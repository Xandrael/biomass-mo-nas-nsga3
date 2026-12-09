import copy
import csv
import json
import logging
import math
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.core.mutation import Mutation
from pymoo.core.problem import ElementwiseProblem
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions
from torchvision import transforms
from tqdm import tqdm

import globals
from tinynas.mcunet.tinynas.elastic_nn.networks.ofa_proxyless import OFAProxylessNASNets
from tinynas.mcunet.utils.bn_utils import set_running_statistics
from utils.common import ResizedLoader, scale_back_up, scale_down, set_seed, to_kb, scale_back_up_rmse, scale_down_rmse
from utils.dataloader import build_loaders
from utils.profile import count_net_flops, profile_config, profile_tinyengine_new
from utils.pymoo_utils import CompletelyRandomMutation, RandomResettingMutation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Monolith time


def evaluate_config(
        model,
        config,
        train_loader,
        val_loader,
        resolution,
        is_multi):

    sram_bytes, flash_bytes, flops = profile_config(model, config, resolution)
    model.set_active_subnet(
        wid=config["wid"], ks=config["ks"], e=config["e"], d=config["d"]
    )

    if is_multi:
        active_train_loader = ResizedLoader(train_loader, resolution)
    else:
        active_train_loader = train_loader

    set_running_statistics(model, active_train_loader, maximum_iter=20)


    # Changed: regression metric
    model.eval()
    squared_error_sum = 0.0
    sample_count = 0

    with torch.no_grad():
        for data, target in val_loader:
            # Changed: to float
            data, target = data.to(device).float(), target.to(device).float().view(-1,1)

            if data.shape[-2:] != (resolution, resolution):
                data = F.interpolate(
                    data,
                    size=(resolution, resolution),
                    mode="bilinear",
                    align_corners=False,
                )


            output = model(data)

            squared_error_sum += ((output - target) ** 2).sum().item()
            sample_count += target.numel()



    rmse = (
            (squared_error_sum / sample_count) ** 0.5
            * globals.TARGET_SCALE
    )
    # Changed: was need to fix learning process
    if not math.isfinite(rmse):
        raise ValueError(f"Invalid RMSE: {rmse}")

    return rmse, sram_bytes, flash_bytes, flops




def decode_config(x, widths, resolutions, len_ks, len_e, len_d, is_multi):
    ks_choices = [3, 5, 7]
    e_choices = [3, 4, 6]
    d_choices = [2, 3, 4]

    x = np.round(x).astype(int)

    if is_multi:
        wid_idx = x[0]
        res_idx = x[1]
        res = resolutions[res_idx]
        idx = 2
    else:
        wid_idx = 0
        res = resolutions[0]
        idx = 0

    ks = [ks_choices[x[i]] for i in range(idx, idx + len_ks)]
    idx += len_ks
    e = [e_choices[x[i]] for i in range(idx, idx + len_e)]
    idx += len_e
    d = [d_choices[x[i]] for i in range(idx, idx + len_d)]

    return {"wid": wid_idx, "ks": ks, "e": e, "d": d, "res": res}


class NASProblem(ElementwiseProblem):
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        dummy_config,
        widths,
        resolutions,
        sram_limit,
        flash_limit,
        is_multi,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.widths = widths
        self.resolutions = resolutions
        self.sram_limit = sram_limit
        self.flash_limit = flash_limit
        self.is_multi = is_multi

        self.len_ks = len(dummy_config["ks"])
        self.len_e = len(dummy_config["e"])
        self.len_d = len(dummy_config["d"])

        if self.is_multi:
            n_var = 2 + self.len_ks + self.len_e + self.len_d
            xl = np.zeros(n_var)
            xu = np.array(
                [len(widths) - 1, len(resolutions) - 1]
                + [2] * self.len_ks
                + [2] * self.len_e
                + [2] * self.len_d
            )
        else:
            n_var = self.len_ks + self.len_e + self.len_d
            xl = 0
            xu = 2

        super().__init__(
            n_var=n_var,
            n_obj=4,
            n_ieq_constr=2,
            xl=xl,
            xu=xu,
        )

    def _evaluate(self, x, out, *args, **kwargs):
        config = decode_config(
            x,
            self.widths,
            self.resolutions,
            self.len_ks,
            self.len_e,
            self.len_d,
            self.is_multi,
        )
        res = config.pop("res")
        # Changed: rmse added
        rmse, sram, flash, flops = evaluate_config(
            self.model,
            config,
            self.train_loader,
            self.val_loader,
            res,
            self.is_multi
        )

        scaled_rmse, scaled_sram, scaled_flash, scaled_flops = (
            scale_down_rmse(rmse, sram, flash, flops)
        )
        # Changed: rmse instead of acc
        out["F"] = [
            scaled_rmse,
            scaled_flash,
            scaled_sram,
            scaled_flops
        ]
        out["G"] = [
            (sram - self.sram_limit) / self.sram_limit,
            (flash - self.flash_limit) / self.flash_limit,
        ]


def main(
    supernet_path: str,
    model_dir: str,
    json_path: str,
    dataset: str = "biomass", # Changed: added
    resolutions: list = [24], # Changed: was 144
    widths: list = [0.5],
    pop_size: int = 100,
    generations: int = 50,
    sram_limit: float = 320,
    flash_limit: float = 1024,
    seed: int = 1602,
    algo_name: str = "nsga3",
    kfold_id: int = 1,# Changed: added
    n_partitions: int = 8,
):
    set_seed(seed)
    sram_limit = sram_limit * 1024
    flash_limit = flash_limit * 1024

    is_multi = len(widths) > 1 or len(resolutions) > 1

    save_path = supernet_path

    logger.info(f"Loading Pre-trained Supernet: {save_path}...")
    model = OFAProxylessNASNets(
        # Changed: new condition for biomass
        n_classes=2 if dataset == "vww" else 10 if dataset == "cifar" else 1 if dataset=="biomass" else 35,
        width_mult_list=widths,
        ks_list=[3, 5, 7],
        expand_ratio_list=[3, 4, 6],
        depth_list=[2, 3, 4],
        no_mix_layer=True,
        dropout_rate=0,
        in_channels=globals.INPUT_CHANNELS if dataset == "biomass" else 3, # Changed: added

    ).to(device)

    model.load_state_dict(torch.load(save_path, map_location=device))

    loader_res = max(resolutions) if is_multi else resolutions[0]
    train_loader = build_loaders(
        dataset, resolution=loader_res, seed=seed, split="train", batch_size=64, kfold_id=kfold_id,
    )
    val_loader = build_loaders(
        dataset, resolution=loader_res, seed=seed, split="val", batch_size=64, kfold_id=kfold_id,
    )

    dummy_config = model.sample_active_subnet()
    problem = NASProblem(
        model,
        train_loader,
        val_loader,
        dummy_config,
        widths=widths,
        resolutions=resolutions,
        sram_limit=sram_limit,
        flash_limit=flash_limit,
        is_multi=is_multi,
    )

    algo_name_lower = algo_name.lower()

    ref_dirs = get_reference_directions("das-dennis", 4, n_partitions=n_partitions)
    H = len(ref_dirs)
    actual_pop_size = math.ceil(H / 4) * 4
    logger.info(
        f"Overwriting requested pop_size ({pop_size}) to {actual_pop_size} "
        f"to match the NSGA-III reference directions (H={H}) rounded to nearest multiple of 4."
        f"Even if NSGA-III is not used (e.g. random or smsemoa)"
    )

    xl = (
        np.array(problem.xl)
        if isinstance(problem.xl, (list, np.ndarray))
        else np.full(problem.n_var, problem.xl)
    )
    xu = (
        np.array(problem.xu)
        if isinstance(problem.xu, (list, np.ndarray))
        else np.full(problem.n_var, problem.xu)
    )

    X_init = np.random.randint(
        low=xl, high=xu + 1, size=(actual_pop_size, problem.n_var)
    )

    X_init[0] = xl
    X_init[1] = xu

    sampling = X_init

    # Set up Algorithms and specific Evolutionary Operators
    if algo_name_lower == "smsemoa":
        crossover = UniformCrossover(prob=0.9)
        mutation = RandomResettingMutation(prob=0.1)
        algorithm = SMSEMOA(
            pop_size=actual_pop_size,
            sampling=sampling,
            crossover=crossover,
            mutation=mutation,
            eliminate_duplicates=True,
        )
    elif algo_name_lower == "nsga3":
        crossover = UniformCrossover(prob=0.9)
        mutation = RandomResettingMutation(prob=0.1)
        algorithm = NSGA3(
            ref_dirs=ref_dirs,
            pop_size=actual_pop_size,
            sampling=sampling,
            crossover=crossover,
            mutation=mutation,
            eliminate_duplicates=True,
        )
    elif algo_name_lower == "random":
        # sike, no crossover happening
        crossover = SBX(prob=0.0, eta=20, vtype=int, repair=RoundingRepair())
        mutation = CompletelyRandomMutation()
        # we use nsga2 as container do keep our PF for us. Technically, I think random search has a global archive but in the logs the front of the curretn generation never got over the popsize
        algorithm = NSGA2(
            pop_size=actual_pop_size,
            sampling=sampling,
            crossover=crossover,
            mutation=mutation,
            eliminate_duplicates=True,
        )
    else:
        raise ValueError(
            f"Unsupported algorithm '{algo_name}'. Please choose from: smsemoa, nsga3, random"
        )

    logger.info(
        f"Starting {algo_name.upper()} Evolution for {generations} generations..."
    )
    res = minimize(
        problem,
        algorithm,
        ("n_gen", generations),
        seed=seed,
        verbose=True,
        save_history=True,
    )

    if res.X is None:
        logger.error(
            "No architectures found that satisfy your SRAM and Flash constraints!"
        )
        return

    pareto_history_rows = []

    if res.history is not None:
        logger.info("Collecting Pareto fronts across generations...")
        for algo in res.history:
            F_gen = algo.opt.get("F")
            gen_num = algo.n_gen

            if F_gen.ndim == 1:
                F_gen = [F_gen]
            # Changed: acc in names changed with rmse
            for f in F_gen:
                raw_rmse, raw_sram, raw_flash, raw_flops = scale_back_up_rmse(
                    f[0], f[2], f[1], f[3]
                )

                pareto_history_rows.append(
                    {
                        "Generation": gen_num,
                        "RMSE": raw_rmse,
                        "SRAM": raw_sram,
                        "Flash": raw_flash,
                        "FLOPs": raw_flops,
                    }
                )

    if res.F.ndim == 1:
        X_pareto, F_pareto = [res.X], [res.F]
    else:
        X_pareto, F_pareto = res.X, res.F

    pareto_archive = []
    for x, f in zip(X_pareto, F_pareto):
        config = decode_config(
            x,
            widths,
            resolutions,
            problem.len_ks,
            problem.len_e,
            problem.len_d,
            is_multi,
        )

        raw_rmse, raw_sram, raw_flash, raw_flops = scale_back_up_rmse(f[0], f[2], f[1], f[3])

        pareto_archive.append(
            {
                "rmse": raw_rmse,
                "flash": raw_flash,
                "sram": raw_sram,
                "flops": raw_flops,
                "config": config,
            }
        )

    pareto_archive.sort(key=lambda x: x["rmse"])#, reverse=True)
    models_to_save = pareto_archive

    save_dir = Path(model_dir)

    if save_dir.exists() and save_dir.is_dir():
        shutil.rmtree(save_dir)

    save_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        f"Evolution complete. Saving all Pareto model(s) to {save_dir.absolute()}..."
    )

    history_path = Path(json_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    csv_path = history_path.with_name(f"{history_path.stem}_history.csv")
    with open(csv_path, "w", newline="") as csvfile:
        fieldnames = ["Generation", "RMSE", "SRAM", "Flash", "FLOPs"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for row in pareto_history_rows:
            writer.writerow(row)
    logger.info(f"Saved raw Pareto fronts across generations to {csv_path}")

    for i, p in enumerate(models_to_save):
        rmse_str = f"{p['rmse']:.2f}".replace(".", "p")

        res_val = p["config"].pop("res")

        if is_multi:
            model_id = (
                f"rank{i+1}_rmse{rmse_str}_sram{int(to_kb(p['sram']))}k_res{res_val}"
            )
        else:
            model_id = f"rank{i+1}_rmse{rmse_str}_sram{int(to_kb(p['sram']))}k"

        model.set_active_subnet(
            wid=p["config"]["wid"],
            ks=p["config"]["ks"],
            e=p["config"]["e"],
            d=p["config"]["d"],
        )
        subnet = model.get_active_subnet(preserve_weight=True).to(device)

        subnet.train()
        if is_multi:
            active_train_loader = ResizedLoader(train_loader, res_val)
        else:
            active_train_loader = train_loader

        set_running_statistics(subnet, active_train_loader, maximum_iter=100)
        subnet.eval()

        torch.save(subnet.state_dict(), save_dir / f"{model_id}.pth")

        final_config = copy.deepcopy(subnet.config)
        #if is_multi:
        final_config["resolution"] = res_val

        with open(save_dir / f"{model_id}.json", "w") as f:
            json.dump(final_config, f, indent=4)

    logger.info(
        f"Export finished. Saved {len(models_to_save)} model(s) and Pareto metrics."
    )
