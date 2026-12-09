import argparse
import logging
import sys
import time
from datetime import timedelta

from tinynas.eval_search_space_constraints import main as eval_constraints_main
from tinynas.evo import main as evo_main
from tinynas.evo_moo import main as evo_moo_main
from tinynas.get_space_metrics import main as get_space_metrics_main
from tinynas.train_supernet import main as train_supernet_main

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
    datefmt="%m/%d/%Y %I:%M:%S %p",
)
logging.getLogger("mcunet").setLevel(logging.INFO)
logger = logging.getLogger(__name__)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


class TinyNASPipeline:
    # aint pretty but it works
    def __init__(self, args: argparse.Namespace):
        self.args = args
        # Changed: new condition biomass
        if self.args.dataset == "biomass":

            if self.args.wid is None:
                self.args.wid = [0.5]

            if self.args.res is None:
                self.args.res = [24]

            if self.args.algo_name is None:
                self.args.algo_name = "nsga3"

            if self.args.test:
                self.args.n_partitions = 2



        self.is_v2 = False
        if (
            self.args.wid is not None
            and isinstance(self.args.wid, list)
            and len(self.args.wid) > 1
        ):
            self.is_v2 = True
        if (
            self.args.res is not None
            and isinstance(self.args.res, list)
            and len(self.args.res) > 1
        ):
            self.is_v2 = True

        if self.is_v2 and self.args.algo_name is None:
            logger.warning("No algo_name given")
            sys.exit(0)

        if not self.is_v2:
            if isinstance(self.args.wid, list):
                self.args.wid = self.args.wid[0] if len(self.args.wid) > 0 else None
            if isinstance(self.args.res, list):
                self.args.res = self.args.res[0] if len(self.args.res) > 0 else None

        if self.args.dataset == "gsc":
            self.args.epochs = 100
            logger.info("Dataset is 'gsc'. Overriding epochs to 100.")
        elif self.args.dataset == "cifar":
            self.args.epochs = 200
            logger.info("Dataset is 'cifar'. Overriding epochs to 200.")
        elif self.args.dataset == "vww":
            logger.info(f"Dataset is 'vww'. Using epochs: {self.args.epochs}")

        if self.args.test:
            self.args.epochs = 1
            self.args.gen = 1
            if self.args.wid is None:
                self.args.wid = 0.2
            if self.args.res is None:
                self.args.res = 32
            logger.warning("test is TRUE! Overriding epochs and generations to 1.")
        else:
            if self.args.wid is None or self.args.res is None:
                logger.warning("No target resolution and/or width given.")
                sys.exit(0)

    def _run_step(self, step_name: str, func: callable, **kwargs):
        """helper to execute a step with logging, kwargs, and time tracking."""
        logger.info(f"--- Starting: {step_name} ---")

        start_time = time.perf_counter()

        try:
            result = func(**kwargs)

            elapsed_time = time.perf_counter() - start_time
            formatted_time = str(timedelta(seconds=int(elapsed_time)))

            logger.info(
                f"--- Completed: {step_name} | Elapsed Time: {formatted_time} ---\n"
            )

            return result
        except Exception as e:
            logger.error(f"Pipeline failed at {step_name} with error: {e}")
            sys.exit(1)

    # Changed: new folder for each new iteration fold
    @property
    def dataset_path(self):
        if self.args.dataset == "biomass":
            return f"biomass/fold_{self.args.kfold_id}"

        return self.args.dataset

    # Changed: all properties below have changed path with dataset_path
    @property
    def _space_str(self):
        min_wid, max_wid = min(self.args.wid), max(self.args.wid)
        min_res, max_res = min(self.args.res), max(self.args.res)

        return f"w{min_wid}-{max_wid}_r{min_res}-{max_res}"


    @property
    def output_csv(self):
        suffix = "-sw" if self.args.sandwich else ""

        if self.is_v2:
            return f"results_new/csv/{self.dataset_path}/{self.args.dataset}_big-sp{suffix}-{self.args.algo_name}_evo-seed_{self.args.evo_seed}_seed_{self.args.seed}_{self._space_str}"

        else:
            algo = self.args.algo_name if self.args.algo_name is not None else "mcunet"

            return f"results_new/csv/{self.dataset_path}/{self.args.dataset}_{algo}{suffix}_evo-seed_{self.args.evo_seed}_seed_{self.args.seed}_wid_{self.args.wid}-res_{self.args.res}"


    @property
    def supernet_path(self):
        suffix = "-sw" if self.args.sandwich else ""

        if self.is_v2:
            return f"models_new/mcunet_models/{self.dataset_path}/supernet{suffix}_seed_{self.args.seed}_{self._space_str}.pth"

        else:
            return f"models_new/mcunet_models/{self.dataset_path}/supernet{suffix}_seed_{self.args.seed}_wid_{self.args.wid}-res_{self.args.res}.pth"


    @property
    def model_dir(self):
        suffix = "-sw" if self.args.sandwich else ""

        if self.is_v2:
            return f"models_new/mcunet_models/{self.dataset_path}/big-sp-{self.args.algo_name}{suffix}_evo-seed_{self.args.evo_seed}_seed_{self.args.seed}_{self._space_str}"

        else:
            algo = self.args.algo_name if self.args.algo_name is not None else "mcunet"

            return f"models_new/mcunet_models/{self.dataset_path}/{algo}{suffix}_evo-seed_{self.args.evo_seed}_seed_{self.args.seed}_wid_{self.args.wid}-res_{self.args.res}"

    def get_space_metrics(self):
        if self.args.run_float_dict:
            self._run_step(
                "Get Space Metrics",
                get_space_metrics_main,
                num_samples=self.args.num_samples,
                dataset=self.args.dataset,
                seed=self.args.seed,
            )

    def eval_constraints(self):
        self._run_step(
            "Evaluate Search Space Constraints",
            eval_constraints_main,
            sram_limit_kb=self.args.sram,
            flash_limit_kb=self.args.flash,
            num_samples=self.args.num_samples,
        )

    def train_supernet(self):
        widths_list = (
            self.args.wid if isinstance(self.args.wid, list) else [self.args.wid]
        )
        res_list = self.args.res if isinstance(self.args.res, list) else [self.args.res]

        base_args = {
            "dataset": self.args.dataset,
            "epochs": self.args.epochs,
            "seed": self.args.seed,
            "supernet_path": self.supernet_path,
            "resolutions": res_list,
            "widths": widths_list,
            "sandwich": self.args.sandwich,
        }
        # Changed: new condition
        if self.args.dataset == "biomass":
            base_args.update(
                {
                    "kfold_id": self.args.kfold_id,
                    "batch_size": self.args.batch_size,
                    "micro_batch_size": self.args.micro_batch_size,
                    "workers": self.args.workers,
                    "lr": self.args.lr,
                    "optimizer": self.args.optimizer,
                }
            )


        self._run_step("Train Supernet", train_supernet_main, **base_args)

    def run_evolution(self):
        base_args = {
            "dataset": self.args.dataset,
            "pop_size": self.args.pop,
            "generations": self.args.gen,
            "sram_limit": self.args.sram,
            "flash_limit": self.args.flash,
            "seed": self.args.evo_seed,
            "model_dir": self.model_dir,
            "json_path": f"{self.output_csv}.json",
            "supernet_path": self.supernet_path,
        }

        is_moo = self.is_v2 or self.args.algo_name is not None

        if is_moo:
            base_args.update(
                {
                    "widths": self.args.wid if self.is_v2 else [self.args.wid],
                    "resolutions": self.args.res if self.is_v2 else [self.args.res],
                    "algo_name": self.args.algo_name,
                }
            )

            # Changed: new condition
            if self.args.dataset == "biomass":
                base_args.update(
                    {
                        "kfold_id": self.args.kfold_id,
                        "n_partitions": self.args.n_partitions,
                    }
                )


            self._run_step("Evo Moo", evo_moo_main, **base_args)
        else:
            base_args.update(
                {
                    "width": self.args.wid,
                    "resolution": self.args.res,
                }
            )
            self._run_step("Evo", evo_main, **base_args)

    def export_tflite(self):

        from tinynas.to_tflite import main as to_tflite

        base_args = {
            "directory": self.model_dir,
            "seed": self.args.seed,
            "dataset": self.args.dataset,
        }

        if not self.is_v2:
            base_args["resolution"] = self.args.res

        if self.args.dataset == "biomass":
            base_args["kfold_id"] = self.args.kfold_id

        self._run_step("To tflite", to_tflite, **base_args)

    def profile(self):

        from utils.profile_pipeline import (
            main as profiler_main_v1
        )

        base_args = {
            "directory": self.model_dir,
            "dataset": self.args.dataset,
            "output_csv": self.output_csv + ".csv",
            "kfold_id": self.args.kfold_id, # Changed: added
            "seed": self.args.seed,
            "split": "val" if self.args.test else "test", # Changed:added
        }

        self._run_step(
            "Profiler",
            profiler_main_v1,
            **base_args
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Changed: biomass added
    parser.add_argument(
        "--dataset", type=str, choices=["vww", "gsc", "cifar", "biomass"], default="biomass"
    )
    parser.add_argument("--seed", type=int, default=1602)
    parser.add_argument("--evo_seed", type=int, default=1)
    parser.add_argument("--test", type=str2bool, nargs="?", const=True, default=False)

    parser.add_argument(
        "--sandwich", type=str2bool, nargs="?", const=True, default=False
    )

    parser.add_argument("--sram", type=int, default=320)
    parser.add_argument("--flash", type=int, default=1024)

    parser.add_argument("--res", type=int, nargs="+", default=None)
    parser.add_argument("--wid", type=float, nargs="+", default=None)

    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--num_samples_required_for_plot", type=int, default=1)
    parser.add_argument(
        "--zero_invalid", type=str2bool, nargs="?", const=True, default=True
    )
    parser.add_argument(
        "--run_float_dict", type=str2bool, nargs="?", const=True, default=False
    )
    parser.add_argument(
        "--algo_name", type=str, choices=["random", "nsga3", "smsemoa"], default=None
    )




    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--pop", type=int, default=100)
    parser.add_argument("--gen", type=int, default=30)



    args = parser.parse_args()

    logger.info(f"initializing pipeline with args: {vars(args)}")

    pipeline_start_time = time.perf_counter()

    pipeline = TinyNASPipeline(args)

    # search space optimization is excluded from the reproduction
    # pipeline.get_space_metrics()
    # pipeline.eval_constraints()

    pipeline.train_supernet()
    pipeline.run_evolution()
    pipeline.export_tflite()
    pipeline.profile()

    total_time = time.perf_counter() - pipeline_start_time
    formatted_total = str(timedelta(seconds=int(total_time)))

    logger.info(f"=== Total Pipeline Wall Clock Time: {formatted_total} ===")
