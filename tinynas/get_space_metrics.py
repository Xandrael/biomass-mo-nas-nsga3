import gc
import logging
import multiprocessing as mp
import pickle
import random
import time
import warnings
from itertools import product
import globals
import numpy as np
import torch
from tqdm import tqdm

from tinynas.mcunet.tinynas.elastic_nn.networks.ofa_proxyless import OFAProxylessNASNets
from utils.common import set_seed, to_kb
from utils.profile import count_net_flops, profile_tinyengine_new

logger = logging.getLogger(__name__)

warnings.simplefilter(action="ignore", category=FutureWarning)

SEED = 1602

# gemini helped with the parallelization ton bc otherwise it took forever


def get_flops(subnet, resolution):
    # Changed: was 3 channels
    data_shape = (1, subnet.first_conv.in_channels, resolution, resolution)
    return count_net_flops(subnet, data_shape) / 1e6


worker_super_net = None


def init_worker(dataset, width_mult_list):
    global worker_super_net
    warnings.simplefilter(action="ignore", category=FutureWarning)

    torch.set_num_threads(1)

    worker_super_net = OFAProxylessNASNets(
        # Changed:condition for biomass
        n_classes=1 if dataset=="biomass" else 2 if dataset == "vww" else 10 if dataset == "cifar" else 35,
        width_mult_list=width_mult_list,
        ks_list=[3, 5, 7],
        expand_ratio_list=[3, 4, 6],
        depth_list=[2, 3, 4],
        no_mix_layer=True,
        dropout_rate=0,
        in_channels=globals.INPUT_CHANNELS if dataset == "biomass" else 3,# Changed:added

    )


def process_combination(task_args):
    """
    The function executed by the worker. Processes one full (r, w) combination.
    """
    r, w, w_idx, num_samples = task_args
    global worker_super_net

    task_seed = int(r * SEED + w_idx)

    np.random.seed(task_seed)
    random.seed(task_seed)
    torch.manual_seed(task_seed)

    metrics_for_space = []

    for i in range(num_samples):
        config = worker_super_net.sample_active_subnet()
        worker_super_net.set_active_subnet(
            wid=w_idx, ks=config["ks"], e=config["e"], d=config["d"]
        )
        sampled_subnet = worker_super_net.get_active_subnet(preserve_weight=False)

        sram_te, flash_te = profile_tinyengine_new(sampled_subnet, r)
        flops = get_flops(sampled_subnet, r)

        metrics_for_space.append(
            {
                "config": config,
                "sram": to_kb(sram_te),
                "flash": to_kb(flash_te),
                "flops": flops,
            }
        )

        del sampled_subnet

        if i % 50 == 0:
            gc.collect()

    return (r, w), metrics_for_space


def main(
    num_samples: int = 1000,
    dataset: str = "vww",
    output: str = "src/tinynas/all_sampled_networks_metrics_1602.pkl",
    seed: int = 1602,
):
    set_seed(seed)
    start_time = time.time()
    all_space_metrics = {}

    resolutions = np.arange(32, 225, 16)
    width_m = np.round(np.arange(0.2, 1.1, 0.1), 1)
    combinations = [(int(r), float(w)) for r, w in product(resolutions, width_m)]
    width_list = list(width_m)

    logger.info(f"Preparing {len(combinations)} tasks for parallel processing...")

    tasks = []
    for r, w in combinations:
        w_idx = width_list.index(w)
        tasks.append((r, w, w_idx, num_samples))

    num_cores = max(1, min(mp.cpu_count() - 4, len(tasks)))
    logger.info(f"Launching multiprocessing pool with {num_cores} workers...")

    with mp.Pool(
        processes=num_cores,
        initializer=init_worker,
        initargs=(dataset, width_list),
        maxtasksperchild=1,
    ) as pool:
        # trying to fix tqdm bar which kind of worked lol
        for (r, w), metrics in tqdm(
            pool.imap_unordered(process_combination, tasks), total=len(tasks)
        ):
            all_space_metrics[(r, w)] = metrics

    wall_clock_hrs = (time.time() - start_time) / 3600
    logger.info(f"Finished in {wall_clock_hrs:.2f} hours")

    with open(output, "wb") as f:
        pickle.dump(all_space_metrics, f)
    logger.info(f"Saved to {output}")


if __name__ == "__main__":
    main()
