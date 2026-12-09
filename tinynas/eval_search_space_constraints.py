import logging
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils.common import set_seed

logger = logging.getLogger(__name__)


def load_metrics(filepath: Path) -> dict:
    with filepath.open("rb") as f:
        data_dict = pickle.load(f)
    logger.info(f"Data successfully loaded from {filepath}")
    return data_dict


def filter_search_spaces(
    all_metrics: dict,
    sram_limit: int,
    flash_limit: int,
    sram_key: str = "sram",
    flash_key: str = "flash",
) -> dict:
    valid_flops_by_space = {}

    for space, networks in all_metrics.items():
        valid_flops = [
            net["flops"]
            for net in networks
            if net[sram_key] <= sram_limit and net[flash_key] <= flash_limit
        ]

        if valid_flops:
            valid_flops_by_space[space] = valid_flops

    return valid_flops_by_space

# Changed: new path added
def main(
    sram_limit_kb: int = 320,
    flash_limit_kb: int = 1024,
    num_samples: int = 1000,
    input_file: str = "tinynas/all_sampled_networks_metrics.pkl",
    seed: int = 1602,
):
    set_seed(seed)

    input_path = Path(input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"Cannot find input file at {input_path}")

    all_space_metrics = load_metrics(input_path)

    standard_valid_flops_main = filter_search_spaces(
        all_metrics=all_space_metrics,
        sram_limit=sram_limit_kb,
        flash_limit=flash_limit_kb,
    )

    if not standard_valid_flops_main:
        logger.warning(
            "No valid search spaces found under standard constraints for the final decision."
        )
        return None

    best_space = max(
        standard_valid_flops_main.keys(),
        key=lambda k: np.sum(standard_valid_flops_main[k]) / num_samples,
    )

    logger.info(
        f"Optimal Search Space S* found: Width {best_space[1]}, Resolution {best_space[0]}"
    )

    return best_space[1], best_space[0]
