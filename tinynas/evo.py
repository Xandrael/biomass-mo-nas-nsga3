import csv
import json
import logging
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm

from tinynas.mcunet.tinynas.elastic_nn.networks.ofa_proxyless import OFAProxylessNASNets
from tinynas.mcunet.utils.bn_utils import set_running_statistics
from utils.common import set_seed, to_kb
from utils.dataloader import build_loaders
from utils.profile import profile_config

logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_config_key(config):
    """Converts a config dict into a hashable string key for caching."""
    ks_str = "".join(map(str, config["ks"]))
    e_str = "".join(map(str, config["e"]))
    d_str = "".join(map(str, config["d"]))
    return f"w{config['wid']}_k{ks_str}_e{e_str}_d{d_str}"


def copy_config(config):
    return {k: list(v) if isinstance(v, list) else v for k, v in config.items()}


def is_valid(model, config, resolution, sram_limit_bytes, flash_limit_bytes, hw_cache):
    """Checks validity against byte limits and caches hardware metrics."""
    config_key = get_config_key(config)

    if config_key not in hw_cache:
        sram_bytes, flash_bytes, flops = profile_config(model, config, resolution)
        hw_cache[config_key] = (sram_bytes, flash_bytes, flops)

    sram_bytes, flash_bytes, _ = hw_cache[config_key]
    return sram_bytes <= sram_limit_bytes and flash_bytes <= flash_limit_bytes


def evaluate_config(model, config, train_loader, val_loader):
    """Evaluates accuracy. Hardware profiling is removed since it's now cached."""
    model.set_active_subnet(
        wid=config["wid"], ks=config["ks"], e=config["e"], d=config["d"]
    )

    set_running_statistics(model, train_loader, maximum_iter=20)

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)

    acc = (correct / total) * 100.0
    return acc


# random choice I guess; they just say 0.1 prob for mutation
def mutate(config, mutation_prob):
    new_config = copy_config(config)
    new_config["ks"] = [
        random.choice([3, 5, 7]) if random.random() < mutation_prob else k
        for k in config["ks"]
    ]
    new_config["e"] = [
        random.choice([3, 4, 6]) if random.random() < mutation_prob else e
        for e in config["e"]
    ]
    new_config["d"] = [
        random.choice([2, 3, 4]) if random.random() < mutation_prob else d
        for d in config["d"]
    ]
    return new_config


# uniform crossover bc they just say crossover
def crossover(p1, p2):
    child = {"wid": random.choice([p1["wid"], p2["wid"]])}
    child["ks"] = [random.choice([k1, k2]) for k1, k2 in zip(p1["ks"], p2["ks"])]
    child["e"] = [random.choice([e1, e2]) for e1, e2 in zip(p1["e"], p2["e"])]
    child["d"] = [random.choice([d1, d2]) for d1, d2 in zip(p1["d"], p2["d"])]
    return child


def main(
    supernet_path: str,
    model_dir: str,
    json_path: str,
    dataset: str = "vww",
    resolution: int = 144,
    width: float = 0.5,
    pop_size: int = 100,
    generations: int = 30,
    num_parents: int = 20,
    mutation_prob: float = 0.1,
    sram_limit: float = 320.0,
    flash_limit: float = 1024.0,
    seed: int = 1602,
):
    set_seed(seed)

    sram_limit_bytes = sram_limit * 1024
    flash_limit_bytes = flash_limit * 1024

    save_path = supernet_path
    width_list = [width]

    logger.info(f"Loading Pre-trained Supernet: {save_path}...")
    model = OFAProxylessNASNets(
        n_classes=2 if dataset == "vww" else 10 if dataset == "cifar" else 35,
        width_mult_list=width_list,
        ks_list=[3, 5, 7],
        expand_ratio_list=[3, 4, 6],
        depth_list=[2, 3, 4],
        no_mix_layer=True,
        dropout_rate=0,
    ).to(device)

    model.load_state_dict(torch.load(save_path, map_location=device))
    train_loader = build_loaders(
        dataset, resolution=resolution, batch_size=64, split="train", seed=seed
    )
    val_loader = build_loaders(
        dataset, resolution=resolution, batch_size=64, split="val", seed=seed
    )

    hw_cache = {}
    eval_cache = {}

    logger.info(f"Initializing Population ({pop_size} valid models)...")
    population = []
    while len(population) < pop_size:
        config = model.sample_active_subnet()
        if is_valid(
            model, config, resolution, sram_limit_bytes, flash_limit_bytes, hw_cache
        ):
            population.append(config)

    global_best_entry = None
    history_rows = []

    for gen in range(generations):
        logger.info(f"=== Generation {gen+1}/{generations} ===")
        scored_population = []

        for config in tqdm(population, desc="Evaluating"):
            config_key = get_config_key(config)

            sram_bytes, flash_bytes, flops = hw_cache[config_key]

            if config_key in eval_cache:
                acc = eval_cache[config_key]
            else:
                acc = evaluate_config(model, config, train_loader, val_loader)
                eval_cache[config_key] = acc

            entry = {
                "acc": acc,
                "sram": sram_bytes,
                "flash": flash_bytes,
                "flops": flops,
                "config": config,
            }
            scored_population.append(entry)

        scored_population.sort(key=lambda x: x["acc"], reverse=True)

        gen_best = scored_population[0]
        if global_best_entry is None or gen_best["acc"] > global_best_entry["acc"]:
            global_best_entry = {
                "acc": gen_best["acc"],
                "sram": gen_best["sram"],
                "flash": gen_best["flash"],
                "flops": gen_best["flops"],
                "config": copy_config(gen_best["config"]),
            }

        history_rows.append(
            {
                "Generation": gen + 1,
                "Accuracy": gen_best["acc"],
                "SRAM": gen_best["sram"],  # Raw bytes
                "Flash": gen_best["flash"],  # Raw bytes
                "FLOPs": gen_best["flops"],  # Raw count
            }
        )

        logger.info(
            f"Gen Best -> Acc: {gen_best['acc']:.2f}% | SRAM: {to_kb(gen_best['sram']):.1f}KB | Flash: {to_kb(gen_best['flash']):.1f}KB"
        )
        logger.info(f"Global Best so far -> Acc: {global_best_entry['acc']:.2f}%")

        # top-20 candidates as parents
        parents = [item["config"] for item in scored_population[:num_parents]]
        new_population = []

        # geneate 50 candidates from crossover
        target_crossover = 50
        while len(new_population) < target_crossover:
            p1, p2 = random.sample(parents, 2)
            child = crossover(p1, p2)
            if is_valid(
                model, child, resolution, sram_limit_bytes, flash_limit_bytes, hw_cache
            ):
                new_population.append(child)

        # generate 50 candidates from mutation
        target_mutation = pop_size
        while len(new_population) < target_mutation:
            p = random.choice(parents)
            child = mutate(p, mutation_prob)
            if is_valid(
                model, child, resolution, sram_limit_bytes, flash_limit_bytes, hw_cache
            ):
                new_population.append(child)

        # replace orld population
        population = new_population

    save_dir = Path(model_dir)

    if save_dir.exists() and save_dir.is_dir():
        shutil.rmtree(save_dir)

    save_dir.mkdir(parents=True, exist_ok=True)

    json_p = Path(json_path)
    csv_file = json_p.with_name(f"{json_p.stem}_history.csv")
    csv_file.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_file, "w", newline="") as csvfile:
        fieldnames = ["Generation", "Accuracy", "SRAM", "Flash", "FLOPs"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        for row in history_rows:
            writer.writerow(row)

    logger.info(f"Saved generational best history to {csv_file}")
    logger.info("Evolution complete. Saving the overall best model...")

    p = global_best_entry
    acc_str = f"{p['acc']:.2f}".replace(".", "p")
    model_id = f"{dataset}_best_acc{acc_str}_sram{int(to_kb(p['sram']))}k"

    model.set_active_subnet(
        wid=p["config"]["wid"],
        ks=p["config"]["ks"],
        e=p["config"]["e"],
        d=p["config"]["d"],
    )
    subnet = model.get_active_subnet(preserve_weight=True).to(device)

    subnet.train()
    set_running_statistics(subnet, train_loader, maximum_iter=100)
    subnet.eval()

    torch.save(subnet.state_dict(), save_dir / f"{model_id}.pth")
    with open(save_dir / f"{model_id}.json", "w") as f:
        json.dump(subnet.config, f, indent=4)

    logger.info(f"Export finished. Path: {save_dir.absolute()}")
