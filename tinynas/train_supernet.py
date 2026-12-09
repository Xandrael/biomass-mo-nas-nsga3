import logging
import random
from pathlib import Path
from random import sample

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

import globals
from tinynas.mcunet.tinynas.elastic_nn.networks.ofa_proxyless import OFAProxylessNASNets
from tinynas.mcunet.utils.bn_utils import set_running_statistics
from tinynas.mcunet.utils.common_tools import AverageMeter, accuracy
from utils.common import ResizedLoader, set_seed
from utils.dataloader import build_loaders

logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_optimizer(model_params, lr: float, opt_type: str):
    if opt_type == "sgd":
        return optim.SGD(model_params, lr=lr, momentum=0.9, weight_decay=5e-5)
    else:
        return optim.Adam(model_params, lr=lr, weight_decay=5e-5)

# Changed: funk to resize image, because native code uses 144px but our pics are 20-25px
def resize_if_needed(data, resolution):

    if data.shape[-2:] == (resolution, resolution):
        return data

    return F.interpolate(
        data,
        size=(resolution, resolution),
        mode="bilinear",
        align_corners=False
    )




# Changed: funktion for data augmentation is added
# random modification for each batch
def augment_biomass_batch(data):
    augmented = []

    for image in data:


        # Horizontal flipping
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=([2]))

        # vertical flipping
        if torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=([1]))

        # random rotation

        k = torch.randint(0, 4, (1,)).item()
        image = torch.rot90(image, k=k, dims=([1,2]))
        augmented.append(image)

    return torch.stack(augmented, dim=0)











def train_phase1(
    model,
    train_loader,
    criterion,
    optimizer,
    max_wid_idx: int,
    max_res: int,
    accumulation_steps: int,
    augmentation: bool = False,
):
    model.train()
    train_loss = AverageMeter()
    #train_top1 = AverageMeter()

    model.set_active_subnet(wid=max_wid_idx, ks=7, e=6, d=4)

    optimizer.zero_grad()

    for batch_idx, (data, target) in enumerate(train_loader):
        ## Changed: data to float

        if augmentation:
            data = augment_biomass_batch(data)

        data, target = data.to(device).float(), target.to(device).float().view(-1,1)

        data = resize_if_needed(data, max_res)

        output = model(data)
        loss = criterion(output, target)

        # was needed, because there were issues with NaNs during code execution
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss in Phase 1, batch {batch_idx}"
            )

        scaled_loss = loss / accumulation_steps
        scaled_loss.backward()

        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(
            train_loader
        ):
            optimizer.step()
            optimizer.zero_grad()
        # Changed: disabled accuracy metrics
        #top1 = accuracy(output, target, topk=(1,))[0]
        train_loss.update(loss.item(), data.size(0))
        #train_top1.update(top1.item(), data.size(0))

    return train_loss.avg#, train_top1.avg


def train_phase2(
    model,
    train_loader,
    criterion,
    optimizer,
    max_wid_idx: int,
    resolutions: list,
    accumulation_steps: int = 1,
    sandwich: bool = False,
    augmentation: bool = False,
):
    model.train()
    train_loss = AverageMeter()
    #train_top1 = AverageMeter()

    max_res = max(resolutions)
    min_res = min(resolutions)

    optimizer.zero_grad()

    for batch_idx, (data, target) in enumerate(train_loader):

        if augmentation:
            data = augment_biomass_batch(data)

        data, target = data.to(device).float(), target.to(device).float().view(-1,1)
        total_batch_loss = 0.0

        model.set_active_subnet(wid=max_wid_idx, ks=7, e=6, d=4)
        data_max = resize_if_needed(data, max_res)
        output_max = model(data_max)




        if sandwich:
            loss_max = criterion(output_max, target)

            if not torch.isfinite(loss_max):
                raise FloatingPointError("Non-finite loss_max")

            (loss_max / (4 * accumulation_steps)).backward()
            total_batch_loss += loss_max.item() / 4

            model.set_active_subnet(wid=0, ks=3, e=3, d=2)
            data_min = resize_if_needed(data, min_res)
            output_min = model(data_min)

            loss_min = criterion(output_min, target)

            if not torch.isfinite(loss_min):
                raise FloatingPointError("Non-finite loss_min")

            (loss_min / (4 * accumulation_steps)).backward()
            total_batch_loss += loss_min.item() / 4

            num_rand_passes = 2
        else:
            num_rand_passes = 4

        for _ in range(num_rand_passes):
            model.sample_active_subnet()
            rand_res = random.choice(resolutions)
            data_rand = resize_if_needed(data,rand_res)

            output_rand = model(data_rand)
            loss_rand = criterion(output_rand, target)

            if not torch.isfinite(loss_rand):
                raise FloatingPointError("Non-finite loss_rand")

            (loss_rand / (4 * accumulation_steps)).backward()

            total_batch_loss += loss_rand.item() / 4

        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(
            train_loader
        ):
            optimizer.step()
            optimizer.zero_grad()

        #top1 = accuracy(output_max, target, topk=(1,))[0]
        train_loss.update(total_batch_loss, data.size(0))
        #train_top1.update(top1.item(), data.size(0))

    return train_loss.avg#, train_top1.avg


def validate_max(model, val_loader, max_wid_idx: int, max_res: int):
    model.eval()
    model.set_active_subnet(wid=max_wid_idx, ks=7, e=6, d=4)
    #val_top1 = AverageMeter()

    # Changed: RMSE instead of accuracy
    squared_error_sum = 0.0
    sample_count = 0
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device).float(), target.to(device).float().view(-1, 1)
            data = resize_if_needed(data, max_res)
            output = model(data)
            #top1 = accuracy(output, target, topk=(1,))[0]
            #val_top1.update(top1.item(), n=data.size(0))

            squared_error_sum += ((output - target) ** 2).sum().item()
            sample_count += target.numel()

    if sample_count == 0:
        raise ValueError("no samples in validation loader")

    rmse = (
            (squared_error_sum / sample_count) ** 0.5
            * globals.TARGET_SCALE
    )
    return rmse


def validate(
    model,
    val_loader,
    train_loader,
    max_wid_idx: int,
    resolutions: list,
    seed: int = 1602,
    sandwich: bool = False,
):
    model.eval()
    rng_state = random.getstate()
    random.seed(seed)

    if sandwich:
        subnets_to_evaluate = {
            "max": {
                "wid": max_wid_idx,
                "ks": 7,
                "e": 6,
                "d": 4,
                "res": max(resolutions),
            },
            "min": {"wid": 0, "ks": 3, "e": 3, "d": 2, "res": min(resolutions)},
        }
        rand_evals = 2
    else:
        subnets_to_evaluate = {}
        rand_evals = 4

    for i in range(1, rand_evals + 1):
        rand_config = model.sample_active_subnet()
        subnets_to_evaluate[f"rand_{i}"] = {
            "wid": rand_config.get("wid", max_wid_idx),
            "ks": rand_config.get("ks"),
            "e": rand_config.get("e"),
            "d": rand_config.get("d"),
            "res": random.choice(resolutions),
        }

    random.setstate(rng_state)

    results = {}
    #overall_avg_acc = 0.0




    #
    for name, config in subnets_to_evaluate.items():
        #!!!!!
        res = config["res"]
        model.set_active_subnet(
            wid=config["wid"],
            ks=config["ks"],
            e=config["e"],
            d=config["d"],
        )

        wrapped_train_loader = ResizedLoader(train_loader, res)


        set_running_statistics(model, wrapped_train_loader, maximum_iter=20)
        model.eval()

        #val_top1 = AverageMeter()

        squared_error_sum = 0.0
        sample_count = 0
        # Changed: regression instead of accuracy
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device).float(), target.to(device).float().view(-1, 1)
                data = resize_if_needed(data, res)

                output = model(data)
                #top1 = accuracy(output, target, topk=(1,))[0]
                #val_top1.update(top1.item(), n=data.size(0))

                squared_error_sum += ((output - target) ** 2).sum().item()
                sample_count += target.numel()

        if sample_count == 0:
            raise ValueError("no samples in validation loader")
        rmse = (
                (squared_error_sum / sample_count) ** 0.5
                * globals.TARGET_SCALE
        )

        results[name] = rmse

    if not results:
        raise ValueError("no subnet configs were evaluaed")

        #results[name] = val_top1.avg
        #overall_avg_acc += val_top1.avg
    overall_avg_rmse = sum(results.values()) / len(results)
    #overall_avg_acc /= len(subnets_to_evaluate)

    return overall_avg_rmse, results


def main(
    supernet_path: str,
    dataset: str = "biomass", # Changed: biomass as basecase
    batch_size: int = 64, ### 256 # Changed: size reduction due to little data sample
    micro_batch_size: int = 8, ### 64
    workers: int = globals.NUM_WORKERS,
    epochs: int = 30,
    lr: float = 0.05,
    optimizer: str = "sgd",
    resolutions: list = [24], # Changed: was 144
    widths: list = [0.5],
    seed: int = 1602,
    sandwich: bool = False,
    kfold_id = 1, # Changed: added
    augmentation: bool = False,
):
    set_seed(seed)

    accumulation_steps = max(1, batch_size // micro_batch_size)
    scaled_lr = lr * (batch_size / 256.0)

    max_res = max(resolutions)
    min_res = min(resolutions)

    logger.info(
        f"Task: {dataset.upper()} | Optimizer: {optimizer.upper()} | Seed: {seed} | "
        f"Target Batch: {batch_size} (Micro: {micro_batch_size}, Acc Steps: {accumulation_steps}) | "
        f"Scaled LR: {scaled_lr:.4f} | Sandwich: {sandwich} | "
        f"For Widths: {widths} | For Resolutions: {resolutions}"
    )

    max_wid_idx = len(widths) - 1

    model = OFAProxylessNASNets(
        # Changed: biomass added
        n_classes=1 if dataset=="biomass"
        else 2 if dataset == "vww"
        else 10 if dataset == "cifar"
        else 35,

        in_channels=globals.INPUT_CHANNELS if dataset == "biomass" else 3,


        width_mult_list=widths,
        ks_list=[3, 5, 7],
        expand_ratio_list=[3, 4, 6],
        depth_list=[2, 3, 4],
        no_mix_layer=True,
        dropout_rate=0,
    ).to(device)

    train_loader = build_loaders(
        dataset_type=dataset,
        split="train",
        resolution=max_res,
        batch_size=micro_batch_size,
        workers=workers,
        seed=seed,
        kfold_id=kfold_id,# Changed:added
    )

    search_val_loader = build_loaders(
        dataset_type=dataset,
        split="val",
        resolution=max_res,
        batch_size=micro_batch_size,
        workers=workers,
        seed=seed,
        kfold_id=kfold_id, # Changed:added
    )

    criterion = nn.MSELoss().to(device) # Changed: was CrossEntropyLoss

    best_rmse = float("inf") # Changed: was best_acc = 0.0

    opt = get_optimizer(model.parameters(), scaled_lr, optimizer)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    logger.info(f"=== Starting Phase 1: Max Sub-network Training ({epochs} Epochs) ===")
    for epoch in tqdm(range(1, epochs + 1), desc="Phase 1"):
        loss = train_phase1(
            model,
            train_loader,
            criterion,
            opt,
            max_wid_idx,
            max_res,
            accumulation_steps,
            augmentation=augmentation,
        )
        # Changed: regression metric, it was max_val_acc. s.u.
        max_val_rmse = validate_max(model, search_val_loader, max_wid_idx, max_res)
        scheduler.step()
        # Changed: names changed
        logger.info(
            f"Phase 1 Epoch {epoch} | "
            f"Train MSE: {loss * globals.TARGET_SCALE**2:.2f} | "
            f"Train RMSE: {loss**0.5 * globals.TARGET_SCALE:.2f} | "
            f"Max Val RMSE: {max_val_rmse:.2f}"
        )

    logger.info("=== Sorting channel weights by importance (L1-norm) ===")
    model.re_organize_middle_weights()

    phase2_epochs = epochs * 2

    opt = get_optimizer(model.parameters(), scaled_lr, optimizer)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=phase2_epochs)

    logger.info(
        f"=== Starting Phase 2: Super Network Training ({phase2_epochs} Epochs) ==="
    )
    for epoch in tqdm(range(1, phase2_epochs + 1), desc="Phase 2"):
        loss = train_phase2(
            model,
            train_loader,
            criterion,
            opt,
            max_wid_idx,
            resolutions,
            accumulation_steps,
            sandwich,
            augmentation=augmentation,
        )
        # Changed: acc in names changed to rmse
        avg_rmse, rmse_dict = validate(
            model,
            search_val_loader,
            train_loader,
            max_wid_idx,
            resolutions,
            seed,
            sandwich,
        )
        scheduler.step()

        if sandwich:
            val_log_str = f"Avg Val RMSE: {avg_rmse:.2f} | Max RMSE: {rmse_dict.get('max', 0.0):.2f} | Min RMSE: {rmse_dict.get('min', 0.0):.2f}"
        else:
            val_log_str = f"Avg Val RMSE: {avg_rmse:.2f}"


        logger.info(
                f"Phase 2 Epoch {epoch} | "
                f"Train MSE: {loss * globals.TARGET_SCALE ** 2:.3f} | "
                f"Train RMSE: {loss ** 0.5 * globals.TARGET_SCALE:.2f} | "
                f"{val_log_str}")


        if avg_rmse < best_rmse:
            best_rmse = avg_rmse
            save_path = Path(supernet_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            logger.info(f"Saved new best supernet weights to {save_path}!"
                        f"Avg Val RMSE: {best_rmse:.4f} g/m^2")
