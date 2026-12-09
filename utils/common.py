import copy
import json
import os
import random

import numpy as np
import tensorflow as tf
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
from torchprofile import profile_macs

import globals
from tinynas.mcunet.tinynas.nn.networks import ProxylessNASNets


def load_yaml(filepath):
    """
    replacement for closed source load_yaml lol
    ARS MOBOpt uses this function which is closed source and hwile this worked the actual function might actually have done more or the authors changed the code prior to the release bc some names in the config files were worng when read like this
    """
    import yaml

    with open(filepath, "r") as f:
        config = yaml.safe_load(f)

    return config


def format_bytes(size):
    # 2^10 = 1024
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} PB"


def to_kb(size_in_bytes):
    return size_in_bytes / 1024


def kb_to_bytes(kb):
    return kb * 1024


def bytes_to_mb(size_in_bytes):
    return size_in_bytes / (1024**2)


def set_seed(seed: int = 1602):
    """sets the seed"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tf.random.set_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU, i.e., palma

        cudnn.benchmark = False
        cudnn.deterministic = True

        torch.use_deterministic_algorithms(True, warn_only=True)

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    os.environ["PYTHONHASHSEED"] = str(seed)


class ResizedLoader:
    def __init__(self, loader, res):
        self.loader = loader
        self.res = res

    def __iter__(self):
        for batch in self.loader:
            data, *other = batch # Changed: *other supports batches with different cample count, so dataset is little

            if data.shape[-2:] != (self.res, self.res):

                data = F.interpolate(data, size=(self.res, self.res), mode="bilinear", align_corners=False)


            yield data, *other # Changed: *other added

    def __len__(self): # added
        return len(self.loader)

def scale_down(acc, sram, flash, flops):
    acc_min, acc_max = globals.BOUND_ACCURACY
    scaled_acc = (acc_max - acc) / (acc_max - acc_min)

    sram_min, sram_max = globals.BOUND_RAM
    scaled_sram = (sram - sram_min) / (sram_max - sram_min)

    flash_min, flash_max = globals.BOUND_ROM
    scaled_flash = (flash - flash_min) / (flash_max - flash_min)

    flops_min, flops_max = globals.BOUND_FLOPS
    scaled_flops = (flops - flops_min) / (flops_max - flops_min)

    return scaled_acc, scaled_sram, scaled_flash, scaled_flops


def scale_back_up(scaled_acc, scaled_sram, scaled_flash, scaled_flops):
    acc_min, acc_max = globals.BOUND_ACCURACY
    raw_acc = acc_max - (scaled_acc * (acc_max - acc_min))

    sram_min, sram_max = globals.BOUND_RAM
    raw_sram = (scaled_sram * (sram_max - sram_min)) + sram_min

    flash_min, flash_max = globals.BOUND_ROM
    raw_flash = (scaled_flash * (flash_max - flash_min)) + flash_min

    flops_min, flops_max = globals.BOUND_FLOPS
    raw_flops = (scaled_flops * (flops_max - flops_min)) + flops_min

    return raw_acc, raw_sram, raw_flash, raw_flops


def rm_bn_from_net(net):
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
            m.forward = lambda x: x
            del m.weight
            del m.bias
            del m.running_mean
            del m.running_var


def get_net_device(net):
    return next(net.parameters()).device


def rm_bn(module):
    module_output = module
    if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
        module_output = nn.Identity()
    for name, child in module.named_children():
        module_output.add_module(name, rm_bn(child))
    return module_output


def load_mcunet_baseline_model(
    path="models/mcunet_models/vww/baselines/big",
):
    # net_config = "models/mcunet_models/vww/baselines/mcunet-320kb-1mb_vww.json"
    # pth_path = "models/mcunet_models/vww/baselines/mcunet-320kb-1mb_vww.pth"
    net_config = path + ".json"
    pth_path = path + ".pth"

    with open(net_config, "r") as f:
        cfg = json.load(f)

    model = ProxylessNASNets.build_from_config(cfg)
    if pth_path != "None":
        checkpoint = torch.load(pth_path, map_location="cpu")

        if "state_dict" in checkpoint:
            sd = checkpoint["state_dict"]
        else:
            sd = checkpoint

        model.load_state_dict(sd)

    return model, cfg["resolution"]


# Changed: new method added to support Regression
def scale_down_rmse(rmse, sram, flash, flops):

    rmse_min, rmse_max = globals.BOUND_RMSE
    scaled_rmse = (
        (rmse - rmse_min) / (rmse_max - rmse_min)
    )
    #Normalization of MO targets
    sram_min, sram_max = globals.BOUND_RAM
    scaled_sram = (
        (sram - sram_min) / (sram_max - sram_min)
    )

    flash_min, flash_max = globals.BOUND_ROM
    scaled_flash = (
        (flash - flash_min) / (flash_max - flash_min)
    )

    flops_min, flops_max = globals.BOUND_FLOPS
    scaled_flops = (
        (flops - flops_min) / (flops_max - flops_min)
    )

    return scaled_rmse, scaled_sram, scaled_flash, scaled_flops

# Changed: normalized MO targets to normal
def scale_back_up_rmse(
    scaled_rmse,
    scaled_sram,
    scaled_flash,
    scaled_flops
):

    rmse_min, rmse_max = globals.BOUND_RMSE
    raw_rmse = (
        scaled_rmse * (rmse_max - rmse_min) + rmse_min
    )

    sram_min, sram_max = globals.BOUND_RAM
    raw_sram = (
        scaled_sram * (sram_max - sram_min) + sram_min
    )

    flash_min, flash_max = globals.BOUND_ROM
    raw_flash = (
        scaled_flash * (flash_max - flash_min) + flash_min
    )

    flops_min, flops_max = globals.BOUND_FLOPS
    raw_flops = (
        scaled_flops * (flops_max - flops_min) + flops_min
    )

    return raw_rmse, raw_sram, raw_flash, raw_flops