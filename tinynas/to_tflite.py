import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch

from utils.common import set_seed

logger = logging.getLogger(__name__)

# NOTE: this code heavily relies on the original mcunet code just adjusted to fit my needs of running it across multiple models. Basically, our input is just the process directory function basically


def generate_tflite_with_weight(
    pt_model, resolution, tflite_fname, calib_loader, n_calibrate_sample=500
):
    logger.info("Converting PyTorch state_dict to TensorFlow format...")
    pt_sd = pt_model.state_dict()

    tf_sd = {}
    for key, v in pt_sd.items():
        if key.endswith("depth_conv.conv.weight"):
            v = v.permute(2, 3, 0, 1)
        elif key.endswith("conv.weight"):
            v = v.permute(2, 3, 1, 0)
        elif key == "classifier.linear.weight":
            v = v.permute(1, 0)
        tf_sd[key.replace(".", "/")] = v.numpy()

    logger.info("Building TF2 Keras network...")
    net_config = pt_model.config

    from utils.tflite.tf_modules import build_proxyless_nas_net

    n_classes = pt_model.classifier.linear.out_features
    model = build_proxyless_nas_net(
        net_config=net_config,
        img_size=resolution,
        n_classes=n_classes,
        net_weights=tf_sd,
        is_training=False,
    )

    logger.info("Converting to TFLite (INT8 quantization)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    def representative_dataset_gen():
        for i_b, (data, _) in enumerate(calib_loader):
            if i_b == n_calibrate_sample:
                break
            data = data.numpy().transpose(0, 2, 3, 1).astype(np.float32)
            yield [data]

    converter.representative_dataset = representative_dataset_gen
    tflite_buffer = converter.convert()

    with open(tflite_fname, "wb") as f:
        f.write(tflite_buffer)
    logger.info(f"Successfully saved TFLite model to {tflite_fname}")


def process_directory(
    directory_path: str,
    seed: int = 1602,
    dataset: str = "vww",
    resolution: int = None,
    kfold_id:int = 1,# Changed: added
):
    """
    Loops through a directory, finds all matching .json and .pth files,
    and generates a quantized .tflite model for each pair.
    """
    set_seed(seed)

    sys.path.append("")

    target_dir = Path(directory_path)
    if not target_dir.is_dir():
        logger.error(f"The directory '{directory_path}' does not exist.")
        return

    from tinynas.mcunet.tinynas.nn.networks import ProxylessNASNets
    from utils.dataloader import build_loaders

    for cfg_path in target_dir.glob("*.json"):
        ckpt_path = cfg_path.with_suffix(".pth")

        if not ckpt_path.exists():
            logger.debug(f"Skipping {cfg_path.name}: No matching .pth file found.")
            continue

        # Load config
        with open(cfg_path, "r") as f:
            cfg = json.load(f)

        if "first_conv" not in cfg:
            logger.info(
                f"Skipping {cfg_path.name}: Found a .pth file, but the JSON is not a valid model config."
            )
            continue

        tflite_path = cfg_path.with_suffix(".tflite")
        logger.info(
            f"--- Processing model pair: {cfg_path.name} & {ckpt_path.name} ---"
        )

        cfg_resolution = cfg.pop("resolution", None)

        if resolution is not None:
            model_resolution = resolution
        elif dataset == "biomass":
            model_resolution =24 # Changed: 24px res for biomass and non 144
        else:
            model_resolution = cfg_resolution if cfg_resolution is not None else 144

        logger.info("Building PyTorch model from config...")
        model = ProxylessNASNets.build_from_config(cfg)

        logger.info("Loading PyTorch weights...")
        sd = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(sd)

        logger.info(
            f"Preparing calibration dataloader (Resolution: {model_resolution})..."
        )
        train_loader = build_loaders(
            dataset,
            resolution=model_resolution,
            seed=seed,
            batch_size=1,
            workers=0, # Changed: to 0
            split="train", # Changed: was full_train
            for_calib=True,
            kfold_id=kfold_id,# Changed: added
        )

        try:
            generate_tflite_with_weight(
                model,
                model_resolution,
                str(tflite_path),
                train_loader,
                n_calibrate_sample=500,
            )
        except Exception as e:
            logger.error(f"Failed to convert {cfg_path.name} to TFLite: {e}")


def main(
    directory: str,
    seed: int = 1602,
    dataset: str = "vww",
    resolution: int = None,
    kfold_id:int = 1, # Changed:added
):
    process_directory(directory, seed, dataset, resolution, kfold_id)
