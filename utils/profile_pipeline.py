import copy
import csv
import json
import logging
import os
import sys
from multiprocessing import Pool
from pathlib import Path
import math
import numpy as np
from utils.common import set_seed
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from utils.hypervolume import (
    calculate_scaled_hypervolume_rmse
)

import globals


try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf

    Interpreter = tf.lite.Interpreter
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

import torch
import torch.nn as nn
from tqdm import tqdm

from tinynas.mcunet.tinynas.nn.modules import ZeroLayer
from tinynas.mcunet.tinynas.nn.networks import (
    MobileInvertedResidualBlock,
    ProxylessNASNets,
)
from utils.dataloader import build_loaders

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

from utils.common import get_net_device, rm_bn, rm_bn_from_net
from utils.hypervolume import calculate_scaled_hypervolume
from utils.profile import count_net_flops, count_parameters


def calculate_and_log_hypervolume(csv_path: str):
    logger.info(f"\n--- Calculating Hypervolume from {csv_path} ---")

    if not Path(csv_path).is_file():
        logger.error(f"Failed to calculate hypervolume: '{csv_path}' does not exist.")
        return 0.0

    front_data = []

    with open(csv_path, mode="r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                acc_str = row["accuracy_tflite"]
                if acc_str == "Error/Missing":
                    acc_str = row["accuracy_pth"]

                acc = float(acc_str)
                rom = float(row["ROM"])
                ram = float(row["RAM"])
                flops = float(row["flops"])

                front_data.append([acc, rom, ram, flops])
            except (ValueError, KeyError) as e:
                logger.debug(
                    f"Skipping model {row.get('model_name', 'unknown')} for hypervolume: missing/invalid data."
                )
                continue

    if not front_data:
        logger.warning("No valid data points found to calculate hypervolume.")
        return 0.0

    pareto_front = np.array(front_data)
    logger.info(f"Loaded {len(pareto_front)} valid points for hypervolume calculation.")

    hv = calculate_scaled_hypervolume(
        pareto_front=pareto_front,
        debug=True,
    )

    logger.info(f"\n*** Final Scaled Hypervolume: {hv} ***\n")
    return hv

# Changed: rmse instead of acc
def validate_rmse(
    subnet,
    dataset,
    resolution,
    batch_size=64,
    kfold_id=1, # Changed:added kfold,split,seed
    split="test",
    seed=1602
):

    device = get_net_device(subnet)
    subnet.eval()

    logger.info(
        f"Loading {split} data ({dataset}) "
        f"at {resolution}x{resolution}..."
    )

    val_loader = build_loaders(
        dataset,
        batch_size=batch_size,
        split=split,
        resolution=resolution,
        workers=0,
        kfold_id=kfold_id,
        seed=seed
    )
    # Changed: rmse metric
    squared_error_sum = 0.0
    sample_count = 0

    with torch.no_grad():

        for data, target in tqdm(
            val_loader,
            desc="Calculating RMSE",
            leave=False
        ):

            data = data.to(device).float()

            target = (
                target.to(device)
                .float()
                .view(-1, 1)
            )

            output = subnet(data)

            squared_error_sum += (
                (output - target) ** 2
            ).sum().item()

            sample_count += target.numel()
    # Changed: needed to catch NaN problem
    if sample_count == 0:
        raise ValueError("Empty evaluation dataset")

    rmse = math.sqrt(
        squared_error_sum / sample_count
    ) * globals.TARGET_SCALE

    if not math.isfinite(rmse):
        raise ValueError(f"Invalid RMSE: {rmse}")

    return rmse


_tflite_interpreter = None
_tflite_input_details = None
_tflite_output_details = None
_current_dataset = None


def _init_tflite_worker(tflite_path, dataset):
    global _tflite_interpreter, _tflite_input_details, _tflite_output_details, _current_dataset
    _tflite_interpreter = Interpreter(model_path=tflite_path)
    _tflite_interpreter.allocate_tensors()
    _tflite_input_details = _tflite_interpreter.get_input_details()
    _tflite_output_details = _tflite_interpreter.get_output_details()
    _current_dataset = dataset


def _eval_image_tflite(data):
    image, target = data
    if len(image.shape) == 3:
        image = image.unsqueeze(0)

    image = image.permute(0, 2, 3, 1)
    image_np = image.cpu().numpy()

    if _current_dataset == "gsc":
        image_np = (image_np * 255 - 128).astype(np.int8)
    else:
        image_np = np.clip(np.round(image_np * 127.5), -128, 127).astype(np.int8)

    input_shape = _tflite_input_details[0]["shape"]
    _tflite_interpreter.set_tensor(
        _tflite_input_details[0]["index"], image_np.reshape(*input_shape)
    )
    _tflite_interpreter.invoke()
    output_data = _tflite_interpreter.get_tensor(_tflite_output_details[0]["index"])

    output = torch.from_numpy(output_data).view(1, -1)
    is_correct = torch.argmax(output, dim=1).item() == target.item()
    return is_correct


def validate_tflite_accuracy(tflite_path, dataset, resolution):
    logger.info(f"--- Loading TFLite Validation Data ({dataset}) ---")

    val_loader = build_loaders(
        dataset, batch_size=256, resolution=resolution, split="test"
    )

    logger.info(" * Caching the test set... ")
    val_loader_cache = []
    for images, targets in val_loader:
        for x, y in zip(images, targets):
            val_loader_cache.append([x, y])
    logger.info(f"Done. Dataset size: {len(val_loader_cache)}")

    n_thread = 32
    correctness = []

    with Pool(
        n_thread, initializer=_init_tflite_worker, initargs=(tflite_path, dataset)
    ) as p:
        pbar = tqdm(
            p.imap_unordered(_eval_image_tflite, val_loader_cache),
            total=len(val_loader_cache),
            desc="Evaluating (TFLite)",
        )
        for correct in pbar:
            correctness.append(correct)

    if len(correctness) == 0:
        return 0.0
    return sum(correctness) / len(correctness) * 100.0






# Changed: new function based on validate_tflite_accuracy
# Made by GPT
def validate_tflite_rmse(
    tflite_path,
    dataset,
    resolution,
    kfold_id=1,
    split="test",
    seed=1602
):

    logger.info(
        f"Loading TFLite evaluation data ({dataset})"
    )

    val_loader = build_loaders(
        dataset,
        batch_size=1,
        resolution=resolution,
        split=split,
        workers=0,
        kfold_id=kfold_id,
        seed=seed
    )

    interpreter = Interpreter(
        model_path=str(tflite_path)
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_scale, input_zero_point = (
        input_details["quantization"]
    )

    output_scale, output_zero_point = (
        output_details["quantization"]
    )

    input_dtype = input_details["dtype"]
    output_dtype = output_details["dtype"]

    squared_error_sum = 0.0
    sample_count = 0

    for image, target in tqdm(
        val_loader,
        desc="Evaluating TFLite RMSE",
        leave=False
    ):

        # NCHW -> NHWC

        image_np = (
            image.permute(0, 2, 3, 1)
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        # Input quantization

        if np.issubdtype(input_dtype, np.integer):

            if input_scale <= 0:
                raise ValueError("Invalid input scale")

            dtype_info = np.iinfo(input_dtype)

            image_np = np.clip(
                np.round(image_np / input_scale)
                + input_zero_point,
                dtype_info.min,
                dtype_info.max
            ).astype(input_dtype)

        else:
            image_np = image_np.astype(input_dtype)

        # Inference

        interpreter.set_tensor(
            input_details["index"],
            image_np
        )

        interpreter.invoke()

        output_data = interpreter.get_tensor(
            output_details["index"]
        )

        # Output dequantization

        if np.issubdtype(output_dtype, np.integer):

            if output_scale <= 0:
                raise ValueError("Invalid output scale")

            output_data = (
                output_data.astype(np.float32)
                - output_zero_point
            ) * output_scale

        # Regression error

        if output_data.size != 1:
            raise ValueError(
                f"Expected one regression output, "
                f"got {output_data.shape}"
            )

        prediction = float(output_data.item())

        target_value = float(target.item())

        squared_error_sum += (
            prediction - target_value
        ) ** 2

        sample_count += 1

    if sample_count == 0:
        raise ValueError("Empty evaluation dataset")

    rmse = math.sqrt(
        squared_error_sum / sample_count
    ) * globals.TARGET_SCALE

    if not math.isfinite(rmse):
        raise ValueError(f"Invalid RMSE: {rmse}")

    return rmse












# Changed: kfold, split, seed, biomass added
def profile_directory(
    directory_path: str, dataset: str = "biomass", output_csv: str = "profiling_results.csv", kfold_id=1, split="test", seed=1602
):
    """
    Loops through a directory, finds all matching .json, .pth, and .tflite files,
    profiles the models (Accuracy, MACs, FLOPs, Memory), and saves to a CSV.
    """
    set_seed(seed)

    Path(output_csv).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Changed: below acc renamed with rmse
    sys.path.append("")
    target_dir = Path(directory_path)

    if not target_dir.is_dir():
        logger.error(f"The directory '{directory_path}' does not exist.")
        return

    # Prepare CSV Writer
    csv_headers = [
        "model_name",
        "rmse_pth",
        "rmse_tflite",
        "flops",
        "macs",
        "parameters",
        "base_sram",
        "RAM",
        "ROM",
        "tflite_size",
    ]

    with open(output_csv, mode="w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(csv_headers)

        try:
            from utils.profile import profile_tinyengine_with_code
        except ImportError:
            logger.error(
                "Failed to import profile_tinyengine_with_code. Ensure it's in your PYTHONPATH."
            )
            return

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {device}")

        json_files = sorted(list(target_dir.glob("*.json")))
        if not json_files:
            logger.warning(f"No .json config files found in {directory_path}.")
            return

        for cfg_path in json_files:
            model_name = cfg_path.stem
            ckpt_path = cfg_path.with_suffix(".pth")
            tflite_path = cfg_path.with_suffix(".tflite")

            if not ckpt_path.exists():
                logger.debug(f"Skipping {model_name}: No matching .pth file found.")
                continue

            with open(cfg_path, "r") as f:
                cfg = json.load(f)

            if "first_conv" not in cfg:
                logger.debug(
                    f"Skipping {model_name}: JSON is not a valid model config."
                )
                continue

            logger.info(f"\n--- Profiling model: {model_name} ---")

            rmse_pth = rmse_tflite = "Error/Missing"

            macs = flops = params = "Error/Missing"

            te_sram_base = te_sram = te_flash = "Error/Missing"

            tflite_size = "Error/Missing"

            try:
                RESOLUTION = cfg.pop("resolution", None)
                if RESOLUTION is None:
                    if tflite_path.exists():
                        logger.info(
                            "Resolution not found in JSON. Extracting from TFLite..."
                        )
                        try:
                            temp_interp = Interpreter(model_path=str(tflite_path))
                            temp_interp.allocate_tensors()
                            input_shape = temp_interp.get_input_details()[0]["shape"]
                            RESOLUTION = int(input_shape[1])
                            logger.info(
                                f"Extracted Resolution: {RESOLUTION}x{RESOLUTION}"
                            )
                        except Exception as e:
                            logger.warning(
                                f"Failed to extract resolution from TFLite: {e}. Defaulting to 144."
                            )
                            RESOLUTION = 144
                    else:
                        logger.warning(
                            "Resolution missing in JSON and no TFLite found. Defaulting to 144."
                        )
                        RESOLUTION = 144

                # Changed: cfg[][] instead of 3
                data_shape = (1, cfg["first_conv"]["in_channels"], RESOLUTION, RESOLUTION)

                logger.info("Building PyTorch model...")
                model = ProxylessNASNets.build_from_config(cfg)
                sd = torch.load(ckpt_path, map_location="cpu")
                model.load_state_dict(sd)
                model = model.to(device)

                params = count_parameters(model)

                logger.info("Profiling FLOPs...")
                flops = count_net_flops(model, data_shape)
                macs = int(flops / 2)

                logger.info("Validating PyTorch RMSE...")
                rmse_pth = validate_rmse(model, dataset, RESOLUTION, kfold_id=kfold_id,split=split,seed=seed)

                if tflite_path.exists():
                    try:
                        tflite_size = os.path.getsize(tflite_path)
                    except Exception:
                        logger.exception(
                            f"Failed during profiling of {model_name}"
                        )
                        raise
                    logger.info("Validating TFLite RMSE...")
                    rmse_tflite = validate_tflite_rmse(
                        str(tflite_path), dataset, RESOLUTION, kfold_id=kfold_id,split=split,seed=seed
                    )

                    logger.info("Profiling TinyEngine stats from TFLite...")
                    te_sram_base, te_sram, te_flash = profile_tinyengine_with_code(
                        str(tflite_path)
                    )
                else:
                    logger.warning(
                        f"No .tflite file found for {model_name}. Skipping TFLite accuracy and TinyEngine profiling."
                    )

            except Exception as e:
                logger.error(f"Failed during profiling of {model_name}: {e}")

            row = [
                model_name,
                f"{rmse_pth:.2f}" if isinstance(rmse_pth, float) else rmse_pth,
                f"{rmse_tflite:.2f}" if isinstance(rmse_tflite, float) else rmse_tflite,
                flops,
                macs,
                params,
                te_sram_base,
                te_sram,
                te_flash,
                tflite_size,
            ]
            writer.writerow(row)
            csv_file.flush()

    logger.info(f"\nSuccessfully profiled models. Results saved to {output_csv}")



# Changed: modified through  calculate_scaled_hypervolume_rmse fron Hypervolume.py
def calculate_and_log_hypervolume_rmse(
    csv_path: str
):

    logger.info(
        f"Calculating Hypervolume from {csv_path}"
    )

    if not Path(csv_path).is_file():
        raise FileNotFoundError(csv_path)

    front_data = []

    with open(csv_path, mode="r") as f:

        reader = csv.DictReader(f)

        for row in reader:

            try:

                rmse = float(row["rmse_tflite"])

                rom = float(row["ROM"])
                ram = float(row["RAM"])
                flops = float(row["flops"])

                point = [
                    rmse,
                    rom,
                    ram,
                    flops
                ]

                if not np.isfinite(point).all():
                    continue

                front_data.append(point)

            except (ValueError, KeyError, TypeError):

                logger.warning(
                    f"Skipping model "
                    f"{row.get('model_name', 'unknown')}: "
                    f"missing or invalid metrics"
                )

    if not front_data:

        logger.warning(
            "No valid TFLite results for Hypervolume"
        )

        return None

    pareto_front = np.array(
        front_data,
        dtype=float
    )

    hv = calculate_scaled_hypervolume_rmse(
        pareto_front=pareto_front,
        debug=True
    )

    logger.info(
        f"Final Scaled Hypervolume: {hv}"
    )

    return hv













# Changed: biomass, kfold, split added
def main(
    directory: str,
    dataset: str = "biomass",
    output_csv: str = "results/csv/tmp_study.csv",
    kfold_id: int = 1,
    split: str = "test",
    seed: int = 1602
):
    profile_directory(
        directory_path=directory,
        dataset=dataset,
        output_csv=output_csv,
        kfold_id=kfold_id,
        split=split,
        seed=seed
    )
    calculate_and_log_hypervolume_rmse(output_csv)


if __name__ == "__main__":
    main()
