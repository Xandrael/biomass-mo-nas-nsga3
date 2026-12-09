import logging
import os

import litert_torch
import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter
from ai_edge_quantizer import quantizer, recipe

logger = logging.getLogger(__name__)


def generate_tflite_with_weight(
    pt_model,
    resolution,
    tflite_fname,
    calib_loader,
    n_calibrate_sample=500,
):
    device = next(pt_model.parameters()).device

    os.makedirs(os.path.dirname(tflite_fname) or ".", exist_ok=True)

    base_name, ext = os.path.splitext(tflite_fname)
    float_tflite_path = f"{base_name}_float{ext}"

    logger.info("Putting PyTorch model in eval mode...")
    pt_model.eval()

    sample_inputs_nchw = (torch.randn(1, 3, resolution, resolution).to(device),)
    sample_inputs_nhwc = (torch.permute(sample_inputs_nchw[0], (0, 2, 3, 1)),)

    with torch.no_grad():
        torch_output = pt_model(*sample_inputs_nchw)

    nhwc_pt_model = litert_torch.to_channel_last_io(pt_model, args=[0])

    logger.info("Converting PyTorch model to Float TFLite via litert_torch...")
    edge_model = litert_torch.convert(nhwc_pt_model, sample_inputs_nhwc)
    edge_output = edge_model(*sample_inputs_nhwc)

    torch_out_np = torch_output.cpu().detach().numpy()

    max_diff = np.max(np.abs(torch_out_np - edge_output))
    logger.info(f"Max difference between PyTorch and Float TFLite: {max_diff:.6f}")

    if np.allclose(torch_out_np, edge_output, atol=1e-3, rtol=1e-3):
        logger.info("Inference result with PyTorch and TFLite was within tolerance.")
    else:
        logger.warning(
            "Discrepancy found between PyTorch and TFLite outputs! Proceeding with caution."
        )

    edge_model.export(float_tflite_path)
    logger.info(f"Float TFLite model temporarily saved to {float_tflite_path}")

    interpreter = Interpreter(model_path=float_tflite_path)
    signature_keys = list(interpreter.get_signature_list().keys())
    sig_key = signature_keys[0] if signature_keys else "serving_default"

    signature_runner = interpreter.get_signature_runner(sig_key)
    sig_input_details = signature_runner.get_input_details()
    input_name = list(sig_input_details.keys())[0]

    logger.info(f"Feeding calibration data to signature input: '{input_name}'")

    def representative_dataset_gen():
        samples_yielded = 0

        for images, _ in calib_loader:
            for i in range(images.size(0)):
                if samples_yielded >= n_calibrate_sample:
                    return
                single_image = images[i : i + 1].numpy()
                single_image = np.transpose(single_image, (0, 2, 3, 1))
                yield {input_name: single_image}
                samples_yielded += 1

    logger.info(f"--- Running Calibration with {n_calibrate_sample} samples ---")
    calib_data = list(representative_dataset_gen())

    custom_recipe = recipe.static_wi8_ai8()

    qt = quantizer.Quantizer(float_tflite_path, custom_recipe)
    calibration_result = qt.calibrate({sig_key: calib_data})

    logger.info("--- Exporting Quantized Model ---")
    qt.quantize(calibration_result).export_model(tflite_fname, overwrite=True)

    logger.info(f"Quantized model successfully saved to {tflite_fname}")

    if os.path.exists(float_tflite_path):
        os.remove(float_tflite_path)
