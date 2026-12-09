import json
import sys

import numpy as np
import tensorflow as tf
import torch


def generate_tflite_with_weight(
    pt_model, resolution, tflite_fname, calib_loader, n_calibrate_sample=500
):
    # 1. Convert the PyTorch state_dict to TensorFlow format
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

    # 2. Build the TF2 Keras network using the same config
    net_config = pt_model.config

    # Assuming tf_modules is in the same directory or adjust import accordingly
    from utils.tflite.tf_modules import build_proxyless_nas_net

    n_classes = pt_model.classifier.linear.out_features
    model = build_proxyless_nas_net(
        net_config=net_config,
        img_size=resolution,
        n_classes=n_classes,
        net_weights=tf_sd,
        is_training=False,
    )

    # 3. Convert to TFLite (with INT8 quantization)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # TF2 quantization specifications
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

    # Standard python file writing
    with open(tflite_fname, "wb") as f:
        f.write(tflite_buffer)


if __name__ == "__main__":
    import json
    import sys

    import torch

    sys.path.append("")

    # 1. Hardcoded model paths
    cfg_path = "models/mcunet_models/vww/final/vww_0.5-144_finetuned.json"
    ckpt_path = "models/mcunet_models/vww/final/vww_0.5-144_finetuned.pth"

    # Allow passing the output TFLite path via CLI, or default to a standard name
    tflite_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "models/mcunet_models/vww/final/vww_0.5-144_finetuned_mcunet.tflite"
    )

    from tinynas.mcunet.tinynas.nn.networks import ProxylessNASNets

    with open(cfg_path, "r") as f:
        cfg = json.load(f)

    RESOLUTION = cfg["resolution"]

    model = ProxylessNASNets.build_from_config(cfg)
    if ckpt_path != "None":
        sd = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(sd)

    from utils.dataloader import build_loaders

    train_loader = build_loaders(
        "vww", resolution=RESOLUTION, batch_size=1, split="test"
    )

    # 4. Generate the quantized TFLite model
    # Note: Make sure generate_tflite_with_weight is updated to the TF2 version provided previously!
    generate_tflite_with_weight(
        model, RESOLUTION, tflite_path, train_loader, n_calibrate_sample=500
    )
