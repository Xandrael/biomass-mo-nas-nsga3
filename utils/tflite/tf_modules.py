import numpy as np
import tensorflow as tf

from utils.tflite.tf_layers import *


class NetConfigWrapper:
    """Helper configuration payload to pass globals easily"""

    def __init__(self, net_config, is_training):
        self.net_config = net_config
        self.is_training = is_training

    @property
    def bn_eps(self):
        return self.net_config["bn"]["eps"]

    @property
    def bn_decay(self):
        return 1.0 - self.net_config["bn"]["momentum"]


class MBInvertedConvLayer:
    def __init__(self, _id, filter_num, kernel_size=3, stride=1, expand_ratio=6):
        self.id = _id
        self.filter_num = filter_num
        self.kernel_size = kernel_size
        self.stride = stride
        self.expand_ratio = expand_ratio

    def build(self, _input, net, init=None):
        output = _input
        in_features = int(_input.shape[-1])

        if self.expand_ratio > 1:
            feature_dim = round(in_features * self.expand_ratio)
            output = conv2d(
                output,
                feature_dim,
                1,
                1,
                param_initializer=init,
                scope_name=f"{self.id}/inverted_bottleneck/conv",
            )
            output = batch_norm(
                output,
                net.is_training,
                epsilon=net.bn_eps,
                decay=net.bn_decay,
                param_initializer=init,
                scope_name=f"{self.id}/inverted_bottleneck/bn",
            )
            output = activation(output, "relu6")

        output = depthwise_conv2d(
            output,
            self.kernel_size,
            self.stride,
            param_initializer=init,
            scope_name=f"{self.id}/depth_conv/conv",
        )
        output = batch_norm(
            output,
            net.is_training,
            epsilon=net.bn_eps,
            decay=net.bn_decay,
            param_initializer=init,
            scope_name=f"{self.id}/depth_conv/bn",
        )
        output = activation(output, "relu6")

        output = conv2d(
            output,
            self.filter_num,
            1,
            1,
            param_initializer=init,
            scope_name=f"{self.id}/point_linear/conv",
        )
        output = batch_norm(
            output,
            net.is_training,
            epsilon=net.bn_eps,
            decay=net.bn_decay,
            param_initializer=init,
            scope_name=f"{self.id}/point_linear/bn",
        )
        return output


class ConvLayer:
    def __init__(self, _id, filter_num, kernel_size=3, stride=1):
        self.id = _id
        self.filter_num = filter_num
        self.kernel_size = kernel_size
        self.stride = stride

    def build(self, _input, net, init=None):
        output = conv2d(
            _input,
            self.filter_num,
            self.kernel_size,
            self.stride,
            param_initializer=init,
            scope_name=f"{self.id}/conv",
        )
        output = batch_norm(
            output,
            net.is_training,
            epsilon=net.bn_eps,
            decay=net.bn_decay,
            param_initializer=init,
            scope_name=f"{self.id}/bn",
        )
        output = activation(output, "relu6")
        return output


class ConvLayer_fc:
    def __init__(self, _id, filter_num, kernel_size=3, stride=1):
        self.id = _id
        self.filter_num = filter_num
        self.kernel_size = kernel_size
        self.stride = stride

    def build(self, _input, net, init=None):
        output = conv2d(
            _input,
            self.filter_num,
            self.kernel_size,
            self.stride,
            padding="VALID",
            param_initializer=init,
            scope_name=f"{self.id}/linear",
            use_bias=True,
        )
        return output


class LinearLayer:
    def __init__(self, _id, n_units, drop_rate=0):
        self.id = _id
        self.n_units = n_units
        self.drop_rate = drop_rate

    def build(self, _input, net, init=None):
        output = _input
        if self.drop_rate > 0:
            output = dropout(output, 1.0 - self.drop_rate, net.is_training)
        output = fc_layer(
            output,
            self.n_units,
            use_bias=True,
            param_initializer=init,
            scope_name=f"{self.id}/linear",
        )
        return output


class MobileInvertedResidualBlock:
    def __init__(self, _id, mobile_inverted_conv, has_residual):
        self.id = _id
        self.mobile_inverted_conv = mobile_inverted_conv
        self.has_residual = has_residual

    def build(self, _input, net, init=None):
        # Override the sub-layer id dynamically to mirror TF1 variable scopes
        self.mobile_inverted_conv.id = f"{self.id}/mobile_inverted_conv"
        output = self.mobile_inverted_conv.build(_input, net, init)

        if self.has_residual:
            output = tf.keras.layers.Add()([output, _input])
        return output


def build_proxyless_nas_net(
    net_config, img_size, n_classes=1001, net_weights=None, is_training=False
):
    """
    Main entry point: Acts like the constructor of ProxylessNASNets but returns a tf.keras.Model
    """
    net_cfg_obj = NetConfigWrapper(net_config, is_training)

    if isinstance(img_size, (list, tuple)):
        input_shape = (img_size[0], img_size[1], 3)
    # Changed: get the actual number of channels
    else:
        in_channels = net_config["first_conv"]["in_channels"]
        # Changed: input_shape made with in_channels not with 3
        if isinstance(img_size, (list, tuple)):
            input_shape = (img_size[0], img_size[1], in_channels)
        else:
            input_shape = (img_size, img_size, in_channels)

    inputs = tf.keras.Input(shape=input_shape, name="input_images")
    output = inputs

    # first conv
    first_conv = ConvLayer("first_conv", net_config["first_conv"]["out_channels"], 3, 2)
    output = first_conv.build(output, net_cfg_obj, net_weights)

    # Blocks
    for i, block_config in enumerate(net_config["blocks"]):
        if block_config["mobile_inverted_conv"]["name"] == "ZeroLayer":
            continue

        mobile_inverted_conv = MBInvertedConvLayer(
            "mobile_inverted_conv",
            block_config["mobile_inverted_conv"]["out_channels"],
            block_config["mobile_inverted_conv"]["kernel_size"],
            block_config["mobile_inverted_conv"]["stride"],
            block_config["mobile_inverted_conv"]["expand_ratio"],
        )

        has_residual = not (
            block_config["shortcut"] is None
            or block_config["shortcut"]["name"] == "ZeroLayer"
        )
        block = MobileInvertedResidualBlock(
            f"blocks/{i}", mobile_inverted_conv, has_residual
        )
        output = block.build(output, net_cfg_obj, net_weights)

    # Feature mix layer
    if net_config["feature_mix_layer"] is not None:
        feature_mix_layer = ConvLayer(
            "feature_mix_layer", net_config["feature_mix_layer"]["out_channels"], 1, 1
        )
        output = feature_mix_layer.build(output, net_cfg_obj, net_weights)

    # Avg pool (global context if output.shape matches pool size)
    pool_size = int(output.shape[1])
    output = avg_pool(output, pool_size, pool_size)

    # Classifier
    classifier = ConvLayer_fc("classifier", n_classes, 1, 1)
    output = classifier.build(output, net_cfg_obj, net_weights)

    # Final logits
    output = tf.keras.layers.Reshape((-1, n_classes))(output)

    # UPDATED: Replaced raw tf.squeeze with Keras ops equivalent
    output = tf.keras.ops.squeeze(
        output, axis=1
    )  # Squeeze the dummy dimensions to output [batch_size, n_classes]

    # Create the model using the Keras Functional API
    model = tf.keras.Model(inputs=inputs, outputs=output, name="ProxylessNAS")

    return model
