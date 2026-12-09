import numpy as np
import tensorflow as tf

USE_TORCH_PADDING = True


def get_initializer(init_dict, key, default="glorot_uniform"):
    """Helper to fetch and construct constant initializer if weight exists in map."""
    if init_dict is not None and key in init_dict:
        # UPDATED: Use Keras Constant initializer instead of tf.constant_initializer
        return tf.keras.initializers.Constant(init_dict[key])
    return default


def conv2d(
    _input,
    out_features,
    kernel_size,
    stride=1,
    padding="SAME",
    param_initializer=None,
    scope_name="conv",
    use_bias=False,
):
    k_init = get_initializer(
        param_initializer, f"{scope_name}/weight", "variance_scaling"
    )
    b_init = get_initializer(param_initializer, f"{scope_name}/bias", "zeros")

    output = _input
    if padding == "SAME" and USE_TORCH_PADDING:
        pad = kernel_size // 2
        output = tf.keras.layers.ZeroPadding2D(padding=(pad, pad))(output)
        conv_pad = "valid"
    else:
        conv_pad = "same" if padding == "SAME" else "valid"

    output = tf.keras.layers.Conv2D(
        filters=out_features,
        kernel_size=kernel_size,
        strides=stride,
        padding=conv_pad,
        use_bias=use_bias,
        kernel_initializer=k_init,
        bias_initializer=b_init,
        name=scope_name.replace("/", "_"),
    )(output)
    return output


def depthwise_conv2d(
    _input,
    kernel_size,
    stride=1,
    padding="SAME",
    param_initializer=None,
    scope_name="conv",
):
    k_init = get_initializer(
        param_initializer, f"{scope_name}/weight", "variance_scaling"
    )

    output = _input
    if padding == "SAME" and USE_TORCH_PADDING:
        pad = kernel_size // 2
        output = tf.keras.layers.ZeroPadding2D(padding=(pad, pad))(output)
        conv_pad = "valid"
    else:
        conv_pad = "same" if padding == "SAME" else "valid"

    output = tf.keras.layers.DepthwiseConv2D(
        kernel_size=kernel_size,
        strides=stride,
        padding=conv_pad,
        use_bias=False,
        depthwise_initializer=k_init,
        name=scope_name.replace("/", "_"),
    )(output)
    return output


def avg_pool(_input, k=2, s=2):
    return tf.keras.layers.AveragePooling2D(
        pool_size=(k, k), strides=(s, s), padding="valid"
    )(_input)


def fc_layer(
    _input, out_units, use_bias=False, param_initializer=None, scope_name="linear"
):
    w_init = get_initializer(
        param_initializer, f"{scope_name}/weight", "glorot_uniform"
    )
    b_init = get_initializer(param_initializer, f"{scope_name}/bias", "zeros")

    output = tf.keras.layers.Dense(
        units=out_units,
        use_bias=use_bias,
        kernel_initializer=w_init,
        bias_initializer=b_init,
        name=scope_name.replace("/", "_"),
    )(_input)
    return output


def batch_norm(
    _input,
    is_training,
    epsilon=1e-3,
    decay=0.9,
    param_initializer=None,
    scope_name="bn",
):
    gamma_init = get_initializer(param_initializer, f"{scope_name}/weight", "ones")
    beta_init = get_initializer(param_initializer, f"{scope_name}/bias", "zeros")
    mm_init = get_initializer(param_initializer, f"{scope_name}/running_mean", "zeros")
    mv_init = get_initializer(param_initializer, f"{scope_name}/running_var", "ones")

    output = tf.keras.layers.BatchNormalization(
        epsilon=epsilon,
        momentum=decay,
        gamma_initializer=gamma_init,
        beta_initializer=beta_init,
        moving_mean_initializer=mm_init,
        moving_variance_initializer=mv_init,
        name=scope_name.replace("/", "_"),
    )(_input, training=is_training)
    return output


def activation(x, act_type="relu6"):
    if act_type == "relu6":
        # UPDATED: Use Keras ReLU layer instead of raw tf.nn.relu6
        return tf.keras.layers.ReLU(max_value=6.0)(x)
    else:
        raise ValueError(f"Do not support {act_type}")


def flatten(_input):
    return tf.keras.layers.Flatten()(_input)


def dropout(_input, keep_prob, is_training):
    return tf.keras.layers.Dropout(1.0 - keep_prob)(_input, training=is_training)


def _make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v
