#Changed: changed from 4 to 0 because of PC/Windows
NUM_WORKERS = 0


BOUND_ACCURACY = (80.0, 100.0)
BOUND_ROM = (0.0, 1 * 1024 * 1024)  # 1 MiB
BOUND_RAM = (0.0, 0.5 * 1024 * 1024)  # 0.5 MiB
BOUND_FLOPS = (0.0, 1e9)


BOUND_RMSE = (0.0, 500.0)
TARGET_SCALE = 1000.0

#Changed: added channels amount
IMAGE_CHANNELS = 8
#Changed: added soil types amount
SOIL_CHANNELS = 4
#Changed: Early fusion is used,
# so we have 12 input channels 4 from soil and 8 from Image specters

INPUT_CHANNELS = IMAGE_CHANNELS + SOIL_CHANNELS

STYLES = {
    "mcunet_corrected": {
        "color": "dimgrey",
        "marker": "s",
        "markersize": 5,
        "linestyle": "--",
        "linewidth": 2.5,
        "alpha": 0.4,
        "s": 25,
        "zorder": 5,
    },
    "mcunet_reported": {
        "color": "lightgrey",
        "marker": "s",
        "markersize": 5,
        "linestyle": "--",
        "linewidth": 2.5,
        "alpha": 0.4,
        "s": 25,
        "zorder": 5,
    },
    "baseline": {
        "color": "grey",
        "marker": "s",
        "markersize": 5,
        "linestyle": "--",
        "linewidth": 2.5,
        "alpha": 0.35,
        "s": 25,
        "zorder": 2,
    },
    "mcunet": {
        "color": "black",
        "marker": "s",
        "markersize": 5,
        "linestyle": "--",
        "linewidth": 2.5,
        "alpha": 0.4,
        "s": 25,
        "zorder": 4,
    },
    "ars-mobopt_128": {
        "color": "tab:purple",
        "marker": "P",
        "markersize": 6,
        # "linestyle": ":",
        "linestyle": "-",
        "linewidth": 1.5,
        "alpha": 0.8,
        "s": 40,
        "zorder": 5,
    },
    "ars-mobopt_mul-res": {
        # "color": "darkorchid",
        "color": "tab:green",
        "marker": "X",
        "markersize": 6,
        # "linestyle": ":",
        "linestyle": "-",
        "linewidth": 1.5,
        "alpha": 0.8,
        "s": 40,
        "zorder": 7,
    },
    "ars-mobopt": {
        "color": "indigo",
        "marker": "*",
        "markersize": 6,
        # "linestyle": ":",
        "linestyle": "-",
        "linewidth": 1.5,
        "alpha": 0.8,
        "s": 40,
        "zorder": 6,
    },
    "big-sp-smsemoa": {
        "color": "tab:red",
        "marker": "D",
        "markersize": 4.5,
        "linestyle": "-",
        "linewidth": 1.5,
        "alpha": 0.3,
        "s": 25,
        "zorder": 6,
    },
    "smsemoa": {
        "color": "tab:orange",
        "marker": "o",
        "markersize": 5,
        "linestyle": "-",
        "linewidth": 1.5,
        "alpha": 0.3,
        "s": 25,
        "zorder": 4,
    },
    "big-sp-nsga3": {
        "color": "tab:blue",
        "marker": "D",
        "markersize": 4.5,
        "linestyle": "-",
        "linewidth": 1.5,
        "alpha": 0.3,
        "s": 25,
        "zorder": 5,
    },
    "nsga3": {
        "color": "tab:cyan",
        "marker": "o",
        "markersize": 5,
        "linestyle": "-",
        "linewidth": 1.5,
        "alpha": 0.3,
        "s": 25,
        "zorder": 4,
    },
    "default": {
        "color": "tab:cyan",
        "marker": "o",
        "markersize": 5,
        "linestyle": "-",
        "linewidth": 1.5,
        "alpha": 0.3,
        "s": 25,
        "zorder": 3,
    },
}
