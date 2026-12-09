# NOTE: This hypervolume logic and most of this code is taken from "Combining Multi-Objective Bayesian Optimization with Reinforcement Learning for TinyML"
import logging

import numpy as np
from pymoo.indicators.hv import Hypervolume

import globals

logger = logging.getLogger(__name__)


def scale_minmax(arr: np.ndarray, rmin=None, rmax=None, tmin=0.0, tmax=1.0):
    """linearly scale the values in an array to a given range."""
    if len(arr) <= 0:
        return arr
    rmin = rmin if rmin is not None else np.amin(arr)
    rmax = rmax if rmax is not None else np.amax(arr)
    return ((arr - rmin) / (rmax - rmin)) * (tmax - tmin) + tmin


def unscale_minmax(arr: np.ndarray, rmin, rmax, tmin=0.0, tmax=1.0):
    """linearly unscale the values to their originally given range."""
    if len(arr) <= 0:
        return arr
    return ((arr - tmin) * (rmax - rmin)) / (tmax - tmin) + rmin


def calculate_scaled_hypervolume(
    pareto_front: np.ndarray,
    objective_bounds: np.ndarray = np.array(
        [
            globals.BOUND_ACCURACY,
            globals.BOUND_ROM,
            globals.BOUND_RAM,
            globals.BOUND_FLOPS,
        ]
    ),
    ref_point: np.ndarray = np.array([1.0, 1.0, 1.0, 1.0]),
    invert_indices: list = [0],
    invert_max_vals: list = [100.0],
    debug: bool = False,
) -> float:
    """
    Calculates the scaled hypervolume for a given Pareto front.
    """
    if len(pareto_front) == 0:
        logger.info("--- HV DEBUG: No pareto front found. Returning 0.0")
        return 0.0

    front = np.array(pareto_front, dtype=float).copy()
    bounds = np.array(objective_bounds, dtype=float).copy()
    if debug:
        logger.info(f"--- HV DEBUG: Raw front:\n{front}")

    if invert_indices is not None and invert_max_vals is not None:
        if len(invert_indices) != len(invert_max_vals):
            raise ValueError(
                "invert_indices and invert_max_vals must have the same length."
            )

        for idx, max_val in zip(invert_indices, invert_max_vals):
            front[:, idx] = max_val - front[:, idx]

            bounds[idx] = [
                bounds[idx, 0] - bounds[idx, 0],
                bounds[idx, 1] - bounds[idx, 0],
            ]

    scaled_front = scale_minmax(front, bounds[:, 0], bounds[:, 1])

    if debug:
        logger.info(f"--- HV DEBUG: Adjusted Objective bounds:\n{bounds}")
        logger.info(f"--- HV DEBUG: Scaled front:\n{scaled_front}")
        logger.info(f"--- HV DEBUG: Ref point: {ref_point}")

    try:
        hv_indicator = Hypervolume(ref_point)
        hv = hv_indicator.do(scaled_front)
        if debug:
            logger.info(f"--- HV DEBUG: Final Calculated HV: {hv}")
        return hv
    except Exception as e:
        logger.error(f"--- HV DEBUG: PyMoo crashed: {e}")
        return 0.0

# Changed: funk for calculating HV for Regression
def calculate_scaled_hypervolume_rmse(
    pareto_front: np.ndarray,
    debug: bool = False,
) -> float:
    # limits of MO targets from native globals.py
    objective_bounds = np.array([
        globals.BOUND_RMSE,
        globals.BOUND_ROM,
        globals.BOUND_RAM,
        globals.BOUND_FLOPS,
    ], dtype=float)

    return calculate_scaled_hypervolume(
        pareto_front=pareto_front,

        objective_bounds=objective_bounds,

        ref_point=np.array([
            1.0, 1.0, 1.0, 1.0
        ]),
        # Changed: no invertion needed for regression
        invert_indices=None,
        invert_max_vals=None,

        debug=debug,
    )