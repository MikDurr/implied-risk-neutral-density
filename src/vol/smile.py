"""Fit a smoothing spline through the implied volatility smile, with controlled wing extrapolation."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline

SMOOTHING_FACTOR = 0.001


def fit_smile(df: pd.DataFrame) -> UnivariateSpline:
    """Fit a smoothing spline of implied vol against strike, sorted and deduplicated by strike."""
    data = df[["strike", "implied_vol"]].drop_duplicates("strike").sort_values("strike")
    k = data["strike"].to_numpy()
    iv = data["implied_vol"].to_numpy()

    n = len(k)
    smoothing = SMOOTHING_FACTOR * n * np.var(iv)
    return UnivariateSpline(k, iv, s=smoothing, k=3)


def add_wings(spline: UnivariateSpline, k_min: float, k_max: float) -> Callable[[np.ndarray], np.ndarray]:
    """Extend the fit linearly beyond [k_min, k_max], matching value and slope at each boundary.

    Raw cubic extrapolation from a UnivariateSpline can diverge quickly once you leave the fitted
    range (it just continues the boundary polynomial piece). A linear continuation is a deliberate,
    much cruder assumption about the tails -- it cannot curve back down or up -- but it stays stable
    arbitrarily far out, which is the tradeoff wing extrapolation is making explicit.
    """
    deriv = spline.derivative()
    v_lo, slope_lo = float(spline(k_min)), float(deriv(k_min))
    v_hi, slope_hi = float(spline(k_max)), float(deriv(k_max))

    def smile(k: np.ndarray) -> np.ndarray:
        k = np.asarray(k, dtype=float)
        return np.where(
            k < k_min,
            v_lo + slope_lo * (k - k_min),
            np.where(k > k_max, v_hi + slope_hi * (k - k_max), spline(k)),
        )

    return smile
