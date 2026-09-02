"""Fit a smoothing spline through the implied volatility smile."""
from __future__ import annotations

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
