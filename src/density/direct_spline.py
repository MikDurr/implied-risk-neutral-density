"""Second route to the density: smooth call prices directly, skipping volatility space entirely."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline


def synthetic_call_curve(df: pd.DataFrame, forward: float, discount_factor: float) -> pd.DataFrame:
    """Convert each OTM quote to a call price via parity, so every strike has one comparable price."""
    is_put = df["option_type"] == "put"
    call_price = np.where(is_put, df["mid"] + discount_factor * (forward - df["strike"]), df["mid"])
    return pd.DataFrame({"strike": df["strike"], "call_price": call_price}).sort_values("strike")


def fit_price_spline(df: pd.DataFrame, smoothing_factor: float = 0.001) -> UnivariateSpline:
    """Fit a smoothing spline directly on the synthetic call price curve (price space, not vol space)."""
    data = df.drop_duplicates("strike")
    k = data["strike"].to_numpy()
    c = data["call_price"].to_numpy()
    n = len(k)
    smoothing = smoothing_factor * n * np.var(c)
    return UnivariateSpline(k, c, s=smoothing, k=3)
