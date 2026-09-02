"""Invert Black-76 (forward) prices to implied volatilities, out-of-the-money only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

VOL_LOWER_BOUND = 1e-4
VOL_UPPER_BOUND = 5.0


def _bs_price(forward: float, strike: float, t: float, discount_factor: float, vol: float, is_call: bool) -> float:
    """Black-76 price: needs only forward and discount factor, so it stays dividend-consistent
    with the parity-derived forward from Stage 1.3 (no separate spot/rate assumption)."""
    d1 = (np.log(forward / strike) + 0.5 * vol ** 2 * t) / (vol * np.sqrt(t))
    d2 = d1 - vol * np.sqrt(t)
    if is_call:
        return discount_factor * (forward * norm.cdf(d1) - strike * norm.cdf(d2))
    return discount_factor * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))


def implied_vol(price: float, forward: float, strike: float, t: float, discount_factor: float, is_call: bool) -> float:
    """Solve for the volatility that makes the Black-76 price match the quoted price."""
    objective = lambda vol: _bs_price(forward, strike, t, discount_factor, vol, is_call) - price
    return brentq(objective, VOL_LOWER_BOUND, VOL_UPPER_BOUND)


def add_implied_vols(df: pd.DataFrame, forward: float, discount_factor: float, t: float) -> pd.DataFrame:
    """Keep only OTM quotes (puts below forward, calls above) and attach implied vol per row."""
    is_otm_put = (df["option_type"] == "put") & (df["strike"] <= forward)
    is_otm_call = (df["option_type"] == "call") & (df["strike"] > forward)
    df = df[is_otm_put | is_otm_call].copy()

    df["implied_vol"] = df.apply(
        lambda row: implied_vol(
            row["mid"], forward, row["strike"], t, discount_factor, row["option_type"] == "call"
        ),
        axis=1,
    )
    return df.reset_index(drop=True)
