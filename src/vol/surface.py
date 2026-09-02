"""Build an implied volatility surface across strike and maturity, and enforce calendar-spread
no-arbitrage: total variance w(K,T) = sigma(K,T)^2 * T must be non-decreasing in T at fixed K,
or a calendar spread (long the longer expiry, short the shorter, same strike) has negative cost.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.data.clean import clean_chain
from src.data.fetch import fetch_option_chain
from src.vol.forward import forward_and_discount
from src.vol.implied import add_implied_vols
from src.vol.smile import add_wings, fit_smile


def build_surface(ticker: str, expiries: list[str], moneyness_grid: np.ndarray) -> pd.DataFrame:
    """Fit a smile per expiry and sample each on a common moneyness grid (K/forward), not raw K."""
    rows = []
    for expiry in expiries:
        raw = fetch_option_chain(ticker, expiry)
        clean = clean_chain(raw)
        forward, discount_factor = forward_and_discount(clean)
        t = (date.fromisoformat(expiry) - date.today()).days / 365.0
        with_iv = add_implied_vols(clean, forward, discount_factor, t)
        k_min, k_max = with_iv["strike"].min(), with_iv["strike"].max()
        smile = add_wings(fit_smile(with_iv), k_min, k_max)

        strikes = moneyness_grid * forward
        vols = smile(strikes)
        for m, vol in zip(moneyness_grid, vols):
            rows.append({"expiry": expiry, "t": t, "moneyness": m, "vol": float(vol)})
    return pd.DataFrame(rows)


def calendar_arbitrage_violations(surface: pd.DataFrame) -> pd.DataFrame:
    """At each moneyness level, total variance w = vol^2 * T must not decrease as T increases."""
    surface = surface.copy()
    surface["total_variance"] = surface["vol"] ** 2 * surface["t"]

    violations = []
    for m, group in surface.groupby("moneyness"):
        g = group.sort_values("t")
        dw = g["total_variance"].diff()
        bad = g[dw < 0]
        for _, row in bad.iterrows():
            violations.append({"moneyness": m, "expiry": row["expiry"], "t": row["t"]})
    return pd.DataFrame(violations)
