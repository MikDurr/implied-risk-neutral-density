"""Recover the forward price and discount factor from put-call parity."""
from __future__ import annotations

import numpy as np
import pandas as pd


NEAR_MONEY_BAND = 0.20


def forward_and_discount(df: pd.DataFrame) -> tuple[float, float]:
    """Fit C - P = a + b*K near the money, where parity legs carry the least dollar-scale noise."""
    calls = df[df["option_type"] == "call"].set_index("strike")["mid"]
    puts = df[df["option_type"] == "put"].set_index("strike")["mid"]
    strikes = calls.index.intersection(puts.index)

    spot_guess = df["spot"].iloc[0]
    near_money = strikes[
        (strikes >= spot_guess * (1 - NEAR_MONEY_BAND)) & (strikes <= spot_guess * (1 + NEAR_MONEY_BAND))
    ]

    diff = (calls.loc[near_money] - puts.loc[near_money]).to_numpy()
    k = near_money.to_numpy(dtype=float)

    slope, intercept = np.polyfit(k, diff, 1)
    discount_factor = -slope
    forward = intercept / discount_factor
    return float(forward), float(discount_factor)
