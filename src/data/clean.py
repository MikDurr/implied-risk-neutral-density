"""Filter an option chain down to quotes that carry real information about value."""
from __future__ import annotations

import pandas as pd

MAX_RELATIVE_SPREAD = 0.15
MIN_OPEN_INTEREST = 1


def clean_chain(df: pd.DataFrame) -> pd.DataFrame:
    """Drop quotes with zero bid, wide relative spread, zero open interest, or non-positive mid."""
    df = df[df["bid"] > 0]
    df = df[df["open_interest"] >= MIN_OPEN_INTEREST]
    df = df[df["mid"] > 0]

    relative_spread = (df["ask"] - df["bid"]) / df["mid"]
    df = df[relative_spread <= MAX_RELATIVE_SPREAD]

    return df.reset_index(drop=True)
