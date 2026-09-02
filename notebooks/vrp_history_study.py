"""Proper multi-date variance risk premium study, using VIX as the market-implied vol series.

yfinance only exposes the *current* option chain, not historical ones, so we can't rerun this
project's own pipeline on thousands of past dates. VIX is a model-free 30-day implied volatility
measure computed the same way every trading day since 1990, so it stands in for "what would this
project's pipeline have recovered on that date" -- this is the standard approach in the academic
variance risk premium literature (e.g. Carr & Wu, 2009).

Methodology: for each date t, implied_var(t) = (VIX(t)/100)^2. realized_var(t) is the realized
variance of SPY over the following ~21 trading days (matching VIX's ~30 calendar day horizon),
computed as the annualized sum of squared daily log returns -- not a rolling sample variance --
which is the standard realized-variance estimator in this literature. VRP(t) = implied - realized.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HORIZON_TRADING_DAYS = 21


def vrp_time_series(horizon_trading_days: int = HORIZON_TRADING_DAYS) -> pd.DataFrame:
    vix = yf.Ticker("^VIX").history(period="max")["Close"]
    spy = yf.Ticker("SPY").history(period="max")["Close"]
    vix.index = vix.index.tz_localize(None)
    spy.index = spy.index.tz_localize(None)

    df = pd.DataFrame({"vix": vix, "spy": spy}).dropna()
    log_return = np.log(df["spy"]).diff()
    sq_return = log_return ** 2

    implied_var = (df["vix"] / 100) ** 2
    # Sum of squared daily returns over the NEXT h days, annualized -- shift(-h) moves the
    # forward-looking rolling sum back onto today's row (see module docstring for the alignment).
    realized_var = sq_return.rolling(horizon_trading_days).sum().shift(-horizon_trading_days)
    realized_var = realized_var * (252 / horizon_trading_days)

    out = pd.DataFrame({"implied_var": implied_var, "realized_var": realized_var}).dropna()
    out["vrp"] = out["implied_var"] - out["realized_var"]
    return out


def summarize(vrp_series: pd.DataFrame, horizon_trading_days: int = HORIZON_TRADING_DAYS) -> None:
    vrp = vrp_series["vrp"]
    print(f"Full sample (daily, overlapping windows): {len(vrp)} observations, "
          f"{vrp_series.index.min().date()} to {vrp_series.index.max().date()}")
    print(f"  mean VRP:   {vrp.mean():+.5f}")
    print(f"  median VRP: {vrp.median():+.5f}")
    print(f"  % positive: {(vrp > 0).mean():.1%}")

    # Overlapping daily windows share up to (h-1) days of return data with their neighbors, which
    # understates the true standard error if used naively -- subsample to non-overlapping windows
    # (every h-th observation) for a conservative significance check on the mean.
    non_overlapping = vrp.iloc[::horizon_trading_days]
    n = len(non_overlapping)
    se = non_overlapping.std(ddof=1) / np.sqrt(n)
    t_stat = non_overlapping.mean() / se
    print(f"\nNon-overlapping subsample (every {horizon_trading_days}th day, ~independent): n={n}")
    print(f"  mean VRP: {non_overlapping.mean():+.5f}, t-stat vs. zero: {t_stat:.2f}")

    print("\nBy decade:")
    by_decade = vrp.groupby(vrp_series.index.year // 10 * 10)
    for decade, values in by_decade:
        print(f"  {decade}s: mean VRP={values.mean():+.5f}, % positive={(values > 0).mean():.1%}, n={len(values)}")


def plot_vrp_history(vrp_series: pd.DataFrame, save_path: str) -> None:
    """Two panels: implied vs. realized vol as explicit, separately-labeled lines, then their
    gap (the VRP) below -- so which line is which is never ambiguous."""
    implied_vol = np.sqrt(vrp_series["implied_var"]) * 100
    realized_vol = np.sqrt(vrp_series["realized_var"]) * 100

    fig, (ax_vol, ax_vrp) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, height_ratios=[2, 1])

    ax_vol.plot(vrp_series.index, implied_vol, linewidth=0.7, color="tab:orange", label="Implied vol (VIX)")
    ax_vol.plot(vrp_series.index, realized_vol, linewidth=0.5, color="tab:blue", alpha=0.7, label="Realized vol (next 21 days)")
    ax_vol.set_ylabel("Annualized vol (%)")
    ax_vol.set_title("SPY implied vs. realized volatility, 1990-present")
    ax_vol.legend(loc="upper left")

    ax_vrp.plot(vrp_series.index, vrp_series["vrp"], linewidth=0.6, color="tab:green")
    ax_vrp.axhline(0, color="grey", linestyle=":")
    ax_vrp.set_ylabel("VRP\n(implied² - realized²)")
    ax_vrp.set_xlabel("Implied above the zero line = premium; realized spikes above implied during crises")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    vrp_series = vrp_time_series()
    summarize(vrp_series)
    plot_vrp_history(vrp_series, "vrp_history.png")
    print("\nplot saved to vrp_history.png")
