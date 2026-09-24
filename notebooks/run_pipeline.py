"""End-to-end run: fetch a chain, clean it, recover the density, validate, and plot.

Each day's first run fetches fresh quotes; reruns that day reuse the cached snapshot.

Usage:
    python notebooks/run_pipeline.py                          # SPY, monthly expiry ~60 days out
    python notebooks/run_pipeline.py --ticker NVDA --expiry 2026-12-18
    python notebooks/run_pipeline.py --ticker SPY --ticker QQQ
    python notebooks/run_pipeline.py --expiry 2026-11-20 --as-of 2026-09-02   # reload a past snapshot
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.fetch import default_expiry, fetch_option_chain, time_to_expiry
from src.data.clean import clean_chain
from src.vol.forward import forward_and_discount
from src.vol.implied import add_implied_vols
from src.vol.smile import fit_smile, add_wings
from src.density.rnd import strike_grid, reconstruct_prices, breeden_litzenberger
from src.density.arbitrage import enforce_convexity
from src.density.moments import mean, variance, log_return_skewness
from src.validate.checks import is_non_negative, integrates_to_one, mean_matches_forward
from src.viz.plots import plot_density_vs_lognormal


def run(ticker: str, expiry: str, grid_points: int = 400, as_of: str | None = None) -> None:
    raw = fetch_option_chain(ticker, expiry, as_of)
    clean = clean_chain(raw)
    fetched_on = raw["fetched_on"].iloc[0]
    print(f"{ticker} {expiry} (quotes as of {fetched_on}): {len(raw)} raw -> {len(clean)} after cleaning")

    forward, discount_factor = forward_and_discount(clean)
    t = time_to_expiry(raw)
    print(f"forward={forward:.2f} discount_factor={discount_factor:.5f} T={t:.4f}")

    with_iv = add_implied_vols(clean, forward, discount_factor, t)
    spline = fit_smile(with_iv)

    k_min, k_max = with_iv["strike"].min(), with_iv["strike"].max()
    winged_smile = add_wings(spline, k_min, k_max)
    pad = 0.3
    grid = strike_grid(k_min * (1 - pad), k_max * (1 + pad), grid_points)
    prices = reconstruct_prices(winged_smile, grid, forward, t, discount_factor)
    prices = enforce_convexity(prices)
    q = breeden_litzenberger(prices, grid, discount_factor)
    inner_grid = grid[1:-1]

    print("non-negative:", is_non_negative(q))
    print("integrates to 1:", integrates_to_one(q, inner_grid))
    print("mean matches forward:", mean_matches_forward(q, inner_grid, forward))

    q_mean = mean(q, inner_grid)
    q_std = np.sqrt(variance(q, inner_grid))
    q_log_skew = log_return_skewness(q, inner_grid, forward)
    print(f"density mean={q_mean:.2f} std={q_std:.2f} log-return skew={q_log_skew:+.4f}")

    out_path = f"{ticker}_{expiry}_asof_{fetched_on}_density.png"
    plot_density_vs_lognormal(q, inner_grid, forward, out_path)
    print(f"plot saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker", action="append", default=None, help="repeatable; defaults to SPY")
    parser.add_argument("--expiry", default=None, help="YYYY-MM-DD; defaults to the monthly ~60 days out")
    parser.add_argument("--as-of", default=None, help="YYYY-MM-DD of a cached snapshot; defaults to today")
    parser.add_argument("--grid-points", type=int, default=400)
    args = parser.parse_args()
    if args.as_of and not args.expiry:
        parser.error("--as-of needs --expiry (expiry choice is relative to today)")

    for ticker in args.ticker or ["SPY"]:
        expiry = args.expiry or default_expiry(ticker)
        run(ticker, expiry, args.grid_points, args.as_of)
