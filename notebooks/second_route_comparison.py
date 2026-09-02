"""Recover the density two independent ways -- vol-space smoothing vs. direct price-space smoothing
-- and check they agree. Vol-space is the method used throughout this project because Stage 1.5
argued price-space smoothing is poorly behaved (huge dynamic range, a kink near the money); this
is the empirical check of that argument.
"""
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.fetch import fetch_option_chain
from src.data.clean import clean_chain
from src.density.arbitrage import enforce_convexity
from src.density.direct_spline import fit_price_spline, synthetic_call_curve
from src.density.moments import log_return_skewness
from src.density.rnd import breeden_litzenberger, reconstruct_prices, strike_grid
from src.vol.forward import forward_and_discount
from src.vol.implied import add_implied_vols
from src.vol.smile import add_wings, fit_smile
from src.validate.checks import integrates_to_one, is_non_negative, mean_matches_forward


def compare(ticker: str, expiry: str, grid_points: int = 400) -> None:
    raw = fetch_option_chain(ticker, expiry)
    clean = clean_chain(raw)
    forward, discount_factor = forward_and_discount(clean)
    t = (date.fromisoformat(expiry) - date.today()).days / 365.0
    with_iv = add_implied_vols(clean, forward, discount_factor, t)
    k_min, k_max = with_iv["strike"].min(), with_iv["strike"].max()
    grid = strike_grid(k_min * 0.9, k_max * 1.1, grid_points)
    inner = grid[1:-1]

    # Route A: vol-space (this project's primary method).
    smile = fit_smile(with_iv)
    winged = add_wings(smile, k_min, k_max)
    prices_a = enforce_convexity(reconstruct_prices(winged, grid, forward, t, discount_factor))
    q_a = breeden_litzenberger(prices_a, grid, discount_factor)

    # Route B: smooth the price curve directly, no vol transform at all.
    call_curve = synthetic_call_curve(with_iv, forward, discount_factor)
    price_spline = fit_price_spline(call_curve)
    prices_b = enforce_convexity(price_spline(grid))
    q_b = breeden_litzenberger(prices_b, grid, discount_factor)

    print(f"{ticker} {expiry}: comparing vol-space vs. direct price-space smoothing")
    for name, q in [("vol-space (A)", q_a), ("price-space (B)", q_b)]:
        print(
            f"  {name:<18} non-neg={is_non_negative(q)!s:<5} "
            f"integral_ok={integrates_to_one(q, inner)!s:<5} "
            f"mean_ok={mean_matches_forward(q, inner, forward)!s:<5} "
            f"log-skew={log_return_skewness(q, inner, forward):+.4f} "
            f"peak={q.max():.5f}"
        )

    max_diff = np.max(np.abs(q_a - q_b))
    rel_diff = max_diff / q_a.max()
    print(f"  max|q_A - q_B| = {max_diff:.5f} ({rel_diff:.1%} of peak A)")


if __name__ == "__main__":
    compare("SPY", "2026-11-20")
