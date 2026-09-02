"""Sweep smoothing strength, grid spacing, and the relative-spread filter; watch skew/tails move."""
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.interpolate import UnivariateSpline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.fetch import fetch_option_chain
from src.data.clean import clean_chain
from src.density.moments import log_return_skewness, tail_probability
from src.density.rnd import breeden_litzenberger, reconstruct_prices, strike_grid
from src.vol.forward import forward_and_discount
from src.vol.implied import add_implied_vols
from src.vol.smile import fit_smile


def _fixed_inputs(ticker: str, expiry: str):
    """Fetch and clean once; everything the sweep varies is downstream of this fixed snapshot."""
    raw = fetch_option_chain(ticker, expiry)
    clean = clean_chain(raw)
    forward, discount_factor = forward_and_discount(clean)
    t = (date.fromisoformat(expiry) - date.today()).days / 365.0
    with_iv = add_implied_vols(clean, forward, discount_factor, t)
    return with_iv, forward, discount_factor, t


def _density_for_smoothing(with_iv, forward, discount_factor, t, smoothing_factor, grid_points=400):
    data = with_iv[["strike", "implied_vol"]].drop_duplicates("strike").sort_values("strike")
    k, iv = data["strike"].to_numpy(), data["implied_vol"].to_numpy()
    n = len(k)
    spline = UnivariateSpline(k, iv, s=smoothing_factor * n * np.var(iv), k=3)
    k_min, k_max = k.min(), k.max()
    grid = strike_grid(k_min * 0.9, k_max * 1.1, grid_points)
    prices = reconstruct_prices(spline, grid, forward, t, discount_factor)
    q = breeden_litzenberger(prices, grid, discount_factor)
    return q, grid[1:-1]


def sweep_smoothing(ticker: str, expiry: str, factors) -> None:
    """Hold the ticker, expiry, and cleaning thresholds fixed; vary only the smoothing strength."""
    with_iv, forward, discount_factor, t = _fixed_inputs(ticker, expiry)
    print(f"{ticker} {expiry}: sweeping SMOOTHING_FACTOR (grid spacing and filters held fixed)")
    for factor in factors:
        q, grid = _density_for_smoothing(with_iv, forward, discount_factor, t, factor)
        skew = log_return_skewness(q, grid, forward)
        left_tail = tail_probability(q, grid, forward * 0.9, direction="below")
        print(
            f"  factor={factor:<8g} log-skew={skew:+.4f} "
            f"P(K<0.9F)={left_tail:.4f} negcount={(q < -1e-8).sum():>3d} "
            f"integral={np.trapezoid(q, grid):.4f}"
        )


def sweep_grid_spacing(ticker: str, expiry: str, grid_point_counts) -> None:
    """Hold smoothing and filters fixed; vary only how finely the reconstruction grid is sampled."""
    with_iv, forward, discount_factor, t = _fixed_inputs(ticker, expiry)
    print(f"{ticker} {expiry}: sweeping grid spacing (smoothing and filters held fixed)")
    for n_points in grid_point_counts:
        q, grid = _density_for_smoothing(with_iv, forward, discount_factor, t, 0.001, n_points)
        skew = log_return_skewness(q, grid, forward)
        left_tail = tail_probability(q, grid, forward * 0.9, direction="below")
        print(
            f"  grid_points={n_points:<6d} log-skew={skew:+.4f} "
            f"P(K<0.9F)={left_tail:.4f} negcount={(q < -1e-8).sum():>3d}"
        )


if __name__ == "__main__":
    sweep_smoothing("SPY", "2026-11-20", [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05])
    sweep_grid_spacing("SPY", "2026-11-20", [50, 100, 200, 400, 800, 1600])
