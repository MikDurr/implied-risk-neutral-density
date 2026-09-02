"""Reconstruct a smooth price curve from the fitted smile and differentiate it into a density."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import UnivariateSpline

from src.vol.implied import _bs_price


def strike_grid(k_min: float, k_max: float, n_points: int) -> np.ndarray:
    """Evenly spaced strikes spanning the traded range, needed for a valid finite-difference stencil."""
    return np.linspace(k_min, k_max, n_points)


def reconstruct_prices(
    spline: UnivariateSpline, grid: np.ndarray, forward: float, t: float, discount_factor: float
) -> np.ndarray:
    """Evaluate the smoothed smile on the grid and convert each volatility back into a call price."""
    vols = spline(grid)
    return np.array(
        [_bs_price(forward, k, t, discount_factor, vol, is_call=True) for k, vol in zip(grid, vols)]
    )


def breeden_litzenberger(prices: np.ndarray, grid: np.ndarray, discount_factor: float) -> np.ndarray:
    """Three-point second difference of call prices w.r.t. strike, scaled by discount, gives q(K)."""
    dk = grid[1] - grid[0]
    q = (prices[:-2] - 2 * prices[1:-1] + prices[2:]) / (discount_factor * dk ** 2)
    return q
