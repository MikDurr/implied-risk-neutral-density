"""Recover known densities from noiseless synthetic option prices to isolate numerical error."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import lognorm

from src.density.moments import log_return_skewness
from src.density.rnd import breeden_litzenberger, reconstruct_prices, strike_grid
from src.vol.implied import _bs_price, add_implied_vols
from src.vol.smile import fit_smile
from src.validate.checks import integrates_to_one, is_non_negative, mean_matches_forward

FORWARD = 100.0
T = 0.25
DISCOUNT_FACTOR = 0.99
STRIKES = np.arange(50.0, 155.0, 2.5)


def _synthetic_chain(vol_fn) -> pd.DataFrame:
    """Exact Black-76 prices at each strike from a given vol(K) function -- no bid/ask, no spread."""
    is_call = STRIKES > FORWARD
    mids = [
        _bs_price(FORWARD, k, T, DISCOUNT_FACTOR, vol_fn(k), bool(c))
        for k, c in zip(STRIKES, is_call)
    ]
    option_type = np.where(is_call, "call", "put")
    return pd.DataFrame({"strike": STRIKES, "mid": mids, "option_type": option_type})


def _recover_density(vol_fn, grid_points: int = 2000):
    chain = _synthetic_chain(vol_fn)
    with_iv = add_implied_vols(chain, FORWARD, DISCOUNT_FACTOR, T)
    spline = fit_smile(with_iv)
    grid = strike_grid(STRIKES.min(), STRIKES.max(), grid_points)
    prices = reconstruct_prices(spline, grid, FORWARD, T, DISCOUNT_FACTOR)
    q = breeden_litzenberger(prices, grid, DISCOUNT_FACTOR)
    return q, grid[1:-1], with_iv


def test_constant_vol_recovers_lognormal():
    """Flat vol never exercises smile-fitting logic -- this only checks inversion and differencing."""
    true_vol = 0.20
    q, grid, with_iv = _recover_density(lambda k: true_vol)

    assert np.allclose(with_iv["implied_vol"], true_vol, atol=1e-6)
    assert is_non_negative(q)
    assert integrates_to_one(q, grid, tol=0.01)
    assert mean_matches_forward(q, grid, FORWARD, tol=0.005)

    true_pdf = lognorm.pdf(grid, s=true_vol * np.sqrt(T), scale=FORWARD * np.exp(-0.5 * true_vol ** 2 * T))
    assert np.max(np.abs(q - true_pdf)) < 5e-4


def test_skewed_vol_recovers_skewed_density():
    """A vol curve that actually slopes exercises the smile-fitting logic a flat curve cannot."""
    vol_fn = lambda k: max(0.05, 0.25 - 0.10 * (k - FORWARD) / FORWARD)
    q, grid, _ = _recover_density(vol_fn)

    assert is_non_negative(q)
    assert integrates_to_one(q, grid, tol=0.01)
    assert mean_matches_forward(q, grid, FORWARD, tol=0.01)

    # Raw price-level skewness is misleading (a lognormal is already right-skewed in level space
    # purely from the exponential transform). Log-return skewness is the quantity that should
    # respond to the smile's slope, and should go negative for a downward-sloping vol curve.
    log_skew = log_return_skewness(q, grid, FORWARD)
    assert log_skew < -0.1, "downward-sloping vol (higher for low strikes) should skew log-returns left"

    # Ground truth: apply Breeden-Litzenberger directly to the assumed vol_fn on the same fine grid,
    # bypassing market discretization and spline fitting entirely. If the full pipeline agrees with
    # this, the discrete-strike + spline-fit round trip isn't distorting a genuinely smooth skew.
    dk = grid[1] - grid[0]
    full_grid = np.concatenate(([grid[0] - dk], grid, [grid[-1] + dk]))
    true_prices = np.array([_bs_price(FORWARD, k, T, DISCOUNT_FACTOR, vol_fn(k), True) for k in full_grid])
    true_q = breeden_litzenberger(true_prices, full_grid, DISCOUNT_FACTOR)

    assert np.max(np.abs(q - true_q)) < 0.01 * np.max(true_q)
