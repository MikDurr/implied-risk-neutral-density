"""Recover densities at several expiries for one underlying and check how width/skew scale with T."""
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.fetch import fetch_option_chain
from src.data.clean import clean_chain
from src.density.moments import log_return_skewness, variance
from src.density.rnd import breeden_litzenberger, reconstruct_prices, strike_grid
from src.vol.forward import forward_and_discount
from src.vol.implied import add_implied_vols
from src.vol.smile import fit_smile


def density_for_expiry(ticker: str, expiry: str, grid_points: int = 400):
    raw = fetch_option_chain(ticker, expiry)
    clean = clean_chain(raw)
    forward, discount_factor = forward_and_discount(clean)
    t = (date.fromisoformat(expiry) - date.today()).days / 365.0
    with_iv = add_implied_vols(clean, forward, discount_factor, t)
    spline = fit_smile(with_iv)
    k_min, k_max = with_iv["strike"].min(), with_iv["strike"].max()
    grid = strike_grid(k_min * 0.9, k_max * 1.1, grid_points)
    prices = reconstruct_prices(spline, grid, forward, t, discount_factor)
    q = breeden_litzenberger(prices, grid, discount_factor)
    return q, grid[1:-1], forward, t


def term_structure(ticker: str, expiries) -> None:
    print(f"{ticker}: term structure across {len(expiries)} expiries")
    print(f"{'expiry':<12} {'T (yrs)':>8} {'std':>10} {'std/sqrt(T)':>13} {'log-skew':>10}")
    for expiry in expiries:
        q, grid, forward, t = density_for_expiry(ticker, expiry)
        std = np.sqrt(variance(q, grid))
        skew = log_return_skewness(q, grid, forward)
        print(f"{expiry:<12} {t:>8.4f} {std:>10.3f} {std / np.sqrt(t):>13.3f} {skew:>10.4f}")


if __name__ == "__main__":
    term_structure("SPY", ["2026-10-16", "2026-10-30", "2026-11-20", "2026-11-30", "2026-12-18"])
