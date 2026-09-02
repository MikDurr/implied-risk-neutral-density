"""Compare risk-neutral variance (from options) to realized variance (from history) -- the gap
is the variance risk premium: the market systematically prices more variance than materializes,
compensating whoever is short volatility for bearing that risk.
"""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.fetch import fetch_option_chain
from src.data.clean import clean_chain
from src.density.arbitrage import enforce_convexity
from src.density.moments import log_return_variance
from src.density.rnd import breeden_litzenberger, reconstruct_prices, strike_grid
from src.vol.forward import forward_and_discount
from src.vol.implied import add_implied_vols
from src.vol.smile import add_wings, fit_smile


def risk_neutral_annualized_variance(ticker: str, expiry: str) -> tuple[float, float]:
    """Annualized variance implied by the recovered density, and T in years."""
    raw = fetch_option_chain(ticker, expiry)
    clean = clean_chain(raw)
    forward, discount_factor = forward_and_discount(clean)
    t = (date.fromisoformat(expiry) - date.today()).days / 365.0
    with_iv = add_implied_vols(clean, forward, discount_factor, t)
    spline = fit_smile(with_iv)
    k_min, k_max = with_iv["strike"].min(), with_iv["strike"].max()
    winged = add_wings(spline, k_min, k_max)
    grid = strike_grid(k_min * 0.7, k_max * 1.3, 400)
    prices = enforce_convexity(reconstruct_prices(winged, grid, forward, t, discount_factor))
    q = breeden_litzenberger(prices, grid, discount_factor)
    var = log_return_variance(q, grid[1:-1], forward)
    return var / t, t


def realized_annualized_variance(ticker: str, horizon_years: float, history_years: int = 20) -> float:
    """Variance of overlapping horizon-length log returns over a long historical window, annualized."""
    history = yf.Ticker(ticker).history(period=f"{history_years}y")["Close"].to_numpy()
    horizon_days = round(horizon_years * 252)
    log_prices = np.log(history)
    log_returns = log_prices[horizon_days:] - log_prices[:-horizon_days]
    return float(np.var(log_returns)) / horizon_years


if __name__ == "__main__":
    ticker, expiry = "SPY", "2026-11-20"
    rn_var, t = risk_neutral_annualized_variance(ticker, expiry)
    real_var = realized_annualized_variance(ticker, t)

    print(f"{ticker} {expiry}: T={t:.4f} years")
    print(f"risk-neutral annualized variance:  {rn_var:.5f}  (annualized vol {np.sqrt(rn_var):.2%})")
    print(f"realized annualized variance:       {real_var:.5f}  (annualized vol {np.sqrt(real_var):.2%})")
    print(f"variance risk premium (RN - realized): {rn_var - real_var:+.5f}")
