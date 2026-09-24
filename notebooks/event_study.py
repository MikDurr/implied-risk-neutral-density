"""Compare ATM implied vol across expiries that do/don't span a known scheduled event (earnings)."""
import sys
from datetime import date
from pathlib import Path

import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.fetch import expiries_between, fetch_option_chain, time_to_expiry
from src.data.clean import clean_chain
from src.vol.forward import forward_and_discount
from src.vol.implied import add_implied_vols
from src.vol.smile import fit_smile


def atm_vol(ticker: str, expiry: str) -> tuple[float, float]:
    """Return (implied vol at-the-money, T in years) for one expiry."""
    raw = fetch_option_chain(ticker, expiry)
    clean = clean_chain(raw)
    forward, discount_factor = forward_and_discount(clean)
    t = time_to_expiry(raw)
    with_iv = add_implied_vols(clean, forward, discount_factor, t)
    spline = fit_smile(with_iv)
    return float(spline(forward)), t


def expiries_around(ticker: str, event_date: date) -> tuple[str, str]:
    """Last monthly expiry before the event and first one after it."""
    monthlies = [date.fromisoformat(e) for e in expiries_between(ticker, 7, 365, monthly_only=True)]
    before = [e for e in monthlies if e < event_date]
    after = [e for e in monthlies if e > event_date]
    if not before or not after:
        raise ValueError(f"no monthly {ticker} expiries on both sides of {event_date}")
    return before[-1].isoformat(), after[0].isoformat()


def event_study(ticker: str, pre_event_expiry: str, post_event_expiry: str) -> None:
    earnings_dates = yf.Ticker(ticker).calendar.get("Earnings Date", [])
    print(f"{ticker} next scheduled earnings date(s): {earnings_dates}")

    vol_pre, t_pre = atm_vol(ticker, pre_event_expiry)
    vol_post, t_post = atm_vol(ticker, post_event_expiry)
    print(f"{pre_event_expiry} (T={t_pre:.4f}, does not span earnings): ATM vol = {vol_pre:.4f}")
    print(f"{post_event_expiry} (T={t_post:.4f}, spans earnings): ATM vol = {vol_post:.4f}")

    # Annualized vol mixes together "normal" variance accrued over time and the one-off event
    # variance. Total variance (vol^2 * T) is additive, so back out the event's variance directly.
    total_var_pre = vol_pre ** 2 * t_pre
    total_var_post = vol_post ** 2 * t_post
    implied_daily_var = total_var_pre / t_pre
    expected_var_post_no_event = implied_daily_var * t_post
    excess_var = total_var_post - expected_var_post_no_event
    print(
        f"Excess variance in the post-earnings expiry beyond what steady-state daily variance "
        f"would predict: {excess_var:.6f} (attributable to the single event date)"
    )


if __name__ == "__main__":
    ticker = "AAPL"
    earnings = yf.Ticker(ticker).calendar.get("Earnings Date", [])
    upcoming = [d for d in earnings if d > date.today()]
    if not upcoming:
        raise SystemExit(f"{ticker} has no upcoming earnings date listed")
    pre, post = expiries_around(ticker, upcoming[0])
    event_study(ticker, pre, post)
