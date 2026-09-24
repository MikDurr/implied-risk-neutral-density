"""Fetch option chains, cached once per day, and pick expiries relative to today."""
from __future__ import annotations

from datetime import date

import pandas as pd
import yfinance as yf

from src.config import CACHE_DIR


def fetch_option_chain(ticker: str, expiry: str, as_of: str | None = None) -> pd.DataFrame:
    """Calls and puts with mid prices, cached per (ticker, expiry, day).

    The first call each day fetches live quotes; later calls that day reuse them, so results don't
    shift mid-session. Pass as_of="YYYY-MM-DD" to reload an earlier day's snapshot instead.
    """
    today = date.today().isoformat()
    as_of = as_of or today
    cache_path = CACHE_DIR / f"{ticker}_{expiry}_{as_of}.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)
    if as_of != today:
        raise FileNotFoundError(f"no cached snapshot for {ticker} {expiry} on {as_of}")

    tk = yf.Ticker(ticker)
    chain = tk.option_chain(expiry)
    spot = tk.history(period="1d")["Close"].iloc[-1]

    calls = chain.calls.copy()
    calls["option_type"] = "call"
    puts = chain.puts.copy()
    puts["option_type"] = "put"
    df = pd.concat([calls, puts], ignore_index=True)

    df = df[["strike", "bid", "ask", "volume", "openInterest", "option_type"]]
    df = df.rename(columns={"openInterest": "open_interest"})
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["expiry"] = expiry
    df["spot"] = spot
    df["fetched_on"] = today

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def time_to_expiry(df: pd.DataFrame) -> float:
    """Years from when the quotes were observed to expiry -- not from today, or cached prices get
    paired with a shorter horizon than they were quoted at and implied vol is inflated."""
    fetched_on = date.fromisoformat(df["fetched_on"].iloc[0])
    expiry = date.fromisoformat(df["expiry"].iloc[0])
    return (expiry - fetched_on).days / 365.0


def _is_monthly(expiry: str) -> bool:
    """Standard monthly expiry: the third Friday, the most liquid expiry in each month."""
    d = date.fromisoformat(expiry)
    return d.weekday() == 4 and 15 <= d.day <= 21


def expiries_between(ticker: str, min_days: int, max_days: int, monthly_only: bool = False) -> list[str]:
    """Currently listed expiries between min_days and max_days from today."""
    today = date.today()
    out = []
    for e in yf.Ticker(ticker).options:
        days = (date.fromisoformat(e) - today).days
        if min_days <= days <= max_days and (not monthly_only or _is_monthly(e)):
            out.append(e)
    return out


def default_expiry(ticker: str, target_days: int = 60, min_days: int = 30, max_days: int = 90) -> str:
    """Monthly expiry closest to target_days out, within the 30-90 day window the method targets."""
    candidates = expiries_between(ticker, min_days, max_days, monthly_only=True)
    if not candidates:
        raise ValueError(f"no monthly {ticker} expiry between {min_days} and {max_days} days out")
    return min(candidates, key=lambda e: abs((date.fromisoformat(e) - date.today()).days - target_days))
