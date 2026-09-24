"""Fetch a live option chain and cache it to disk so results do not shift underneath us."""
from __future__ import annotations

from datetime import date

import pandas as pd
import yfinance as yf

from src.config import CACHE_DIR


def fetch_option_chain(ticker: str, expiry: str) -> pd.DataFrame:
    """Return calls and puts for one ticker/expiry with mid prices, reading from cache if present."""
    cache_path = CACHE_DIR / f"{ticker}_{expiry}.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)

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
    df["fetched_on"] = date.today().isoformat()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def time_to_expiry(df: pd.DataFrame) -> float:
    """Years from when the quotes were observed to expiry -- not from today, or cached prices get
    paired with a shorter horizon than they were quoted at and implied vol is inflated."""
    fetched_on = date.fromisoformat(df["fetched_on"].iloc[0])
    expiry = date.fromisoformat(df["expiry"].iloc[0])
    return (expiry - fetched_on).days / 365.0
