"""Sanity checks a recovered risk-neutral density must pass to be trustworthy."""
from __future__ import annotations

import numpy as np


def is_non_negative(q: np.ndarray) -> bool:
    """A negative density value implies an arbitrage; the estimate must never dip below zero."""
    return bool(np.all(q >= -1e-8))


def integrates_to_one(q: np.ndarray, grid: np.ndarray, tol: float = 0.01) -> bool:
    """Total probability mass should be 1, within a small numerical-integration tolerance."""
    total = np.trapezoid(q, grid)
    return bool(abs(total - 1.0) <= tol)


def mean_matches_forward(q: np.ndarray, grid: np.ndarray, forward: float, tol: float = 0.005) -> bool:
    """E[K] under q should recover the forward price, the strongest cross-pipeline check."""
    mean = np.trapezoid(q * grid, grid)
    return bool(abs(mean - forward) / forward <= tol)
