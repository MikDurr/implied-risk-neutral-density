"""Compute moments and probability queries directly from a recovered density array."""
from __future__ import annotations

import numpy as np


def mean(q: np.ndarray, grid: np.ndarray) -> float:
    """First moment: E[K] = integral of K * q(K) dK."""
    return float(np.trapezoid(q * grid, grid))


def variance(q: np.ndarray, grid: np.ndarray) -> float:
    """Second central moment: E[(K - mean)^2]."""
    mu = mean(q, grid)
    return float(np.trapezoid(q * (grid - mu) ** 2, grid))


def skewness(q: np.ndarray, grid: np.ndarray) -> float:
    """Standardized third central moment: E[(K - mean)^3] / std^3."""
    mu = mean(q, grid)
    sigma = np.sqrt(variance(q, grid))
    return float(np.trapezoid(q * (grid - mu) ** 3, grid) / sigma ** 3)


def kurtosis(q: np.ndarray, grid: np.ndarray) -> float:
    """Standardized fourth central moment: E[(K - mean)^4] / std^4."""
    mu = mean(q, grid)
    sigma = np.sqrt(variance(q, grid))
    return float(np.trapezoid(q * (grid - mu) ** 4, grid) / sigma ** 4)


def log_return_variance(q: np.ndarray, grid: np.ndarray, forward: float) -> float:
    """Variance of log(K/forward) under q -- the risk-neutral variance of the log-return."""
    x = np.log(grid / forward)
    weight = q * grid
    total = np.trapezoid(weight, x)
    mu = np.trapezoid(x * weight, x) / total
    return float(np.trapezoid((x - mu) ** 2 * weight, x) / total)


def log_return_skewness(q: np.ndarray, grid: np.ndarray, forward: float) -> float:
    """Skewness of log(K/forward) under q, via change of variables q(K)dK -> q(K)*K dx.

    A lognormal is symmetric in log-space but right-skewed in raw price levels purely from the
    exponential transform -- so comparing "crash risk" skew across densities only makes sense in
    log-return space, where a flat (no-smile) baseline correctly gives zero.
    """
    x = np.log(grid / forward)
    weight = q * grid
    total = np.trapezoid(weight, x)
    mu = np.trapezoid(x * weight, x) / total
    var = np.trapezoid((x - mu) ** 2 * weight, x) / total
    return float(np.trapezoid((x - mu) ** 3 * weight, x) / total / var ** 1.5)


def tail_probability(q: np.ndarray, grid: np.ndarray, threshold: float, direction: str = "below") -> float:
    """Probability mass with K below (or above) a threshold, by integrating only that sub-range."""
    if direction == "below":
        mask = grid <= threshold
    elif direction == "above":
        mask = grid >= threshold
    else:
        raise ValueError("direction must be 'below' or 'above'")
    return float(np.trapezoid(q[mask], grid[mask]))
