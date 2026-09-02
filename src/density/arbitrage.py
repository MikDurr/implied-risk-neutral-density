"""Repair a reconstructed call price curve to the nearest monotonic, convex curve."""
from __future__ import annotations

import numpy as np
from scipy.optimize import LinearConstraint, minimize


def enforce_convexity(prices: np.ndarray) -> np.ndarray:
    """Project prices onto {monotonic non-increasing, convex} by minimizing squared distance."""
    n = len(prices)

    mono = np.zeros((n - 1, n))
    for i in range(n - 1):
        mono[i, i] = -1.0
        mono[i, i + 1] = 1.0
    mono_constraint = LinearConstraint(mono, -np.inf, 0.0)

    convex = np.zeros((n - 2, n))
    for i in range(n - 2):
        convex[i, i] = 1.0
        convex[i, i + 1] = -2.0
        convex[i, i + 2] = 1.0
    convex_constraint = LinearConstraint(convex, 0.0, np.inf)

    objective = lambda x: 0.5 * np.sum((x - prices) ** 2)
    gradient = lambda x: x - prices

    result = minimize(
        objective,
        x0=prices,
        jac=gradient,
        constraints=[mono_constraint, convex_constraint],
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-10},
    )
    return result.x
