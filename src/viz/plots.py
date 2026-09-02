"""Plot the recovered density against a lognormal with matched mean and variance."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import lognorm


def plot_density_vs_lognormal(q: np.ndarray, grid: np.ndarray, forward: float, save_path: str) -> None:
    """Overlay the recovered density, a matched-moment lognormal, and a line at the forward."""
    mean = np.trapezoid(q * grid, grid)
    var = np.trapezoid(q * (grid - mean) ** 2, grid)

    sigma2 = np.log(1 + var / mean ** 2)
    sigma = np.sqrt(sigma2)
    mu = np.log(mean) - 0.5 * sigma2
    lognorm_pdf = lognorm.pdf(grid, s=sigma, scale=np.exp(mu))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(grid, q, label="Recovered risk-neutral density", color="tab:blue")
    ax.plot(grid, lognorm_pdf, label="Matched-moment lognormal", color="tab:orange", linestyle="--")
    ax.axvline(forward, color="grey", linestyle=":", label="Forward price")
    ax.set_xlabel("Strike (terminal price)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
