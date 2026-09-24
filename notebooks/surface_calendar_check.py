"""Build a real SPY vol surface across several expiries and check for calendar-arbitrage violations."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.fetch import expiries_between
from src.vol.surface import build_surface, calendar_arbitrage_violations

if __name__ == "__main__":
    expiries = expiries_between("SPY", 14, 200, monthly_only=True)
    moneyness_grid = np.array([0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15])

    surface = build_surface("SPY", expiries, moneyness_grid)
    print(surface.pivot(index="moneyness", columns="expiry", values="vol").round(4))

    violations = calendar_arbitrage_violations(surface)
    if violations.empty:
        print("\nNo calendar-arbitrage violations: total variance is non-decreasing in T at every moneyness checked.")
    else:
        print(f"\n{len(violations)} calendar-arbitrage violation(s):")
        print(violations)
