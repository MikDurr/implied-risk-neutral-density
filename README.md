# Implied Risk-Neutral Density from Option Prices

## What this does

Given a live option chain for one underlying and one expiry, this recovers the probability
distribution the options market is currently pricing in for that underlying's value on the
expiry date. It does this by converting option prices into implied volatilities, fitting a
smooth curve through them, converting back to prices on a fine strike grid, and differentiating
that price curve twice with respect to strike.

## Running it

    python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
    python notebooks/run_pipeline.py                        # SPY, monthly expiry ~60 days out
    python notebooks/run_pipeline.py --ticker QQQ --ticker NVDA
    python notebooks/run_pipeline.py --expiry 2026-11-20 --as-of 2026-09-02   # reload a past day

The first run each day fetches live quotes; later runs that day reuse that day's cached snapshot,
so results don't shift mid-session. Every day's snapshot is kept in `data_cache/` and can be
reloaded with `--as-of`. Expiries are chosen relative to today (the other scripts in `notebooks/`
do the same), so nothing needs editing as dates pass.

**The option-chain numbers in this README come from the 2026-09-24 snapshot** and are reproducible
with `--as-of 2026-09-24`. A fresh run on a later date will give different numbers, because the
market moved. The exception is the VIX-based VRP study, which always uses full history up to the
most recent date and so extends a little on every run.

## The equation

    q(K) = e^{rT} · ∂²C/∂K²

The risk-neutral density at strike K is the second derivative of the call price curve with
respect to strike, scaled by the discount factor. In plain terms: how curved the call price
curve is at each strike tells you how much probability the market has placed there. A butterfly
spread centered at K — long a call below K, short two calls at K, long a call above K — has a
payoff that only pays off near K, and its price is (up to scaling) the market's price on the
underlying landing near K.

## Assumptions

- Options are priced under a single risk-neutral measure common to all strikes at this expiry.
- Put-call parity holds (pure no-arbitrage replication — this requires no distributional
  assumption, only that riskless profit cannot persist).
- Black-76 (forward-based) pricing is used to move between price and volatility space: it
  requires only the forward and discount factor, not spot or an assumed dividend yield, so it
  stays consistent with a forward extracted directly from parity on a dividend-paying underlying.
- Implied volatility is a smooth, well-behaved function of strike, so a smoothing spline is a
  legitimate model of the *shape* of the smile (not a claim that Black-Scholes describes reality).
- Quotes with zero bid, zero open interest, or a relative bid-ask spread above 15% are treated as
  carrying no reliable information and are dropped before any fitting.
- The reconstruction grid is extended 30% beyond the outermost surviving strike on each side. As
  of Phase 2, that extension uses a controlled linear extrapolation of the vol smile (matching
  value and slope at the last knot — see `add_wings`), not the raw spline's own cubic
  continuation, which diverges well before 30%. This reduces, but does not eliminate, the
  tail-truncation bias described below.
- Before differentiating, the reconstructed price curve is projected onto the nearest monotonic,
  convex curve (`enforce_convexity`). This guarantees non-negativity by construction but means the
  density is only as good as that repair — a badly-fit smile gets a valid-looking but still wrong
  density, not a warning.

## Known limitations

- **Tail mass is still not fully measured.** Real markets only quote a finite range of strikes,
  and quotes get less reliable (very wide relative spreads) as they move deep out-of-the-money.
  Phase 2's linear wing extrapolation (`add_wings`) is a deliberate, stable assumption about the
  tail shape beyond the last reliable strike — not a measurement of it. A different extrapolation
  choice (e.g., a curve that keeps rising on the downside instead of a straight line) would give a
  different left-tail probability without changing anything the market actually quoted.
- **Results depend on quote quality.** The pipeline discarded 22-37% of quotes as unreliable
  across the three test underlyings (see numbers below), which is expected, but a chain with fewer
  liquid strikes than SPY/QQQ (see the AAPL discussion below) can leave too few OTM points to
  recover a reliable curve at all.
- **Exercise style is idealized.** SPY, QQQ, and single-name US equity options are American-style
  (early exercise is possible), but this pipeline treats every option as European throughout —
  Black-76, put-call parity, and Breeden-Litzenberger all assume European exercise. American puts
  in particular can carry an early-exercise premium the model does not account for.
- **This is a risk-neutral density, not a real-world forecast.** It reflects risk-neutral
  probabilities, which are distorted from real-world probabilities by risk premia — in
  particular, the market pays up for downside protection, so the risk-neutral density tends to
  overstate the true likelihood of large drops relative to the real-world distribution.
- **The discount factor here is a fitted number, not a market rate lookup.** For a short-dated
  expiry, `r = -ln(discount_factor)/T` is extremely sensitive to small regression noise in the
  discount factor (a 1% error in the discount factor swings the implied rate by several
  percentage points for a ~10-week expiry). The pipeline never actually needs `r` — Black-76 uses
  the discount factor and forward directly — but the discount factor itself should not be read as
  a precise estimate of the true risk-free rate.
- **Whether a single-name chain works depends on the day.** On 2026-09-02, AAPL (same expiry)
  failed all three checks: its surviving out-of-the-money strikes only reached down to 73% of the
  forward, and no amount of smoothing-parameter tuning fixed the missing left tail. On 2026-09-24
  it passes (strikes span 69%-118% of the forward, from only 33 OTM points), while SPY and QQQ
  reach down to 50% and 56%. Same code, different liquidity — so a pass on one day is not a
  guarantee for a thinner name on the next.

## Validation results

All three below: expiry 2026-11-20 (57 days out), quotes as of 2026-09-24, run through the current
pipeline (wing extrapolation, 30% grid padding, convexity repair).

| Ticker | Raw quotes | After cleaning | OTM points used | Forward | Discount factor | Density min | Integral (target 1, tol 1%) | Mean vs. forward (tol 0.5%) |
|---|---|---|---|---|---|---|---|---|
| SPY | 244 | 189 | 102 | 772.31 | 1.00422 | 4.3e-08 | 0.9999 (0.011% off) | 772.28 (0.004% off) |
| QQQ | 279 | 180 | 95 | 745.13 | 1.00571 | ≈0 (−6e-18) | 0.9994 (0.055% off) | 744.90 (0.030% off) |
| AAPL | 145 | 92 | 33 | 339.95 | 1.00209 | 1.1e-06 | 0.9987 (0.128% off) | 339.77 (0.053% off) |

All three checks (non-negativity, integration to 1, mean matching the forward) pass on all three.
The mean check is the strongest evidence here: the forward came from a linear regression on raw
put-call parity, untouched by any smoothing; the density's mean passed through implied-vol
inversion, spline fitting, price reconstruction, and double differentiation. Agreement to within
0.004-0.053% across two independent computational paths is not something a broken pipeline
produces by accident.

## Phase 2 and 3

**Arbitrage constraints** (`src/density/arbitrage.py`): `enforce_convexity` projects a reconstructed
price curve onto the nearest curve satisfying monotonicity and convexity (both are no-arbitrage
conditions — see the theory questions), via constrained least squares. Verified on a deliberately
under-smoothed spline (`s=0`, pure interpolation) that produced 123 strictly negative density
points (min −0.024): after repair, all points are non-negative (min ≈ −7e-14, floating-point
noise) with a max single-strike price adjustment of $0.07.

**Wing extrapolation** (`add_wings` in `src/vol/smile.py`): extends the fitted smile linearly
beyond the traded strike range, matching value and first derivative at each boundary knot. A raw
`UnivariateSpline` continues its boundary cubic polynomial when evaluated out-of-range, which
drifts badly — on the 2026-09-24 SPY chain, the raw spline's density integrates to 1.04 with 20%
padding beyond the traded range, 1.20 at 30%, and 1.84 at 50%, while `add_wings` stays at 1.000 at
every padding. (On 2026-09-02 the raw spline also produced a spurious spike and negative density
past ~20%.)

**Sensitivity analysis** (`notebooks/sensitivity_analysis.py`): sweeps `SMOOTHING_FACTOR` and grid
resolution independently, holding everything else fixed, and reports log-return skewness and
P(K < 0.9×forward). Skewness moved measurably across the smoothing sweep before plateauing once
the fit was smooth enough; the grid-resolution sweep converged to a stable value by ~200-400
points and barely changed after — consistent with the theory (smoothing strength changes the
fitted curve's actual curvature, grid resolution just samples an already-fixed curve more finely).

**Synthetic tests** (`tests/test_synthetic.py`): generates exact Black-76 prices (no bid/ask, no
noise) from a known vol(K) function, runs them through the real pipeline (`add_implied_vols`,
`fit_smile`, `reconstruct_prices`, `breeden_litzenberger`), and checks recovery.
  - Flat vol recovers the exact lognormal implied by that vol and T (max pointwise error < 5e-4),
    and never exercises the smile-fitting logic since there's nothing to smooth.
  - A downward-sloping vol curve (the standard equity skew shape) is checked against an
    independent reference: Breeden-Litzenberger applied directly to the same vol(K) function on
    the same grid, bypassing market discretization and spline-fitting entirely. The two agree to
    within 1% of peak density.
  - **A real subtlety found while writing this test**: raw price-level skewness is a *misleading*
    metric here — a lognormal is already right-skewed in raw price levels purely from the
    exponential transform (skew ≈ +0.30 for a plausible flat-vol case), even with zero smile. The
    "equity skew implies negative skewness" result only holds in **log-return** space
    (`log_return_skewness` in `src/density/moments.py`), where a flat vol correctly gives skew ≈ 0
    and the downward-sloping case gives skew ≈ −0.29.

**Moments and tail queries** (`src/density/moments.py`): `mean`, `variance`, `skewness`,
`kurtosis`, `log_return_skewness`, and `tail_probability` computed directly from the density array
via numerical integration.

**Term structure** (`notebooks/term_structure.py`): recovered SPY densities across the five
monthly expiries 22-176 days out. `std/sqrt(T)` stayed in a narrow band (123-131) across expiries
rather than diverging, consistent with the square-root-of-time scaling a random walk predicts, and
log-return skewness stayed negative throughout (−1.5 to −3.3) without a clear flattening trend —
though six months isn't enough horizon to say whether skew is a persistent risk premium or would
eventually flatten.

**Event study** (`notebooks/event_study.py`): pulled AAPL's actual next scheduled earnings date
(2026-10-29) from `yfinance`, then compared ATM implied vol between the last monthly expiry before
it (2026-10-16, T=0.06, ATM vol 22.3%) and the first after it (2026-11-20, T=0.16, ATM vol 25.5%). Backing
out the variance the second expiry would need if it accrued at the same steady daily rate as the
first, the actual excess variance attributable to the single earnings date came out positive
(≈0.0024) — a real, if modest, event-risk premium visible in this specific chain on this date.

## Phase 4 (stretch)

**Variance risk premium** (`notebooks/variance_risk_premium.py`): compared the risk-neutral
annualized variance from the recovered SPY density (a single snapshot) against realized variance
from historical log returns: implied vol 17.7% vs. 16.3% realized over 20 years. Robustness-checked
before trusting the sign: VRP stayed positive across historical windows from 5 to 30 years (+0.0050
to +0.0128), and risk-neutral variance itself was stable across a 500x range of smoothing strength
(0.0302-0.0315) — so the result isn't an artifact of either constant. **This single-date comparison is not, on its own,
evidence of a persistent effect** — it only shows that one day's implied vol happens to sit above one
historical average.

**Proper multi-date VRP study** (`notebooks/vrp_history_study.py`): `yfinance` only exposes the
*current* option chain, so the pipeline itself can't be rerun on past dates. Used VIX as a
model-free implied-vol series instead (available daily since 1990 — the standard substitute in
the academic VRP literature, e.g. Carr & Wu 2009) and compared it against realized SPY variance
over the following ~21 trading days, for every trading day from 1993-01-29 to 2026-08-24 (8,449
overlapping observations). Results: mean VRP +0.0099, positive on 84% of days; on a non-overlapping
subsample (n=403, avoiding the autocorrelation inflation overlapping daily windows would cause in a
naive significance test), mean VRP +0.0093 with t-stat 3.42 against zero. Positive in every decade from
1993-99 through the 2020s (80-87% of days in each decade). The time series itself (see figure
below) shows the textbook pattern: a small, persistent positive premium most of the time,
punctured by sharp negative spikes exactly during real crises (2008, 2020) — realized volatility
only exceeds what was priced in when something actually goes wrong.

**Second route — direct price-space smoothing** (`src/density/direct_spline.py`,
`notebooks/second_route_comparison.py`): converted every OTM quote to a synthetic call price via
parity and fit a smoothing spline directly on price, skipping volatility space entirely, then
compared to this project's primary (vol-space) method. They disagree badly: on the 2026-09-24 SPY
chain, the price-space spline collapses to just 2 knots (one cubic segment across the whole strike
range) at every smoothing strength tried, down to the lightest, and its density peaks at 0.209
against vol-space's 0.0106 — about 20x too tall — and fails the integration and mean checks. The
fit is dominated by the huge dollar-scale of deep-ITM prices, which swamps the much smaller OTM
price differences that actually carry the distribution's shape. (On 2026-09-02 light smoothing
gave a spurious spike instead, and heavier smoothing collapsed to 2 knots; neither was usable.) This is exactly Stage 1.5's argument (price space has poor, non-uniform dynamic range)
confirmed empirically rather than just asserted.

**Full surface + calendar arbitrage** (`src/vol/surface.py`,
`notebooks/surface_calendar_check.py`): built a SPY vol surface across the five monthly expiries
22-176 days out on a common moneyness grid, and checked that total variance w(K,T) = vol² × T is
non-decreasing in T at each moneyness (a calendar spread must have non-negative cost). The
2026-09-24 surface has no violations. The 2026-09-02 surface had one real violation: at 15%
out-of-the-money, total variance dipped slightly from the 2026-11-20 expiry to the 2026-12-18
expiry. Root cause: each expiry's smile is fit **independently** (including its
own wing extrapolation), so nothing enforces consistency between neighboring expiries at their far
edges. A proper fix would jointly fit the whole surface with an explicit calendar constraint
(e.g., a parametric surface like SVI); this project detects the violation but does not repair it.

## Figures

![SPY risk-neutral density vs. matched-moment lognormal](SPY_2026-11-20_density.png)

The recovered SPY density for the 2026-11-20 expiry, from quotes as of 2026-09-24 (blue), against a
lognormal with matched mean and variance (orange). Any visible difference in shape is isolated to
skew and kurtosis, since the first two moments are pinned to match. The market's density has a
taller, narrower peak sitting just above the forward, a right tail that cuts off much faster than
the lognormal's, and a far-left tail (below about 650) slightly above it — the negatively skewed,
crash-risk shape typical of equity indices (log-return skew −3.5). The 2026-09-02 snapshot showed
thinner tails on both sides instead, a reminder that the textbook shape is typical, not guaranteed
on any single date.

![SPY implied vs. realized volatility and the resulting variance risk premium, 1993-present](vrp_history.png)

Top panel: implied volatility (VIX, orange) against realized volatility over the following 21
trading days (blue) — implied sits above realized almost all the time. Bottom panel: their
resulting variance gap (VRP). Realized only spikes above implied during genuine, largely
unforeseeable crises (2008, 2020) — otherwise the market persistently prices in a bit more
variance than materializes.
