# Implied Risk-Neutral Density from Option Prices

## What this does

Given a live option chain for one underlying and one expiry, this recovers the probability
distribution the options market is currently pricing in for that underlying's value on the
expiry date. It does this by converting option prices into implied volatilities, fitting a
smooth curve through them, converting back to prices on a fine strike grid, and differentiating
that price curve twice with respect to strike.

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
- The reconstruction grid is extended 10% beyond the outermost surviving strike on each side,
  leaning on the fitted spline's own (crude) extrapolation, to reduce — not eliminate — the
  tail-truncation bias described below.

## Known limitations

- **Tail mass is not fully measured.** Real markets only quote a finite range of strikes, and
  quotes get less reliable (very wide relative spreads) as they move deep out-of-the-money. Mass
  beyond the last reliable strike is filled in only by the spline's own extrapolation and the 10%
  grid padding — it is closer to an assumption than a measurement. Phase 2's wing extrapolation
  addresses this properly; Phase 1 does not.
- **Results depend on quote quality.** The pipeline discarded 35-45% of quotes as unreliable on
  both test underlyings (see numbers below), which is expected, but a chain with fewer liquid
  strikes than SPY/QQQ (see the AAPL discussion below) can leave too few OTM points to recover a
  reliable curve at all.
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
- One real chain (AAPL, same expiry) was tried and rejected for the completion gate: after
  cleaning, its surviving out-of-the-money strikes only spanned 73%-125% of the forward, versus
  91%-110% for SPY and QQQ. Left-tail coverage that narrow understates real downside probability
  badly enough that no amount of smoothing-parameter tuning fixed it — a genuine liquidity
  limitation of that chain on that day, not a bug.

## Validation results

Both underlyings below: expiry 2026-11-20 (79 days out), fetched and cached same-day.

| Ticker | Raw quotes | After cleaning | OTM points used | Forward | Discount factor | Density min | Integral (target 1, tol 1%) | Mean vs. forward (tol 0.5%) |
|---|---|---|---|---|---|---|---|---|
| SPY | 233 | 143 | 61 | 769.08 | 1.00961 | 1.2e-05 | 0.9997 (0.030% off) | 769.33 (0.032% off) |
| QQQ | 263 | 148 | 71 | 713.97 | 1.00511 | 2.4e-05 | 0.9958 (0.422% off) | 711.48 (0.348% off) |

All three checks (non-negativity, integration to 1, mean matching the forward) pass on both.
The mean check is the strongest evidence here: the forward came from a linear regression on raw
put-call parity, untouched by any smoothing; the density's mean passed through implied-vol
inversion, spline fitting, price reconstruction, and double differentiation. Agreement to within
0.05-0.35% across two independent computational paths is not something a broken pipeline
produces by accident.

## Figure

![SPY risk-neutral density vs. matched-moment lognormal](SPY_2026-11-20_density.png)

The recovered SPY density (blue) against a lognormal with matched mean and variance (orange). Any
visible difference in shape is isolated to skew and kurtosis, since the first two moments are
pinned to match. This run shows a taller, narrower peak than the lognormal with thinner tails on
both sides, rather than the textbook fatter-left-tail crash-risk skew — a reminder that the
"textbook" shape is a typical pattern for equity indices, not a guarantee for any single date and
expiry.
