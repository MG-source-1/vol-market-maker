# Vol Market Maker

An options market-making simulator. You quote a small SPY-style option
chain against simulated order flow, carry whatever greeks book that
leaves you with, hedge it (or don't), and get scored on P&L. There's also
a batch mode that runs a few rule-based quoting bots across hundreds of
sessions and compares them.

Fully self-contained. Synthetic price paths, a parametric vol surface, no
market data subscription, no API keys. Clone it and run it.

![Naive vs hedged vs inventory-skewed market makers, 300 paired sessions](outputs/maker_comparison.png)

## The mechanics

A session compresses one trading day into about 60 ticks. There's a small
option chain sitting on a simulated underlying — 5 strikes, calls and
puts, one shared expiry with 2 to 15 days left. Each tick:

1. The underlying moves. The whole session's path is drawn up front from
   GBM, at a realised vol sampled independently from the surface's
   implied vol, so some sessions run cheap and some run rich — the same
   gap between what options price in and what actually happens that
   shows up in real markets.
2. Order flow might arrive for one instrument. If you have a live quote
   on it, it fills with a probability that decays the further your price
   sits from fair. Quote generously and you get run over; quote
   defensively and you barely trade.
3. Your book (or a bot's) marks to the surface, and P&L gets attributed
   by greek — delta, gamma, vega, theta, the spread edge from any fill,
   and a residual.
4. You can hedge the underlying to manage delta, at a small cost.

The main thing you're fighting is adverse selection. Some of the order
flow is informed — it leans toward whichever way the session ultimately
ends up moving, not just the next tick, so a maker who lets directional
exposure build up gets run over consistently rather than just unlucky
once. The rest is noise flow, which is close to free money. You can't
tell which is which when the order shows up. You only find out afterward,
in the P&L.

Risk limits are enforced for real. Breach the delta or vega limit for too
long and the book gets force-liquidated at a penalty price, then you sit
out a few ticks before you can quote again.

## Play it

```bash
python play.py                        # 60 ticks, 15s per tick
python play.py --ticks 40 --time 10
python play.py --no-timer             # learn the mechanics first
```

Every tick starts with a full market already resting on every instrument
(fair vol ± 1.5 points), so you're never flat-footed. Override it with
short commands, one per line, until you type `go` or the clock runs out:

```
100C 17.5 19.0     quote the 100 call at bid 17.5 / ask 19.0 (vol points)
105P off           pull your quote on the 105 put entirely
hedge -12          sell 12 shares of the underlying
```

The timer uses `select` on stdin, so it's macOS/Linux only — use
`--no-timer` on Windows.

## Run the statistics

```bash
python simulate.py --sessions 300
```

Three bots, in increasing order of sophistication, run across the same
300 session paths so the comparison is paired rather than independent:

- **Naive fixed-spread** quotes fair ± a constant spread and never hedges.
- **Hedged fixed-spread** quotes the same but flattens delta with the
  underlying every tick.
- **Inventory-skew** additionally skews every instrument's quote based on
  how much that instrument's own delta and vega would help or hurt the
  current inventory, adapted from the inventory-skewing idea in
  Avellaneda & Stoikov (2008). Their closed-form solves for a single
  asset with a terminal liquidation horizon; this applies the same
  mechanism per-instrument across a multi-strike, multi-type book, which
  is an adaptation, not their literal formula.

Over 300 paired sessions, naive fixed-spread loses money on average (mean
P&L −0.71, worst session −31), while hedged flips the same quotes to
+4.68, with a per-session Sharpe of 1.70 and a worst session of just −4.2.
Inventory-skewing comes out roughly indistinguishable from plain hedging
here (+4.67) — once delta is hedged flat every tick there isn't much
inventory risk left for quote-skewing to manage. It would probably start
to matter with slower or costlier hedging; at these settings it doesn't.
The attribution shows why hedging is what matters, and it's almost one
line:

```
Naive fixed-spread    delta -6.18   theta +0.02   gamma -0.02   vega +0.00   edge +5.46   resid +0.01   costs -0.00
Hedged fixed-spread    delta -0.35   theta +0.02   gamma -0.02   vega +0.00   edge +5.46   resid +0.01   costs -0.44
```

Both bots capture identical spread edge (+5.46) — same spread, same flow,
so of course they do. The whole difference is delta: carrying real,
unhedged directional exposure that informed flow is specifically biased
to trade against. Hedging doesn't make the quoting better, it just stops
you giving back the edge you already captured. `resid` is a smile effect
(implied vol depends on moneyness, which depends on spot) that a share
hedge can't touch, since it has no gamma or vega of its own — it's near
zero for everyone once the smile is calibrated sanely.

## The vol surface

Implied vol is a real smile, not a flat number. The ATM term structure
mean-reverts from a short-horizon level to a long-run level, and the
smile itself is a quadratic in standardised log-moneyness — moneyness
scaled by `atm_vol * sqrt(T)`, which is the usual trick for keeping a
skew parameter meaning roughly the same thing at every tenor. Negative
skew prices low strikes richer than high strikes, the normal equity-index
shape.

Two calibration issues showed up while building this, both caught by
actually reading the output rather than staring at the formulas. The
standardisation has `T` in the denominator, so as expiry approaches,
off-ATM strikes diverge toward infinite vol unless something stops them —
the `T` used for that scaling is floored (pricing and time decay still
use the real `T`) and vol is capped at 200% as a backstop. The other one
was worse: skew and curvature have to be sized for standardised units,
where a 10%-OTM strike at 8 days out is about 3.5 units away, not 0.1. My
first pass used coefficients that were roughly 10x too steep, which
pinned the put wing to the cap and the near call to the floor and bent
the curve back the wrong way inside the quoted chain — the game was
literally printing fills at $0.000. Both are covered by tests now
(`test_wings_stay_bounded_as_expiry_approaches`,
`test_smile_is_sane_inside_the_quoted_chain`), including the case where a
2-day, 10%-OTM put is allowed to price near 90% vol, because a strike
that far out that close to expiry is basically a lottery ticket and
should look expensive.

## Testing

```bash
pytest -q
```

30 tests. The one that matters most: every tick's P&L — delta, gamma,
vega, theta, spread edge, hedging cost, liquidation cost, and a residual —
has to sum exactly to the change in equity, checked under random fills
and random paths rather than a hand-picked example. Another layer checks
that the mechanics behave the way they're supposed to: fill probability
decays with distance from fair, informed flow actually correlates with
where the session ends up, hedging reduces delta P&L specifically (and
can't touch the smile residual), and a risk breach really does force a
liquidation and freeze the book.

Two bugs worth mentioning since the numbers above depend on them being
fixed. The batch script used to print theta/gamma/vega/edge/cost without
ever collecting delta_pnl, so the printed rows didn't actually sum to the
reported P&L — and my first guess at why hedging helped (that it should
shrink the residual) turned out to be wrong, since a share hedge has no
gamma and can't touch a gamma-driven residual at all. The real reason is
simpler: unhedged directional exposure walks straight into informed flow.
Separately, the liquidation logic latched a permanent flag the first time
it fired, so risk limits silently stopped being enforced for the rest of
the session after one breach — a violating position could then sit on
the book indefinitely. Both are fixed and both are pinned down by tests
now.

## Structure

```
mm/
  options.py    Black-Scholes price, greeks, implied-vol solver
  surface.py    ATM term structure + skew smile
  market.py     GBM path per session; realised vol sampled around implied
  chain.py      The quotable strike/type grid
  flow.py       Order arrivals, fill probability, informed/uninformed split
  book.py       Positions, greeks, P&L attribution, risk limits
  session.py    Wires the above into one tick-by-tick loop
  makers.py     The three benchmark bots
play.py         Interactive human play
simulate.py     Batch bot comparison + stats + chart
tests/
```

## What's not modelled

No transaction costs on the option legs beyond the spread you choose to
quote — real fills would also cross an exchange spread on top of that.
No multi-day carry; a session is exactly one compressed day. The
underlying has zero drift, mostly because a single session is too short
for drift to matter and it keeps the story about vol and inventory rather
than getting lucky on direction. Vol-of-vol isn't modelled either — the
surface's shape is fixed for the session, only its ATM level and its
position in time move.

---

*Mark Garcera*
