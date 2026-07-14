"""
Interactive play mode.

    python play.py                  # default: 60 ticks, 15s per tick
    python play.py --ticks 40 --time 10
    python play.py --no-timer        # untimed, for learning the mechanics first

Each tick starts with a default two-sided market already resting on every
instrument (fair vol +- a default half-spread) — you are never flat-footed
with no market up. Within the tick's time limit, type zero or more
commands to override it:

    100C 17.5 19.0     quote the 100-strike call at bid=17.5, ask=19.0 (vol points)
    105P off           pull your quote entirely on the 105-strike put
    hedge -12          trade the underlying: negative = sell, positive = buy
    go                 end your turn early (default: waits out the timer)

Labels are STRIKE + C/P, e.g. 95C, 100P — shown in the chain header each tick.

The per-tick timer uses `select` on stdin, which is POSIX-only (macOS/
Linux). On an unsupported platform, use --no-timer.
"""

import argparse
import sys
import time

from mm.book import RiskLimits
from mm.session import Session, SessionConfig

DEFAULT_HALF_SPREAD = 0.015   # 1.5 vol points


def _read_commands_with_timeout(seconds: float) -> list:
    """Read lines from stdin until `seconds` elapse or the user types `go`.
    POSIX-only (uses select); falls back to a single blocking read if
    select is unavailable."""
    lines = []
    if seconds <= 0:
        while True:
            try:
                line = input()
            except EOFError:
                break
            if line.strip().lower() == "go":
                break
            lines.append(line)
        return lines

    try:
        import select
    except ImportError:
        print("[play] select unavailable on this platform — falling back to --no-timer.")
        return _read_commands_with_timeout(0)

    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print("  (time's up)")
            break
        ready, _, _ = select.select([sys.stdin], [], [], remaining)
        if not ready:
            print("  (time's up)")
            break
        line = sys.stdin.readline()
        if line == "":       # EOF
            break
        line = line.rstrip("\n")
        if line.strip().lower() == "go":
            break
        if line.strip():
            lines.append(line)
    return lines


def _label(inst) -> str:
    return inst.label


def _find_by_label(chain, label: str):
    label = label.upper()
    for inst in chain:
        if inst.label == label:
            return inst
    return None


def _print_state(st, cfg):
    print(f"\n--- Tick {st.tick + 1}/{st.tick + st.ticks_remaining}  "
          f"({st.dte_days:.1f} days to expiry)  spot={st.spot:.2f} ---")
    if st.in_cooldown:
        print("  ** IN THE PENALTY BOX after a risk-limit liquidation — no quoting **")
    print(f"  {'Instr':<7} {'Fair(vol)':>10}")
    for inst in sorted(st.chain, key=lambda i: (i.strike, i.cp)):
        print(f"  {inst.label:<7} {st.fair_vols[inst]*100:9.2f}")
    g = st.net_greeks
    print(f"  Book: delta={g['delta']:+7.2f}  vega={g['vega']:+7.2f}  "
          f"theta={g['theta']:+6.2f}/day   Equity=${st.equity:+,.2f}")
    held = {inst.label: q for inst, q in st.positions.items() if q != 0}
    if held:
        print(f"  Positions: {held}")


def _apply_commands(lines, chain, quotes):
    hedge = 0.0
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0].lower() == "hedge" and len(parts) == 2:
            try:
                hedge = float(parts[1])
            except ValueError:
                print(f"  ! couldn't parse hedge size: {line}")
            continue
        inst = _find_by_label(chain, parts[0])
        if inst is None:
            print(f"  ! unknown instrument: {parts[0]}")
            continue
        if len(parts) == 2 and parts[1].lower() == "off":
            quotes[inst] = None
        elif len(parts) == 3:
            try:
                quotes[inst] = (float(parts[1]) / 100.0, float(parts[2]) / 100.0)
            except ValueError:
                print(f"  ! couldn't parse quote: {line}")
        else:
            print(f"  ! didn't understand: {line}")
    return hedge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=60)
    ap.add_argument("--time", type=float, default=15.0, help="seconds per tick")
    ap.add_argument("--no-timer", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = SessionConfig(n_ticks=args.ticks, risk=RiskLimits())
    session = Session(cfg, seed=args.seed)

    print("=" * 62)
    print("  VOL MARKET MAKER — you are quoting a small SPY-style chain")
    print("=" * 62)
    print("  Commands each tick: '<label> <bid> <ask>' | '<label> off' |")
    print("  'hedge <shares>' | 'go' to end your turn early.")
    print(f"  {'Untimed' if args.no_timer else f'{args.time:.0f}s per tick'}. "
          f"{args.ticks} ticks this session.\n")

    while not session.done:
        st = session.state()
        _print_state(st, cfg)
        quotes = {inst: (fv - DEFAULT_HALF_SPREAD, fv + DEFAULT_HALF_SPREAD)
                 for inst, fv in st.fair_vols.items()}
        if not st.in_cooldown:
            print("  (resting market is fair +/- 1.5 vol pts on everything; "
                  "override below, vols in POINTS e.g. 18.5)")
            lines = _read_commands_with_timeout(0.0 if args.no_timer else args.time)
            hedge = _apply_commands(lines, st.chain, quotes)
        else:
            quotes, hedge = {}, 0.0

        result = session.step(quotes, hedge)
        if result.fills:
            for inst, side, size, price in result.fills:
                verb = "SOLD" if side == 1 else "BOUGHT"
                print(f"  FILL: {verb} {size}x {inst.label} @ {price:.3f} "
                     f"({'lifted your offer' if side == 1 else 'hit your bid'})")
        print(f"  Tick P&L: ${result.total_pnl:+,.2f}  "
              f"(delta {result.delta_pnl:+.2f}  gamma {result.gamma_pnl:+.2f}  "
              f"vega {result.vega_pnl:+.2f}  theta {result.theta_pnl:+.2f}  "
              f"edge {result.edge_pnl:+.2f})")
        if result.liquidated:
            print("  !! RISK LIMIT BREACHED — book force-liquidated, "
                 f"cost ${result.liquidation_cost:,.2f}. "
                 f"{cfg.liquidation_cooldown_ticks} ticks in the penalty box.")

    print("\n" + "=" * 62)
    print(f"  SESSION OVER — Final equity: ${session.book.equity:+,.2f}")
    print("=" * 62)
    n_liq = sum(1 for r in session.history if r.liquidated)
    n_fills = sum(len(r.fills) for r in session.history)
    print(f"  Fills: {n_fills}   Liquidations: {n_liq}   "
         f"True session vol: {session.true_vol*100:.1f}%")


if __name__ == "__main__":
    main()
