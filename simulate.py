"""
Batch mode: run many sessions per maker and compare them statistically.

    python simulate.py                 # 300 sessions per maker (default)
    python simulate.py --sessions 1000

Runs the same session seeds across all three bots (naive / hedged / skewed)
so the comparison is paired — a session with a nasty gap hits all three
makers on the identical path, the way the prior project always compared
strategies on identical price data rather than independent random draws.
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mm.book import RiskLimits
from mm.makers import NaiveFixedSpreadMaker, HedgedFixedSpreadMaker, InventorySkewMaker
from mm.session import Session, SessionConfig

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def run_one(seed: int, maker, cfg: SessionConfig) -> dict:
    s = Session(cfg, seed=seed)
    results = s.run(maker)
    n_liq = sum(1 for r in results if r.liquidated)
    return {
        "seed": seed,
        "pnl": s.book.equity,
        "n_liquidations": n_liq,
        "delta": sum(r.delta_pnl for r in results),
        "theta": sum(r.theta_pnl for r in results),
        "gamma": sum(r.gamma_pnl for r in results),
        "vega": sum(r.vega_pnl for r in results),
        "edge": sum(r.edge_pnl for r in results),
        "hedge_cost": sum(r.hedge_cost for r in results),
        "liquidation_cost": sum(r.liquidation_cost for r in results),
        "residual": sum(r.residual_pnl for r in results),
        "avg_abs_delta": float(np.mean([abs(r.greeks_after["delta"]) for r in results])),
        "true_vol": s.true_vol,
        "dte0_days": s.T0 * 252,
    }


def summarize(df: pd.DataFrame, name: str) -> dict:
    pnl = df["pnl"]
    return {
        "Maker": name,
        "Mean P&L": pnl.mean(),
        "Std P&L": pnl.std(),
        "Session Sharpe": pnl.mean() / pnl.std() if pnl.std() > 0 else float("nan"),
        "Win rate": (pnl > 0).mean(),
        "Worst session": pnl.min(),
        "Best session": pnl.max(),
        "Liquidations/session": df["n_liquidations"].mean(),
        "Avg |delta|": df["avg_abs_delta"].mean(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=300)
    ap.add_argument("--n-ticks", type=int, default=60)
    args = ap.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cfg = SessionConfig(n_ticks=args.n_ticks, risk=RiskLimits())

    makers = {
        "Naive fixed-spread": NaiveFixedSpreadMaker(),
        "Hedged fixed-spread": HedgedFixedSpreadMaker(),
        "Inventory-skew (AS-style)": InventorySkewMaker(),
    }

    print(f"\n{'='*68}")
    print(f"  Market-making bot comparison — {args.sessions} paired sessions each")
    print(f"{'='*68}\n")

    frames = {}
    for name, maker in makers.items():
        rows = [run_one(seed, maker, cfg) for seed in range(args.sessions)]
        frames[name] = pd.DataFrame(rows)
        print(f"[simulate] {name}: done")

    summary = pd.DataFrame([summarize(df, name) for name, df in frames.items()])
    pd.options.display.float_format = "{:,.2f}".format
    print("\nSummary")
    print("-" * 72)
    print(summary.set_index("Maker").to_string())

    print("\nP&L attribution (mean per session, $) — rows sum to Mean P&L above")
    print("-" * 72)
    for name, df in frames.items():
        print(f"  {name:<28} delta {df['delta'].mean():+7.2f}  theta {df['theta'].mean():+7.2f}  "
              f"gamma {df['gamma'].mean():+7.2f}  vega {df['vega'].mean():+7.2f}  "
              f"edge {df['edge'].mean():+7.2f}  resid {df['residual'].mean():+7.2f}  "
              f"costs {-(df['hedge_cost']+df['liquidation_cost']).mean():+7.2f}")
    print("\n  'delta' is the P&L from carrying directional exposure — this is the")
    print("  line that separates the makers: a book that hedges to flat every")
    print("  tick has almost no delta P&L left for informed flow to run against.")
    print("  'resid' is a smile/vanna effect (implied vol depends on moneyness,")
    print("  which depends on spot) that a share hedge cannot touch — it has no")
    print("  gamma or vega of its own — so it looks the same across all three.")

    combined = pd.concat([df.assign(maker=name) for name, df in frames.items()])
    combined.to_csv(os.path.join(OUTPUT_DIR, "simulate_sessions.csv"), index=False)
    print(f"\n[output] Session-level CSV -> {OUTPUT_DIR}/simulate_sessions.csv")

    # ---- charts ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"Naive fixed-spread": "firebrick",
             "Hedged fixed-spread": "darkorange",
             "Inventory-skew (AS-style)": "steelblue"}

    ax = axes[0]
    for name, df in frames.items():
        ax.hist(df["pnl"], bins=30, alpha=0.5, label=name, color=colors[name])
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_title("Session P&L distribution")
    ax.set_xlabel("P&L ($)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    names = list(makers.keys())
    x = np.arange(len(names))
    ax.bar(x, [frames[n]["pnl"].mean() for n in names],
          yerr=[frames[n]["pnl"].sem() for n in names],
          color=[colors[n] for n in names], alpha=0.85, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_title("Mean P&L per session (± SEM)")
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "maker_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[output] Chart -> {path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
