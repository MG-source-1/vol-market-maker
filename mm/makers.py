"""
Benchmark market-making bots, in increasing sophistication — used both as
opponents/reference scores in play mode and as the subjects of the
statistical comparison in simulate.py.

  NaiveFixedSpreadMaker   — quotes a constant spread around fair, never
                            hedges. The "do nothing about risk" baseline.
  HedgedFixedSpreadMaker  — same quotes, but flattens delta with the
                            underlying every tick. Isolates how much of
                            the naive maker's pain is just un-hedged
                            directional exposure.
  InventorySkewMaker      — additionally skews EVERY instrument's quote
                            away from fair in proportion to how much that
                            instrument's own delta/vega would help or hurt
                            the current inventory. This is a genuine
                            adaptation of the inventory-skewing idea in
                            Avellaneda & Stoikov (2008) "High-frequency
                            trading in a limit order book" — not their
                            literal closed-form (which prices a SINGLE
                            asset with a terminal liquidation horizon),
                            but the same mechanism applied per-instrument
                            across a small multi-strike, multi-type book:
                            skew_i = -k_delta * net_delta * delta_i
                                     -k_vega  * net_vega  * vega_i
                            A maker that's too long delta makes it cheaper
                            to buy calls off it and more rewarding to sell
                            puts to it — both of which pull inventory back
                            toward flat — without ever touching the
                            underlying.
"""

from mm.options import bs_greeks
from mm.surface import fair_vol


class NaiveFixedSpreadMaker:
    def __init__(self, half_spread: float = 0.015):
        self.half_spread = half_spread

    def quote(self, state) -> dict:
        return {inst: (fv - self.half_spread, fv + self.half_spread)
                for inst, fv in state.fair_vols.items()}

    def hedge(self, state) -> float:
        return 0.0


class HedgedFixedSpreadMaker(NaiveFixedSpreadMaker):
    def hedge(self, state) -> float:
        return -state.net_greeks["delta"]


class InventorySkewMaker(HedgedFixedSpreadMaker):
    def __init__(self, half_spread: float = 0.015, k_delta: float = 0.0015,
                k_vega: float = 0.02, max_skew: float = 0.06):
        super().__init__(half_spread)
        self.k_delta = k_delta
        self.k_vega = k_vega
        self.max_skew = max_skew

    def quote(self, state) -> dict:
        net_delta = state.net_greeks["delta"]
        net_vega = state.net_greeks["vega"]
        quotes = {}
        for inst, fv in state.fair_vols.items():
            g = bs_greeks(state.spot, inst.strike, max(state.T, 1e-6), 0.0, fv, inst.cp)
            inst_delta, inst_vega = float(g["delta"]), float(g["vega"])
            skew = -self.k_delta * net_delta * inst_delta - self.k_vega * net_vega * inst_vega
            skew = max(min(skew, self.max_skew), -self.max_skew)
            quotes[inst] = (fv + skew - self.half_spread, fv + skew + self.half_spread)
        return quotes
