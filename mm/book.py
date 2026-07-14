"""
The market maker's book: positions, greeks, P&L attribution, risk limits.

Same attribution discipline as the short-vol project this was spun out of:
every tick's P&L is split into named components that sum EXACTLY to the
total (checked by a test, not just eyeballed) — plus one component that
didn't exist there because that book never actively traded a two-sided
market: SPREAD EDGE, the P&L earned the instant a trade prints, before the
market has moved at all.

Sign convention throughout: `side` is the TAKER's side. side=+1 means the
taker buys (lifts the market maker's offer); side=-1 means the taker sells
(hits the market maker's bid). The market maker's position always moves
opposite the taker: position_change = -side * size.

One more line item than a pure directional book needs: `residual_pnl`.
Delta/gamma/vega/theta are a first-order-in-vol, second-order-in-spot
Taylor explanation of how the book's value moved; they are not exact,
mainly because the smile makes each strike's OWN implied vol a function
of spot (moneyness = ln(K/F) with F=S), so moving spot shifts vol along
the smile in a way the "vega" greek — which holds sigma fixed — doesn't
capture (a vanna-via-skew effect). This residual is a property of the
OPTIONS positions and the smile, not of hedging: a share hedge carries
delta=1 and gamma=vega=0, so it cannot reduce this term at all.

What hedging actually eliminates is `delta_pnl` itself — the naive bot in
makers.py loses money mainly because it carries real, uncontrolled delta
that informed flow (see flow.py) is specifically biased to run against.
That is the textbook adverse-selection story, and it is the dominant term
in the naive-vs-hedged comparison in simulate.py, not the smile residual.
"""

from dataclasses import dataclass, field

import numpy as np

from mm.options import bs_price, bs_greeks
from mm.surface import atm_vol, fair_vol


RATE = 0.0    # session is too short for carry to matter; kept at 0 for simplicity


def _book_value(positions: dict, hedge_shares: float, S: float, T: float, params) -> float:
    total = hedge_shares * S
    for inst, qty in positions.items():
        if qty == 0:
            continue
        sigma = fair_vol(inst.strike, S, T, params)
        total += qty * float(bs_price(S, inst.strike, T, RATE, sigma, inst.cp))
    return total


def _net_greeks(positions: dict, hedge_shares: float, S: float, T: float, params) -> dict:
    net = {"delta": hedge_shares, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    for inst, qty in positions.items():
        if qty == 0:
            continue
        sigma = fair_vol(inst.strike, S, T, params)
        g = bs_greeks(S, inst.strike, T, RATE, sigma, inst.cp)
        for k in net:
            if k in g:
                net[k] += qty * float(g[k])
    return net


@dataclass
class RiskLimits:
    max_delta: float = 60.0      # in underlying-share equivalents
    max_vega: float = 40.0       # $ per vol point
    breach_grace_ticks: int = 2  # consecutive breached ticks tolerated before liquidation
    liquidation_penalty_vol: float = 1.5   # vol pts crossed against you on a forced flatten


@dataclass
class TickResult:
    tick: int
    spot: float
    total_pnl: float
    delta_pnl: float
    gamma_pnl: float
    vega_pnl: float
    theta_pnl: float
    residual_pnl: float
    edge_pnl: float
    hedge_cost: float
    liquidation_cost: float
    fills: list
    greeks_after: dict
    breached: bool = False
    liquidated: bool = False


class Book:
    def __init__(self, chain: list, params, risk: RiskLimits = None):
        self.chain = chain
        self.params = params
        self.risk = risk or RiskLimits()
        self.positions = {inst: 0 for inst in chain}
        self.hedge_shares = 0.0
        self.equity = 0.0
        self._breach_streak = 0

    def mark_and_settle(self, tick: int, S_prev: float, T_prev: float,
                        S_now: float, T_now: float, fills: list,
                        hedge_trade_shares: float = 0.0,
                        hedge_cost_bps: float = 1.0) -> TickResult:
        """
        Advance the book by one tick: attribute the market-move P&L on the
        PRE-FILL book, then apply this tick's fills (spread edge), then
        apply any hedge trade the caller wants executed.
        """
        greeks_prev = _net_greeks(self.positions, self.hedge_shares, S_prev, T_prev, self.params)
        value_before = _book_value(self.positions, self.hedge_shares, S_prev, T_prev, self.params)
        value_after  = _book_value(self.positions, self.hedge_shares, S_now, T_now, self.params)
        market_move_pnl = value_after - value_before

        dS   = S_now - S_prev
        dvol = (atm_vol(T_now, self.params) - atm_vol(T_prev, self.params)) * 100.0  # -> vol points
        ddays = max(T_prev - T_now, 0.0) * 365.0

        delta_pnl = greeks_prev["delta"] * dS
        gamma_pnl = 0.5 * greeks_prev["gamma"] * dS ** 2
        vega_pnl  = greeks_prev["vega"] * dvol
        theta_pnl = greeks_prev["theta"] * ddays
        residual_pnl = market_move_pnl - (delta_pnl + gamma_pnl + vega_pnl + theta_pnl)

        edge_pnl = 0.0
        for fill in fills:
            inst, side, size, trade_price = fill
            fair = float(bs_price(S_now, inst.strike, T_now, RATE,
                                  fair_vol(inst.strike, S_now, T_now, self.params), inst.cp))
            edge_pnl += side * size * (trade_price - fair)
            self.positions[inst] = self.positions.get(inst, 0) - side * size

        hedge_cost = abs(hedge_trade_shares) * S_now * hedge_cost_bps / 1e4
        self.hedge_shares += hedge_trade_shares

        total_pnl = market_move_pnl + edge_pnl - hedge_cost
        self.equity += total_pnl

        greeks_after = _net_greeks(self.positions, self.hedge_shares, S_now, T_now, self.params)

        breached = (abs(greeks_after["delta"]) > self.risk.max_delta
                   or abs(greeks_after["vega"]) > self.risk.max_vega)
        self._breach_streak = self._breach_streak + 1 if breached else 0
        liquidated = False
        liq_cost = 0.0
        # No one-shot flag here: liquidation flattens the book, which resets
        # the breach streak naturally next tick — and if the maker builds a
        # second violating position later in the session, the risk desk
        # steps in AGAIN. (An earlier version latched a permanent
        # `liquidated` flag, which silently disabled all risk enforcement
        # after the first breach.)
        if self._breach_streak > self.risk.breach_grace_ticks:
            liquidated = True
            liq_cost = self._liquidate(S_now, T_now)
            self.equity -= liq_cost
            total_pnl -= liq_cost
            greeks_after = _net_greeks(self.positions, self.hedge_shares, S_now, T_now, self.params)

        return TickResult(
            tick=tick, spot=S_now, total_pnl=total_pnl,
            delta_pnl=delta_pnl, gamma_pnl=gamma_pnl, vega_pnl=vega_pnl,
            theta_pnl=theta_pnl, residual_pnl=residual_pnl, edge_pnl=edge_pnl,
            hedge_cost=hedge_cost, liquidation_cost=liq_cost, fills=fills,
            greeks_after=greeks_after, breached=breached, liquidated=liquidated,
        )

    def _liquidate(self, S: float, T: float) -> float:
        """Force-flatten everything, paying a penalty spread — this is the
        risk desk stepping in, not a graceful exit."""
        penalty = self.risk.liquidation_penalty_vol
        cost = 0.0
        for inst, qty in list(self.positions.items()):
            if qty == 0:
                continue
            sigma = fair_vol(inst.strike, S, T, self.params)
            fair_price = float(bs_price(S, inst.strike, T, RATE, sigma, inst.cp))
            # closing a long sells (crosses down); closing a short buys (crosses up)
            adverse_sigma = max(sigma - np.sign(qty) * penalty / 100.0, 0.01)
            close_price = float(bs_price(S, inst.strike, T, RATE, adverse_sigma, inst.cp))
            cost += abs(qty) * abs(fair_price - close_price)
            self.positions[inst] = 0
        cost += abs(self.hedge_shares) * S * 5.0 / 1e4  # cross the underlying spread too
        self.hedge_shares = 0.0
        return cost

    def net_greeks(self, S: float, T: float) -> dict:
        return _net_greeks(self.positions, self.hedge_shares, S, T, self.params)
