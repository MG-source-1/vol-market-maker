"""
One session = one compressed trading day: a chain of options ticks toward
expiry over N discrete ticks, order flow arrives, and something —
a human via play.py, or a bot via makers.py — has to quote it and manage
the resulting book.

Both the human and the bots go through this exact same loop, via a common
"maker" interface (`quote(state)` and `hedge(state)`), so the game and the
research/statistics mode are the same simulation, not two different codebases
that could quietly drift apart.
"""

from dataclasses import dataclass, field

import numpy as np

from mm.book import Book, RiskLimits
from mm.chain import build_chain
from mm.flow import generate_flow, fill_probability
from mm.market import simulate_path, draw_session_true_vol
from mm.options import bs_price
from mm.surface import SurfaceParams, atm_vol, fair_vol, smile


TRADING_DAYS_PER_YEAR = 252


@dataclass
class SessionConfig:
    n_ticks: int = 40
    session_days: float = 1.0          # calendar time compressed into the session
    min_dte: float = 2.0                # session start: min days-to-expiry
    max_dte: float = 15.0
    true_vol_dispersion: float = 0.03   # session-to-session IV-vs-RV noise (decimal, 0.03 = 3 vol pts)
    p_informed: float = 0.30
    flow_arrival_prob: float = 0.55
    fill_k_intensity: float = 6.0
    hedge_cost_bps: float = 1.0
    risk: RiskLimits = field(default_factory=RiskLimits)
    liquidation_cooldown_ticks: int = 5


@dataclass
class SessionState:
    """Everything a maker (human or bot) needs to decide what to quote."""
    tick: int
    ticks_remaining: int
    spot: float
    T: float                    # years to expiry, remaining
    dte_days: float
    fair_vols: dict              # Instrument -> fair implied vol
    net_greeks: dict
    equity: float
    positions: dict
    in_cooldown: bool
    chain: list


class Session:
    def __init__(self, config: SessionConfig = None, params: SurfaceParams = None,
                seed: int = None):
        self.cfg = config or SessionConfig()
        self.params = params or SurfaceParams()
        self.rng = np.random.default_rng(seed)

        dte0 = self.rng.uniform(self.cfg.min_dte, self.cfg.max_dte)
        self.T0 = dte0 / TRADING_DAYS_PER_YEAR
        self.dt = (self.cfg.session_days / TRADING_DAYS_PER_YEAR) / self.cfg.n_ticks

        self.S0 = 100.0
        atm = atm_vol(self.T0, self.params)
        self.true_vol = draw_session_true_vol(atm, self.cfg.true_vol_dispersion, self.rng)
        self.path = simulate_path(self.S0, self.true_vol, self.cfg.n_ticks, self.dt, rng=self.rng)

        self.chain = build_chain(self.S0)
        self.flow = generate_flow(self.cfg.n_ticks, self.chain, self.path.spot,
                                  p_informed=self.cfg.p_informed,
                                  arrival_prob=self.cfg.flow_arrival_prob, rng=self.rng)
        self._flow_by_tick = {}
        for ev in self.flow:
            self._flow_by_tick.setdefault(ev.tick, []).append(ev)

        self.book = Book(self.chain, self.params, self.cfg.risk)
        self.tick = 0
        self.T = self.T0
        self.cooldown_left = 0
        self.history = []
        self.done = False

    def state(self) -> SessionState:
        S = self.path.spot[self.tick]
        fairs = smile([i.strike for i in self.chain], S, self.T, self.params)
        # smile() dedupes strikes; re-expand to (strike, cp) so callers can index by Instrument
        fair_by_inst = {inst: fairs[inst.strike] for inst in self.chain}
        greeks = self.book.net_greeks(S, self.T)
        return SessionState(
            tick=self.tick, ticks_remaining=self.cfg.n_ticks - self.tick,
            spot=S, T=self.T, dte_days=self.T * TRADING_DAYS_PER_YEAR,
            fair_vols=fair_by_inst, net_greeks=greeks, equity=self.book.equity,
            positions=dict(self.book.positions), in_cooldown=self.cooldown_left > 0,
            chain=self.chain,
        )

    def step(self, quotes: dict, hedge_trade_shares: float = 0.0):
        """
        `quotes`: {Instrument: (bid_vol, ask_vol)} — omit an instrument, or
        pass None for one side, to not make a market on that side.
        Returns the tick's book.TickResult.
        """
        if self.done:
            raise RuntimeError("session already finished")

        S_prev = self.path.spot[self.tick]
        T_prev = self.T
        S_now = self.path.spot[self.tick + 1]
        T_now = max(self.T - self.dt, 0.0)

        fills = []
        if self.cooldown_left <= 0:
            for ev in self._flow_by_tick.get(self.tick, []):
                q = quotes.get(ev.instrument)
                if not q:
                    continue
                bid_vol, ask_vol = q
                quote_vol = ask_vol if ev.side == 1 else bid_vol
                if quote_vol is None:
                    continue
                fair = fair_vol(ev.instrument.strike, S_now, T_now, self.params)
                p_fill = fill_probability(quote_vol, fair, ev.side, self.cfg.fill_k_intensity)
                if self.rng.random() < p_fill:
                    trade_price = float(bs_price(S_now, ev.instrument.strike, T_now, 0.0,
                                                 quote_vol, ev.instrument.cp))
                    fills.append((ev.instrument, ev.side, ev.size, trade_price))
        else:
            hedge_trade_shares = 0.0   # frozen in the penalty box

        result = self.book.mark_and_settle(
            self.tick, S_prev, T_prev, S_now, T_now, fills,
            hedge_trade_shares=hedge_trade_shares, hedge_cost_bps=self.cfg.hedge_cost_bps,
        )

        if result.liquidated:
            self.cooldown_left = self.cfg.liquidation_cooldown_ticks
        elif self.cooldown_left > 0:
            self.cooldown_left -= 1

        self.tick += 1
        self.T = T_now
        self.history.append(result)
        if self.tick >= self.cfg.n_ticks:
            self.done = True
        return result

    def run(self, maker) -> list:
        """Drive the whole session with a `maker` object exposing
        `quote(state) -> dict` and `hedge(state) -> float`."""
        results = []
        while not self.done:
            st = self.state()
            quotes = {} if st.in_cooldown else maker.quote(st)
            hedge = 0.0 if st.in_cooldown else maker.hedge(st)
            results.append(self.step(quotes, hedge))
        return results
