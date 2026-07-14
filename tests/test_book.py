"""
Book tests. The one that matters most: greeks attribution plus spread
edge must sum EXACTLY to the change in equity, tick after tick, under
random fills and a random path — not just on a hand-picked example.
"""

import numpy as np
import pytest

from mm.book import Book, RiskLimits
from mm.chain import Instrument, build_chain
from mm.surface import SurfaceParams


def _random_fill(chain, rng):
    inst = rng.choice(chain)
    side = int(rng.choice([-1, 1]))
    size = int(rng.integers(1, 4))
    # trade away from a plausible fair price so edge_pnl is nonzero and signed either way
    price = max(rng.normal(5.0, 2.0), 0.05)
    return (inst, side, size, price)


def test_attribution_reconciles_every_tick():
    rng = np.random.default_rng(7)
    params = SurfaceParams()
    chain = build_chain(100.0)
    book = Book(chain, params, RiskLimits(max_delta=1e9, max_vega=1e9))  # disable breach for this test

    S, T = 100.0, 20 / 365
    dt = (1 / 365)
    for t in range(15):
        S_next = S * (1 + rng.normal(0, 0.01))
        T_next = max(T - dt, 0.0)
        fills = [_random_fill(chain, rng) for _ in range(rng.integers(0, 3))]
        equity_before = book.equity
        result = book.mark_and_settle(t, S, T, S_next, T_next, fills)
        equity_after = book.equity

        explained = (result.delta_pnl + result.gamma_pnl + result.vega_pnl
                    + result.theta_pnl + result.residual_pnl + result.edge_pnl
                    - result.hedge_cost - result.liquidation_cost)
        assert explained == pytest.approx(result.total_pnl, abs=1e-9)
        assert (equity_after - equity_before) == pytest.approx(result.total_pnl, abs=1e-9)
        S, T = S_next, T_next


def test_attribution_reconciles_through_a_liquidation():
    """The same reconciliation must hold even when a breach forces a
    liquidation mid-tick — liquidation_cost has to be its own attributed
    line, not silently folded into total_pnl only."""
    rng = np.random.default_rng(9)
    params = SurfaceParams()
    chain = build_chain(100.0)
    tight = RiskLimits(max_delta=0.01, max_vega=1e9, breach_grace_ticks=0)
    book = Book(chain, params, tight)

    S, T = 100.0, 20 / 365
    inst = chain[0]
    saw_liquidation = False
    for t in range(8):
        fills = [(inst, -1, 5, 3.0)] if t == 0 else []
        equity_before = book.equity
        result = book.mark_and_settle(t, S, T, S, T, fills)
        equity_after = book.equity
        explained = (result.delta_pnl + result.gamma_pnl + result.vega_pnl
                    + result.theta_pnl + result.residual_pnl + result.edge_pnl
                    - result.hedge_cost - result.liquidation_cost)
        assert explained == pytest.approx(result.total_pnl, abs=1e-9)
        assert (equity_after - equity_before) == pytest.approx(result.total_pnl, abs=1e-9)
        if result.liquidated:
            saw_liquidation = True
            assert result.liquidation_cost > 0
    assert saw_liquidation


def test_edge_pnl_sign_matches_who_got_the_better_price():
    """Selling above fair (as the market maker) must show positive edge;
    selling below fair must show negative edge."""
    params = SurfaceParams()
    chain = build_chain(100.0)
    inst = chain[0]
    book = Book(chain, params)

    S, T = 100.0, 20 / 365
    from mm.options import bs_price
    from mm.surface import fair_vol
    fair = float(bs_price(S, inst.strike, T, 0.0, fair_vol(inst.strike, S, T, params), inst.cp))

    good_sale = book.mark_and_settle(0, S, T, S, T, [(inst, +1, 1, fair + 1.0)])
    assert good_sale.edge_pnl > 0

    book2 = Book(chain, params)
    bad_sale = book2.mark_and_settle(0, S, T, S, T, [(inst, +1, 1, fair - 1.0)])
    assert bad_sale.edge_pnl < 0


def test_hedge_flattens_delta():
    params = SurfaceParams()
    chain = build_chain(100.0)
    book = Book(chain, params)
    S, T = 100.0, 20 / 365

    # get long some calls (taker sold to us -> we bought)
    inst = [i for i in chain if i.cp == 1 and i.strike == 100.0][0]
    book.mark_and_settle(0, S, T, S, T, [(inst, -1, 5, 3.0)])
    greeks = book.net_greeks(S, T)
    assert abs(greeks["delta"]) > 0.1

    needed_hedge = -greeks["delta"]
    book.mark_and_settle(1, S, T, S, T, [], hedge_trade_shares=needed_hedge)
    greeks_after = book.net_greeks(S, T)
    assert abs(greeks_after["delta"]) < 1e-6


def test_risk_limits_rearm_after_liquidation():
    """A second breach later in the session must liquidate AGAIN. An
    earlier version latched a permanent flag on the first liquidation,
    which silently disabled all risk enforcement for the rest of the
    session — a violating position could then sit on the book forever."""
    params = SurfaceParams()
    chain = build_chain(100.0)
    tight = RiskLimits(max_delta=0.01, max_vega=1e9, breach_grace_ticks=0)
    book = Book(chain, params, tight)
    S, T = 100.0, 20 / 365
    inst = chain[0]

    liq_ticks = []
    for t in range(12):
        fills = [(inst, -1, 5, 3.0)] if t in (0, 6) else []   # breach twice
        r = book.mark_and_settle(t, S, T, S, T, fills)
        if r.liquidated:
            liq_ticks.append(t)
    assert len(liq_ticks) == 2, f"expected two liquidations, got {liq_ticks}"
    assert all(q == 0 for q in book.positions.values())


def test_risk_breach_forces_liquidation():
    params = SurfaceParams()
    chain = build_chain(100.0)
    tight = RiskLimits(max_delta=0.01, max_vega=1e9, breach_grace_ticks=1)
    book = Book(chain, params, tight)
    S, T = 100.0, 20 / 365

    inst = [i for i in chain if i.cp == 1 and i.strike == 100.0][0]
    liquidated_tick = None
    for t in range(6):
        fills = [(inst, -1, 5, 3.0)] if t == 0 else []
        result = book.mark_and_settle(t, S, T, S, T, fills)
        if result.liquidated:
            liquidated_tick = t
            break
    assert liquidated_tick is not None
    final_greeks = book.net_greeks(S, T)
    assert abs(final_greeks["delta"]) < 1e-6
    assert all(q == 0 for q in book.positions.values())
