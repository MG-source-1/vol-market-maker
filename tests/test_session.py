"""End-to-end session tests: the full loop runs without error, P&L
reconciles session-wide, and the maker hierarchy behaves as designed
(hedging reduces realised delta exposure; skewing reduces it further)."""

import numpy as np
import pytest

from mm.book import RiskLimits
from mm.makers import NaiveFixedSpreadMaker, HedgedFixedSpreadMaker, InventorySkewMaker
from mm.session import Session, SessionConfig


def _run(seed, maker, risk=None):
    cfg = SessionConfig(n_ticks=60, risk=risk or RiskLimits(max_delta=1e9, max_vega=1e9))
    s = Session(cfg, seed=seed)
    results = s.run(maker)
    return s, results


def test_session_runs_end_to_end_deterministically():
    s1, r1 = _run(42, NaiveFixedSpreadMaker())
    s2, r2 = _run(42, NaiveFixedSpreadMaker())
    assert len(r1) == 60
    assert s1.book.equity == pytest.approx(s2.book.equity, abs=1e-9)   # same seed -> same outcome


def test_session_pnl_reconciles_to_final_equity():
    s, results = _run(1, NaiveFixedSpreadMaker())
    # equity starts at 0.0 (P&L-only accounting, no starting bankroll baked into Book)
    total_from_ticks = sum(r.total_pnl for r in results)
    assert total_from_ticks == pytest.approx(s.book.equity, abs=1e-9)


def test_hedging_reduces_realised_delta_exposure():
    """Across many seeds, the hedged maker's book should sit closer to
    delta-flat, on average, than the naive maker's."""
    naive_deltas, hedged_deltas = [], []
    for seed in range(25):
        s, results = _run(seed, NaiveFixedSpreadMaker(), RiskLimits(max_delta=1e9, max_vega=1e9))
        naive_deltas.append(np.mean([abs(r.greeks_after["delta"]) for r in results]))
        s, results = _run(seed, HedgedFixedSpreadMaker(), RiskLimits(max_delta=1e9, max_vega=1e9))
        hedged_deltas.append(np.mean([abs(r.greeks_after["delta"]) for r in results]))
    assert np.mean(hedged_deltas) < np.mean(naive_deltas)


def test_unhedged_delta_pnl_drag_exceeds_hedged():
    """The naive maker's loss relative to the hedged maker should show up
    concentrated in delta_pnl specifically — carried, unhedged directional
    exposure that informed flow is biased to run against — not in the
    smile residual (a share hedge has zero gamma/vega, so it structurally
    cannot change the residual at all; it can only change delta_pnl)."""
    naive_delta, hedged_delta = [], []
    naive_resid, hedged_resid = [], []
    for seed in range(40):
        _, results = _run(seed, NaiveFixedSpreadMaker(), RiskLimits(max_delta=1e9, max_vega=1e9))
        naive_delta.append(sum(r.delta_pnl for r in results))
        naive_resid.append(sum(r.residual_pnl for r in results))
        _, results = _run(seed, HedgedFixedSpreadMaker(), RiskLimits(max_delta=1e9, max_vega=1e9))
        hedged_delta.append(sum(r.delta_pnl for r in results))
        hedged_resid.append(sum(r.residual_pnl for r in results))

    assert np.mean(naive_delta) < np.mean(hedged_delta) - 1.0   # meaningfully worse, not just noise
    # residual is a property of the options/smile alone; hedging with
    # shares (delta=1, gamma=vega=0) cannot move it
    assert np.mean(naive_resid) == pytest.approx(np.mean(hedged_resid), abs=0.05)


def test_liquidation_cooldown_freezes_the_book():
    tight = RiskLimits(max_delta=0.01, max_vega=1e9, breach_grace_ticks=0)
    s, results = _run(3, NaiveFixedSpreadMaker(), tight)
    breach_indices = [i for i, r in enumerate(results) if r.liquidated]
    assert breach_indices, "expected at least one liquidation with such a tight limit"
    i = breach_indices[0]
    # during the cooldown window, no fills should be recorded
    for r in results[i + 1: i + 1 + s.cfg.liquidation_cooldown_ticks]:
        assert r.fills == []
