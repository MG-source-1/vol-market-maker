"""Order flow tests: fill probability decays with distance from fair, and
informed flow actually correlates with the next tick's direction (which is
the entire point of modelling adverse selection)."""

import numpy as np
import pytest

from mm.chain import build_chain
from mm.flow import fill_probability, generate_flow


def test_fill_probability_decays_with_distance():
    fair = 0.20
    p_at_fair = fill_probability(0.20, fair, side=1)
    p_generous = fill_probability(0.18, fair, side=1)   # asking less than fair -> easy fill
    p_greedy = fill_probability(0.25, fair, side=1)      # asking much more -> hard fill
    assert p_generous >= p_at_fair >= p_greedy
    assert p_generous == pytest.approx(1.0, abs=1e-6)


def test_fill_probability_symmetric_for_bid_side():
    fair = 0.20
    p_generous_bid = fill_probability(0.22, fair, side=-1)   # bidding above fair -> easy fill
    p_stingy_bid = fill_probability(0.15, fair, side=-1)
    assert p_generous_bid > p_stingy_bid


def test_informed_flow_correlates_with_next_tick_direction():
    rng = np.random.default_rng(3)
    chain = build_chain(100.0)
    n = 2000
    # a path with an obvious, large positive drift so "informed" bias is detectable
    path = 100.0 * np.exp(np.linspace(0, 0.5, n + 1))
    events = generate_flow(n, chain, path, p_informed=1.0, arrival_prob=1.0, rng=rng)

    bullish_calls = sum(1 for e in events if e.instrument.cp == 1 and e.side == 1)
    bearish_calls = sum(1 for e in events if e.instrument.cp == 1 and e.side == -1)
    # with a purely upward path, informed flow should almost all be "buy calls"
    assert bullish_calls > bearish_calls * 5


def test_uninformed_flow_has_no_directional_bias():
    rng = np.random.default_rng(11)
    chain = build_chain(100.0)
    n = 3000
    path = 100.0 * np.exp(np.linspace(0, 0.5, n + 1))   # same strong drift
    events = generate_flow(n, chain, path, p_informed=0.0, arrival_prob=1.0, rng=rng)

    calls_bought = sum(1 for e in events if e.instrument.cp == 1 and e.side == 1)
    calls_sold = sum(1 for e in events if e.instrument.cp == 1 and e.side == -1)
    total = calls_bought + calls_sold
    assert abs(calls_bought / total - 0.5) < 0.05
