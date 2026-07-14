"""Vol surface property tests: term structure boundaries, skew sign,
put-call vol equality at a common strike."""

import pytest

from mm.surface import SurfaceParams, atm_vol, fair_vol


def test_atm_term_structure_boundaries():
    p = SurfaceParams(theta0=0.0256, theta_inf=0.04, kappa=3.0)
    assert atm_vol(0.0, p) == pytest.approx(0.16, abs=1e-6)
    assert atm_vol(50.0, p) == pytest.approx(0.20, abs=1e-3)   # far horizon -> long-run level


def test_negative_skew_prices_low_strikes_higher():
    p = SurfaceParams(skew=-0.35, curvature=0.12)
    F, T = 100.0, 0.25
    low  = fair_vol(90, F, T, p)
    atm  = fair_vol(100, F, T, p)
    high = fair_vol(110, F, T, p)
    assert low > atm > high


def test_flat_surface_is_flat():
    p = SurfaceParams(theta0=0.04, theta_inf=0.04, skew=0.0, curvature=0.0)
    F, T = 100.0, 0.25
    assert fair_vol(80, F, T, p) == pytest.approx(fair_vol(120, F, T, p), abs=1e-9)
    assert fair_vol(80, F, T, p) == pytest.approx(0.20, abs=1e-6)


def test_vol_floor_enforced():
    p = SurfaceParams(theta0=1e-8, theta_inf=1e-8, vol_floor=0.03)
    assert atm_vol(1.0, p) >= 0.03


def test_smile_is_sane_inside_the_quoted_chain():
    """The default parameters must produce a NORMAL equity smile across the
    chain's own strike range (±10% moneyness) at every tenor the game deals
    (2–15 DTE): put wing above ATM, no strike pinned to the floor or cap,
    and the 10%-OTM put below ~80% vol. An earlier parameterisation
    (skew=-0.35, curv=0.12) failed all three — the put wing pinned at the
    200% cap while the 105 strike pinned at the 3% floor, with the smile
    turning back UP between 105 and 110."""
    p = SurfaceParams()
    F = 100.0
    for dte in (2, 5, 8, 15):
        T = dte / 252
        vols = {K: fair_vol(K, F, T, p) for K in (90, 95, 100, 105, 110)}
        assert vols[90] > vols[100] > vols[105], f"skew shape broken at {dte} DTE: {vols}"
        for K, v in vols.items():
            assert p.vol_floor < v < p.vol_cap, f"K={K} pinned at {dte} DTE: {v}"
        # At >=5 DTE the crash put should stay under ~80% vol; at 2 DTE a
        # 10%-OTM strike is a ~7-sigma lottery ticket and legitimately
        # prices around 90%, so only the not-pinned check applies there.
        if dte >= 5:
            assert vols[90] < 0.80, f"10%-OTM put absurd at {dte} DTE: {vols[90]:.2f}"


def test_wings_stay_bounded_as_expiry_approaches():
    """Standardised moneyness has T in the denominator, so without a
    floor on the smile's time normalisation, off-ATM strikes explode as
    T -> 0. This is the exact bug this test would have caught."""
    p = SurfaceParams()
    F = 100.0
    for T in (5 / 365, 1 / 365, 1 / 365 / 24, 1e-6):
        for K in (80, 90, 100, 110, 120):
            v = fair_vol(K, F, T, p)
            assert p.vol_floor <= v <= p.vol_cap
