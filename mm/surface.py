"""
Parametric implied-vol surface — skew and term structure.

The prior project's short-vol strategy priced everything off a single flat
number (the VIX), which was an honestly-flagged simplification. This one
builds an actual smile:

  ATM term structure — variance mean-reverts from a short-term level to a
  long-run level (the same shape Heston-style stochastic vol models
  produce, and the same shape realised vol shows after any vol spike):

      atm_var(T) = theta_inf + (theta0 - theta_inf) * exp(-kappa * T)

  Skew — a quadratic smile in STANDARDISED log-moneyness (moneyness scaled
  by atm_vol * sqrt(T), so the same skew/curvature parameters produce a
  consistent-looking smile at every tenor, which is the practitioner
  convention — a smile that's "wide" in strike space at 3 months should
  look similarly wide in standardised units at 1 month):

      k(K, T)  = ln(K/F) / (atm_vol(T) * sqrt(T))
      sigma(K,T) = atm_vol(T) + skew * k + curvature * k**2

  Negative skew (the equity-index norm) means low strikes trade at higher
  implied vol than high strikes — puts are bid because portfolio hedgers
  buy them and crashes make realised vol spike with price going DOWN, so
  the market prices that correlation in.

This is not a calibrated market surface — there's no live options data to
calibrate to — but it is a real, standard parametric family (a simplified
SVI-style smile), not a flat number, and its parameters are named and
adjustable, which is the whole point: the game is about trading a surface
that moves and skews, not a single implied vol.
"""

import math
from dataclasses import dataclass


@dataclass
class SurfaceParams:
    theta0: float = 0.0256      # short-horizon ATM variance (16% vol)
    theta_inf: float = 0.04     # long-run ATM variance (20% vol)
    kappa: float = 3.0          # mean-reversion speed (1/years)
    # Skew/curvature are per unit of STANDARDISED moneyness, where one unit
    # is one "sigma·sqrt(T)" of distance — so a 10%-OTM strike at 8 DTE on a
    # 16-vol underlying is ~3.5 units out, not 0.1. Coefficients must be
    # sized for that scale: skew=-0.05 puts the 1-month 25-delta put ~2-3
    # vol pts over ATM and the 8-DTE 10%-OTM put around 50-55% vol — a
    # normal equity-index smile. (An earlier -0.35/0.12 parameterisation
    # was ~10x too steep and pinned the quoted chain's wings to the
    # floor/cap, with the parabola's vertex INSIDE the chain.)
    skew: float = -0.05         # d(sigma)/d(standardised log-moneyness); negative = put skew
    curvature: float = 0.015    # smile convexity (wings trade above the linear extrapolation)
    vol_floor: float = 0.03     # no strike may price below this — avoids non-physical vols
    vol_cap: float = 2.00       # ...or above this
    min_t_for_smile: float = 5 / 365   # see fair_vol() docstring


def atm_variance(T: float, p: SurfaceParams) -> float:
    T = max(T, 0.0)
    return p.theta_inf + (p.theta0 - p.theta_inf) * math.exp(-p.kappa * T)


def atm_vol(T: float, p: SurfaceParams) -> float:
    return math.sqrt(max(atm_variance(T, p), p.vol_floor ** 2))


def fair_vol(K: float, F: float, T: float, p: SurfaceParams) -> float:
    """
    Implied vol for a single strike/expiry off the smile.

    Standardised log-moneyness k = ln(K/F) / (atm_vol * sqrt(T)) has T in
    the denominator, so as an option runs down toward expiry, k for any
    OFF-ATM strike blows up and the quadratic smile explodes with it (a
    real pathology of this simplified parametrisation, not a numerical
    accident — a proper calibrated surface avoids it by construction,
    this one avoids it by flooring the T used ONLY for the moneyness
    scaling, not for atm_vol(T) or actual pricing, so time decay stays
    accurate while the smile's wings stay sane in the closing days.
    """
    a_vol = atm_vol(T, p)
    if T <= 1e-8 or a_vol <= 0:
        return a_vol
    T_smile = max(T, p.min_t_for_smile)
    k = math.log(K / F) / (a_vol * math.sqrt(T_smile))
    sigma = a_vol + p.skew * k + p.curvature * k * k
    return min(max(sigma, p.vol_floor), p.vol_cap)


def smile(strikes, F: float, T: float, p: SurfaceParams) -> dict:
    """Fair vol at each strike in `strikes`, for display (e.g. the chain header)."""
    return {K: fair_vol(K, F, T, p) for K in strikes}
