"""
Underlying price path for one session.

A session compresses a trading day into N ticks. The path is drawn
up-front from GBM at the session's TRUE realised vol — which is sampled
independently from the surface's ATM implied vol, so some sessions run
"cheap" (implied was rich, the seller wins) and some run "rich" (implied
was cheap, the seller gets run over). That gap is exactly the volatility
risk premium the prior project traded explicitly; here it's implicit in
every session and the player has to feel it rather than read it off a
dashboard.

Drawing the whole path up-front (rather than one step at a time) is what
lets the flow model peek at the session's remaining path to generate
informed flow that leans toward where the day ultimately ends — see
flow.py. It is not lookahead by the PLAYER; the path is never shown
beyond the current tick.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class SessionPath:
    spot: np.ndarray     # length n_ticks + 1, spot[0] is the open
    dt: float             # time step in years
    true_vol: float       # realised vol actually used to draw the path


def simulate_path(s0: float, true_vol: float, n_ticks: int, dt: float,
                  drift: float = 0.0, rng: np.random.Generator = None) -> SessionPath:
    rng = rng or np.random.default_rng()
    z = rng.standard_normal(n_ticks)
    log_rets = (drift - 0.5 * true_vol ** 2) * dt + true_vol * math.sqrt(dt) * z
    log_path = np.concatenate([[0.0], np.cumsum(log_rets)])
    spot = s0 * np.exp(log_path)
    return SessionPath(spot=spot, dt=dt, true_vol=true_vol)


def draw_session_true_vol(atm_implied_vol: float, dispersion: float,
                          rng: np.random.Generator = None) -> float:
    """
    The realised vol a session actually runs at, drawn around the surface's
    implied level with `dispersion` (in vol points) of session-to-session
    noise — this is the IV-vs-RV gap. `dispersion` set to 0 makes realised
    always equal implied (a fair coin, no edge either way); the default
    calling code biases it slightly negative, matching the historical VRP.
    """
    rng = rng or np.random.default_rng()
    noise = rng.normal(loc=-dispersion * 0.4, scale=dispersion)
    return max(atm_implied_vol + noise, 0.03)
