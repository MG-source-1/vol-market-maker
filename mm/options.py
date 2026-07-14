"""
Vanilla European option pricing — Black-Scholes-Merton.

Ported from a prior project's pricing library (same tested implementation:
put-call parity, textbook values, and finite-difference greeks all check
out). No exotics, no trees — just closed-form BSM, since that's all a
market-making game on European-style index options needs.

Conventions:
  S      spot                     K      strike
  T      time to expiry in YEARS  r      cont.-comp. risk-free rate
  sigma  annualised implied vol   q      cont.-comp. dividend yield
  cp     +1 call / -1 put

Greeks:
  delta  — per 1.00 move in spot        gamma — per 1.00 move, of delta
  vega   — per 1 VOL POINT (1.00 = 1%)  theta — per CALENDAR DAY
"""

import math
import numpy as np

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _norm_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, dtype=float) / math.sqrt(2.0)))


def _norm_pdf(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def _d1_d2(S, K, T, r, sigma, q):
    S, K, T, sigma = (np.asarray(v, dtype=float) for v in (S, K, T, sigma))
    T = np.maximum(T, 1e-12)
    sigma = np.maximum(sigma, 1e-6)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def bs_price(S, K, T, r, sigma, cp=1, q=0.0):
    """Black-Scholes-Merton price. At T<=0 returns intrinsic value."""
    S, K = np.asarray(S, dtype=float), np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    intrinsic = np.maximum(cp * (S - K), 0.0)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    price = cp * (S * np.exp(-q * T) * _norm_cdf(cp * d1)
                  - K * np.exp(-r * T) * _norm_cdf(cp * d2))
    return np.where(T <= 0, intrinsic, price)


def bs_greeks(S, K, T, r, sigma, cp=1, q=0.0) -> dict:
    """Delta, gamma, vega (per vol point), theta (per calendar day)."""
    S = np.asarray(S, dtype=float)
    T = np.asarray(T, dtype=float)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    sqrtT = np.sqrt(np.maximum(T, 1e-12))
    pdf = _norm_pdf(d1)
    sigma_arr = np.asarray(sigma, dtype=float)

    delta = cp * np.exp(-q * T) * _norm_cdf(cp * d1)
    gamma = np.exp(-q * T) * pdf / (S * np.maximum(sigma_arr, 1e-6) * sqrtT)
    vega = S * np.exp(-q * T) * pdf * sqrtT / 100.0
    theta_yr = (-S * np.exp(-q * T) * pdf * sigma_arr / (2.0 * sqrtT)
                - cp * r * K * np.exp(-r * T) * _norm_cdf(cp * d2)
                + cp * q * S * np.exp(-q * T) * _norm_cdf(cp * d1))
    theta = theta_yr / 365.0

    expired = T <= 0
    settle_delta = cp * (cp * (S - K) > 0).astype(float)
    return {
        "delta": np.where(expired, settle_delta, delta),
        "gamma": np.where(expired, 0.0, gamma),
        "vega":  np.where(expired, 0.0, vega),
        "theta": np.where(expired, 0.0, theta),
    }


def implied_vol(price, S, K, T, r, cp=1, q=0.0,
                lo=1e-4, hi=5.0, tol=1e-8, max_iter=100) -> float:
    """Implied vol by bisection. NaN if price is outside no-arbitrage bounds."""
    price = float(price)
    if T <= 0:
        return float("nan")
    p_lo = float(bs_price(S, K, T, r, lo, cp, q))
    p_hi = float(bs_price(S, K, T, r, hi, cp, q))
    if not (p_lo <= price <= p_hi):
        return float("nan")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if float(bs_price(S, K, T, r, mid, cp, q)) < price:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)
