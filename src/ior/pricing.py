"""Black-Scholes pricing used for *scenario estimates only* (never as a substitute for historical quotes)."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

MINUTES_PER_YEAR = 365.0 * 24 * 60


def bs_price(S, K, T, sigma, right, r: float = 0.04):
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    T = np.maximum(T, 1e-8)
    sigma = np.maximum(sigma, 1e-4)
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    is_call = np.asarray(right) == "C"
    call = S * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)
    put = K * np.exp(-r * T) * ndtr(-d2) - S * ndtr(-d1)
    return np.where(is_call, call, put)


def bs_delta(S, K, T, sigma, right, r: float = 0.04):
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    T = np.maximum(T, 1e-8)
    sigma = np.maximum(sigma, 1e-4)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return np.where(np.asarray(right) == "C", ndtr(d1), ndtr(d1) - 1.0)
