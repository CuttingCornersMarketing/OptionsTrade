"""Outcome labels: persistent uptrend / downtrend / mixed from the regular OPEN to the CLOSE.

UP   if  (close/open - 1) >= +min_abs_return  AND  fraction of completed 5m closes ABOVE session VWAP >= f
DOWN if  (close/open - 1) <= -min_abs_return  AND  fraction of completed 5m closes BELOW session VWAP >= f
RANGE otherwise.

The overnight gap is excluded by construction (open, not prior close, is the reference), so a gap up
followed by an intraday selloff can be a DOWN day. Labels use same-day regular-session bars and
therefore are *outcomes only*: they are never available to the premarket forecast.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

UP, DOWN, RANGE = "UP", "DOWN", "RANGE"
CLASSES = [UP, DOWN, RANGE]


def label_paths(
    openp: np.ndarray, close: np.ndarray, high: np.ndarray, low: np.ndarray, volume: np.ndarray, n_bars: np.ndarray,
    min_abs_return: float = 0.006, min_frac: float = 0.65,
) -> Dict[str, np.ndarray]:
    """Vectorised over days. close/high/low/volume are (D, B) arrays; columns >= n_bars[d] are ignored."""
    D, B = close.shape
    mask = np.arange(B)[None, :] < n_bars[:, None]
    tp = (high + low + close) / 3.0
    v = np.where(mask, volume, 0.0)
    cum_pv = np.cumsum(tp * v, axis=1)
    cum_v = np.cumsum(v, axis=1)
    vwap = np.divide(cum_pv, cum_v, out=np.full_like(cum_pv, np.nan), where=cum_v > 0)
    above = np.where(mask, close > vwap, False).sum(axis=1)
    below = np.where(mask, close < vwap, False).sum(axis=1)
    n = np.maximum(n_bars, 1)
    last_close = close[np.arange(D), n_bars - 1]
    oc = last_close / openp - 1.0
    fa, fb = above / n, below / n
    lab = np.where((oc >= min_abs_return) & (fa >= min_frac), UP,
                   np.where((oc <= -min_abs_return) & (fb >= min_frac), DOWN, RANGE))
    return {"oc_ret": oc, "frac_above": fa, "frac_below": fb, "label": lab}


def label_session(bars: pd.DataFrame, min_abs_return: float = 0.006, min_frac: float = 0.65) -> Dict[str, object]:
    """Label one symbol-session from its regular-session 5m bars (ordered, completed)."""
    if bars.empty:
        return {"label": None, "oc_ret": np.nan, "frac_above": np.nan}
    b = bars.sort_values("ts")
    r = label_paths(
        np.array([b["open"].iloc[0]]), b["close"].to_numpy()[None, :], b["high"].to_numpy()[None, :],
        b["low"].to_numpy()[None, :], b["volume"].to_numpy()[None, :].astype(float), np.array([len(b)]),
        min_abs_return, min_frac,
    )
    return {k: (v[0] if not isinstance(v[0], np.str_) else str(v[0])) for k, v in r.items()}


def apply_rule(oc_ret, frac_above, frac_below, min_abs_return: float, min_frac: float) -> np.ndarray:
    oc, fa, fb = (np.asarray(x, dtype=float) for x in (oc_ret, frac_above, frac_below))
    return np.where((oc >= min_abs_return) & (fa >= min_frac), UP,
                    np.where((oc <= -min_abs_return) & (fb >= min_frac), DOWN, RANGE))
