"""Strategy module contract.

Input: completed bars for ONE symbol, ordered, columns ts (bar end, UTC), open, high, low, close[, volume].
Output: one row per input bar with
    knowable_at  earliest timestamp the value can be known (>= that bar's end time)
    signal       +1 bullish, -1 bearish, 0 none -- the module's state as of knowable_at
    strength     non-negative magnitude (ATR-normalised where meaningful)
    event        short text tag for the triggering event ('' if none)
    anchor       index of the bar whose price action triggered the signal (for overlap detection)
A consumer at decision time T must use the last row with knowable_at <= T, never a later row.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd


class StrategyUnavailable(RuntimeError):
    pass


@dataclass
class StrategyDoc:
    name: str
    formula: str
    timeframe: str
    trigger: str
    invalidation: str
    knowable: str


class Strategy:
    name = "base"
    doc: StrategyDoc

    def __init__(self, enabled: bool = True, **params: Any):
        self.enabled = enabled
        self.params = params

    def run(self, bars: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover - interface
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "params": self.params, **self.doc.__dict__}


def atr(bars: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = bars["close"].shift(1)
    tr = pd.concat([bars["high"] - bars["low"], (bars["high"] - pc).abs(), (bars["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=1).mean()


def output(bars: pd.DataFrame, signal, strength=None, event=None, anchor=None, knowable_shift: int = 0) -> pd.DataFrame:
    n = len(bars)
    ts = bars["ts"].reset_index(drop=True)
    kn = ts.shift(-knowable_shift) if knowable_shift else ts
    return pd.DataFrame({
        "knowable_at": kn,
        "signal": np.asarray(signal, dtype=int) if n else np.array([], dtype=int),
        "strength": np.asarray(strength if strength is not None else np.zeros(n), dtype=float),
        "event": event if event is not None else [""] * n,
        "anchor": np.asarray(anchor if anchor is not None else np.arange(n), dtype=int),
    })
