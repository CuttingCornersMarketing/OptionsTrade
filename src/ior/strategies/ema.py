"""Triple EMA stack (alignment + crossings) and the TEMA indicator -- two separate modules."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy, StrategyDoc, atr, output


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()   # causal: value at t uses data <= t only


class EmaStack(Strategy):
    name = "ema_stack"
    doc = StrategyDoc(
        name="Triple EMA stack",
        formula="EMA_n(t) = a*close(t) + (1-a)*EMA_n(t-1), a = 2/(n+1); fast/medium/slow configurable (8/21/55).",
        timeframe="Configurable; default completed daily bars.",
        trigger="Alignment: +1 when fast > medium > slow, -1 when fast < medium < slow. Crossing: event tag and "
                "strength boost on the bar where fast crosses medium in the aligned direction.",
        invalidation="Alignment breaks (any EMA out of order) -> 0.",
        knowable="At the close of the bar used for the latest EMA update; requires `slow` bars of warm-up.",
    )

    def run(self, bars: pd.DataFrame) -> pd.DataFrame:
        f, m, s = (int(self.params.get(k, d)) for k, d in (("fast", 8), ("medium", 21), ("slow", 55)))
        c = bars["close"]
        ef, em, es = ema(c, f), ema(c, m), ema(c, s)
        align = np.where((ef > em) & (em > es), 1, np.where((ef < em) & (em < es), -1, 0))
        align[: s] = 0
        cross = np.sign(ef - em).diff().fillna(0).to_numpy()
        a = atr(bars).to_numpy()
        strength = np.abs((ef - es).to_numpy()) / np.maximum(a, 1e-9)
        ev = ["fast/medium cross up" if x > 0 else "fast/medium cross down" if x < 0 else "" for x in cross]
        out = output(bars, align, strength, ev)
        out["cross"] = np.sign(cross).astype(int)
        return out


class Tema(Strategy):
    name = "tema"
    doc = StrategyDoc(
        name="Triple Exponential Moving Average (TEMA)",
        formula="E1 = EMA(close,n), E2 = EMA(E1,n), E3 = EMA(E2,n); TEMA = 3*E1 - 3*E2 + E3.",
        timeframe="Configurable; default completed daily bars, n = 20.",
        trigger="+1 when close > TEMA and TEMA rose over the bar; -1 when close < TEMA and TEMA fell.",
        invalidation="Either condition fails -> 0.",
        knowable="At the close of the bar; requires 3n bars of warm-up.",
    )

    def run(self, bars: pd.DataFrame) -> pd.DataFrame:
        n = int(self.params.get("period", 20))
        c = bars["close"]
        e1 = ema(c, n)
        e2 = ema(e1, n)
        e3 = ema(e2, n)
        t = 3 * e1 - 3 * e2 + e3
        slope = t.diff()
        sig = np.where((c > t) & (slope > 0), 1, np.where((c < t) & (slope < 0), -1, 0))
        sig[: 3 * n] = 0
        a = atr(bars).to_numpy()
        return output(bars, sig, np.abs((c - t).to_numpy()) / np.maximum(a, 1e-9))
