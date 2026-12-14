"""Fair value gaps (FVG) and inverse fair value gaps (IFVG)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .base import Strategy, StrategyDoc, atr, output


@dataclass
class Gap:
    side: int            # +1 bullish gap, -1 bearish gap
    bottom: float
    top: float
    formed: int          # bar index (gap is knowable at this bar's close)
    retests: List[int] = field(default_factory=list)
    filled: Optional[int] = None
    invalidated: Optional[int] = None
    inverse_retest: Optional[int] = None


def detect_gaps(bars: pd.DataFrame, max_age: int = 20) -> List[Gap]:
    """Three-candle gaps and their lifecycle. Bullish: low[i] > high[i-2]; zone [high[i-2], low[i]].
    Bearish: high[i] < low[i-2]; zone [high[i], low[i-2]]. Lifecycle is evaluated on bars after `formed`.
    retest: price trades back into the zone without closing through it
    fill:   price trades through the far edge of the zone
    invalidated: a bar CLOSES beyond the far edge (bullish: close < bottom; bearish: close > top)
    inverse_retest: after invalidation, a later bar trades back to the zone from the other side and closes away
    """
    h, l, c = bars["high"].to_numpy(), bars["low"].to_numpy(), bars["close"].to_numpy()
    n = len(bars)
    gaps: List[Gap] = []
    for i in range(2, n):
        if l[i] > h[i - 2]:
            gaps.append(Gap(+1, h[i - 2], l[i], i))
        elif h[i] < l[i - 2]:
            gaps.append(Gap(-1, h[i], l[i - 2], i))
    for g in gaps:
        for j in range(g.formed + 1, min(n, g.formed + 1 + 2 * max_age)):
            if g.invalidated is None:
                if g.side > 0:
                    if l[j] <= g.top and c[j] >= g.bottom:
                        g.retests.append(j)
                    if l[j] <= g.bottom and g.filled is None:
                        g.filled = j
                    if c[j] < g.bottom:
                        g.invalidated = j
                else:
                    if h[j] >= g.bottom and c[j] <= g.top:
                        g.retests.append(j)
                    if h[j] >= g.top and g.filled is None:
                        g.filled = j
                    if c[j] > g.top:
                        g.invalidated = j
            elif g.inverse_retest is None and j > g.invalidated:
                if g.side > 0 and h[j] >= g.bottom and c[j] < g.bottom:     # bullish gap now resistance
                    g.inverse_retest = j
                    break
                if g.side < 0 and l[j] <= g.top and c[j] > g.top:          # bearish gap now support
                    g.inverse_retest = j
                    break
    return gaps


class FairValueGap(Strategy):
    name = "fvg"
    doc = StrategyDoc(
        name="Fair value gap",
        formula="Bullish FVG at bar i if low[i] > high[i-2] (zone high[i-2]..low[i]); bearish if high[i] < low[i-2].",
        timeframe="Configurable; default completed daily bars.",
        trigger="+1 on the first bar that retests an un-invalidated bullish FVG (trades into the zone) and closes "
                "above the zone bottom, within max_age bars of formation; -1 mirror for bearish.",
        invalidation="A close beyond the far edge of the zone (bullish: close < bottom). Gaps older than max_age "
                     "bars are ignored. Formation, retest, fill and invalidation bars are all tracked.",
        knowable="Formation is knowable at the close of the third candle; a retest signal at the close of the "
                 "retesting bar.",
    )

    def run(self, bars: pd.DataFrame) -> pd.DataFrame:
        max_age = int(self.params.get("max_age", 20))
        n = len(bars)
        a = atr(bars).to_numpy()
        sig = np.zeros(n, int)
        st = np.zeros(n)
        ev = [""] * n
        anchor = np.arange(n)
        for g in detect_gaps(bars, max_age):
            if not g.retests:
                continue
            j = g.retests[0]
            if j - g.formed > max_age or (g.invalidated is not None and g.invalidated <= j):
                continue
            if abs(st[j]) < (g.top - g.bottom) / max(a[j], 1e-9):
                sig[j] = g.side
                st[j] = (g.top - g.bottom) / max(a[j], 1e-9)
                ev[j] = f"{'bull' if g.side > 0 else 'bear'} FVG retest (formed bar {g.formed})"
                anchor[j] = g.formed
        return output(bars, sig, st, ev, anchor)


class InverseFairValueGap(Strategy):
    name = "ifvg"
    doc = StrategyDoc(
        name="Inverse fair value gap",
        formula="An existing FVG that is closed through (bullish gap: close < bottom) flips polarity.",
        timeframe="Configurable; default completed daily bars.",
        trigger="-1 when, after a bullish FVG is invalidated by a close below it, a later bar trades up into the "
                "zone from below and closes back below the zone bottom; +1 mirror for an invalidated bearish FVG.",
        invalidation="A close back through the inverted zone in the original direction, or no retest within "
                     "max_age bars of the invalidating close.",
        knowable="At the close of the retesting bar (which is strictly after the invalidating close).",
    )

    def run(self, bars: pd.DataFrame) -> pd.DataFrame:
        max_age = int(self.params.get("max_age", 20))
        n = len(bars)
        a = atr(bars).to_numpy()
        sig = np.zeros(n, int)
        st = np.zeros(n)
        ev = [""] * n
        anchor = np.arange(n)
        for g in detect_gaps(bars, max_age):
            j = g.inverse_retest
            if j is None or g.invalidated is None or j - g.invalidated > max_age:
                continue
            sig[j] = -g.side
            st[j] = (g.top - g.bottom) / max(a[j], 1e-9)
            ev[j] = f"inverse {'bull' if g.side > 0 else 'bear'} FVG retest (closed through at bar {g.invalidated})"
            anchor[j] = g.invalidated
        return output(bars, sig, st, ev, anchor)
