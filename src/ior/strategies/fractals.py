"""Williams Fractals (5-bar swing points)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy, StrategyDoc, atr, output


def fractal_points(bars: pd.DataFrame) -> pd.DataFrame:
    """up[i] / down[i] flag bar i as a fractal. Confirmed (knowable) only at the close of bar i+2."""
    h, l = bars["high"].to_numpy(), bars["low"].to_numpy()
    n = len(bars)
    up = np.zeros(n, bool)
    dn = np.zeros(n, bool)
    for i in range(2, n - 2):
        up[i] = h[i] > max(h[i - 2], h[i - 1], h[i + 1], h[i + 2])
        dn[i] = l[i] < min(l[i - 2], l[i - 1], l[i + 1], l[i + 2])
    confirm_idx = np.arange(n) + 2
    return pd.DataFrame({"up": up, "down": dn, "confirmed_at_bar": confirm_idx})


class Fractals(Strategy):
    name = "fractals"
    doc = StrategyDoc(
        name="Williams Fractals",
        formula="Up fractal at bar i: high[i] > high[i-2], high[i-1], high[i+1], high[i+2]. Down fractal: mirror on lows.",
        timeframe="Configurable; default completed daily bars.",
        trigger="+1 when a bar closes above the most recent CONFIRMED up-fractal high (breakout); "
                "-1 when a bar closes below the most recent confirmed down-fractal low.",
        invalidation="Bullish state ends when price closes back below the broken fractal level, or a newer down "
                     "fractal is broken; mirror for bearish.",
        knowable="A fractal at bar i is usable only after bar i+2 has closed; the breakout signal at bar j is "
                 "knowable at bar j's close and uses only fractals confirmed at or before bar j.",
    )

    def run(self, bars: pd.DataFrame) -> pd.DataFrame:
        fp = fractal_points(bars)
        fup, fdn = fp["up"].to_numpy(), fp["down"].to_numpy()
        c = bars["close"].to_numpy()
        h, l = bars["high"].to_numpy(), bars["low"].to_numpy()
        a = atr(bars).to_numpy()
        n = len(bars)
        sig = np.zeros(n, int)
        strength = np.zeros(n)
        ev = [""] * n
        anchor = np.arange(n)
        last_up = last_dn = None
        up_i = dn_i = -1
        state = 0
        for j in range(n):
            i = j - 2  # fractal at i becomes confirmed at the close of j = i + 2
            if i >= 2:
                if fup[i]:
                    last_up, up_i = h[i], i
                if fdn[i]:
                    last_dn, dn_i = l[i], i
            if last_up is not None and c[j] > last_up and (j == 0 or c[j - 1] <= last_up):
                state, ev[j], anchor[j] = 1, "close above confirmed up-fractal", j
                strength[j] = (c[j] - last_up) / max(a[j], 1e-9)
            elif last_dn is not None and c[j] < last_dn and (j == 0 or c[j - 1] >= last_dn):
                state, ev[j], anchor[j] = -1, "close below confirmed down-fractal", j
                strength[j] = (last_dn - c[j]) / max(a[j], 1e-9)
            elif state == 1 and last_up is not None and c[j] < last_up:
                state = 0
            elif state == -1 and last_dn is not None and c[j] > last_dn:
                state = 0
            sig[j] = state
            if not ev[j] and j:
                anchor[j] = anchor[j - 1]
        return output(bars, sig, strength, ev, anchor)
