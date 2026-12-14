"""ICT-style liquidity sweep -> displacement -> market structure shift."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy, StrategyDoc, atr, output
from .fractals import fractal_points


class IctSweepMss(Strategy):
    name = "ict"
    doc = StrategyDoc(
        name="ICT-style sweep + displacement + MSS",
        formula=(
            "Prior high/low = max(high)/min(low) of the `lookback` bars before bar j (the prior bar's high/low is "
            "the 1-bar case). Sell-side setup: (1) SWEEP bar s: high[s] > prior high AND close[s] < prior high; "
            "(2) DISPLACEMENT bar d >= s: bearish body (open-close) >= displacement_atr * ATR14; (3) MSS bar m >= d: "
            "close[m] < most recent swing low confirmed by Williams fractal (fractal bar + 2 <= m). Buy-side mirrors."
        ),
        timeframe="Configurable; default completed daily bars. All three steps must occur within `lookback` bars.",
        trigger="Signal on the MSS bar: -1 after a buy-side sweep (bearish), +1 after a sell-side sweep (bullish).",
        invalidation="Bearish: a close above the sweep bar's high; bullish: a close below the sweep low. The "
                     "sequence expires if the MSS does not occur within `lookback` bars of the sweep.",
        knowable="At the close of the MSS bar. Confirmation = all three steps closed, in order.",
    )

    def run(self, bars: pd.DataFrame) -> pd.DataFrame:
        L = int(self.params.get("lookback", 10))
        k = float(self.params.get("displacement_atr", 1.2))
        o, h, l, c = (bars[x].to_numpy() for x in ("open", "high", "low", "close"))
        a = atr(bars).to_numpy()
        fp = fractal_points(bars)
        fup, fdn = fp["up"].to_numpy(), fp["down"].to_numpy()
        n = len(bars)
        sig = np.zeros(n, int)
        st = np.zeros(n)
        ev = [""] * n
        anchor = np.arange(n)
        # setups: dict side -> (sweep_idx, sweep_extreme, displaced)
        bear = None
        bull = None
        last_swing_low = last_swing_high = None
        state = 0
        for j in range(n):
            i = j - 2
            if i >= 2:
                if fdn[i]:
                    last_swing_low = l[i]
                if fup[i]:
                    last_swing_high = h[i]
            if j >= L:
                ph, pl = h[j - L:j].max(), l[j - L:j].min()
                if h[j] > ph and c[j] < ph:
                    bear = [j, h[j], False]
                if l[j] < pl and c[j] > pl:
                    bull = [j, l[j], False]
            # bearish sequence
            if bear is not None:
                if j - bear[0] > L or c[j] > bear[1]:
                    bear = None
                else:
                    if (o[j] - c[j]) >= k * a[j]:
                        bear[2] = True
                    if bear[2] and last_swing_low is not None and c[j] < last_swing_low:
                        state, ev[j], anchor[j] = -1, f"bearish MSS after sweep at bar {bear[0]}", bear[0]
                        st[j] = (last_swing_low - c[j]) / max(a[j], 1e-9) + 1
                        bear = None
            if bull is not None:
                if j - bull[0] > L or c[j] < bull[1]:
                    bull = None
                else:
                    if (c[j] - o[j]) >= k * a[j]:
                        bull[2] = True
                    if bull[2] and last_swing_high is not None and c[j] > last_swing_high:
                        state, ev[j], anchor[j] = 1, f"bullish MSS after sweep at bar {bull[0]}", bull[0]
                        st[j] = (c[j] - last_swing_high) / max(a[j], 1e-9) + 1
                        bull = None
            # state persists until invalidated by a close through the opposite extreme of the last 3 bars
            if not ev[j]:
                if state == -1 and c[j] > h[max(0, j - 3):j].max(initial=-np.inf):
                    state = 0
                elif state == 1 and c[j] < l[max(0, j - 3):j].min(initial=np.inf):
                    state = 0
                if j:
                    anchor[j] = anchor[j - 1]
            sig[j] = state
        return output(bars, sig, st, ev, anchor)
