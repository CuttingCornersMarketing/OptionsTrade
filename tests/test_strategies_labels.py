from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ior.labels import DOWN, RANGE, UP, label_session
from ior.strategies import overlap_clusters, state_at
from ior.strategies.base import StrategyUnavailable
from ior.strategies.ema import EmaStack, Tema
from ior.strategies.fractals import Fractals, fractal_points
from ior.strategies.fvg import FairValueGap, InverseFairValueGap, detect_gaps
from ior.strategies.order_flow import OrderFlow

T0 = datetime(2024, 1, 2, tzinfo=timezone.utc)


def bars(highs, lows, closes=None, opens=None):
    n = len(highs)
    closes = closes if closes is not None else [(h + l) / 2 for h, l in zip(highs, lows)]
    opens = opens if opens is not None else closes
    return pd.DataFrame({"ts": [T0 + timedelta(days=i) for i in range(n)], "open": opens, "high": highs, "low": lows, "close": closes})


def test_fractal_needs_two_following_bars():
    b = bars([1, 2, 5, 2, 1, 1, 1], [0.5] * 7)
    fp = fractal_points(b)
    assert fp["up"].iloc[2] and fp["confirmed_at_bar"].iloc[2] == 4
    # breakout above the fractal high: knowable only at the breaking bar's close
    b2 = bars([1, 2, 5, 2, 1, 6.5, 7], [0.5] * 7, closes=[1, 2, 4, 2, 1, 6, 6.5])
    out = Fractals().run(b2)
    assert out["signal"].iloc[4] == 0 and out["signal"].iloc[5] == 1
    # a decision made before bar 5 closed cannot see the signal
    assert state_at(out, b2["ts"].iloc[5] - timedelta(seconds=1))["signal"] == 0
    assert state_at(out, b2["ts"].iloc[5])["signal"] == 1


def test_fvg_lifecycle_and_inverse():
    # bar2 low (12) > bar0 high (10): bullish gap 10..12; bar4 retests; bar5 closes below 10 (invalidated);
    # bar7 trades back up into the zone from below and closes under it -> bearish inverse FVG
    hi = [10, 13, 15, 14, 12.5, 11, 9.5, 10.5, 9]
    lo = [9, 11, 12, 12.5, 11.5, 9, 8.5, 9, 8]
    cl = [9.5, 12.5, 14, 13, 12, 9.5, 9, 9.6, 8.5]
    b = bars(hi, lo, cl)
    g = [x for x in detect_gaps(b) if x.side > 0][0]
    assert (g.bottom, g.top, g.formed) == (10, 12, 2)
    assert g.retests[0] == 4 and g.invalidated == 5 and g.filled == 5 and g.inverse_retest == 7
    assert FairValueGap().run(b)["signal"].iloc[4] == 1
    inv = InverseFairValueGap().run(b)
    assert inv["signal"].iloc[7] == -1 and (inv["signal"].iloc[:7] == 0).all()


def test_ema_and_tema_are_causal():
    rng = np.random.default_rng(0)
    c = 100 + np.cumsum(rng.normal(0, 1, 300))
    b = bars(list(c + 1), list(c - 1), list(c))
    for S in (EmaStack(), Tema()):
        full = S.run(b)["signal"].to_numpy()
        part = S.run(b.iloc[:200])["signal"].to_numpy()
        assert (full[:200] == part).all(), S.name   # adding future bars never changes past values


def test_order_flow_disabled_and_refuses_ohlc():
    with pytest.raises(StrategyUnavailable):
        OrderFlow().run(bars([1, 2], [0, 1]))
    with pytest.raises(StrategyUnavailable):
        OrderFlow(enabled=True).run(bars([1, 2], [0, 1]))


def test_overlap_clusters_merge_same_move():
    states = {"fvg": {"signal": 1, "anchor": 10}, "fractals": {"signal": 1, "anchor": 11},
              "tema": {"signal": 1, "anchor": 30}, "ict": {"signal": -1, "anchor": 10}}
    cl = overlap_clusters(states)
    assert ["fvg", "fractals"] in cl and len(cl) == 3


def _session_bars(path, vol=None):
    n = len(path) - 1
    ts = [T0 + timedelta(minutes=5 * (i + 1)) for i in range(n)]
    o, c = np.array(path[:-1]), np.array(path[1:])
    return pd.DataFrame({"ts": ts, "open": o, "high": np.maximum(o, c) + 0.01, "low": np.minimum(o, c) - 0.01,
                         "close": c, "volume": vol or [1000] * n})


def test_label_gap_up_then_selloff_is_downtrend():
    # opens high after a gap (gap not part of the label) and sells off steadily all day
    path = list(np.linspace(110, 106, 79))
    r = label_session(_session_bars(path))
    assert r["label"] == DOWN and r["oc_ret"] < -0.006


def test_label_up_and_range():
    assert label_session(_session_bars(list(np.linspace(100, 102, 79))))["label"] == UP
    chop = [100 + 0.3 * np.sin(i / 3) for i in range(79)]
    assert label_session(_session_bars(chop))["label"] == RANGE
