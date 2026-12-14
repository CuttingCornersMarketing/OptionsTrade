"""Timing-leakage tests: the premarket forecast may only see information available by the cutoff."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from ior.calendar import ET, UTC, session
from ior.features import LeakageError, assert_no_leakage, cutoff_for
from ior.news import point_in_time
from ior.panel import build_panel

D = date(2024, 5, 14)


def test_cutoff_is_0825_et():
    c = cutoff_for(D)
    assert c.astimezone(ET).strftime("%H:%M") == "08:25"


def test_panel_inputs_all_before_cutoff(world, cfg):
    pr = build_panel(world, world, [D, date(2024, 5, 15)], cfg)
    p = pr.panel
    assert len(p) > 20
    for col in ("_ts_daily", "_ts_pm", "_ts_news", "_ts_fx"):
        ts = pd.to_datetime(p[col], utc=True)
        assert (ts.isna() | (ts <= pd.to_datetime(p["cutoff"], utc=True))).all(), col
    # the last daily bar used is the previous session, never the forecast day itself
    assert (p["bar_date"] < p["date"]).all()


def test_same_day_outcomes_cannot_change_features(world, cfg):
    """Perturb everything that happens after the cutoff on D (regular-session prices, labels, intraday news);
    the premarket feature rows must be identical."""
    feats_before = build_panel(world, world, [D], cfg).panel.set_index("symbol")
    saved = {s: f.copy() for s, f in world.frames.items()}
    try:
        for s, f in world.frames.items():
            m = f["date"] == D
            f.loc[m, ["high", "low", "close", "oc_ret", "drift", "px_exit"]] *= 1.37   # session outcome changes
            f.loc[m, "label"] = "UP"
        world._news_cache.clear()
        feats_after = build_panel(world, world, [D], cfg).panel.set_index("symbol")
    finally:
        world.frames.update(saved)
        world._news_cache.clear()
    cols = [c for c in feats_before.columns if c.startswith(("ret_", "rv20", "atr", "gap", "pm_", "sig_", "news_", "fx_"))]
    pd.testing.assert_frame_equal(feats_before[cols], feats_after[cols])


def test_news_after_cutoff_excluded(world):
    cut = cutoff_for(D)
    items = world.news([s.symbol for s in world.specs], cut - timedelta(days=1), cut + timedelta(hours=8)).data
    late = [i for i in items if i.published_at > cut]
    assert late, "fixture should contain intraday stories"
    pit = point_in_time(items, cut)
    assert all(i.received_at <= cut for i in pit)
    assert not any(i.item_id.endswith("-late") and i.published_at.astimezone(ET).date() == D for i in pit)


def test_leakage_guard_raises():
    bad = pd.DataFrame({"symbol": ["X"], "date": [D], "cutoff": [cutoff_for(D)],
                        "_ts_news": [session(D).open_utc + timedelta(minutes=5)]})
    with pytest.raises(LeakageError):
        assert_no_leakage(bad)


def test_premarket_snapshot_uses_only_bars_before_cutoff(world):
    cut = cutoff_for(D)
    sym = world.specs[5].symbol
    snap = world.premarket_snapshot([sym], [D], {D: cut}).data.iloc[0]
    bars = world.intraday_bars([sym], D, datetime(2024, 5, 14, 4, 0, tzinfo=ET).astimezone(UTC), cut).data
    assert snap["pm_ts"] <= cut
    assert abs(bars["close"].iloc[-1] - snap["pm_last"]) < 1e-9
