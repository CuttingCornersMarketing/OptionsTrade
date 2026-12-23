"""Full-market feed on the free plan: which feed each request uses, and that training sees only what a live run can."""
from datetime import date, datetime, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest

import ior.data.alpaca as al
from ior import feed_test
from ior.calendar import ET, UTC, session
from ior.config import load_settings
from ior.db import Database
from ior.panel import _premarket_generic
from ior.safety import ReadOnlyHttp

D = date(2026, 12, 22)
CUT = datetime(2026, 12, 22, 8, 25, tzinfo=ET).astimezone(UTC)


def _md(monkeypatch, now, feed="delayed_sip"):
    asked = []

    def handler(req):
        q = dict(req.url.params)
        asked.append(q)
        end = pd.Timestamp(q["end"])
        if q["feed"] == "sip" and end > pd.Timestamp(now) - pd.Timedelta(minutes=15):
            return httpx.Response(403, json={"message": "subscription does not permit querying recent SIP data"})
        ts = pd.date_range(pd.Timestamp(q["start"]), end, freq="5min")
        bars = [{"t": t.isoformat(), "o": 10.0, "h": 10.0, "l": 10.0, "c": 10.0 + i, "v": 100} for i, t in enumerate(ts)]
        return httpx.Response(200, json={"bars": {s: bars for s in q["symbols"].split(",")}})
    monkeypatch.setattr(al, "utcnow", lambda: now)
    http = ReadOnlyHttp(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    return al.AlpacaData(feed, http=http), asked


def test_live_premarket_uses_the_full_market_and_stops_20_minutes_early(monkeypatch):
    md, asked = _md(monkeypatch, CUT)                                  # the moment the report build starts
    pm, provs = _premarket_generic(md, {D: ["AAA"]}, [D], {D: CUT})
    assert {q["feed"] for q in asked} == {"sip"} and provs[0].status.value == "ok"
    assert pm["pm_ts"].iloc[0] == pd.Timestamp(CUT - timedelta(minutes=20))


def test_training_sees_the_same_premarket_window_as_live(monkeypatch):
    live, _ = _premarket_generic(_md(monkeypatch, CUT)[0], {D: ["AAA"]}, [D], {D: CUT})
    later, _ = _premarket_generic(_md(monkeypatch, CUT + timedelta(days=30))[0], {D: ["AAA"]}, [D], {D: CUT})
    pd.testing.assert_frame_equal(live, later)


def test_requests_reaching_now_fall_back_to_iex_and_say_so(monkeypatch):
    s = session(D)
    now = s.open_utc + timedelta(minutes=20)
    md, asked = _md(monkeypatch, now)
    f = md.intraday_bars(["AAA"], D, s.open_utc, now)
    assert asked[-1]["feed"] == "iex" and f.prov.feed == "iex"
    f = md.intraday_bars(["AAA"], date(2026, 12, 21), session(date(2026, 12, 21)).open_utc, session(date(2026, 12, 21)).close_utc)
    assert f.prov.feed == "sip"


def test_daily_bars_never_mix_feeds(monkeypatch):
    now = session(D).open_utc + timedelta(hours=1)
    md, asked = _md(monkeypatch, now)
    f = md.daily_bars(["AAA"], date(2026, 12, 21), D)
    assert {q["feed"] for q in asked} == {"sip"} and f.prov.feed == "sip" and f.prov.status.value == "ok"


def test_other_feeds_are_unchanged(monkeypatch):
    for feed in ("iex", "sip"):
        md, asked = _md(monkeypatch, CUT + timedelta(days=2), feed)
        _premarket_generic(md, {D: ["AAA"]}, [D], {D: CUT})
        assert md.premarket_lag == timedelta(0) and asked[-1]["feed"] == feed


def test_each_day_asks_only_for_its_own_names(monkeypatch):
    md, asked = _md(monkeypatch, CUT + timedelta(days=2))
    e = date(2026, 12, 21)
    _premarket_generic(md, {e: ["AAA"], D: ["BBB"]}, [e, D], {e: CUT - timedelta(days=1), D: CUT})
    assert [q["symbols"] for q in asked] == ["AAA", "BBB"]


@pytest.mark.parametrize("feed,floor", [("iex", 20e6), ("sip", 400e6), ("delayed_sip", 400e6)])
def test_volume_floor_follows_the_feed(monkeypatch, feed, floor):
    monkeypatch.setenv("ALPACA_STOCK_FEED", feed)
    monkeypatch.setenv("IOR_DATA_MODE", "live")
    assert load_settings().universe.min_avg_dollar_volume == floor


def _blob(seed, skill, days=300, names=40):
    r = np.random.default_rng(0)
    d = pd.bdate_range("2024-01-02", periods=days).date
    n = days * names
    oc = r.normal(0, 0.02, n)
    x = skill * np.sign(oc) + np.random.default_rng(seed).normal(0, 1, n)
    df = pd.DataFrame({"date": np.repeat(d, names), "symbol": np.tile([f"S{i}" for i in range(names)], days), "x": x, "oc_ret": oc,
                       "rv20": 0.4, "premarket_ok": True, "label": np.where(oc > .006, "UP", np.where(oc < -.006, "DOWN", "RANGE"))})
    return {"data": df, "windows": {"holdout": [str(z) for z in d[-20:]]}, "synthetic": True}


def test_comparison_sees_a_better_feed_and_never_opens_the_holdout(tmp_path):
    rc = load_settings(overrides={"research": {"attribution_min_train_sessions": 120, "attribution_folds": 3, "attribution_bootstrap": 300}}).research
    good, noise = _blob(1, 0.5), _blob(2, 0.0)
    r = feed_test.compare(noise, good, ["x"], "logistic", rc)
    assert r["better"] and r["switch"] and r["direction_skill"]
    assert r["window"][1] < good["windows"]["holdout"][0]
    back = feed_test.compare(good, noise, ["x"], "logistic", rc)
    assert not back["switch"] and not back["direction_skill"]
    db = Database(str(tmp_path / "f.sqlite3"))
    db.migrate() if hasattr(db, "migrate") else None
    rid = feed_test.store(db, r, good)
    assert feed_test.latest(db)["run_id"] == rid and "better" in feed_test.plain(r)[0]
    from ior.lab import feed_section
    assert "full market" in feed_section(db)
