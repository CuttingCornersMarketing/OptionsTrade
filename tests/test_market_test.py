"""Market-direction test. Synthetic prices: checks timing, arithmetic and the predeclared rules, not markets."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ior import market_test as mt
from ior.calendar import trading_days
from ior.db import Database


def _world(skill, seed=0, start=date(2016, 1, 4), end=date(2023, 12, 29), drift=0.0):
    """Prices where SPY's premarket gap predicts the open-to-close move with strength `skill` (0 = pure noise)."""
    rng, days = np.random.default_rng(seed), trading_days(start, end)
    rows, pre = [], []
    gap = rng.normal(0, 0.005, len(days))
    for s in mt.SYMBOLS:
        g = gap if s == "SPY" else rng.normal(0, 0.005, len(days))
        oc = rng.normal(drift, 0.008, len(days)) + (skill * g if s == "SPY" else 0)
        px = 100.0
        for i, d in enumerate(days):
            o = px * (1 + g[i])
            c = o * (1 + oc[i])
            rows.append((s, d, o, max(o, c) * 1.001, min(o, c) * 0.999, c, 1e6))
            if s in mt.PRE:
                pre.append((s, d, o))
            px = c
    return {"daily": pd.DataFrame(rows, columns=["symbol", "date", "open", "high", "low", "close", "volume"]),
            "pre": pd.DataFrame(pre, columns=["symbol", "date", "pre"])}


@pytest.fixture(scope="module")
def noise():
    return _world(0.0)


def test_inputs_ignore_the_session_being_forecast(noise):
    a, feats = mt.build(noise["daily"], noise["pre"])
    last = a["date"].max()
    d2 = noise["daily"].copy()
    k = d2["date"] == last
    d2.loc[k, ["open", "high", "low", "close"]] *= [1.5, 1.6, 1.4, 1.2]          # rewrite the forecast day itself
    b, _ = mt.build(d2, noise["pre"])
    pd.testing.assert_series_equal(a.iloc[-1][feats].astype(float), b.iloc[-1][feats].astype(float))
    assert a.iloc[-1]["oc"] != b.iloc[-1]["oc"]


def test_premarket_price_stops_at_eight():
    t = pd.to_datetime(["2024-06-11 07:30", "2024-06-11 11:30", "2024-06-11 12:00", "2024-01-10 12:30", "2024-01-10 13:00"], utc=True)
    b = pd.DataFrame({"t": t, "c": [1.0, 2.0, 3.0, 4.0, 5.0], "symbol": "SPY"})   # 3:30, 7:30, 8:00 EDT; 7:30, 8:00 EST
    r = mt.premarket_last(b).set_index("date")["pre"]
    assert r[date(2024, 6, 11)] == 2.0 and r[date(2024, 1, 10)] == 4.0


def test_strong_day_rule_uses_only_earlier_forecasts():
    p = pd.Series(0.5 + np.random.default_rng(0).normal(0, 0.05, 400))
    a = mt.strong_days(p)
    q = p.copy()
    q.iloc[300:] = 0.99
    assert (a.iloc[:300] == mt.strong_days(q).iloc[:300]).all() and not a.iloc[:mt.MIN_PRIOR].any()


def test_noise_fails_and_leaves_the_locked_year_closed(noise, tmp_path):
    db = Database(str(tmp_path / "a.sqlite3"))
    r = mt.run(db, noise, holdout_from=date(2023, 1, 3))
    assert not r["passed_development"] and r["holdout"] is None and "No reliable" in mt.plain(r)
    assert mt.latest(db)["run_id"] == r["run_id"]


def test_always_up_is_not_counted_as_skill(tmp_path):
    r = mt.run(Database(str(tmp_path / "b.sqlite3")), _world(0.0, 1, drift=0.004), holdout_from=date(2023, 1, 3), store=False)
    assert r["primary"]["hit"] > 0.6 and not r["passed_development"]              # a rising market alone cannot pass


def test_real_signal_passes_and_the_locked_year_is_scored_once(tmp_path):
    db, h = Database(str(tmp_path / "c.sqlite3")), _world(1.5, 2)
    r = mt.run(db, h, holdout_from=date(2023, 1, 3))
    assert r["passed_development"] and r["holdout"]["confirmed"] and r["holdout"]["days_scored"] <= 252
    r2 = mt.run(db, _world(1.5, 3), holdout_from=date(2023, 1, 3))
    assert r2["holdout_reused"] and r2["holdout"] == r["holdout"]


def test_lab_shows_the_stored_verdict(noise, tmp_path):
    from ior.lab import market_section
    db = Database(str(tmp_path / "d.sqlite3"))
    assert "Not run yet" in market_section(db)
    mt.run(db, noise, holdout_from=date(2023, 1, 3))
    h = market_section(db)
    assert "No reliable market-direction skill" in h and "Only the first row decides" in h
