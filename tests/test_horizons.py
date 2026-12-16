"""Candidate indicators, their admission test, and extra forecast horizons (synthetic fixtures: software tests only)."""
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import ior.pipeline as pl
from ior import attribution, horizons as hz
from ior.api import create_app
from ior.calendar import session, trading_days
from ior.config import ResearchConfig
from ior.db import Database
from ior.features import all_feature_columns
from ior.pipeline import Pipeline
from ior.technical import CANDIDATES, DAILY_COLS, PRIOR_COLS, candidate_columns, daily_indicators, session_shape
from test_research_platform import _constructed

D = date(2024, 6, 11)
S = session(D)
STRATS = ["ict", "fvg", "ifvg", "ema_stack", "tema", "fractals"]


def _daily(n=400, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = c * np.exp(rng.normal(0, 0.005, n))
    return pd.DataFrame({"date": trading_days(date(2022, 1, 3), date(2024, 6, 1))[:n], "open": o, "close": c,
                         "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "volume": rng.integers(1e5, 1e6, n)})


def test_indicators_use_only_the_past_and_do_not_depend_on_download_length():
    d = _daily()
    full = daily_indicators(d)
    assert full[DAILY_COLS].iloc[-1].notna().all()
    assert full["rsi14"].dropna().between(0, 100).all() and full["close_location"].dropna().between(-1.001, 1.001).all()
    cut = daily_indicators(d.iloc[:350])
    pd.testing.assert_frame_equal(full.iloc[:350], cut)                              # later bars change nothing earlier
    short = daily_indicators(d.iloc[-275:]).iloc[-1]                                   # a live run's shorter download
    for c in DAILY_COLS:
        assert short[c] == pytest.approx(full[c].iloc[-1], rel=0.01, abs=1e-3), c


def _bars(closes, first_open=100.0):
    o = np.concatenate([[first_open], closes[:-1]])
    return pd.DataFrame({"ts": [S.open_utc + timedelta(minutes=5 * (i + 1)) for i in range(len(closes))], "open": o, "close": closes,
                         "high": np.maximum(o, closes), "low": np.minimum(o, closes), "volume": 100.0})


def test_intraday_windows_are_exact():
    c = 100 + np.arange(1, 79) * 0.1
    r = hz.open_returns(_bars(c), S.open_utc)
    assert r["h_open_to_15m"] == pytest.approx(c[2] / 100 - 1) and r["h_open_to_60m"] == pytest.approx(c[11] / 100 - 1)
    late = _bars(c).iloc[4:]
    assert all(np.isnan(v) for v in hz.open_returns(late, S.open_utc).values())       # first trade too late: unknown start
    s = session_shape(_bars(c), S.open_utc)
    assert set(s) == set(PRIOR_COLS) and s["pi_first30"] == pytest.approx(c[5] / 100 - 1)
    assert s["pi_last60"] == pytest.approx(c[-1] / c[-13] - 1)


def test_daily_horizon_returns_and_labels():
    d = _daily(30).assign(symbol="A")
    x = hz.add_daily_returns(d[["symbol", "date"]].copy(), d)
    assert x["h_open_to_3d"].iloc[0] == pytest.approx(d["close"].iloc[3] / d["open"].iloc[0] - 1)
    assert x["h_open_to_10d"].iloc[-10:].isna().all()                                  # not finished yet: unknown, not zero
    assert list(hz.label_for("open_to_1d", [0.05, -0.05, 0.0001, np.nan], [0.3] * 4)) == ["UP", "DOWN", "RANGE", None]


def test_admission_accepts_signal_and_rejects_noise(tmp_path):
    data, feats = _constructed()
    rng = np.random.default_rng(5)
    z = data["oc_ret"] * 100
    data = data.drop(columns=[c for c in candidate_columns() if c in data])
    feats = [f for f in feats if f not in candidate_columns()]
    for c in CANDIDATES["ta_momentum"] + CANDIDATES["ta_bands"]:
        data[c] = rng.normal(size=len(data))
    data["rsi14"] = z + rng.normal(size=len(data))                                      # constructed to carry information
    data["squeeze_unused"] = 0.0
    rc = ResearchConfig(attribution_folds=4, attribution_min_train_sessions=180, attribution_bootstrap=300)
    r = attribution.run_admission(data, feats, CANDIDATES, rc, db=Database(str(tmp_path / "a.sqlite3")), synthetic=True)
    assert r["admitted"] == ["ta_momentum"] and r["sources"]["ta_bands"]["verdict"] in ("no_evidence", "hurts")
    assert r["sources"]["ta_trend"]["verdict"] == "not_measurable" and "all_candidates" in r["sources"]


def test_study_purges_overlapping_outcomes(monkeypatch):
    data, feats = _constructed(n_days=330, per_day=12)
    data["h_open_to_5d"] = np.random.default_rng(2).normal(0, 0.05, len(data))
    data["rv20"] = 0.4                                                                  # outcome below is pure noise
    seen = []
    real = attribution.purged_folds
    monkeypatch.setattr(attribution, "purged_folds", lambda d, n, m, e, *a: (seen.append(e), real(d, n, m, e, *a))[1])
    rc = ResearchConfig(attribution_folds=3, attribution_min_train_sessions=180, attribution_bootstrap=300)
    r = hz.study(data, {"x": feats[:8]}, rc, ["logistic"], embargo=1)
    assert seen == [1, 6]
    v = {x["horizon"]: x["verdict"] for x in r["rows"]}
    assert v["session_open_to_close"] == "direction skill" and v["open_to_5d"] in ("no measurable skill", "worse than baseline")


def test_predicting_only_move_size_is_not_called_direction_skill():
    data, feats = _constructed(n_days=330, per_day=30)
    rng = np.random.default_rng(3)
    data["rv20"] = 0.4
    data["atr14_pct"] = rng.uniform(0.2, 2.0, len(data))                                # knows the size of the move, not its sign
    data["h_open_to_1d"] = rng.normal(size=len(data)) * 0.03 * data["atr14_pct"]
    rc = ResearchConfig(attribution_folds=3, attribution_min_train_sessions=180, attribution_bootstrap=300)
    r = hz.study(data, {"x": ["atr14_pct", "ret_1d"]}, rc, ["tree"])
    assert {x["horizon"]: x["verdict"] for x in r["rows"]}["open_to_1d"] == "move size only"


def test_horizon_models_are_recorded_scored_and_never_published(world, cfg, tmp_path):
    cfg.research.prior_session_bars = True
    p = Pipeline(cfg, Database(cfg.db_path), world, world, model_dir=str(tmp_path / "models"))
    champ = p.champion_or_bootstrap(D)
    assert set(champ.features) == set(all_feature_columns(STRATS))                       # new indicators are not used by default
    data, win = pl.build_training_data(world, world, cfg, date(2024, 6, 8))
    assert data[PRIOR_COLS + DAILY_COLS[:3]].notna().mean().min() > 0.8
    out = p.train_horizons(data, win, champ.features)
    assert {"open_to_1d", "open_to_3d"} <= set(out["trained"])
    assert p.store.champion_for(D).version == champ.version                              # separate folders, separate purpose
    rep = p.premarket(D, S.publish_time(60) - timedelta(minutes=4))
    j = pd.read_sql_query("SELECT * FROM prediction_journal WHERE role='horizon'", p.db.conn)
    assert set(j["horizon"]) == set(out["trained"]) and len(j) == len(rep["rows"]) * len(out["trained"])
    assert "rsi14" in json.loads(j["features"].iloc[0])
    st = p.evaluate_outcomes(S.close_utc + timedelta(hours=1))["horizons"]
    assert st["evaluated"] == 0 and st["waiting"] == len(j)
    st = p.evaluate_outcomes(session(date(2024, 6, 12)).close_utc + timedelta(hours=1))["horizons"]
    one = j[j["horizon"] == "open_to_1d"]
    assert st["evaluated"] + st["missing"] == len(one) and st["evaluated"] > 0            # only the horizon that finished
    o = pd.read_sql_query("SELECT * FROM prediction_outcomes WHERE status='matured'", p.db.conn).merge(one, on="prediction_id").iloc[0]
    b = world.daily_bars([o["ticker"]], D, date(2024, 6, 12)).data.sort_values("date")
    assert o["oc_ret"] == pytest.approx(b["close"].iloc[-1] / b["open"].iloc[0] - 1)
    c = TestClient(create_app(cfg, p.db))
    assert all(x in c.get("/lab").text for x in ("Forecast horizons", "Candidate indicators", "Next close"))
