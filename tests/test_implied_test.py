"""Move-size forecasts against option prices (implied_test.py). Synthetic rows: checks the arithmetic and the rules."""
import json
from datetime import date, timedelta

import numpy as np
import pytest

from ior import implied_test as it
from ior.config import ResearchConfig
from ior.db import Database


def test_implied_probability_formula():
    p = it.implied_big_move(np.array([0.5, 0.5, 1.0, 0.0]), np.array([0.5, 1.0, 0.5, 0.5]))
    assert abs(p[0] - 0.6892) < 1e-3                  # IV equal to recent volatility: P(|z| > 0.4)
    assert p[1] < p[0] < p[2]                          # higher IV relative to rv20 -> more likely to clear the threshold
    assert np.isnan(p[3])                              # no IV, no probability (never guessed)
    assert it.auc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1, 1, 0, 0])) == 1.0


def _fill(db, n_days, per_day, model_knows, seed=0, iv_known=True, horizon="open_to_5d"):
    """Each stock has a true big-move probability q. The model sees q (or noise); options see q only through IV."""
    rng = np.random.default_rng(seed)
    d0 = date(2026, 1, 5)
    for k in range(n_days):
        d = str(d0 + timedelta(days=k))
        for i in range(per_day):
            q = rng.uniform(0.2, 0.9)
            y = rng.random() < q
            pm = q if model_knows else rng.uniform(0.2, 0.9)
            rv = 0.5
            z = np.interp(q, [0.2, 0.9], [1.28, 0.125])        # IV that implies q under the normal model...
            iv = it.MOVE * rv / z
            if not iv_known:
                iv = rng.uniform(0.3, 1.2)                     # ...or IV that says nothing
            pid = f"{d}-{i}-{horizon}"
            db.conn.execute("INSERT INTO prediction_journal (prediction_id, report_id, session_date, kind, role, horizon, issued_at, "
                            "data_cutoff, ticker, classification, direction_signal, p_up, p_down, p_range, model_version, data_quality, "
                            "features, source_contrib, news, assumptions, payload_hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (pid, "r", d, "premarket", "horizon", horizon, d, d, f"T{i}", "NO TRADE", "NO TRADE", pm / 2, pm / 2, 1 - pm,
                             "hz", "ok", json.dumps({"rv20": rv}), "{}", "{}", "{}", pid))
            db.conn.execute("INSERT INTO prediction_outcomes (prediction_id, revision, evaluated_at, status, label, oc_ret, option_status) "
                            "VALUES (?,?,?,?,?,?,?)", (pid, 1, d, "matured", "UP" if y else "RANGE", 0.05 if y else 0.0, "not_applicable"))
            db.conn.execute("INSERT INTO option_surface_daily (session_date, slot, captured_at, ticker, iv30, atm_iv, feed) VALUES (?,?,?,?,?,?,?)",
                            (d, "entry", d, f"T{i}", iv, iv, "test"))


def test_verdicts_follow_the_predeclared_rule(tmp_path):
    rc = ResearchConfig()
    db = Database(str(tmp_path / "a.sqlite3"))
    _fill(db, 30, 30, model_knows=True, iv_known=False)
    r = it.run(db, rc, store=True)
    assert r["verdict"] == "model beats option prices" and r["run_id"]
    p = next(x for x in r["rows"] if x["horizon"] == "open_to_5d")
    assert p["brier_model"] < p["brier_options"] and p["auc_model"] > p["auc_options"]

    db2 = Database(str(tmp_path / "b.sqlite3"))
    _fill(db2, 30, 30, model_knows=False, iv_known=True, seed=1)
    assert it.run(db2, rc)["verdict"] == "option prices beat the model"


def test_no_verdict_until_enough_data_and_missing_iv_is_excluded(tmp_path):
    rc = ResearchConfig()
    db = Database(str(tmp_path / "c.sqlite3"))
    _fill(db, 10, 30, model_knows=True, iv_known=False)
    r = it.run(db, rc)
    assert r["verdict"] == "collecting data" and "Collecting data" in it.plain(r)
    db.conn.execute("INSERT INTO prediction_journal (prediction_id, report_id, session_date, kind, role, horizon, issued_at, data_cutoff, "
                    "ticker, classification, direction_signal, p_up, p_down, p_range, model_version, data_quality, features, source_contrib, "
                    "news, assumptions, payload_hash) VALUES ('x','r','2026-03-01','premarket','horizon','open_to_5d','t','t','NOIV','NO TRADE',"
                    "'NO TRADE',0.3,0.3,0.4,'hz','ok','{\"rv20\": 0.5}','{}','{}','{}','x')")
    db.conn.execute("INSERT INTO prediction_outcomes (prediction_id, revision, evaluated_at, status, label, option_status) "
                    "VALUES ('x',1,'t','matured','UP','not_applicable')")
    p = next(x for x in it.run(db, rc)["rows"] if x["horizon"] == "open_to_5d")
    assert p["matured"] == p["with_option_data"] + 1                 # counted as matured, never compared without option data


def test_manual_research_rows_are_not_mixed_in(tmp_path):
    db = Database(str(tmp_path / "d.sqlite3"))
    _fill(db, 3, 5, model_knows=True)
    db.conn.execute("INSERT INTO prediction_journal (prediction_id, report_id, session_date, kind, role, horizon, issued_at, data_cutoff, "
                    "ticker, classification, direction_signal, p_up, p_down, p_range, model_version, data_quality, features, source_contrib, "
                    "news, assumptions, payload_hash) VALUES ('m','r','2026-01-05','manual','horizon','open_to_5d','t','t','T0','NO TRADE',"
                    "'NO TRADE',0.3,0.3,0.4,'hz','ok','{\"rv20\": 0.5}','{}','{}','{}','m')")
    db.conn.execute("INSERT INTO prediction_outcomes (prediction_id, revision, evaluated_at, status, label, option_status) "
                    "VALUES ('m',1,'t','matured','UP','not_applicable')")
    d = it.dataset(db)
    assert len(d) == 15 and "m" not in set(d["prediction_id"])      # searches are a separate population
