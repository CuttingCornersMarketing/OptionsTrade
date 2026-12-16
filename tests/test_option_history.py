"""Option quote collection, reference-contract scoring, regimes and the auditor (synthetic fixtures: software tests only)."""
import sqlite3
from datetime import date, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ior import option_history as oh
from ior import regimes
from ior.api import create_app
from ior.audit import audit
from ior.calendar import session
from ior.db import Database
from ior.pipeline import Pipeline
from ior.scheduler import Runner

D = date(2024, 6, 11)
S = session(D)


@pytest.fixture()
def pipe(world, cfg, tmp_path):
    p = Pipeline(cfg, Database(cfg.db_path), world, world, model_dir=str(tmp_path / "models"))
    p.premarket(D, S.publish_time(60) - timedelta(minutes=4))
    return p


def rows(p, q, *a):
    return [dict(r) for r in p.db.conn.execute(q, a)]


def test_quotes_are_collected_and_scored_at_ask_then_bid(pipe, cfg):
    t0, t1 = S.open_utc + timedelta(minutes=15), S.close_utc - timedelta(minutes=15)
    a = pipe.collect_options(D, "entry", t0)
    pipe.collect_options(D, "exit", t1)
    assert a["stored"] > 0 and a["contracts"] > 0
    ent = {(r["ticker"], r["opt_right"], r["delta_group"]): r for r in rows(pipe, "SELECT * FROM option_quotes_collected WHERE slot='entry'")}
    ext = {(r["ticker"], r["opt_right"], r["delta_group"]): r for r in rows(pipe, "SELECT * FROM option_quotes_collected WHERE slot='exit'")}
    assert ext and all(ent[k]["contract"] == v["contract"] for k, v in ext.items())        # exit never re-picks
    assert oh.evaluate(pipe.db, cfg, S.close_utc) == {"evaluated": 0, "missing": 0}        # not before the delay
    st = pipe.evaluate_outcomes(S.close_utc + timedelta(hours=1))
    n_pred = rows(pipe, "SELECT COUNT(*) n FROM prediction_journal WHERE role='champion'")[0]["n"]
    assert st["options"]["evaluated"] > 0 and st["options"]["evaluated"] + st["options"]["missing"] == 4 * n_pred
    o = rows(pipe, "SELECT * FROM option_outcomes WHERE status='evaluated'")[0]
    e = next(v for v in ent.values() if v["contract"] == o["contract"])
    x = next(v for v in ext.values() if v["contract"] == o["contract"])
    fee = cfg.options.commission_per_contract
    assert o["return_pct"] == pytest.approx(((x["bid"] - e["ask"]) * 100 - 2 * fee) / (e["ask"] * 100 + fee) * 100)
    assert o["entry_quote_ts"] < o["exit_quote_ts"]
    assert rows(pipe, "SELECT COUNT(*) n FROM prediction_outcomes WHERE option_status='reference_evaluated'")[0]["n"] > 0
    assert oh.evaluate(pipe.db, cfg, S.close_utc + timedelta(hours=2)) == {"evaluated": 0, "missing": 0}   # once only
    with pytest.raises(sqlite3.DatabaseError):
        pipe.db.conn.execute("UPDATE option_outcomes SET return_pct=100")
    s = oh.summary(pipe.db)
    assert s["days_collected"] == 1 and {g["set"] for g in s["groups"]} >= {"all names (baseline)"}


def test_missed_readings_are_counted(pipe, cfg):
    pipe.collect_options(D, "entry", S.open_utc + timedelta(minutes=15))
    st = oh.evaluate(pipe.db, cfg, S.close_utc + timedelta(hours=1))
    assert st["evaluated"] == 0 and st["missing"] > 0
    assert "exit quotes were not collected" in oh.summary(pipe.db)["missing_reasons"]


def test_reference_rule(cfg, world):
    def q(right, delta, bid, ask, dte, strike, ts=S.open_utc + timedelta(minutes=10)):
        return {"contract": f"{right}{strike}{dte}", "right": right, "delta": delta, "bid": bid, "ask": ask, "iv": 0.5, "strike": strike,
                "expiration": D + timedelta(days=dte), "quote_ts": pd.Timestamp(ts), "volume": 1, "open_interest": 1, "feed": "x"}
    ch = pd.DataFrame([q("C", 0.52, 2.0, 2.1, 7, 100), q("C", 0.31, 1.0, 1.1, 7, 105), q("C", 0.50, 1.0, 1.1, 3, 100),
                       q("P", -0.49, 1.0, 2.0, 7, 100),                                       # spread too wide
                       q("P", -0.48, 1.0, 1.1, 10, 100, S.open_utc - timedelta(minutes=20))])   # quoted before the open
    got = {(r["right"], r["group"]): r["row"]["contract"] for r in oh.select_reference(ch, D, cfg)}
    assert got == {("C", "d50"): "C1007", ("C", "d30"): "C1057"}


def test_surface_and_iv_rank(pipe, world, cfg):
    t = rows(pipe, "SELECT ticker FROM prediction_journal LIMIT 1")[0]["ticker"]
    at = S.open_utc + timedelta(minutes=15)
    f = oh.surface(world.option_chain(t, at).data, D, 50.0)
    assert 0.05 < f["atm_iv"] < 5 and f["put_call_oi"] > 0
    assert oh.surface(pd.DataFrame(), D, None)["iv30"] is None
    for i in range(5):
        pipe.db.conn.execute("INSERT INTO option_surface_daily(session_date, slot, captured_at, ticker, iv30, feed) VALUES (?,?,?,?,?,?)",
                             (f"2024-01-0{i + 1}", "exit", "t", "ZZZ", 0.2 + 0.1 * i, "x"))
    assert oh.iv_rank(pipe.db, "ZZZ", "2024-01-05")["rank"] is None                            # too little history
    k = oh.iv_rank(pipe.db, "ZZZ", "2024-01-03", min_days=3)
    assert k["rank"] == pytest.approx(100) and k["percentile"] == 100


def test_scheduler_takes_both_readings_once_and_skips_missed_windows(pipe, cfg):
    def run(t):
        return Runner(pipe, cfg, clock=lambda: t, sleep=lambda s: None)
    a, b = S.open_utc + timedelta(minutes=16), S.close_utc - timedelta(minutes=10)
    assert run(a).run_once() == "option_quotes_entry"
    assert run(a).run_once() is None
    assert run(S.open_utc + timedelta(minutes=50)).option_slot_due(S, S.open_utc + timedelta(minutes=50)) is None
    assert run(b).option_slot_due(S, b) == "exit"
    assert run(b).option_slot_due(S, S.close_utc) is None


def test_regimes_and_auditor(pipe, world, cfg):
    assert regimes.label(0.05, 0.1) == "rising, low vol" and regimes.label(-0.03, 0.3) == "falling, high vol"
    assert regimes.label(None, 0.1) == "unknown"
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(40)]
    b = regimes.breakdown({d: 1.0 + 0.001 * (i % 3) for i, d in enumerate(days)}, {d: "x" if i < 30 else "y" for i, d in enumerate(days)})
    assert b["x"]["status"] == "better than baseline" and b["y"]["status"] == "too few days"
    assert audit(pipe.db) == []
    pipe.evaluate_outcomes(S.close_utc + timedelta(hours=1))
    f = audit(pipe.db)
    assert f and all(x["status"] == "too early to tell" for x in f if x["category"] != "data quality")   # one session proves nothing
    assert "market_regime" in rows(pipe, "SELECT assumptions FROM prediction_journal LIMIT 1")[0]["assumptions"]
    c = TestClient(create_app(cfg, pipe.db))
    assert all(x in c.get("/lab").text for x in ("Market regimes", "Prediction auditor", "reference contracts"))
    assert c.get("/lab/options").status_code == c.get("/lab/audit").status_code == 200
