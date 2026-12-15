"""Journal, outcome evaluation, source attribution, champion/challenger and the Research Lab.

These run on synthetic fixtures: they test that the software records, evaluates and decides correctly. They are
not evidence about markets.
"""
import json
import sqlite3
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ior import attribution, journal, outcomes, promotion
from ior.api import create_app
from ior.calendar import ET, UTC, session
from ior.config import ResearchConfig
from ior.data.base import Fetched
from ior.db import Database
from ior.metrics import summarize
from ior.model import fit
from ior.pipeline import Pipeline
from ior.safety import AUDIT_LOG
from ior.scheduler import Runner
from ior.sources import all_sources, sources_for

D2 = date(2024, 6, 11)


@pytest.fixture()
def pipe(world, cfg, tmp_path):
    return Pipeline(cfg, Database(cfg.db_path), world, world, model_dir=str(tmp_path / "models"))


@pytest.fixture()
def published(pipe):
    s = session(D2)
    rep = pipe.premarket(D2, s.publish_time(60) - timedelta(minutes=4))
    return rep


# ------------------------------------------------------------------ journal
def test_journal_records_every_row_with_inputs_and_is_append_only(pipe, published):
    db = pipe.db
    j = journal.load(db, "champion")
    assert len(j) == len(published["rows"]) > 0
    assert set(j["classification"]) <= {"CALL", "PUT", "NO TRADE"}          # NO TRADE rows are journaled too
    assert (j["horizon"] == "session_open_to_close").all()
    assert (j["issued_at"] >= j["data_cutoff"]).all()                          # written after the cutoff, at publish
    f0 = json.loads(j.iloc[0]["features"])
    model = pipe.store.champion_for(D2)
    assert set(model.features) <= set(f0)                                       # exactly what the model saw
    sc = json.loads(j.iloc[0]["source_contrib"])
    assert set(sc) <= set(sources_for(model.features)) and sc
    with pytest.raises(sqlite3.DatabaseError):
        db.conn.execute("UPDATE prediction_journal SET classification='CALL'")
    with pytest.raises(sqlite3.DatabaseError):
        db.conn.execute("DELETE FROM prediction_journal")
    pid = j.iloc[0]["prediction_id"]
    cid = journal.add_correction(db, pid, "test correction", {"field": "x"})
    assert cid > 0 and journal.load(db, "champion").iloc[0]["payload_hash"] == j.iloc[0]["payload_hash"]
    with pytest.raises(sqlite3.DatabaseError):
        db.conn.execute("DELETE FROM journal_corrections")
    fun = db.conn.execute("SELECT stage, passed FROM candidate_funnel WHERE ticker != '_UNIVERSE_'").fetchall()
    assert sum(1 for r in fun if r["passed"]) == len(published["rows"]) and len(fun) >= len(published["rows"])


# ------------------------------------------------------------------ outcomes
def test_outcomes_wait_for_the_close_then_match_the_training_label(pipe, published, world, cfg):
    s = session(D2)
    st = outcomes.evaluate(pipe.db, world, cfg, now=s.close_utc - timedelta(minutes=5))
    assert st["evaluated"] == 0 and st["skipped_not_closed"] > 0
    st = outcomes.evaluate(pipe.db, world, cfg, now=s.close_utc + timedelta(hours=2))
    assert st["evaluated"] == len(published["rows"])
    df = outcomes.joined(pipe.db, "champion")
    truth = world.truth(list(df["ticker"]), D2, D2).set_index("symbol")
    from ior.labels import apply_rule
    for r in df.itertuples():
        t = truth.loc[r.ticker]
        expect = apply_rule([t["oc_ret"]], [t["vwap_frac_above"]], [t["vwap_frac_below"]],
                            cfg.labels.min_abs_return, cfg.labels.min_vwap_side_fraction)[0]
        assert r.label == expect
        if r.classification == "NO TRADE":
            assert pd.isna(r.direction_hit) and r.abstain_correct == (1 if r.label == "RANGE" else 0)
    assert set(df["option_status"]) <= {"not_evaluable", "no_contract"}       # never invented from model prices
    # nothing pending twice; a forced re-evaluation is a new revision, the first is kept
    assert outcomes.evaluate(pipe.db, world, cfg, now=s.close_utc + timedelta(hours=3))["evaluated"] == 0
    outcomes.evaluate(pipe.db, world, cfg, now=s.close_utc + timedelta(hours=3), reevaluate=True)
    revs = pipe.db.conn.execute("SELECT DISTINCT revision FROM prediction_outcomes").fetchall()
    assert sorted(r[0] for r in revs) == [1, 2]


def test_missing_outcome_data_is_counted_not_dropped(pipe, published, world, cfg, monkeypatch):
    s = session(D2)
    first = published["rows"][0]["ticker"]
    orig = world.intraday_bars

    def drop_one(symbols, day, a, b):
        f = orig(symbols, day, a, b)
        return Fetched(f.data[f.data["symbol"] != first], f.prov)

    monkeypatch.setattr(world, "intraday_bars", drop_one)
    outcomes.evaluate(pipe.db, world, cfg, now=s.close_utc + timedelta(hours=2))
    m = summarize(outcomes.joined(pipe.db, "champion"))
    assert m["outcomes"]["missing"] == 1 and m["outcomes"]["matured"] == len(published["rows"]) - 1
    row = outcomes.joined(pipe.db, "champion").set_index("ticker").loc[first]
    assert row["outcome_status"] == "missing" and "no regular-session bars" in row["missing_reason"]


def test_metrics_refuse_to_pool_horizons(pipe, published):
    df = outcomes.joined(pipe.db, "champion")
    df.loc[df.index[0], "horizon"] = "next_5_days"
    with pytest.raises(ValueError):
        summarize(df)


# ------------------------------------------------------------------ attribution
def _constructed(n_days=360, per_day=40, seed=1):
    rng = np.random.default_rng(seed)
    feats = [c for cols in all_sources().values() for c in cols]
    days = [date(2022, 1, 3) + timedelta(days=i) for i in range(n_days)]
    rows = []
    for d in days:
        mkt = rng.normal()
        for _ in range(per_day):
            x = {f: rng.normal() for f in feats}
            z = 1.2 * x["ret_5d"] + 0.3 * mkt + rng.normal()
            rows.append({"date": d, "label": "UP" if z > 0.8 else "DOWN" if z < -0.8 else "RANGE",
                         "rv20": 0.4, "oc_ret": z * 0.01, **x})
    return pd.DataFrame(rows), feats


def test_purged_folds_keep_an_embargo_and_never_overlap():
    days = [date(2023, 1, 1) + timedelta(days=i) for i in range(100)]
    folds = attribution.purged_folds(days, 4, 40, embargo=2)
    tested = []
    for tr, te in folds:
        assert days.index(te[0]) - days.index(tr[-1]) >= 3      # at least 2 days skipped between train and test
        assert max(tr) < min(te)
        tested += te
    assert len(tested) == len(set(tested))


def test_attribution_finds_the_informative_source_and_gives_noise_little_influence(tmp_path):
    data, feats = _constructed()
    rc = ResearchConfig(attribution_folds=4, attribution_min_train_sessions=180, attribution_bootstrap=400)
    db = Database(str(tmp_path / "a.sqlite3"))
    r = attribution.run_ablation(data, feats, rc, db=db, synthetic=True)
    assert r["summary"]["helps"] == ["momentum"]
    assert r["sources"]["momentum"]["influence"] == 1.0
    assert all(v["influence"] < 0.6 for k, v in r["sources"].items() if k != "momentum")
    assert r["synthetic"] is True and r["run_id"]
    again = attribution.run_ablation(data, feats, rc, db=db, synthetic=True)   # identical config + data: not re-run
    assert again["reused_run"] == r["run_id"]
    assert attribution.pruned_sources(r) == r["summary"]["hurts"]
    assert set(attribution.pruned_sources(r, prune_no_evidence=True)) == set(r["summary"]["no_evidence"]) | set(r["summary"]["hurts"])


# ------------------------------------------------------------------ promotion
def _models(data, feats):
    tr = data[data["date"] < date(2022, 10, 1)]
    good = fit("logistic", tr, ["ret_5d", "mkt_gap"])
    bad = fit("logistic", tr, ["fx_usd_on"])
    for m in (good, bad):
        m.min_prob, m.min_margin = 0.4, 0.05
        m.metrics["data_end"] = "2022-09-30"
    return good, bad


def test_promotion_rules(tmp_path):
    data, feats = _constructed()
    good, bad = _models(data, feats)
    ho = data[data["date"] >= date(2022, 11, 1)]
    rc = ResearchConfig(require_shadow_sessions=0, min_holdout_rows=500, min_holdout_days=15, attribution_bootstrap=300)
    d = promotion.decide_promotion(bad, [good], ho, rc, date(2022, 12, 30))[0]
    assert d["promote"] and d["rules"]["significantly_better"]
    d = promotion.decide_promotion(good, [bad], ho, rc, date(2022, 12, 30))[0]
    assert not d["promote"]
    # a challenger that wins by almost never signalling is refused
    lazy = fit("logistic", data[data["date"] < date(2022, 10, 1)], ["ret_5d", "mkt_gap"])
    lazy.min_prob, lazy.min_margin, lazy.metrics["data_end"] = 0.99, 0.9, "2022-09-30"
    d = promotion.decide_promotion(bad, [lazy], ho, rc, date(2022, 12, 30))[0]
    assert not d["rules"]["coverage_ok"] or promotion.holdout_scores(bad, ho)["coverage"] == 0
    # shadow evidence required by default
    rc2 = ResearchConfig(min_holdout_rows=500, min_holdout_days=15, attribution_bootstrap=300)
    d = promotion.decide_promotion(bad, [good], ho, rc2, date(2022, 12, 30), shadow={})[0]
    assert not d["promote"] and d["rules"]["shadow_sessions_ok"] is False
    d = promotion.decide_promotion(bad, [good], ho, rc2, date(2022, 12, 30),
                                   shadow={good.version: {"sessions": 5, "diff_daily": {"mean": -0.01}}})[0]
    assert d["promote"]


def test_registry_baseline_challengers_promotion_and_rollback(pipe, tmp_path):
    data, feats = _constructed()
    good, bad = _models(data, feats)
    st = pipe.store
    st.save(bad)
    assert st.ensure_baseline(date(2023, 1, 3)) == bad.version
    st.save(good)
    st.add_event(good.version, "registered_challenger", "2022-12-31", {})
    assert st.champion_for(date(2023, 1, 3)).version == bad.version          # a new model is NOT used automatically
    assert [m.version for m in st.challengers_for(date(2023, 1, 3))] == [good.version]
    st.add_event(good.version, "promoted", "2023-01-03", {})
    assert st.champion_for(date(2023, 1, 2)).version == bad.version          # promotion takes effect from its session
    assert st.champion_for(date(2023, 1, 3)).version == good.version
    assert st.challengers_for(date(2023, 1, 3)) == []
    assert st.rollback(date(2023, 1, 4), "test") == bad.version
    assert st.champion_for(date(2023, 1, 4)).version == bad.version
    assert [e["event"] for e in st.events()] == ["baseline_champion", "registered_challenger", "promoted", "rolled_back"]
    with pytest.raises(sqlite3.DatabaseError):
        pipe.db.conn.execute("DELETE FROM model_events")


def test_shadow_challenger_is_journaled_but_not_published(pipe, world):
    data, feats = _constructed()
    champ = pipe.champion_or_bootstrap(D2)
    m = fit("logistic", data[data["date"] < date(2022, 10, 1)], champ.features[:10])
    m.metrics["data_end"] = "2024-06-07"
    pipe.store.save(m)
    pipe.store.add_event(m.version, "registered_challenger", "2024-06-08", {})
    rep = pipe.premarket(D2, session(D2).publish_time(60) - timedelta(minutes=4))
    assert rep["model_version"] == champ.version
    j = journal.load(pipe.db)
    assert set(j["role"]) == {"champion", "challenger"}
    assert (j[j["role"] == "challenger"]["model_version"] == m.version).all()
    assert len(j[j["role"] == "challenger"]) == len(rep["rows"])


# ------------------------------------------------------------------ scheduler + viewer
def test_scheduler_evaluates_outcomes_once_after_the_close(pipe, published, cfg):
    s = session(D2)
    after = s.close_utc + timedelta(minutes=cfg.research.outcome_delay_minutes_after_close + 1)
    r = Runner(pipe, cfg, clock=lambda: after, sleep=lambda x: None)
    assert r.outcomes_due(s.close_utc + timedelta(minutes=10)) is None or r.outcomes_due(s.close_utc + timedelta(minutes=10)) < D2
    assert r.outcomes_due(after) == D2
    assert r.run_once() == "evaluate_outcomes"
    assert r.outcomes_due(after) is None
    assert pipe.db.conn.execute("SELECT COUNT(*) FROM prediction_outcomes").fetchone()[0] == len(published["rows"])


def test_research_lab_page_and_json(pipe, published, world, cfg):
    outcomes.evaluate(pipe.db, world, cfg, now=session(D2).close_utc + timedelta(hours=2))
    c = TestClient(create_app(cfg, pipe.db))
    r = c.get("/lab")
    assert r.status_code == 200
    for txt in ("AI Research Lab", "Which research sources help", "Forward performance", "Champion and challengers",
                "Prediction history", "Missed opportunities", "Candidate funnel", "Not built yet"):
        assert txt in r.text
    js = c.get("/lab/journal").json()
    assert len(js) == len(published["rows"]) and "features" not in js[0]
    assert c.get("/lab/overview").json()["predictions_journaled"] == len(published["rows"])
    assert c.post("/lab").status_code in (404, 405)                            # read-only
    assert not [a for a in AUDIT_LOG if a.method != "GET" and a.allowed]       # refused attempts by safety tests are fine
