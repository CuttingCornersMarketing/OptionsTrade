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

import ior.pipeline as pl
from ior import attribution, journal, outcomes, promotion
from ior.api import create_app
from ior.calendar import ET, UTC, session
from ior.config import ResearchConfig
from ior.data.base import Fetched
from ior.db import Database
from ior.metrics import summarize
from ior.model import assign_members, fit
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


# ------------------------------------------------------------------ source-weighted challenger
def test_members_follow_weights():
    srcs = {"a": ["x"], "b": ["y"], "c": ["z"], "d": ["w"]}
    g = assign_members(srcs, {"a": 1.0, "b": 0.3, "c": 0.0, "d": 0.01}, 10)
    n = {s: sum(s in m for m in g) for s in srcs}
    assert n == {"a": 10, "b": 3, "c": 0, "d": 1}             # zero removes; any positive weight keeps one member
    assert g == assign_members(srcs, {"a": 1.0, "b": 0.3, "c": 0.0, "d": 0.01}, 10)
    with pytest.raises(ValueError):
        assign_members({"a": ["x"]}, {"a": 0.0}, 10)


@pytest.mark.parametrize("kind", ["logistic", "tree"])
def test_source_weights_really_change_the_forecast(kind, tmp_path):
    data, feats = _constructed(n_days=200)
    plain = fit(kind, data, feats)
    w = {s: 1.0 for s in all_sources()}
    low = fit(kind, data, feats, source_weights={**w, "momentum": 0.2}, n_members=5)
    off = fit(kind, data, feats, source_weights={**w, "momentum": 0.0}, n_members=5)
    push = {}
    for name, m in (("plain", plain), ("low", low), ("off", off)):
        p = m.predict_proba(data)
        assert p.shape == (len(data), 3) and np.allclose(p.sum(axis=1), 1)
        push[name] = np.mean([abs(c["momentum"]) for c in m.source_contributions(data.head(300), sources_for(feats))])
    assert push["off"] == 0.0
    assert 0 < push["low"] < 0.5 * push["plain"]
    assert len({plain.version, low.version, off.version}) == 3
    low.save(str(tmp_path / "m.pkl"))
    assert np.allclose(type(low).load(str(tmp_path / "m.pkl")).predict_proba(data), low.predict_proba(data))


def test_influence_becomes_weights_and_constant_sources_are_not_judged():
    data, feats = _constructed()
    data["earn_today"] = data["earn_prev_amc"] = 0.0
    early = data["date"] < date(2022, 11, 1)                      # a feed that starts late in the history
    data.loc[early, ["news_score", "news_abs", "news_count"]] = 0.0
    rc = ResearchConfig(attribution_folds=4, attribution_min_train_sessions=180, attribution_bootstrap=400)
    r = attribution.run_ablation(data, feats, rc)
    assert r["sources"]["earnings_calendar"]["verdict"] == "not_measurable"
    assert r["sources"]["news"]["verdict"] == "not_measurable" and 0 < r["sources"]["news"]["days_with_data"] < 180
    json.dumps(r, allow_nan=False)
    w = attribution.source_weights(r)
    assert w["momentum"] == 1.0 and w["earnings_calendar"] == w["news"] == 0.1
    for s, v in w.items():
        if s != "momentum":
            assert v == 0.0 if r["sources"][s]["verdict"] == "hurts" else 0.1 <= v < 0.6
    r["sources"]["news"]["verdict"] = "hurts"
    assert attribution.source_weights(r)["news"] == 0.0


def test_attribution_uses_the_published_models_type(cfg):
    data, feats = _constructed(n_days=60)
    tree = fit("tree", data, feats)
    assert pl.attribution_kind(cfg, tree) == "tree" and pl.attribution_kind(cfg, None) == "logistic"
    cfg.research.attribution_model = "logistic"
    assert pl.attribution_kind(cfg, tree) == "logistic"


def test_retrain_registers_a_weighted_challenger(pipe, cfg):
    cfg.research.attribution_min_train_sessions, cfg.research.attribution_bootstrap = 80, 200
    cfg.research.weighted_members = 4
    champ = pipe.champion_or_bootstrap(date(2024, 6, 10))
    cp = pipe.retrain(date(2024, 6, 17))
    regs = [json.loads(e["detail"]) for e in pipe.store.events() if e["event"] == "registered_challenger"]
    w = next(d for d in regs if d["sources"] == "weighted")
    assert w["weights"] and w["attribution_run"]
    assert cp["champion"] == champ.version                       # registered, not published
    ms = [m for m in pipe.store.challengers_for(date(2024, 6, 17)) if m.source_weights]
    assert len(ms) == 1 and attribution.latest_runs(pipe.db)[0]["results"]["model_kind"] == champ.kind


def test_every_challenger_of_one_retrain_runs_in_shadow(pipe):
    data, feats = _constructed(n_days=60)
    champ = fit("logistic", data, feats)
    pipe.store.save(champ)
    pipe.store.add_event(champ.version, "baseline_champion", "1900-01-01", {})
    want = set()
    for n in range(1, 6):                                          # all sources, pruned, weighted, expanded, combined
        m = fit("logistic", data, feats[:-n])
        pipe.store.save(m)
        pipe.store.add_event(m.version, "registered_challenger", "2020-01-01", {})
        want.add(m.version)
    assert len(want) == 5
    assert {m.version for m in pipe.store.challengers_for(date(2030, 1, 1))} == want


def test_retrain_registers_one_challenger_with_every_measurable_candidate(pipe, cfg, monkeypatch):
    from ior.technical import CANDIDATES
    cfg.research.attribution_min_train_sessions, cfg.research.attribution_bootstrap = 80, 200
    cfg.research.weighted_challenger = cfg.research.horizons_enabled = False
    monkeypatch.setattr(pipe, "_admission", lambda *a: None)       # it does not depend on any group passing alone
    champ = pipe.champion_or_bootstrap(date(2024, 6, 10))
    cp = pipe.retrain(date(2024, 6, 17))
    regs = {json.loads(e["detail"])["sources"]: e for e in pipe.store.events() if e["event"] == "registered_challenger"}
    info = json.loads(regs["combined"]["detail"])
    m = pipe.store.load(regs["combined"]["version"])
    assert {"ta_momentum", "ta_trend"} <= set(info["added"])
    assert "prior_session_intraday" not in info["added"]           # switched off here, so there is no history to learn from
    extra = {c for s in info["added"] for c in CANDIDATES[s]}
    assert set(m.features) - set(pipe.store.load(regs["all"]["version"]).features) == extra
    assert cp["champion"] == champ.version and m.version in cp["challengers"]      # shadow only, not published
    cfg.research.combined_challenger = False
    cp2 = pipe.retrain(date(2024, 6, 24))
    assert all("combined" not in pipe.store.load(v).metrics.get("note", "") for v in cp2["challengers"])


# ------------------------------------------------------------------ training history reuse
def _spy(monkeypatch):
    calls = []
    real = pl.build_panel
    monkeypatch.setattr(pl, "build_panel", lambda md, fx, days, cfg, **k: (calls.append(list(days)), real(md, fx, days, cfg, **k))[1])
    return calls


def test_history_is_reused_and_matches_a_full_build(world, cfg, monkeypatch):
    calls = _spy(monkeypatch)
    a, b = date(2024, 6, 10), date(2024, 6, 17)
    _, w1, i1 = pl.load_or_build_training_data(world, world, cfg, a)
    data, w2, i2 = pl.load_or_build_training_data(world, world, cfg, b)
    assert i1["mode"] == "full" and i2["mode"] == "incremental"
    assert calls[1] == w2["all"][-8:]                             # 5 new sessions + 3 rebuilt for the check
    full, _ = pl.build_training_data(world, world, cfg, b)
    assert not data.duplicated(["date", "symbol"]).any() and set(data["date"]) == set(full["date"])
    # Names tied on volatility score at the cutoff can swap between any two builds, so membership is not exactly equal.
    agr = pl.overlap_agreement(data, full, pl.all_feature_columns(["ict", "fvg", "ifvg", "ema_stack", "tema", "fractals"]))
    assert agr["names"] > 0.995 and agr["labels"] == 1.0 and agr["worst"] > 0.99


def test_history_is_rebuilt_when_it_cannot_be_trusted(world, cfg, monkeypatch):
    a, b = date(2024, 6, 10), date(2024, 6, 17)
    pl.load_or_build_training_data(world, world, cfg, a)
    path = next((pl.Path(cfg.db_path).parent / "datasets").glob("*.gz"))
    good = pd.read_pickle(path, compression="gzip")

    def outcome(**change):
        for p in path.parent.glob("*.gz"):
            p.unlink()
        pd.to_pickle({**good, **change}, path, compression="gzip")
        return pl.load_or_build_training_data(world, world, cfg, b)[2]

    wrong = good["data"].copy()
    wrong["ret_5d"] = wrong["ret_5d"] * 1.5                       # saved values that no longer match the source
    assert "no longer match" in outcome(data=wrong)["reason"]
    assert "changed" in outcome(fingerprint="")["reason"]
    assert "days old" in outcome(full_built_at="2020-01-01T00:00:00+00:00")["reason"]
    last = session(date.fromisoformat(good["windows"]["all"][-1]))
    info = outcome(built_at=str(last.close_utc - timedelta(hours=1)))   # saved before its last session closed
    assert info["mode"] == "incremental" and info["built_sessions"] == 9
    cfg.labels.min_abs_return = 0.01
    assert "changed" in outcome()["reason"]


def test_unfinished_session_is_never_labelled(world, cfg, monkeypatch):
    s = session(date(2024, 6, 14))
    assert pl.research_asof(s.close_utc - timedelta(hours=1)) == date(2024, 6, 14)     # today not usable yet
    assert pl.research_asof(s.close_utc + timedelta(hours=1)) == date(2024, 6, 17)
    assert pl.research_asof(datetime(2024, 6, 15, 12, tzinfo=UTC)) == date(2024, 6, 17)
    monkeypatch.setattr(pl, "utcnow", lambda: s.close_utc - timedelta(hours=1))
    with pytest.raises(ValueError, match="has not closed"):
        pl.build_training_data(world, world, cfg, date(2024, 6, 17))


def test_short_runs_fetch_the_full_news_history_that_scoring_uses(world, cfg, monkeypatch):
    starts = []
    real = type(world).news
    monkeypatch.setattr(type(world), "news", lambda self, syms, a, b: (starts.append(a), real(self, syms, a, b))[1])
    d = date(2024, 6, 11)
    pl.build_panel(world, world, [d], cfg)
    assert starts[0] <= pl.cutoff_for(d) - timedelta(days=7)
