"""On-demand research: search, timing, identical forecasts to the Top 50, deduplication, journal separation, outcomes.

Synthetic fixtures: these check the software, not markets.
"""
import json
from datetime import date, datetime, time, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ior import instruments as ins
from ior import ondemand, promotion
from ior.api import create_app
from ior.calendar import ET, UTC, session
from ior.db import Database
from ior.features import cutoff_for
from ior.outcomes import joined
from ior.pipeline import Pipeline

D = date(2024, 6, 11)


@pytest.fixture(autouse=True)
def _fresh_fx_cache():
    ondemand.CachedFx._store.clear()
    yield
    ondemand.CachedFx._store.clear()


@pytest.fixture()
def pipe(world, cfg, tmp_path):
    p = Pipeline(cfg, Database(cfg.db_path), world, world, model_dir=str(tmp_path / "models"))
    ins.refresh_catalog(p.db, world, True, as_of=D)
    return p


def _now(minutes_after_cutoff=2, d=D):
    return cutoff_for(d) + timedelta(minutes=minutes_after_cutoff)


def _run(pipe, iid, now, horizon="session_open_to_close", refresh=False, origin="manual_search"):
    r = ondemand.submit(pipe.db, pipe.cfg, iid, origin, horizon, refresh, now=now)
    if r["status"] == "queued":
        ondemand.Researcher(pipe).run(r["request_id"], now)
    return ondemand.status(pipe.db, r["request_id"]), r


def _sym(pipe, exchange_filter=None):
    a = pipe.md.assets(D).data
    a = a[(a["asset_type"] == "common") & a["optionable"]]
    return a.iloc[0]


# ------------------------------------------------------------------ search
def test_search_by_ticker_name_alias_pair_and_london(pipe):
    db = pipe.db
    r = _sym(pipe)
    hits = ins.search(db, r["symbol"])
    assert hits[0]["symbol"] == r["symbol"] and hits[0]["instrument_id"] == f"US:{r['exchange']}:{r['symbol']}"
    word = r["name"].split()[0][:5]
    assert any(h["symbol"] == r["symbol"] for h in ins.search(db, word))                    # partial company name
    assert any(h["symbol"] == r["symbol"] for h in ins.search(db, r["name"].split()[0][:-1] + "x"))  # misspelled
    q = ins.search(db, "QQQQ")
    assert q[0]["symbol"] == "QQQ" and "former ticker" in q[0]["match"]
    fx = ins.search(db, "eurusd")[0]
    assert fx["instrument_id"] == "FX:EURUSD" and fx["instrument_type"] == "forex" and fx["currency"] == "USD"
    uk = ins.search(db, "VOD.L")[0]
    assert uk["instrument_id"] == "UK:LSE:VOD" and uk["supported"] == "unsupported" and uk["currency"] == "GBX"
    assert ins.search(db, "LON:VOD")[0]["instrument_id"] == "UK:LSE:VOD"
    spx = [h for h in ins.search(db, "S&P 500") if h["instrument_type"] == "index"][0]
    assert spx["proxy_symbol"] == "SPY"
    assert ins.normalize("brk-b") == ins.normalize("BRK/B") == "BRK.B"


def test_same_ticker_on_two_exchanges_stays_apart(pipe):
    db = pipe.db
    r = _sym(pipe)
    db.conn.execute("INSERT INTO instruments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (f"UK:LSE:{r['symbol']}", r["symbol"], "Other company plc", "stock", "London Stock Exchange", "GB", "GBX",
                     0, 1, "unsupported", ins.NO_UK, None, "2024-01-01"))
    hits = [h for h in ins.search(db, r["symbol"]) if h["symbol"] == r["symbol"]]
    assert {h["instrument_id"] for h in hits} == {f"US:{r['exchange']}:{r['symbol']}", f"UK:LSE:{r['symbol']}"}
    assert {h["currency"] for h in hits} == {"USD", "GBX"}


def test_market_status_holidays_weekends_and_hours():
    xmas = datetime(2024, 12, 25, 15, tzinfo=UTC)
    assert ins.market_status("stock", "NYSE", xmas).startswith("closed")
    assert ins.market_status("stock", "NYSE", datetime(2024, 6, 11, 15, tzinfo=UTC)).startswith("open")
    assert ins.market_status("stock", "NYSE", datetime(2024, 6, 11, 12, tzinfo=UTC)) == "premarket"
    assert ins.market_status("forex", "", datetime(2024, 6, 15, 15, tzinfo=UTC)).startswith("closed")   # Saturday
    assert ins.market_status("forex", "", datetime(2024, 6, 12, 3, tzinfo=UTC)).startswith("open")
    assert ins.market_status("stock", "London Stock Exchange", datetime(2024, 6, 11, 10, tzinfo=UTC)) == "open"


def test_snapshot_plan_by_time_of_day(cfg):
    cut = cutoff_for(D)
    assert ondemand.snapshot_plan(cut - timedelta(hours=3), cfg)["mode"] == "unavailable"
    e = ondemand.snapshot_plan(cut - timedelta(minutes=20), cfg)
    assert e["mode"] == "early" and e["minutes_before_scheduled_cutoff"] == 20
    s = ondemand.snapshot_plan(cut + timedelta(minutes=10), cfg)
    assert s["mode"] == "scheduled" and s["cutoff"] == cut.isoformat() and not s["after_open"]
    assert ondemand.snapshot_plan(session(D).open_utc + timedelta(hours=1), cfg)["after_open"]
    after = ondemand.snapshot_plan(session(D).close_utc + timedelta(hours=1), cfg)
    assert after["session_date"] == "2024-06-12" and after["mode"] == "unavailable"
    fri = ondemand.snapshot_plan(datetime(2024, 7, 3, 22, tzinfo=UTC), cfg)          # July 4 holiday is skipped
    assert fri["session_date"] == "2024-07-05"


# ------------------------------------------------------------------ same model, same answer
def test_manual_research_matches_the_top50_for_the_same_snapshot(pipe):
    now = _now(4)
    rep = pipe.build_report(D, "premarket", now)
    assert rep["status"] == "complete"
    top = rep["rows"][0]
    st, _ = _run(pipe, f"US:{top['exchange']}:{top['ticker']}", now)
    assert st["status"] == "done", st
    body = ondemand.report(pipe.db, st["research_id"])
    m = body["model"]
    assert m["status"] == "ok" and m["model_version"] == rep["model_version"] and m["data_cutoff"] == rep["data_cutoff"]
    row = m["row"]
    for k in ("prob_up", "prob_down", "prob_range", "direction_signal", "signal", "expected_move_pct", "data_quality"):
        assert row[k] == top[k], k
    assert m["in_training_population"] and m["in_top50"] and m["volatility_rank"] == top["vol_rank"]
    p = row
    assert abs(p["prob_up"] + p["prob_down"] + p["prob_range"] - 1) < 1e-3


def test_name_outside_the_volatility_pool_is_vetoed_not_forced(pipe, cfg):
    cfg.universe.candidate_pool = 5
    now = _now(4)
    pipe.build_report(D, "premarket", now)
    pool = ondemand.load_pool(cfg, D)["names"]
    a = pipe.md.assets(D).data
    outside = [s for s in a[(a["asset_type"] == "common") & a["optionable"]]["symbol"] if s not in pool]
    assert outside
    sym = outside[0]
    exch = a.set_index("symbol").at[sym, "exchange"]
    st, _ = _run(pipe, f"US:{exch}:{sym}", now)
    m = ondemand.report(pipe.db, st["research_id"])["model"]
    if m["status"] == "ok":
        assert not m["in_training_population"] and m["row"]["signal"] == "NO TRADE"
        assert any("training population" in x for x in m["row"]["major_risks"])
    else:
        assert m["status"] == ondemand.INSUFFICIENT            # e.g. fails the liquidity checks


def test_etf_forex_and_london_get_no_invented_forecast(pipe):
    now = _now(4)
    etf, _ = _run(pipe, "US:NYSE:SPY", now)
    b = ondemand.report(pipe.db, etf["research_id"])
    assert b["final"]["classification"] == ondemand.INSUFFICIENT and "prob_up" not in b["final"]
    uk, _ = _run(pipe, "UK:LSE:VOD", now)
    b = ondemand.report(pipe.db, uk["research_id"])
    assert b["final"]["classification"] == ondemand.INSUFFICIENT and "London" in b["summary"]
    fx, _ = _run(pipe, "FX:EURUSD", now)
    b = ondemand.report(pipe.db, fx["research_id"])
    assert b["final"]["classification"] == ondemand.INSUFFICIENT and "currencies" in b["model"]["why"]
    assert pipe.db.conn.execute("SELECT COUNT(*) FROM prediction_journal WHERE kind='manual'").fetchone()[0] == 0


def test_no_forecast_before_the_snapshot_window(pipe):
    r = _sym(pipe)
    st, _ = _run(pipe, f"US:{r['exchange']}:{r['symbol']}", cutoff_for(D) - timedelta(hours=4))
    b = ondemand.report(pipe.db, st["research_id"])
    assert b["model"]["status"] == "not yet available" and b["final"]["classification"] == "NOT YET AVAILABLE"
    assert pipe.db.conn.execute("SELECT COUNT(*) FROM prediction_journal WHERE kind='manual'").fetchone()[0] == 0


def test_early_snapshot_uses_only_data_before_its_own_cutoff(pipe):
    r = _sym(pipe)
    now = cutoff_for(D) - timedelta(minutes=30)
    st, _ = _run(pipe, f"US:{r['exchange']}:{r['symbol']}", now)
    m = ondemand.report(pipe.db, st["research_id"])["model"]
    if m["status"] == "ok":
        assert m["snapshot"] == "early" and datetime.fromisoformat(m["data_cutoff"]) <= now
        j = pipe.db.conn.execute("SELECT cutoff FROM prediction_journal WHERE kind='manual'").fetchone()
        assert datetime.fromisoformat(j[0]) <= now


# ------------------------------------------------------------------ deduplication and journal
def test_duplicate_requests_and_cached_results(pipe):
    r = _sym(pipe)
    iid = f"US:{r['exchange']}:{r['symbol']}"
    now = _now(5)
    a = ondemand.submit(pipe.db, pipe.cfg, iid, now=now)
    b = ondemand.submit(pipe.db, pipe.cfg, iid, now=now)
    assert a["request_id"] == b["request_id"] and b["deduplicated"]
    ondemand.Researcher(pipe).run(a["request_id"], now)
    c = ondemand.submit(pipe.db, pipe.cfg, iid, now=now + timedelta(minutes=3))
    assert c["cached"] and c["request_id"] == a["request_id"]
    pipe.cfg.ondemand.max_requests_per_hour = 1
    with pytest.raises(ondemand.RateLimited):
        ondemand.submit(pipe.db, pipe.cfg, iid, refresh=True, now=now + timedelta(minutes=4))


def test_predictions_are_preserved_and_counted_once(pipe):
    now = _now(5)
    top = pipe.build_report(D, "premarket", now)["rows"][0]
    iid = f"US:{top['exchange']}:{top['ticker']}"
    st1, _ = _run(pipe, iid, now)
    m = ondemand.report(pipe.db, st1["research_id"])["model"]
    assert m["status"] == "ok"
    assert ondemand.report(pipe.db, st1["research_id"])["journal"]["learning_eligible"]
    st2, _ = _run(pipe, iid, now + timedelta(minutes=1), refresh=True)          # same snapshot, same model
    assert st2["research_id"] != st1["research_id"]
    rows = pipe.db.conn.execute("SELECT * FROM prediction_journal WHERE kind='manual' AND role='manual'").fetchall()
    assert len(rows) == 1                                                       # no duplicate observation
    j2 = ondemand.report(pipe.db, st2["research_id"])["journal"]
    assert j2["status"] == "already recorded" and not j2["learning_eligible"]
    with pytest.raises(Exception):
        pipe.db.conn.execute("UPDATE prediction_journal SET p_up=0.9 WHERE kind='manual'")
    with pytest.raises(Exception):
        pipe.db.conn.execute("DELETE FROM research_reports")
    # an after-open request is recorded but not counted
    st3, _ = _run(pipe, iid, session(D).open_utc + timedelta(minutes=40), refresh=True)
    j3 = ondemand.report(pipe.db, st3["research_id"])["journal"]
    assert not j3["learning_eligible"]


def test_manual_rows_stay_out_of_top50_results_and_get_scored(pipe):
    now = _now(4)
    rep = pipe.premarket(D, now)
    n_top = len(joined(pipe.db, "champion"))
    a = pipe.md.assets(D).data
    names = [s for s in a[(a["asset_type"] == "common") & a["optionable"]]["symbol"] if s not in {x["ticker"] for x in rep["rows"]}]
    done = 0
    for s in names[:6]:
        st, _ = _run(pipe, f"US:{a.set_index('symbol').at[s, 'exchange']}:{s}", now)
        done += ondemand.report(pipe.db, st["research_id"])["model"]["status"] == "ok"
    assert done >= 1
    assert len(joined(pipe.db, "champion")) == n_top                           # Top 50 population unchanged
    assert pipe.evaluate_outcomes(session(D).close_utc + timedelta(hours=2))["evaluated"] >= n_top + done
    man = joined(pipe.db, "manual", kind="manual")
    assert len(man) == done and (man["outcome_status"] == "matured").all()
    ls = ondemand.learning_summary(pipe.db)
    assert ls["evaluated"] == done and ls["learning_observations"] == done


def test_manual_population_can_block_but_not_cause_a_promotion(pipe, cfg):
    from ior.model import fit
    import sys, os; sys.path.insert(0, os.path.dirname(__file__)); from test_research_platform import _constructed
    data, feats = _constructed(n_days=60)
    champ, ch = fit("logistic", data, feats), fit("logistic", data, feats[:-1])
    ho = data[data["date"].isin(sorted(data["date"].unique())[-20:])]
    worse = {ch.version: {"n": 500, "sessions": 40, "diff_daily": {"mean": 0.05}}}
    ok = {ch.version: {"n": 500, "sessions": 40, "diff_daily": {"mean": -0.01}}}
    few = {ch.version: {"n": 10, "sessions": 3, "diff_daily": {"mean": 0.5}}}
    d1 = promotion.decide_promotion(champ, [ch], ho, cfg.research, D, {}, worse, cfg.ondemand)[0]
    assert d1["rules"]["manual_not_worse"] is False and not d1["promote"]
    d2 = promotion.decide_promotion(champ, [ch], ho, cfg.research, D, {}, ok, cfg.ondemand)[0]
    assert d2["rules"]["manual_not_worse"] is True
    d3 = promotion.decide_promotion(champ, [ch], ho, cfg.research, D, {}, few, cfg.ondemand)[0]
    assert "manual_not_worse" not in d3["rules"]                               # too little manual data to judge
    base = promotion.decide_promotion(champ, [ch], ho, cfg.research, D, {})[0]
    assert d2["promote"] == base["promote"]                                    # good manual results never add a promotion


# ------------------------------------------------------------------ API and pages
def test_api_queues_only_with_the_site_header_and_pages_render(pipe, cfg):
    c = TestClient(create_app(cfg, pipe.db))
    r = _sym(pipe)
    iid = f"US:{r['exchange']}:{r['symbol']}"
    assert c.post("/api/research", json={"instrument_id": iid}).status_code == 403
    q = c.post("/api/research", json={"instrument_id": iid}, headers={"X-IOR-Request": "1"})
    assert q.status_code == 200 and q.json()["status"] == "queued"
    assert c.post("/api/research", json={"instrument_id": "US:NYSE:NOPE"}, headers={"X-IOR-Request": "1"}).status_code == 404
    assert c.get("/api/instruments", params={"q": "QQQQ"}).json()[0]["symbol"] == "QQQ"
    ondemand.Researcher(pipe).run(q.json()["request_id"], _now(5))
    st = c.get(f"/api/research/requests/{q.json()['request_id']}").json()
    assert st["status"] == "done" and all(p["status"] != "pending" for p in st["progress"])
    for url in ("/research", f"/research/i/{iid}", f"/research/r/{st['research_id']}", "/research/history",
                f"/research/compare?ids={iid}", "/research/i/UK:LSE:VOD"):
        assert c.get(url).status_code == 200, url
    page = c.get(f"/research/r/{st['research_id']}").text
    assert "AI executive summary" in page and "<script>alert" not in page
    assert c.post("/api/watchlist", json={"instrument_id": iid, "on": True}, headers={"X-IOR-Request": "1"}).json()["watchlist"] == [iid]


def test_scheduler_runs_research_between_jobs_and_queues_the_watchlist(pipe, cfg):
    from ior.scheduler import Runner
    r = _sym(pipe)
    iid = f"US:{r['exchange']}:{r['symbol']}"
    ondemand.set_watch(pipe.db, iid, True)
    cut = cutoff_for(D)
    run = Runner(pipe, cfg, clock=lambda: cut)
    assert run.research_tick(cut - timedelta(minutes=5)) is None               # quiet before the premarket build
    pipe.premarket(D, cut + timedelta(minutes=1))
    after = session(D).publish_time(60) + timedelta(minutes=3)
    assert run.research_tick(after) == "research"
    row = pipe.db.conn.execute("SELECT origin, status FROM research_requests WHERE instrument_id=?", (iid,)).fetchone()
    assert tuple(row) == ("watchlist", "done")


def test_forex_cache_serves_only_covered_hours(world):
    from ior.ondemand import CachedFx
    calls = []

    class Spy:
        configured = True

        def fx_bars(self, pairs, start, end):
            calls.append(end)
            return world.fx_bars(pairs, start, end)
    CachedFx._store.clear()
    fx = CachedFx(Spy())
    a, b = datetime(2024, 3, 1, tzinfo=UTC), datetime(2024, 6, 11, 12, tzinfo=UTC)
    full = fx.fx_bars(["EUR/USD"], a, b)
    again = fx.fx_bars(["EUR/USD"], a + timedelta(days=5), b - timedelta(hours=6))
    assert len(calls) == 1 and again.data["ts"].max() <= pd.Timestamp(b - timedelta(hours=6))
    fx.fx_bars(["EUR/USD"], a, b + timedelta(hours=1))                     # beyond the cache: downloads again
    assert len(calls) == 2
    CachedFx._store.clear()
