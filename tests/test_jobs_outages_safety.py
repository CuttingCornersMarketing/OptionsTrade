"""Duplicate jobs, provider outages, incomplete reports and the research-only guarantees."""
import ast
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd
import pytest

from ior.calendar import ET, UTC, session
from ior.db import Database, DuplicatePublication, JobAlreadyRunning
from ior.pipeline import Pipeline
from ior.provenance import SourceStatus
from ior.safety import AUDIT_LOG, ProviderUnavailable, ReadOnlyHttp, TradingCapabilityBlocked, check_request

SRC = Path(__file__).resolve().parents[1] / "src" / "ior"
D = date(2024, 6, 12)   # news outage day in the test world
D2 = date(2024, 6, 11)


# ------------------------------------------------------------------ duplicate jobs
def test_job_lock_and_resume(tmp_path):
    db = Database(str(tmp_path / "j.sqlite3"))
    assert db.acquire_job("premarket", "2024-06-11") == {}
    with pytest.raises(JobAlreadyRunning):
        db.acquire_job("premarket", "2024-06-11")
    db.checkpoint_job("premarket", "2024-06-11", {"stage": "features"})
    db.finish_job("premarket", "2024-06-11", False, "boom")
    assert db.acquire_job("premarket", "2024-06-11") == {"stage": "features"}   # failed job resumes from checkpoint
    db.finish_job("premarket", "2024-06-11", True)
    assert db.acquire_job("premarket", "2024-06-11")["done"] is True


def test_publication_unique(tmp_path):
    db = Database(str(tmp_path / "p.sqlite3"))
    db.publish("2024-06-11", "premarket", "r1", "complete")
    with pytest.raises(DuplicatePublication):
        db.publish("2024-06-11", "premarket", "r2", "complete")
    db.publish("2024-06-11", "post_open", "r3", "complete")   # a different kind is fine


@pytest.fixture()
def pipe(world, cfg, tmp_path):
    return Pipeline(cfg, Database(cfg.db_path), world, world, model_dir=str(tmp_path / "models"))


def test_end_to_end_premarket_post_open_and_duplicates(pipe):
    s = session(D2)
    now = s.publish_time(60) - timedelta(minutes=4)
    AUDIT_LOG.clear()
    rep = pipe.premarket(D2, now)
    assert rep["status"] == "complete" and 0 < len(rep["rows"]) <= 20
    for r in rep["rows"]:
        assert r["signal"] in ("CALL", "PUT", "NO TRADE") and r["reason"]
        assert abs(r["prob_up"] + r["prob_down"] + r["prob_range"] - 1) < 1e-3
        for k in ("vol_rank", "ticker", "company", "index_tags", "expected_move_pct", "strategy_signals", "news",
                  "options", "quote_status", "major_risks"):
            assert k in r
        if r["signal"] in ("CALL", "PUT"):
            assert r["options"]["decision"] in ("PROVISIONAL", "TRADE")
            assert r["options"]["decision"] != "TRADE"   # 08:25 quotes are never fresh enough to act on
    assert rep["published_et"].endswith("08:30 AM ET") and rep["published_ct"].endswith("07:30 AM CT")
    with pytest.raises(DuplicatePublication):
        pipe.premarket(D2, now)
    post = pipe.post_open(D2, s.open_utc + timedelta(minutes=20))
    assert post["premarket_report_id"] == rep["report_id"]
    pre_again = pipe.db.published_report(str(D2), "premarket")
    assert [r["prob_up"] for r in pre_again["rows"]] == [r["prob_up"] for r in rep["rows"]]   # original preserved
    assert [r["prob_up"] for r in post["rows"]] == [r["prob_up"] for r in rep["rows"]]       # forecast frozen
    directional = [r for r in post["rows"] if r["direction_signal"] in ("CALL", "PUT")]
    assert all("opening_range" in r and r["opening_range"]["veto"] is False for r in directional)   # report-only default
    assert all(pd.Timestamp(r["opening_range"]["event_ts"]) <= s.open_utc + timedelta(minutes=20)
               for r in directional if r["opening_range"].get("event_ts"))                        # no look-ahead
    assert not [a for a in AUDIT_LOG if a.method != "GET"]     # no non-GET request was ever attempted


# ------------------------------------------------------------------ outages
def test_news_outage_is_distinct_from_no_news(pipe):
    rep = pipe.premarket(D, session(D).publish_time(60) - timedelta(minutes=4))
    assert {r["news"]["status"] for r in rep["rows"]} == {"news feed unavailable"}
    assert any("News feed unavailable" in w for w in rep["warnings"])
    assert all(r["data_quality"] != "ok" for r in rep["rows"])


def test_bars_outage_gives_incomplete_report_without_carrying_forward(world, pipe):
    pipe.premarket(D2, session(D2).publish_time(60) - timedelta(minutes=4))     # yesterday's picks exist
    d3 = date(2024, 6, 14)
    world.outage_days.setdefault("daily_bars", set()).add(date(2024, 6, 13))
    try:
        rep = pipe.premarket(d3, session(d3).publish_time(60) - timedelta(minutes=4))
    finally:
        world.outage_days["daily_bars"].discard(date(2024, 6, 13))
    assert rep["status"] == "incomplete" and rep["rows"] == []
    assert any("NOT carried forward" in w for w in rep["warnings"])


def test_http_retries_then_reports_unavailable():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(503)

    http = ReadOnlyHttp(transport=httpx.MockTransport(handler), max_retries=3, sleep=lambda s: None)
    with pytest.raises(ProviderUnavailable):
        http.get("https://data.alpaca.markets/v2/stocks/bars", {"symbols": "AAA"})
    assert calls["n"] == 4


def test_alpaca_adapter_outage_status(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY_ID", "k")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "s")
    from ior.data.alpaca import AlpacaData
    http = ReadOnlyHttp(transport=httpx.MockTransport(lambda r: httpx.Response(503)), max_retries=1, sleep=lambda s: None)
    md = AlpacaData(http=http)
    f = md.daily_bars(["AAA"], date(2024, 1, 2), date(2024, 1, 5))
    assert f.prov.status == SourceStatus.UNAVAILABLE
    n = md.news(["AAA"], datetime(2024, 1, 2, tzinfo=UTC), datetime(2024, 1, 3, tzinfo=UTC))
    assert n.prov.status == SourceStatus.UNAVAILABLE and n.data == []


def test_alpaca_adapter_parses_bars_and_only_uses_get(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY_ID", "k")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "s")
    from ior.data.alpaca import AlpacaData
    seen = []

    def handler(req):
        seen.append((req.method, req.url.host, req.url.path))
        return httpx.Response(200, json={"bars": {"AAA": [{"t": "2024-01-02T05:00:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100}]},
                                         "next_page_token": None})

    md = AlpacaData(http=ReadOnlyHttp(transport=httpx.MockTransport(handler), sleep=lambda s: None))
    f = md.daily_bars(["AAA"], date(2024, 1, 2), date(2024, 1, 2))
    assert f.data.iloc[0]["date"] == date(2024, 1, 2) and f.prov.feed == "iex"
    assert seen == [("GET", "data.alpaca.markets", "/v2/stocks/bars")]


# ------------------------------------------------------------------ research-only guarantees
@pytest.mark.parametrize("method,url", [
    ("POST", "https://api.alpaca.markets/v2/orders"),
    ("POST", "https://paper-api.alpaca.markets/v2/orders"),
    ("GET", "https://api.alpaca.markets/v2/orders"),
    ("GET", "https://api.alpaca.markets/v2/positions"),
    ("GET", "https://api.alpaca.markets/v2/account"),
    ("DELETE", "https://api.alpaca.markets/v2/orders/abc"),
    ("PATCH", "https://paper-api.alpaca.markets/v2/orders/abc"),
    ("GET", "https://broker-api.alpaca.markets/v1/accounts"),
    ("POST", "https://data.alpaca.markets/v2/stocks/bars"),
    ("GET", "https://data.alpaca.markets/v2/orders"),
    ("GET", "https://evil.example.com/v2/stocks/bars"),
])
def test_trading_requests_blocked(method, url):
    with pytest.raises(TradingCapabilityBlocked):
        check_request(method, url)


def test_reference_reads_allowed():
    check_request("GET", "https://api.alpaca.markets/v2/assets")
    check_request("GET", "https://api.alpaca.markets/v2/options/contracts")
    check_request("GET", "https://data.alpaca.markets/v1beta1/options/snapshots/AAA")


def test_no_order_code_in_source():
    pat = re.compile(r"submit_order|replace_order|cancel_order|close_position|alpaca\.trading|TradingClient|\.post\(.*orders", re.I)
    for f in SRC.rglob("*.py"):
        if f.name == "safety.py":
            continue
        assert not pat.search(f.read_text()), f
    # the only network client is ReadOnlyHttp; nothing else imports httpx/requests/urllib.request
    for f in SRC.rglob("*.py"):
        tree = ast.parse(f.read_text())
        mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
               {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        if f.name != "safety.py":
            assert not mods & {"httpx", "requests", "urllib.request", "aiohttp", "http.client"}, f


def test_api_is_get_only(cfg, tmp_path):
    from ior.api import create_app
    app = create_app(cfg, Database(str(tmp_path / "a.sqlite3")))
    from ior.api import POST_ROUTES
    writes = {r.path for r in app.routes if hasattr(r, "methods") and set(r.methods) - {"GET", "HEAD"}}
    assert writes == POST_ROUTES == {"/api/research", "/api/watchlist"}      # research queue and watchlist only
    methods = {m for r in app.routes if hasattr(r, "methods") for m in r.methods}
    assert methods <= {"GET", "HEAD", "POST"}
    assert not any(re.search(r"order|position|account|trade|exercise", p, re.I) for p in writes)
