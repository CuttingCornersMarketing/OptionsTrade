from datetime import date, datetime, timedelta

import httpx

from ior.calendar import UTC, session
from ior.db import Database
from ior.notify import ntfy_message
from ior.pipeline import Pipeline
from ior.provenance import Provenance, SourceStatus, explain_unavailable
from ior.safety import ReadOnlyHttp


def _prov(source, detail):
    return Provenance(source, "x", "y", None, datetime.now(tz=UTC), SourceStatus.UNAVAILABLE, detail)


def test_explanations_name_the_fix():
    m = explain_unavailable(_prov("alpaca", "HTTP 401 from paper-api.alpaca.markets/v2/assets"), "the stock list")
    assert "Alpaca rejected the API keys (HTTP 401 Unauthorized) while loading the stock list" in m
    assert "ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY" in m and "restart the scheduler" in m
    assert "HTTP 403 Forbidden" in explain_unavailable(_prov("alpaca", "HTTP 403 from data.alpaca.markets/v2/stocks/bars"), "bars")
    assert "No Twelve Data API keys are set" in explain_unavailable(_prov("twelvedata", "no API key"), "forex data")
    assert "rate-limited" in explain_unavailable(_prov("alpaca", "HTTP 429 from x"), "bars")
    assert explain_unavailable(_prov("alpaca", "x unavailable after retries"), "news").startswith("news unavailable from Alpaca")


def test_rejected_alpaca_keys_give_a_clear_incomplete_report(monkeypatch, world, cfg, tmp_path):
    monkeypatch.setenv("ALPACA_API_KEY_ID", "old-key")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "old-secret")
    from ior.data.alpaca import AlpacaData
    http = ReadOnlyHttp(transport=httpx.MockTransport(lambda r: httpx.Response(401)), max_retries=1, sleep=lambda s: None)
    md = AlpacaData(http=http)
    pipe = Pipeline(cfg, Database(cfg.db_path), md, world, model_dir=str(tmp_path / "models"))
    d = date(2024, 6, 14)
    rep = pipe.premarket(d, session(d).publish_time(60) - timedelta(minutes=4))
    assert rep["status"] == "incomplete" and rep["rows"] == []
    crit = [w for w in rep["warnings"] if w.startswith("CRITICAL: Alpaca rejected the API keys (HTTP 401 Unauthorized)")]
    assert len(crit) == 1
    assert not any("KeyError" in w for w in rep["warnings"])
    assert "old-key" not in str(rep) and "old-secret" not in str(rep)
    title, body, prio, tags = ntfy_message(rep)
    assert title.startswith("INCOMPLETE Premarket") and "Alpaca rejected the API keys" in body and prio == 4
