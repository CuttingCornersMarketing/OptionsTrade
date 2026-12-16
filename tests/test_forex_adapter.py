"""Twelve Data adapter: long ranges are paged in <5,000-bar windows; errors degrade per pair."""
from datetime import datetime, timedelta

import httpx
import pandas as pd
import pytest

from ior.calendar import UTC
from ior.data.forex import MAX_BARS, WINDOW, TwelveDataFx
from ior.provenance import SourceStatus

START = datetime(2021, 1, 4, tzinfo=UTC)
END = datetime(2025, 6, 2, tzinfo=UTC)


def _bars(a: datetime, b: datetime):
    ts = pd.date_range(a, b, freq="1h", inclusive="left")
    ts = ts[ts.dayofweek < 5]
    return [{"datetime": t.strftime("%Y-%m-%d %H:%M:%S"), "open": "1.1", "high": "1.2", "low": "1.0", "close": "1.15"} for t in ts]


def _adapter(monkeypatch, handler):
    monkeypatch.setenv("TWELVEDATA_API_KEY", "test-key")
    return TwelveDataFx(transport=httpx.MockTransport(handler), rate_per_minute=100000, sleep=lambda s: None)


def _parse(req):
    q = req.url.params
    return (q["symbol"], datetime.strptime(q["start_date"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC),
            datetime.strptime(q["end_date"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC))


def test_windows_stay_under_the_bar_cap():
    w = TwelveDataFx.windows(START, END)
    assert w[0][0] == START and w[-1][1] == END
    assert all(b - a <= WINDOW for a, b in w)
    assert all(w[i][1] == w[i + 1][0] for i in range(len(w) - 1))   # contiguous, no gaps
    assert WINDOW.days * 24 < MAX_BARS


def test_long_range_is_paged_and_stitched(monkeypatch):
    seen = []

    def handler(req):
        pair, a, b = _parse(req)
        seen.append((pair, a, b, req.headers.get("authorization")))
        assert "apikey" not in str(req.url)          # key goes in a header, never the URL
        return httpx.Response(200, json={"status": "ok", "values": _bars(a, b)})

    f = _adapter(monkeypatch, handler).fx_bars(["EUR/USD", "USD/JPY"], START, END)
    n_windows = len(TwelveDataFx.windows(START, END))
    assert len(seen) == 2 * n_windows > 2
    assert all(h == "apikey test-key" for *_, h in seen)
    assert f.prov.status == SourceStatus.OK
    eur = f.data[f.data["pair"] == "EUR/USD"]
    assert eur["ts"].is_monotonic_increasing and eur["ts"].is_unique
    assert eur["ts"].min() <= pd.Timestamp(START + timedelta(hours=1)) and eur["ts"].max() <= pd.Timestamp(END)
    assert len(eur) > MAX_BARS                        # more than one request's worth: paging worked


def test_weekend_window_and_rate_limit_are_tolerated(monkeypatch):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        _, a, b = _parse(req)
        if calls["n"] == 1:
            return httpx.Response(200, json={"code": 429, "status": "error", "message": "run out of API credits for the current minute"})
        if calls["n"] == 2:
            return httpx.Response(200, json={"code": 400, "status": "error", "message": "No data is available on the specified dates."})
        return httpx.Response(200, json={"status": "ok", "values": _bars(a, b)})

    f = _adapter(monkeypatch, handler).fx_bars(["EUR/USD"], START, START + timedelta(days=500))
    assert f.prov.status == SourceStatus.OK and len(f.data) > 0


def test_failed_pair_marks_partial(monkeypatch):
    def handler(req):
        pair, a, b = _parse(req)
        if pair == "USD/CAD":
            return httpx.Response(200, json={"code": 401, "status": "error", "message": "invalid api key"})
        return httpx.Response(200, json={"status": "ok", "values": _bars(a, b)})

    f = _adapter(monkeypatch, handler).fx_bars(["EUR/USD", "USD/CAD"], START, START + timedelta(days=30))
    assert f.prov.status == SourceStatus.PARTIAL
    assert f.prov.extra["failed_pairs"] == ["USD/CAD"]
    assert set(f.data["pair"]) == {"EUR/USD"}


def test_capped_window_is_an_error_not_silent_truncation(monkeypatch):
    def handler(req):
        return httpx.Response(200, json={"status": "ok", "values": [{"datetime": "2021-01-04 00:00:00", "open": "1", "high": "1",
                                                                      "low": "1", "close": "1"}] * MAX_BARS})

    f = _adapter(monkeypatch, handler).fx_bars(["EUR/USD"], START, START + timedelta(days=30))
    assert f.prov.status == SourceStatus.UNAVAILABLE and "cap" in f.prov.detail


def test_missing_key_is_unavailable(monkeypatch):
    monkeypatch.delenv("TWELVEDATA_API_KEY", raising=False)
    f = TwelveDataFx().fx_bars(["EUR/USD"], START, END)
    assert f.prov.status == SourceStatus.UNAVAILABLE


def test_http_429_is_waited_out_but_not_forever(monkeypatch):
    def run(limited, days):
        calls, slept = {"n": 0}, []

        def handler(req):
            calls["n"] += 1
            if calls["n"] <= limited:
                return httpx.Response(429)
            _, a, b = _parse(req)
            return httpx.Response(200, json={"status": "ok", "values": _bars(a, b)})

        ad = _adapter(monkeypatch, handler)
        ad.sleep = slept.append
        return ad.fx_bars(["EUR/USD"], START, START + timedelta(days=days)).prov.status, slept.count(61)

    assert run(7, 900) == (SourceStatus.OK, 1)                       # outlasts the 5 short retries, then recovers
    assert run(10 ** 6, 30) == (SourceStatus.UNAVAILABLE, 1)          # live-size download gives up after one wait


def test_dollar_move_needs_every_pair(world, cfg):
    from datetime import date

    from ior.panel import build_panel
    from ior.provenance import Provenance

    md = fx = world
    d = date(2024, 5, 14)

    class MissingEuro:
        def fx_bars(self, pairs, a, b):
            f = fx.fx_bars([p for p in pairs if p != "EUR/USD"], a, b)
            f.prov.status = SourceStatus.PARTIAL
            f.prov.extra["failed_pairs"] = ["EUR/USD"]
            return f

    good = build_panel(md, fx, [d], cfg)
    bad = build_panel(md, MissingEuro(), [d], cfg)
    assert good.fx_status[d] == SourceStatus.OK and good.panel["fx_usd_on"].notna().all()
    assert bad.fx_status[d] != SourceStatus.OK and bad.panel["fx_usd_on"].isna().all()
    assert bad.panel["fx_usdjpy_on"].notna().all()
    assert any("EUR/USD" in w for w in bad.warnings)
