"""A session must give the same training rows whenever it is built (same evening or days later)."""
from datetime import date, datetime, timedelta

import pandas as pd

import ior.data.alpaca as al
from ior.calendar import UTC, session
from ior.data.base import Fetched
from ior.pipeline import short_days
from ior.provenance import Provenance, SourceStatus


def _client(monkeypatch, now):
    c = al.AlpacaData.__new__(al.AlpacaData)
    c.options_feed = "indicative"
    calls = []

    def chain(sym, as_of):
        calls.append(sym)
        df = pd.DataFrame({"bid": [1.0], "ask": [1.5], "delta": [0.5], "open_interest": [10]})
        return Fetched(df, Provenance("alpaca", "option_chain", "indicative", None, now))
    c.option_chain = chain
    monkeypatch.setattr(al, "utcnow", lambda: now)
    return c, calls


def test_closed_session_is_never_checked_with_after_hours_quotes(monkeypatch):
    d = date(2026, 12, 16)
    evening = session(d).close_utc + timedelta(hours=3)          # same calendar day in New York, market closed
    c, calls = _client(monkeypatch, evening)
    same_evening = c.option_liquidity(["AAA", "BBB"], d).data
    c2, calls2 = _client(monkeypatch, evening + timedelta(days=3))
    later = c2.option_liquidity(["AAA", "BBB"], d).data
    assert not calls and not calls2
    assert list(same_evening["status"]) == list(later["status"]) == ["no_history", "no_history"]


def test_upcoming_session_still_uses_live_quotes(monkeypatch):
    d = date(2026, 12, 16)
    c, calls = _client(monkeypatch, session(d).open_utc - timedelta(hours=1))   # premarket report
    out = c.option_liquidity(["AAA"], d).data
    assert calls == ["AAA"] and out["status"].iloc[0] == "ok"


def test_short_days_flags_partial_sessions_only():
    days = pd.date_range("2026-11-02", periods=15, freq="B").date
    counts = pd.Series([150] * 14 + [39], index=days)
    assert short_days(counts) == [days[-1]]
    ramp = pd.Series([100, 102, 105, 110, 120, 130, 135, 140, 145, 150, 150, 149, 150, 148, 150], index=days)
    assert short_days(ramp) == []                                  # gradual changes are real, not partial downloads
