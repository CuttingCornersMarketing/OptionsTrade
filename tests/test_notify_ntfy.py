import json

import pytest

from ior import notify as nt
from ior.safety import TradingCapabilityBlocked, check_request


def _row(t, sig, pu, pd_, cand=None):
    return {"ticker": t, "signal": sig, "prob_up": pu, "prob_down": pd_, "expected_move_pct": 2.5,
            "options": {"decision": "PROVISIONAL" if cand else "n/a", "reason": "no directional signal", "candidate": cand}}


def _report(rows, warnings=(), status="complete", kind="premarket"):
    counts = {k: sum(1 for r in rows if r["signal"] == k) for k in ("CALL", "PUT", "NO TRADE")}
    return {"kind": kind, "session_date": "2026-12-14", "status": status, "published_et": "08:30 AM ET",
            "published_ct": "07:30 AM CT", "warnings": list(warnings), "rows": rows,
            "headline": {"counts": counts, "market_summary": "SPY premarket +0.10%"}}


CAND = {"structure": "long_call", "legs": [{"contract": "ABC261218C00050000", "side": 1}], "entry_debit": 1.2,
        "max_loss": 121.3, "expected_pnl": 18.0, "actionable": False}


def test_message_lists_signals_with_options():
    rep = _report([_row("ABC", "CALL", 0.55, 0.1, CAND), _row("XYZ", "NO TRADE", 0.3, 0.3)])
    title, body, prio, tags = nt.ntfy_message(rep)
    assert title == "Premarket 2026-12-14: 1 CALL, 0 PUT, 1 NO TRADE"
    assert "CALL ABC: P 55%" in body and "+ABC261218C00050000" in body and "provisional" in body
    assert "Research only" in body and prio == 4


def test_message_without_signals_shows_closest_names_and_warnings():
    rows = [_row(t, "NO TRADE", p, 0.2) for t, p in [("A", 0.31), ("B", 0.39), ("C", 0.35)]]
    title, body, prio, _ = nt.ntfy_message(_report(rows, warnings=["Only 27 names passed"]))
    assert "No signals. Closest to a signal:" in body
    assert body.index("B: P up 39%") < body.index("C: P up 35%") < body.index("A: P up 31%")
    assert "Only 27 names passed" in body and prio == 4
    _, _, prio2, _ = nt.ntfy_message(_report(rows))
    assert prio2 == 3


def test_message_trimmed_to_ntfy_limit():
    rows = [_row(f"T{i:03d}", "PUT", 0.1, 0.6, CAND) for i in range(200)]
    _, body, _, _ = nt.ntfy_message(_report(rows))
    assert len(body.encode()) <= nt.NTFY_MAX_BYTES and body.endswith("(see the full report in the viewer)")


def test_target_parsing():
    assert nt.ntfy_target("https://ntfy.sh/ior-abc123") == ("https://ntfy.sh/", "ior-abc123")
    for bad in ["http://ntfy.sh/x", "https://ntfy.sh/", "https://ntfy.sh/a/b", "ntfy.sh/x"]:
        with pytest.raises(ValueError):
            nt.ntfy_target(bad)


def test_notify_posts_json_only_to_configured_server(monkeypatch):
    sent = {}

    class FakeHttp:
        def post_notification(self, url, payload, configured_url):
            check_request("POST", url, notification_url=configured_url)
            sent.update(url=url, payload=payload)
            return 200

    monkeypatch.setattr(nt, "ReadOnlyHttp", FakeHttp)
    monkeypatch.setenv("IOR_NTFY_TOPIC_URL", "https://ntfy.sh/ior-secret-topic")
    monkeypatch.setenv("IOR_NTFY_CLICK_URL", "https://viewer.example/")

    class Cfg:
        notify_channel = "ntfy"
        report_dir = "."

    nt.notify(Cfg(), _report([_row("ABC", "CALL", 0.55, 0.1, CAND)]))
    assert sent["url"] == "https://ntfy.sh/"
    assert sent["payload"]["topic"] == "ior-secret-topic" and sent["payload"]["click"] == "https://viewer.example/"
    assert "ALPACA" not in json.dumps(sent["payload"])
    # any other POST target is still refused
    with pytest.raises(TradingCapabilityBlocked):
        check_request("POST", "https://ntfy.sh/other", notification_url="https://ntfy.sh/")


def test_notify_failure_never_raises(monkeypatch, caplog):
    class Boom:
        def post_notification(self, *a, **k):
            raise ConnectionError("down")

    monkeypatch.setattr(nt, "ReadOnlyHttp", Boom)
    monkeypatch.setenv("IOR_NTFY_TOPIC_URL", "https://ntfy.sh/ior-secret-topic")

    class Cfg:
        notify_channel = "ntfy"
        report_dir = "."

    nt.notify(Cfg(), _report([]))
    assert "ntfy notification failed: ConnectionError" in caplog.text
    assert "ior-secret-topic" not in caplog.text
