"""A report states when it was really published, not when its build started."""
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from ior import pipeline as pipeline_mod
from ior.calendar import UTC, session
from ior.db import Database
from ior.notify import ntfy_message, summary_text
from ior.pipeline import Pipeline
from ior.report import late_text, publication_times, times_block, to_html
from ior.scheduler import Runner

D = date(2024, 6, 11)
DUE = session(D).publish_time(60)


def _body(kind="premarket"):
    """A stored report as the build writes it: stamped with the scheduled time before it is published."""
    return {"report_id": f"r-{kind}", "session_date": str(D), "kind": kind, "created_at": DUE.isoformat(), "title": "t",
            "scheduled_publish_at": DUE.astimezone(UTC).isoformat(), "published_at": DUE.astimezone(UTC).isoformat(),
            **times_block(DUE), "late_publication": False, "data_cutoff": DUE.isoformat(), "data_cutoff_et": "x",
            "model_version": "m", "status": "complete", "warnings": [], "rows": [],
            "headline": {"counts": {"CALL": 0, "PUT": 0, "NO TRADE": 0}, "market_summary": "", "forex": {}}}


@pytest.fixture()
def pipe(world, cfg, tmp_path, monkeypatch):
    cfg.research.journal_enabled = False
    p = Pipeline(cfg, Database(cfg.db_path), world, world, model_dir=str(tmp_path / "models"))
    monkeypatch.setattr(p, "build_report", lambda d, kind, now=None: _body(kind))
    p.sent = []
    monkeypatch.setattr(pipeline_mod, "notify", lambda c, r: p.sent.append(json.loads(json.dumps(r))))
    return p


def _run(pipe, *times):
    """The scheduler's build-then-wait path on a clock that gives these times in turn, then stays at the last."""
    t = list(times)
    s = Runner(pipe, pipe.cfg, clock=lambda: t.pop(0) if len(t) > 1 else t[0], sleep=lambda x: None)
    s.wait_and_publish(D)


def test_slow_build_is_shown_as_late_everywhere(pipe):
    _run(pipe, DUE - timedelta(minutes=5), DUE + timedelta(minutes=13, seconds=48))
    shown = pipe.db.published_report(str(D))
    files = json.loads((Path(pipe.cfg.report_dir) / str(D) / "premarket.json").read_text())
    for r in (shown, files, pipe.sent[0]):
        assert r["published_et"].endswith("08:43 AM ET") and r["published_ct"].endswith("07:43 AM CT")
        assert r["late_publication"] and r["minutes_late"] == 13
        assert "13 minutes after the scheduled 8:30 AM ET / 7:30 AM CT" in late_text(r)
    assert "LATE: published 13 minutes" in to_html(shown)
    title, body, priority, tags = ntfy_message(shown)
    assert "07:43 AM CT" in body and "LATE: published 13 minutes" in body and tags == ["warning"]
    assert summary_text(shown).startswith("LATE ")
    assert pipe.db.get_report("r-premarket")["published_et"].endswith("08:30 AM ET")      # the stored record is not edited


def test_on_time_report_is_not_called_late(pipe):
    _run(pipe, DUE - timedelta(minutes=5), DUE - timedelta(seconds=20), DUE + timedelta(milliseconds=150))
    r = pipe.db.published_report(str(D))
    assert r["published_et"].endswith("08:30 AM ET") and not r["late_publication"]
    assert "LATE" not in to_html(r) and "LATE" not in ntfy_message(r)[1] and not summary_text(r).startswith("LATE")


def test_reports_published_before_this_fix_show_their_recorded_time(pipe):
    pipe.db.save_report(_body())
    pipe.db.publish(str(D), "premarket", "r-premarket", "complete", DUE + timedelta(minutes=13))
    r = pipe.db.published_report(str(D))
    assert r["published_et"].endswith("08:43 AM ET") and r["late_publication"]


def test_post_open_update_shows_its_own_time_and_is_not_late(pipe):
    pipe.db.save_report(_body())
    pipe.db.publish(str(D), "premarket", "r-premarket", "complete", DUE + timedelta(minutes=13))
    pipe.post_open(D, session(D).open_utc + timedelta(minutes=20))
    r = pipe.db.published_report(str(D), "post_open")
    assert r["published_et"].endswith("09:50 AM ET") and not r["late_publication"] and late_text(r) == ""
    assert datetime.fromisoformat(r["premarket_published_at"]) == DUE + timedelta(minutes=13)


def test_live_publication_always_uses_the_real_clock(pipe, monkeypatch):
    real = datetime(2026, 12, 24, 13, 43, 48, tzinfo=UTC)
    monkeypatch.setattr(pipeline_mod, "utcnow", lambda: real)
    pipe.cfg.data_mode = "live"
    assert pipe._publish_moment(DUE, real - timedelta(minutes=18)) == real        # a --now argument cannot back-date it


@pytest.mark.parametrize("sec, late, n", [(59, False, 0), (60, True, 1), (7200, True, 120)])
def test_late_threshold(sec, late, n):
    t = publication_times(_body(), DUE + timedelta(seconds=sec))
    assert (t["late_publication"], t["minutes_late"]) == (late, n)
