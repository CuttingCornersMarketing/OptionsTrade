"""A scheduler restart around the premarket build never costs the day's report, sends it twice or rebuilds it."""
from datetime import timedelta

import pytest
from test_publication_time import D, DUE, _body, pipe  # noqa: F401  (pipe is a fixture)

from ior.calendar import session
from ior.db import Database, DuplicatePublication, JobAlreadyRunning
from ior.pipeline import Pipeline
from ior.scheduler import Runner


def _restarted(p, world, monkeypatch, build=None):
    """A new process: fresh pipeline and database connection on the same files."""
    q = Pipeline(p.cfg, Database(p.cfg.db_path), world, world, model_dir=str(p.store.root))
    q.built = []

    def b(d, kind, now=None):
        q.built.append(d)
        return {**_body(kind), "report_id": "rebuilt"}
    monkeypatch.setattr(q, "build_report", build or b)
    return q


def _runner(p, at):
    r = Runner(p, p.cfg, clock=lambda: at, sleep=lambda x: None)
    r.recover()
    return r


def test_restart_after_the_build_sends_the_finished_report_late(pipe, world, monkeypatch):
    pipe.premarket(D, DUE - timedelta(minutes=5), publish=False)
    q = _restarted(pipe, world, monkeypatch)
    r = _runner(q, DUE + timedelta(minutes=12, seconds=5))
    assert r.run_once() == "publish_premarket"
    rep = q.db.published_report(str(D))
    assert rep["report_id"] == "r-premarket" and q.built == []            # the same report, not one built later
    assert rep["late_publication"] and rep["minutes_late"] == 12
    assert len(pipe.sent) == 1 and pipe.sent[0]["minutes_late"] == 12     # one alert, marked late
    assert r.run_once() != "publish_premarket" and len(pipe.sent) == 1    # and never a second one
    with pytest.raises(DuplicatePublication):
        q.premarket(D, DUE + timedelta(minutes=13))


def test_later_updates_run_after_a_recovered_report(pipe, world, monkeypatch):
    pipe.premarket(D, DUE - timedelta(minutes=5), publish=False)
    q = _restarted(pipe, world, monkeypatch)
    q.cfg.option_history.enabled = False
    at = session(D).open_utc + timedelta(minutes=30)
    r = _runner(q, at)
    assert [r.run_once(), r.run_once()] == ["publish_premarket", "post_open"]


def test_restart_before_the_publish_time_still_publishes_on_time(pipe, world, monkeypatch):
    pipe.premarket(D, DUE - timedelta(minutes=5), publish=False)
    q = _restarted(pipe, world, monkeypatch)
    t = [DUE - timedelta(minutes=2), DUE - timedelta(seconds=10), DUE]
    Runner(q, q.cfg, clock=lambda: t.pop(0) if len(t) > 1 else t[0], sleep=lambda x: None).wait_and_publish(D)
    rep = q.db.published_report(str(D))
    assert rep["report_id"] == "r-premarket" and not rep["late_publication"] and q.built == []


@pytest.mark.parametrize("minutes", [-3, 4])
def test_restart_during_the_build_builds_again_at_once(pipe, world, monkeypatch, minutes):
    pipe.db.acquire_job("premarket", str(D))                              # the process died while building
    q = _restarted(pipe, world, monkeypatch)
    with pytest.raises(JobAlreadyRunning):
        q.premarket(D, DUE)                                               # without recovery the lock lasts two hours
    r = _runner(q, DUE + timedelta(minutes=minutes))
    if minutes < 0:
        q.premarket(D, DUE - timedelta(minutes=3), publish=False)
    else:
        assert r.run_once() == "publish_premarket"
        assert q.db.published_report(str(D))["minutes_late"] == 4
    assert q.built == [D]


def test_restart_between_saving_and_publishing_a_late_report(pipe, world, monkeypatch):
    pipe.db.acquire_job("premarket", str(D))
    pipe.db.save_report(_body())
    pipe.db.checkpoint_job("premarket", str(D), {"report_id": "r-premarket"})
    q = _restarted(pipe, world, monkeypatch)
    _runner(q, DUE + timedelta(minutes=20)).run_once()
    assert q.db.published_report(str(D))["report_id"] == "r-premarket" and q.built == []
    assert q.db.job_status("premarket", str(D))["status"] == "done"


def test_recovery_touches_only_an_interrupted_premarket_build(pipe):
    pipe.db.acquire_job("retrain", str(D))
    pipe.premarket(D, DUE)
    before = [tuple(x) for x in pipe.db.conn.execute("SELECT * FROM jobs ORDER BY job_name")]
    assert Runner(pipe, pipe.cfg, clock=lambda: DUE).recover() == 0
    assert [tuple(x) for x in pipe.db.conn.execute("SELECT * FROM jobs ORDER BY job_name")] == before


def test_recovered_report_is_journaled(world, cfg, tmp_path, monkeypatch):
    """After a restart the model inputs held in memory are gone; the forecasts themselves must still be journaled."""
    p = Pipeline(cfg, Database(cfg.db_path), world, world, model_dir=str(tmp_path / "models"))
    rep = p.premarket(D, DUE - timedelta(minutes=4), publish=False)
    q = Pipeline(cfg, Database(cfg.db_path), world, world, model_dir=str(tmp_path / "models"))
    _runner(q, DUE + timedelta(minutes=12)).run_once()
    n = q.db.conn.execute("SELECT COUNT(*) FROM prediction_journal WHERE report_id=? AND role='champion'", (rep["report_id"],)).fetchone()[0]
    assert n == len(rep["rows"]) > 0
