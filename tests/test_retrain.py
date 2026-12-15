"""Weekly retrain: due only in the weekend window, runs once, keeps the old model on failure, backs off,
and reports warn when the model in use is stale."""
from datetime import date, datetime, timedelta

import pytest

import ior.pipeline as pl
from ior.calendar import ET, UTC
from ior.db import Database
from ior.pipeline import Pipeline
from ior.scheduler import Runner

SAT = date(2024, 6, 15)          # next session Mon 2024-06-17, last completed session Fri 2024-06-14


def et(d, h, m=0):
    return datetime(d.year, d.month, d.day, h, m, tzinfo=ET).astimezone(UTC)


@pytest.fixture()
def pipe(world, cfg, tmp_path):
    return Pipeline(cfg, Database(cfg.db_path), world, world, model_dir=str(tmp_path / "models"))


def runner(pipe, cfg, now):
    return Runner(pipe, cfg, clock=lambda: now, sleep=lambda s: None)


def test_window(pipe, cfg):
    assert not runner(pipe, cfg, et(date(2024, 6, 12), 10)).retrain_due(et(date(2024, 6, 12), 10))   # Wednesday
    assert not runner(pipe, cfg, et(SAT, 8)).retrain_due(et(SAT, 8))                                  # before 9:00 ET
    assert runner(pipe, cfg, et(SAT, 10)).retrain_due(et(SAT, 10))
    assert runner(pipe, cfg, et(SAT + timedelta(days=1), 7)).retrain_due(et(SAT + timedelta(days=1), 7))   # Sunday catch-up
    late_sun = et(SAT + timedelta(days=1), 22)                       # 10.4h before Monday's 8:25 cutoff
    assert runner(pipe, cfg, late_sun).retrain_due(late_sun)
    cfg.schedule.retrain_min_hours_before_cutoff = 12                 # now too close: must not start
    assert not runner(pipe, cfg, late_sun).retrain_due(late_sun)
    cfg.schedule.retrain_enabled = False
    assert not runner(pipe, cfg, et(SAT, 10)).retrain_due(et(SAT, 10))


def test_runs_once_and_model_is_used(pipe, cfg):
    now = et(SAT, 10)
    r = runner(pipe, cfg, now)
    assert r.run_once() == "retrain"
    m = pipe.store.champion_for(date(2024, 6, 17))              # no champion existed -> bootstrap promotion
    assert m.metrics["data_end"] == "2024-06-14"                # data through Friday, nothing later
    assert m.metrics["val_end"] < "2024-05-20"                  # the last 20 sessions are a locked holdout
    assert [e["event"] for e in pipe.store.events()] == ["registered_challenger", "promoted"]
    assert not r.retrain_due(now) and r.run_once() != "retrain"


def test_failure_keeps_old_model_backs_off_and_gives_up(pipe, cfg, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("provider down")
    monkeypatch.setattr(pl, "train_model", boom)
    t0 = et(SAT, 10)
    assert runner(pipe, cfg, t0).run_once() == "retrain_failed"
    row = pipe.db.job_status("retrain", "2024-06-17")
    assert row["status"] == "failed" and "provider down" in row["error"]
    assert not runner(pipe, cfg, t0).retrain_due(t0 + timedelta(minutes=30))     # backing off
    for i in (2, 3):
        t = t0 + timedelta(hours=2 * i)
        # finished_at is the real clock; pretend the last failure was long ago
        pipe.db.conn.execute("UPDATE jobs SET finished_at=? WHERE job_name='retrain'", ((t - timedelta(hours=2)).isoformat(),))
        assert runner(pipe, cfg, t).run_once() == "retrain_failed"
    pipe.db.conn.execute("UPDATE jobs SET finished_at=? WHERE job_name='retrain'", ((t0 - timedelta(days=1)).isoformat(),))
    assert pipe.db.job_status("retrain", "2024-06-17")["attempt"] == 3
    assert not runner(pipe, cfg, t0 + timedelta(hours=10)).retrain_due(t0 + timedelta(hours=10))   # gave up


def test_stale_model_warning(pipe, cfg):
    cfg.schedule.stale_model_warn_days = 0
    d = date(2024, 6, 11)
    rep = pipe.premarket(d, et(d, 8, 26), publish=False)
    assert rep["model_validated_through"] < str(d)
    assert any(w.startswith("Model is stale") for w in rep["warnings"])
