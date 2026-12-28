"""Scheduler: computes the overnight job plan for the next session and runs due jobs.

Plan for the session S that follows `now` (weekends/holidays included):
  post_close_ingest  prior session close + post_close_delay (ingest completed bars, train/check model)
  refresh            every refresh_interval minutes until the build (forex, premarket, earnings, news)
  build_premarket    at the data cutoff (publish - 5 min)
  publish_premarket  exactly publish_minutes_before_open before S's scheduled open (08:30 ET normally)
  option quotes      open + 15 minutes and close - 15 minutes (see option_history.py)
  post_open          optional, open + N minutes
  retrain            weekly, while the market is closed (default Saturday 9:00 ET onward, through Sunday)
  research           on-demand requests and the watchlist, whenever nothing scheduled is due (not in the 15 minutes
                     before the premarket build); the instrument catalog is refreshed daily
Jobs are idempotent (jobs table) and publication is unique per (session, kind).
"""
from __future__ import annotations

import logging
import time as _time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Callable, List, Optional

from .calendar import ET, UTC, next_session_after, prev_trading_day, session
from .config import Settings
from .db import DuplicatePublication, JobAlreadyRunning
from .features import cutoff_for

log = logging.getLogger(__name__)


@dataclass
class PlannedJob:
    name: str
    session_date: date
    at: datetime


def plan(now: datetime, cfg: Settings) -> List[PlannedJob]:
    s = next_session_after(now)
    prev = session(prev_trading_day(s.day))
    sc = cfg.schedule
    jobs = [PlannedJob("post_close_ingest", s.day, prev.close_utc + timedelta(minutes=sc.post_close_delay_minutes))]
    t = jobs[0].at + timedelta(minutes=sc.refresh_interval_minutes)
    cut = cutoff_for(s.day, sc.publish_minutes_before_open)
    while t < cut:
        jobs.append(PlannedJob("refresh", s.day, t))
        t += timedelta(minutes=sc.refresh_interval_minutes)
    jobs.append(PlannedJob("publish_premarket", s.day, s.publish_time(sc.publish_minutes_before_open).astimezone(UTC)))
    if sc.post_open_update:
        jobs.append(PlannedJob("post_open", s.day, s.open_utc + timedelta(minutes=sc.post_open_update_minutes_after_open)))
    return jobs


class Runner:
    def __init__(self, pipeline, cfg: Settings, clock: Callable[[], datetime], sleep: Callable[[float], None] = _time.sleep):
        self.p, self.cfg, self.clock, self.sleep = pipeline, cfg, clock, sleep

    def run_once(self) -> Optional[str]:
        """Run whatever is due now for the upcoming (or current-day) session; return the action taken."""
        now = self.clock()
        # If today is a session and we are between publish time and the post-open slot, handle today.
        today = now.astimezone(ET).date()
        candidates = []
        try:
            s_today = session(today)
            candidates.append(s_today)
        except ValueError:
            pass
        for s in candidates:
            pub_at = s.publish_time(self.cfg.schedule.publish_minutes_before_open)
            if pub_at <= now < s.close_utc:
                if not self.p.db.publication(str(s.day), "premarket"):
                    # Late start: publish immediately, clearly timestamped by created_at (never back-dated content).
                    return self._publish(s.day, now)
                slot = self.option_slot_due(s, now)
                if slot:
                    try:
                        self.p.collect_options(s.day, slot, now)
                        return f"option_quotes_{slot}"
                    except JobAlreadyRunning:
                        pass
                    except Exception:
                        log.exception("option quote collection (%s) failed", slot)
                        return f"option_quotes_{slot}_failed"
                po = s.open_utc + timedelta(minutes=self.cfg.schedule.post_open_update_minutes_after_open)
                if self.cfg.schedule.post_open_update and now >= po and not self.p.db.publication(str(s.day), "post_open"):
                    try:
                        self.p.post_open(s.day, now)
                        return "post_open"
                    except DuplicatePublication:
                        return None
                return None
        if self.retrain_due(now):
            nxt = next_session_after(now).day
            try:
                self.p.retrain(nxt, now)
                return "retrain"
            except JobAlreadyRunning:
                pass
            except Exception:
                log.exception("weekly retrain failed; keeping the previous model")
                return "retrain_failed"
        if self.cfg.research.evaluate_outcomes:
            d = self.outcomes_due(now)
            if d is not None:
                try:
                    self.p.db.acquire_job("evaluate_outcomes", str(d))
                    st = self.p.evaluate_outcomes(now)
                    self.p.db.checkpoint_job("evaluate_outcomes", str(d), st)
                    self.p.db.finish_job("evaluate_outcomes", str(d), True)
                    log.info("evaluated outcomes through %s: %s", d, st)
                    return "evaluate_outcomes"
                except JobAlreadyRunning:
                    pass
                except Exception as e:
                    log.exception("outcome evaluation failed")
                    self.p.db.finish_job("evaluate_outcomes", str(d), False, f"{type(e).__name__}: {e}")
                    return "evaluate_outcomes_failed"
        for j in plan(now, self.cfg):
            if j.at > now:
                continue
            if j.name in ("post_close_ingest", "refresh"):
                try:
                    self.p.post_close_ingest(j.session_date, now)
                except JobAlreadyRunning:
                    pass
        return None

    def option_slot_due(self, s, now: datetime) -> Optional[str]:
        """Which option reading is due: entry shortly after the open, exit shortly before the close. A missed window
        is not made up later, because a later quote would not be the price at the rule's time."""
        h, o = self.cfg.option_history, self.cfg.options
        if not h.enabled:
            return None
        a = s.open_utc + timedelta(minutes=o.entry_minutes_after_open)
        windows = {"entry": (a, a + timedelta(minutes=h.entry_window_minutes)),
                   "exit": (s.close_utc - timedelta(minutes=o.exit_minutes_before_close), s.close_utc - timedelta(minutes=1))}
        for slot, (lo, hi) in windows.items():
            if lo <= now < hi:
                row = self.p.db.job_status(f"option_quotes_{slot}", str(s.day))
                if row is None or (row["status"] == "failed" and row["attempt"] < 3):
                    return slot
        return None

    def outcomes_due(self, now: datetime) -> Optional[date]:
        """The latest session whose close (+delay) has passed and whose outcomes were not yet evaluated."""
        delay = timedelta(minutes=self.cfg.research.outcome_delay_minutes_after_close)
        d = now.astimezone(ET).date()
        for _ in range(7):
            try:
                s = session(d)
            except ValueError:
                d -= timedelta(days=1)
                continue
            if s.close_utc + delay <= now:
                row = self.p.db.job_status("evaluate_outcomes", str(d))
                if row is None:
                    return d
                if row["status"] == "failed" and row["attempt"] < 3 and row["finished_at"] and \
                        now - datetime.fromisoformat(row["finished_at"]) >= timedelta(hours=1):
                    return d
                return None
            d -= timedelta(days=1)
        return None

    def retrain_due(self, now: datetime) -> bool:
        """True on the retrain weekend window when no model is validated through the last completed session."""
        sc = self.cfg.schedule
        if not sc.retrain_enabled:
            return False
        et = now.astimezone(ET)
        wd = et.weekday()
        if wd < 5 or wd < sc.retrain_weekday or (wd == sc.retrain_weekday and et.hour < sc.retrain_hour_et):
            return False
        nxt = next_session_after(now).day
        if cutoff_for(nxt, sc.publish_minutes_before_open) - now < timedelta(hours=sc.retrain_min_hours_before_cutoff):
            return False
        row = self.p.db.job_status("retrain", str(nxt))
        if row is not None:
            if row["status"] == "done" or (row["status"] == "failed" and row["attempt"] >= 3):
                return False            # done, or gave up after 3 attempts (previous model stays in use)
            if row["status"] == "failed" and row["finished_at"] and \
                    now - datetime.fromisoformat(row["finished_at"]) < timedelta(hours=1):
                return False            # back off an hour between attempts
        from .pipeline import model_data_end
        m = self.p.store.champion_for(nxt)
        if m is None:
            return True
        return str(model_data_end(m)) < str(prev_trading_day(nxt))

    def _publish(self, d: date, now: datetime) -> str:
        try:
            self.p.premarket(d, now)
            return "publish_premarket"
        except (DuplicatePublication, JobAlreadyRunning):
            return "skip_duplicate"

    def wait_and_publish(self, d: date) -> str:
        """Build at the cutoff, then sleep until exactly the publication minute and publish."""
        s = session(d)
        pub_at = s.publish_time(self.cfg.schedule.publish_minutes_before_open)
        report = self.p.premarket(d, self.clock(), publish=False)
        while (delta := (pub_at - self.clock()).total_seconds()) > 0:
            self.sleep(min(delta, 30))
        self.p.publish(report, self.clock())
        return "published"

    def research_tick(self, now: Optional[datetime] = None) -> Optional[str]:
        """Run one queued research request (or queue the watchlist). Never during the run-up to the premarket build."""
        from . import instruments, ondemand
        oc = self.cfg.ondemand
        if not oc.enabled:
            return None
        now = now or self.clock()
        s = next_session_after(now)
        cut = cutoff_for(s.day, self.cfg.schedule.publish_minutes_before_open)
        pub = s.publish_time(self.cfg.schedule.publish_minutes_before_open)
        if cut - timedelta(minutes=oc.quiet_minutes_before_cutoff) <= now < pub + timedelta(minutes=2):
            return None
        db = self.p.db
        age = instruments.catalog_age_hours(db)
        if age is None or age > 24:
            try:
                n = instruments.refresh_catalog(db, self.p.md, getattr(self.p.fx, "configured", True))
                log.info("instrument catalog refreshed: %s", n)
            except Exception:
                log.exception("instrument catalog refresh failed")
        today = now.astimezone(ET).date()
        try:
            st = session(today)
        except ValueError:
            st = None
        if st is not None and db.publication(str(today), "premarket") and now < st.open_utc:
            for iid in ondemand.watchlist(db):          # researched from the same snapshot as the Top 50
                seen = db.conn.execute("SELECT 1 FROM research_requests WHERE instrument_id=? AND origin='watchlist' AND requested_at>=?",
                                       (iid, cut_today(today, self.cfg).isoformat())).fetchone()
                if not seen:
                    try:
                        ondemand.submit(db, self.cfg, iid, origin="watchlist", horizon="all", now=now)
                    except Exception as e:
                        log.warning("watchlist item %s not queued: %s", iid, e)
        rid = ondemand.next_queued(db, now)
        if rid is None:
            return None
        try:
            ondemand.Researcher(self.p).run(rid, now)
            return "research"
        except Exception:
            return "research_failed"

    def has_queued_research(self) -> bool:
        try:
            return self.p.db.conn.execute("SELECT 1 FROM research_requests WHERE status='queued' LIMIT 1").fetchone() is not None
        except Exception:
            return False

    def recover(self) -> int:
        """At startup: a premarket build still marked as running belongs to a scheduler that has stopped. Were a manual
        run in fact still building, the one-publication-per-session rule still prevents a second report."""
        n = self.p.db.release_interrupted("premarket")
        if n:
            log.warning("a premarket build was interrupted by a restart; it will run again now")
        return n

    def forever(self, poll_seconds: int = 30) -> None:  # pragma: no cover - long-running loop
        self.recover()
        while True:
            now = self.clock()
            s = next_session_after(now)
            cut = cutoff_for(s.day, self.cfg.schedule.publish_minutes_before_open)
            pub = s.publish_time(self.cfg.schedule.publish_minutes_before_open)
            try:
                if cut <= now < pub and not self.p.db.publication(str(s.day), "premarket"):
                    log.info("building premarket report for %s", s.day)
                    self.wait_and_publish(s.day)
                elif self.run_once() is None:
                    self.research_tick(now)
            except Exception:
                log.exception("scheduler iteration failed; will retry")
            waited = 0
            while waited < poll_seconds:            # a new research request starts within about 3 seconds
                self.sleep(3)
                waited += 3
                if self.has_queued_research():
                    break


def cut_today(d: date, cfg: Settings) -> datetime:
    return cutoff_for(d, cfg.schedule.publish_minutes_before_open)
