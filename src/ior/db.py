"""SQLite storage: migrations, idempotent job locks, duplicate-proof publications."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from .provenance import Provenance, utcnow

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


class DuplicatePublication(Exception):
    pass


class JobAlreadyRunning(Exception):
    pass


class Database:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL" if path != ":memory:" else "PRAGMA journal_mode=MEMORY")
        self.migrate()

    # ------------------------------------------------------------------ migrations
    def migrate(self, migrations_dir: Path = MIGRATIONS_DIR) -> List[str]:
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        applied = {r[0] for r in self.conn.execute("SELECT name FROM schema_migrations")}
        done = []
        for f in sorted(migrations_dir.glob("*.sql")):
            if f.name in applied:
                continue
            with self.tx():
                self._exec_script(f.read_text())
                self.conn.execute(
                    "INSERT INTO schema_migrations(name, applied_at) VALUES (?, ?)", (f.name, utcnow().isoformat())
                )
            done.append(f.name)
        return done

    def _exec_script(self, script: str) -> None:
        """Run a migration statement by statement inside the caller's transaction. Statements are split with
        sqlite3.complete_statement so trigger bodies (BEGIN ... ; END) stay whole."""
        import re
        no_comments = re.sub(r"--[^\n]*", "", script)
        buf = ""
        for part in no_comments.split(";"):
            buf += part + ";"
            if sqlite3.complete_statement(buf):
                if buf.strip(" \n\t;"):
                    self.conn.execute(buf)
                buf = ""
        if buf.strip(" \n\t;"):
            self.conn.execute(buf)

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    # ------------------------------------------------------------------ jobs
    def acquire_job(self, job_name: str, session_date: str, stale_after: timedelta = timedelta(hours=2)) -> Dict[str, Any]:
        """Claim a job for a session. Returns its checkpoint. Raises JobAlreadyRunning if another
        live worker holds it. A finished job returns {'done': True}. A failed or stale job is resumed."""
        now = utcnow()
        with self.tx() as c:
            row = c.execute(
                "SELECT * FROM jobs WHERE job_name=? AND session_date=?", (job_name, session_date)
            ).fetchone()
            if row is None:
                c.execute(
                    "INSERT INTO jobs(job_name, session_date, status, started_at, checkpoint) VALUES (?,?,?,?,?)",
                    (job_name, session_date, "running", now.isoformat(), "{}"),
                )
                return {}
            if row["status"] == "done":
                return {"done": True, **json.loads(row["checkpoint"] or "{}")}
            if row["status"] == "running" and now - datetime.fromisoformat(row["started_at"]) < stale_after:
                raise JobAlreadyRunning(f"{job_name} for {session_date} is already running")
            c.execute(
                "UPDATE jobs SET status='running', attempt=attempt+1, started_at=?, error=NULL "
                "WHERE job_name=? AND session_date=?",
                (now.isoformat(), job_name, session_date),
            )
            return json.loads(row["checkpoint"] or "{}")

    def release_interrupted(self, job_name: str) -> int:
        """Free a job whose process died while running it, so it can resume at once instead of when its lock expires."""
        return self.conn.execute(
            "UPDATE jobs SET status='failed', finished_at=?, error='interrupted: the scheduler stopped while this was running' "
            "WHERE job_name=? AND status='running'", (utcnow().isoformat(), job_name)).rowcount

    def checkpoint_job(self, job_name: str, session_date: str, checkpoint: Dict[str, Any]) -> None:
        self.conn.execute(
            "UPDATE jobs SET checkpoint=? WHERE job_name=? AND session_date=?",
            (json.dumps(checkpoint, default=str), job_name, session_date),
        )

    def finish_job(self, job_name: str, session_date: str, ok: bool, error: str = "") -> None:
        self.conn.execute(
            "UPDATE jobs SET status=?, finished_at=?, error=? WHERE job_name=? AND session_date=?",
            ("done" if ok else "failed", utcnow().isoformat(), error[:2000], job_name, session_date),
        )

    def job_status(self, job_name: str, session_date: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM jobs WHERE job_name=? AND session_date=?", (job_name, session_date)
        ).fetchone()

    # ------------------------------------------------------------------ reports / publications
    def save_report(self, report: Dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO reports(report_id, session_date, kind, created_at, data_cutoff, model_version, status, body) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (
                report["report_id"], report["session_date"], report["kind"], report["created_at"],
                report["data_cutoff"], report["model_version"], report["status"], json.dumps(report, default=str),
            ),
        )

    def publish(self, session_date: str, kind: str, report_id: str, status: str, at: Optional[datetime] = None) -> None:
        try:
            self.conn.execute(
                "INSERT INTO publications(session_date, kind, report_id, published_at, status) VALUES (?,?,?,?,?)",
                (session_date, kind, report_id, (at or utcnow()).isoformat(), status),
            )
        except sqlite3.IntegrityError as e:
            raise DuplicatePublication(f"{kind} report for {session_date} already published") from e

    def publication(self, session_date: str, kind: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM publications WHERE session_date=? AND kind=?", (session_date, kind)
        ).fetchone()

    def get_report(self, report_id: str) -> Optional[Dict[str, Any]]:
        r = self.conn.execute("SELECT body FROM reports WHERE report_id=?", (report_id,)).fetchone()
        return json.loads(r["body"]) if r else None

    def published_report(self, session_date: Optional[str] = None, kind: str = "premarket") -> Optional[Dict[str, Any]]:
        if session_date:
            pub = self.publication(session_date, kind)
        else:
            pub = self.conn.execute(
                "SELECT * FROM publications WHERE kind=? ORDER BY session_date DESC LIMIT 1", (kind,)
            ).fetchone()
        rep = self.get_report(pub["report_id"]) if pub else None
        if rep is not None:                # the stored body predates publication; the publication record has the real time
            from .report import publication_times
            rep.update(publication_times(rep, datetime.fromisoformat(pub["published_at"])))
        return rep

    def list_publications(self, limit: int = 30) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM publications ORDER BY session_date DESC, kind LIMIT ?", (limit,))]

    # ------------------------------------------------------------------ provenance / predictions
    def log_provenance(self, session_date: str, p: Provenance) -> None:
        self.conn.execute(
            "INSERT INTO provenance_log(session_date, source, dataset, feed, as_of, received_at, status, detail) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (session_date, p.source, p.dataset, p.feed, p.as_of.isoformat() if p.as_of else None,
             p.received_at.isoformat(), p.status.value, p.detail[:500]),
        )

    def log_predictions(self, session_date: str, kind: str, model_version: str, rows: List[Dict[str, Any]]) -> None:
        now = utcnow().isoformat()
        with self.tx() as c:
            for r in rows:
                c.execute(
                    "INSERT OR IGNORE INTO prediction_log VALUES (?,?,?,?,?,?,?,?,?)",
                    (session_date, kind, r["ticker"], model_version, r["signal"],
                     r["prob_up"], r["prob_down"], r["prob_range"], now),
                )

    def save_model_version(self, version: str, kind: str, train_start: str, train_end: str, params: Dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO model_versions VALUES (?,?,?,?,?,?)",
            (version, utcnow().isoformat(), kind, train_start, train_end, json.dumps(params, default=str)),
        )

    # ------------------------------------------------------------------ news snapshots
    def snapshot_news(self, items: List[Any]) -> int:
        n = 0
        with self.tx() as c:
            for it in items:
                cur = c.execute(
                    "INSERT OR IGNORE INTO news_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (it.item_id, utcnow().isoformat(), ",".join(it.symbols), it.source, it.url, it.headline,
                     it.summary, it.published_at.isoformat(), it.received_at.isoformat(), it.kind, it.content_hash),
                )
                n += cur.rowcount
        return n
