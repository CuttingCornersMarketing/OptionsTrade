"""SEC EDGAR filing index: which forms each company filed and the second they were accepted.

Only the index is read (form type, 8-K item numbers, acceptance time), never the documents, so no filing text can
influence the system. Filings are kept in a small local cache, because a past filing never changes.

The SEC asks automated clients to identify themselves with a contact address and to stay under 10 requests a second.
The contact comes from SEC_USER_AGENT in .env; without it this source is simply off.
"""
from __future__ import annotations

import sqlite3
import time as _time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from ..config import secret
from ..provenance import Provenance, SourceStatus, utcnow
from ..safety import ProviderUnavailable, ReadOnlyHttp
from .base import Fetched

FILING_COLS = ["symbol", "form", "items", "accepted_at", "accession"]
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/"
MIN_GAP_SECONDS = 0.13            # under 8 requests a second; the SEC's limit is 10
EARNINGS_FORMS = ("8-K",)
PERIODIC_FORMS = ("10-Q", "10-K", "20-F", "40-F")
OFFERING_FORMS = ("424B1", "424B3", "424B4", "424B5", "S-1", "S-3", "S-3ASR", "F-1", "F-3", "F-3ASR")  # 424B2 is mostly bank notes
INSIDER_FORMS = ("4",)
KEEP_FORMS = set(EARNINGS_FORMS + PERIODIC_FORMS + OFFERING_FORMS + INSIDER_FORMS)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tickers (ticker TEXT PRIMARY KEY, cik INTEGER NOT NULL, seen_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS companies (cik INTEGER PRIMARY KEY, fetched_at TEXT NOT NULL, covered_from TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS filings (cik INTEGER NOT NULL, accession TEXT NOT NULL, form TEXT NOT NULL, items TEXT NOT NULL,
    accepted_at TEXT NOT NULL, PRIMARY KEY (cik, accession));
CREATE INDEX IF NOT EXISTS ix_filings_time ON filings(cik, accepted_at);
"""


def _iso(t: datetime) -> str:
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


class EdgarFilings:
    name = "sec_edgar"

    def __init__(self, cache_path: str, http: Optional[ReadOnlyHttp] = None, transport=None,
                 sleep: Callable[[float], None] = _time.sleep, clock: Callable[[], datetime] = utcnow):
        ua = secret("SEC_USER_AGENT")
        self.configured = ua is not None
        self.http = http or ReadOnlyHttp(headers={"User-Agent": ua.reveal()} if ua else {}, rate_per_minute=450,
                                         max_retries=2, transport=transport, sleep=sleep)
        self.path, self.sleep, self.clock, self._last = cache_path, sleep, clock, 0.0

    def _db(self) -> sqlite3.Connection:
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(self.path, timeout=30)
        c.executescript(_SCHEMA)
        return c

    def _get(self, url: str) -> Any:
        wait = self._last + MIN_GAP_SECONDS - _time.monotonic()
        if wait > 0:
            self.sleep(wait)
        self._last = _time.monotonic()
        return self.http.get(url)

    def _ciks(self, db: sqlite3.Connection, symbols: List[str]) -> Dict[str, int]:
        """Ticker -> company number. Refreshed daily; tickers the SEC later drops keep their last known company."""
        seen = db.execute("SELECT MAX(seen_at) FROM tickers").fetchone()[0]
        if seen is None or seen < _iso(self.clock() - timedelta(hours=20)):
            try:
                js, now = self._get(TICKERS_URL), _iso(self.clock())
                db.executemany("INSERT INTO tickers VALUES (?,?,?) ON CONFLICT(ticker) DO UPDATE SET cik=excluded.cik, seen_at=excluded.seen_at",
                               [(str(v["ticker"]).upper(), int(v["cik_str"]), now) for v in js.values()])
                db.commit()
            except ProviderUnavailable:
                if seen is None:
                    raise
        known = dict(db.execute("SELECT ticker, cik FROM tickers").fetchall())
        return {s: known[s.replace(".", "-").upper()] for s in symbols if s.replace(".", "-").upper() in known}

    @staticmethod
    def _rows(cik: int, block: Dict[str, List[Any]]) -> Tuple[List[tuple], Optional[str]]:
        acc = [str(a)[:19] + "Z" for a in block.get("acceptanceDateTime", [])]           # UTC
        rows = [(cik, n, f, i or "", t) for n, f, i, t in zip(block["accessionNumber"], block["form"], block["items"], acc)
                if f in KEEP_FORMS]
        return rows, (min(acc) if acc else None)

    def _sync(self, db: sqlite3.Connection, cik: int, since: str) -> None:
        """Bring one company up to date, reading older index pages only when the cache does not reach back to `since`."""
        started = _iso(self.clock())
        js = self._get(f"{SUBMISSIONS_URL}CIK{cik:010d}.json")["filings"]
        rows, oldest = self._rows(cik, js["recent"])
        have = db.execute("SELECT fetched_at, covered_from FROM companies WHERE cik=?", (cik,)).fetchone()
        joined = bool(have and oldest and oldest <= have[0])          # no gap between the cache and the newest page
        target = have[0] if have and have[1] <= since else since
        oldest = oldest or started
        for f in sorted(js.get("files", []), key=lambda x: x["filingTo"], reverse=True):
            if oldest <= target:
                break
            more, o = self._rows(cik, self._get(SUBMISSIONS_URL + f["name"]))
            rows += more
            oldest = min(oldest, o or oldest)
            joined = bool(have and oldest <= have[0])
        else:
            oldest = min(oldest, since)                               # read everything the SEC has: coverage is complete
        covered = min(oldest, have[1]) if joined else oldest
        db.executemany("INSERT OR IGNORE INTO filings VALUES (?,?,?,?,?)", rows)
        db.execute("INSERT INTO companies VALUES (?,?,?) ON CONFLICT(cik) DO UPDATE SET fetched_at=excluded.fetched_at, covered_from=excluded.covered_from",
                   (cik, started, covered))
        db.commit()

    def filings(self, symbols: List[str], start: datetime, end: datetime, budget_seconds: Optional[float] = None) -> Fetched:
        """Filings accepted in (start, end]. `symbols` are refreshed in the order given, for at most `budget_seconds`;
        names that could not be refreshed are listed in prov.extra['missing'], never reported as having no filings."""
        def prov(status, detail="", as_of=None, missing=()):
            p = Provenance(self.name, "filing_index", "rest", as_of, utcnow(), status, detail)
            p.extra["missing"] = sorted(missing)
            return p

        none = pd.DataFrame(columns=FILING_COLS)
        if not self.configured:
            return Fetched(none, prov(SourceStatus.UNAVAILABLE, "no contact address configured", missing=symbols))
        t0, since, upto, db = _time.monotonic(), _iso(start), _iso(end), self._db()
        try:
            try:
                ciks = self._ciks(db, symbols)
            except ProviderUnavailable as e:
                return Fetched(none, prov(SourceStatus.UNAVAILABLE, str(e), missing=symbols))
            unknown = [s for s in symbols if s not in ciks]           # not an SEC filer under this ticker
            state = {c: (f, v) for c, f, v in db.execute("SELECT cik, fetched_at, covered_from FROM companies")}
            failed, out_of_time, errors = set(), False, 0
            for cik in dict.fromkeys(ciks[s] for s in symbols if s in ciks):
                f, v = state.get(cik, ("", "9"))
                if f >= upto and v <= since:
                    continue
                out_of_time = out_of_time or (budget_seconds is not None and _time.monotonic() - t0 > budget_seconds) or errors >= 5
                if out_of_time:
                    failed.add(cik)
                    continue
                try:
                    self._sync(db, cik, since)
                    errors = 0
                except (ProviderUnavailable, KeyError, TypeError, ValueError):
                    failed.add(cik)
                    errors += 1                                       # five failures in a row: the service is down, stop asking
            missing = [s for s in symbols if s in ciks and ciks[s] in failed]
            by_cik: Dict[int, List[str]] = {}
            for s, c in ciks.items():
                if c not in failed:
                    by_cik.setdefault(c, []).append(s)
            rows = [(s, f, i, t, n) for c, ss in by_cik.items()
                    for f, i, t, n in db.execute("SELECT form, items, accepted_at, accession FROM filings WHERE cik=? AND accepted_at>? "
                                                 "AND accepted_at<=? ORDER BY accepted_at", (c, since, upto)) for s in ss]
        finally:
            db.close()
        df = pd.DataFrame(rows, columns=FILING_COLS)
        df["accepted_at"] = pd.to_datetime(df["accepted_at"], utc=True)
        status = SourceStatus.OK if not missing else SourceStatus.PARTIAL if by_cik else SourceStatus.UNAVAILABLE
        p = prov(status, f"{len(missing)} names not refreshed" if missing else "",
                 df["accepted_at"].max().to_pydatetime() if len(df) else None, missing)
        p.extra["not_sec_filers"] = sorted(unknown)
        return Fetched(df, p)
