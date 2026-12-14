"""Provenance for every input: source, timestamps, feed type, freshness."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, Optional


class QuoteStatus(str, Enum):
    CURRENT = "current"                    # real-time feed, within freshness limit
    DELAYED = "delayed"                    # delayed feed (e.g. 15-min)
    INDICATIVE = "indicative"              # indicative / non-firm feed (e.g. Alpaca free options feed)
    PREVIOUS_SESSION = "previous_session"  # last quote from the prior regular session
    STALE = "stale"                        # older than allowed for its purpose
    MISSING = "missing"


class SourceStatus(str, Enum):
    OK = "ok"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"   # provider outage / not configured -- distinct from "no data"
    EMPTY = "empty"               # provider responded, nothing to return


@dataclass
class Provenance:
    source: str                    # e.g. "alpaca", "twelvedata", "fixtures"
    dataset: str                   # e.g. "stock_bars_1d", "option_snapshot", "news"
    feed: str                      # e.g. "sip", "iex", "opra", "indicative", "synthetic"
    as_of: Optional[datetime]      # timestamp of the data itself (bar end, quote time, publish time)
    received_at: datetime          # when this system first received it
    status: SourceStatus = SourceStatus.OK
    detail: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def age_seconds(self, now: datetime) -> Optional[float]:
        if self.as_of is None:
            return None
        return (now - self.as_of).total_seconds()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["as_of"] = self.as_of.isoformat() if self.as_of else None
        d["received_at"] = self.received_at.isoformat()
        d["status"] = self.status.value
        return d


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def classify_option_quote(
    quote_ts: Optional[datetime],
    feed: str,
    now: datetime,
    session_open: datetime,
    max_age_seconds: int,
) -> QuoteStatus:
    """Classify an option quote relative to `now` for an actionable-candidate decision."""
    if quote_ts is None:
        return QuoteStatus.MISSING
    if quote_ts < session_open and now >= session_open - timedelta(hours=18):
        # Quote was taken before the session we are deciding for opened.
        if now < session_open:
            return QuoteStatus.PREVIOUS_SESSION
        return QuoteStatus.STALE
    age = (now - quote_ts).total_seconds()
    if age > max_age_seconds:
        return QuoteStatus.STALE
    f = feed.lower()
    if f in ("indicative",):
        return QuoteStatus.INDICATIVE
    if f in ("delayed", "delayed_sip", "15min"):
        return QuoteStatus.DELAYED
    return QuoteStatus.CURRENT


ACTIONABLE_QUOTE_STATUSES = {QuoteStatus.CURRENT}
