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


_PROVIDER_KEYS = {
    "alpaca": "ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY",
    "twelvedata": "TWELVEDATA_API_KEY",
    "sec_edgar": "SEC_USER_AGENT",
}
_PROVIDER_NAMES = {"alpaca": "Alpaca", "twelvedata": "Twelve Data", "sec_edgar": "SEC EDGAR"}


def explain_unavailable(prov: "Provenance", what: str) -> str:
    """Plain-language reason a data source failed, with the fix when it is a credentials problem."""
    name = _PROVIDER_NAMES.get(prov.source, prov.source)
    keys = _PROVIDER_KEYS.get(prov.source, "the API keys")
    d = prov.detail or ""
    if "HTTP 401" in d:
        return (f"{name} rejected the API keys (HTTP 401 Unauthorized) while loading {what}. "
                f"The keys in .env ({keys}) are wrong, expired or were replaced; for Alpaca, a paper-account "
                f"reset or regenerating keys invalidates the old ones. Generate new keys in the {name} dashboard, "
                f"update .env, then restart the scheduler.")
    if "HTTP 403" in d:
        return (f"{name} refused access (HTTP 403 Forbidden) while loading {what}. The keys work but lack "
                f"permission for this data or feed; check the feed settings in .env and your {name} subscription.")
    if "no API key" in d:
        return f"No {name} API keys are set in .env ({keys}), so {what} could not be loaded."
    if "HTTP 429" in d:
        return f"{name} rate-limited the requests (HTTP 429) while loading {what}; it should recover on the next run."
    return f"{what} unavailable from {name}" + (f" ({d})" if d else "")
