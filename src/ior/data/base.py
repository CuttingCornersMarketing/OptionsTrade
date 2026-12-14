"""Data-source interface. Every method returns a Fetched(data, provenance)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Protocol

import pandas as pd

from ..provenance import Provenance


@dataclass
class Fetched:
    data: Any
    prov: Provenance


@dataclass
class NewsItem:
    item_id: str
    source: str
    url: str
    headline: str
    summary: str
    published_at: datetime
    received_at: datetime          # first time this system saw the item
    symbols: List[str]
    kind: str = "company"          # company | earnings | sec_filing | analyst | sector | macro
    updated_at: Optional[datetime] = None
    duplicates: List[Dict[str, str]] = field(default_factory=list)  # syndicated copies

    @property
    def content_hash(self) -> str:
        return hashlib.sha1(f"{self.headline}\n{self.summary}".encode()).hexdigest()[:16]


# DataFrame column contracts -----------------------------------------------------------------
ASSET_COLS = ["symbol", "name", "exchange", "optionable", "listed_from", "delisted_at", "market_cap", "sector"]
DAILY_COLS = ["symbol", "date", "open", "high", "low", "close", "volume"]
# Intraday: ts = bar END time (UTC). A bar is complete (usable) at its end time.
INTRADAY_COLS = ["symbol", "ts", "open", "high", "low", "close", "volume"]
CHAIN_COLS = [
    "contract", "underlying", "expiration", "strike", "right", "bid", "ask", "bid_size", "ask_size",
    "volume", "open_interest", "iv", "delta", "gamma", "theta", "vega", "quote_ts", "feed",
]
FX_COLS = ["pair", "ts", "open", "high", "low", "close"]


class MarketData(Protocol):
    name: str

    def assets(self, as_of: date) -> Fetched: ...
    def index_membership(self, as_of: date) -> Fetched: ...          # DataFrame[symbol, index_name]
    def daily_bars(self, symbols: List[str], start: date, end: date) -> Fetched: ...
    def intraday_bars(self, symbols: List[str], day: date, start_utc: datetime, end_utc: datetime) -> Fetched: ...
    def option_chain(self, underlying: str, as_of: datetime) -> Fetched: ...
    def news(self, symbols: List[str], start: datetime, end: datetime) -> Fetched: ...
    def earnings(self, symbols: List[str], start: date, end: date) -> Fetched: ...
    def macro_events(self, start: date, end: date) -> Fetched: ...


class FxData(Protocol):
    name: str

    def fx_bars(self, pairs: List[str], start: datetime, end: datetime) -> Fetched: ...


def empty(cols: List[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})
