"""Historical option quotes imported from a provider export (CSV/Parquet) into SQLite.

Expected columns (case-insensitive; rename with --map if needed):
  symbol (OCC), underlying, expiration (YYYY-MM-DD), strike, right (C|P), quote_ts (ISO, UTC or with offset),
  bid, ask, [bid_size, ask_size, volume, open_interest, iv, delta]
Every row must carry its own quote timestamp: the backtester never synthesises or back-fills quotes.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Optional

import pandas as pd

from ..db import Database
from ..provenance import Provenance, SourceStatus, utcnow
from .base import CHAIN_COLS, Fetched, empty

REQUIRED = ["symbol", "underlying", "expiration", "strike", "right", "quote_ts", "bid", "ask"]


def import_file(db: Database, path: str, source: str, colmap: Optional[Dict[str, str]] = None) -> int:
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    if colmap:
        df = df.rename(columns=colmap)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df["quote_ts"] = pd.to_datetime(df["quote_ts"], utc=True).map(lambda x: x.isoformat())
    df["expiration"] = pd.to_datetime(df["expiration"]).dt.date.astype(str)
    df["right"] = df["right"].str.upper().str[0]
    for c in ("bid_size", "ask_size", "volume", "open_interest", "iv", "delta"):
        if c not in df.columns:
            df[c] = None
    df["source"] = source
    cols = ["symbol", "underlying", "expiration", "strike", "right", "quote_ts", "bid", "ask", "bid_size", "ask_size",
            "volume", "open_interest", "iv", "delta", "source"]
    with db.tx() as c:
        c.executemany(f"INSERT OR REPLACE INTO hist_option_quotes({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                      df[cols].astype(object).where(df[cols].notna(), None).itertuples(index=False, name=None))
    return len(df)


class ImportedQuotes:
    name = "imported_quotes"

    def __init__(self, db: Database):
        self.db = db

    def coverage(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT underlying, MIN(quote_ts) first, MAX(quote_ts) last, COUNT(*) n FROM hist_option_quotes GROUP BY underlying", self.db.conn)

    def option_chain(self, underlying: str, as_of: datetime, max_age: timedelta = timedelta(minutes=5)) -> Fetched:
        lo = (as_of - max_age).isoformat()
        hi = as_of.isoformat()
        q = pd.read_sql_query(
            "SELECT * FROM hist_option_quotes WHERE underlying=? AND quote_ts>? AND quote_ts<=?", self.db.conn, params=(underlying, lo, hi))
        if q.empty:
            return Fetched(empty(CHAIN_COLS), Provenance("import", "option_chain", "historical", None, utcnow(), SourceStatus.UNAVAILABLE,
                                                          "no quotes within max age"))
        q = q.sort_values("quote_ts").groupby("symbol").tail(1)
        q = q.rename(columns={"symbol": "contract"})
        q["quote_ts"] = pd.to_datetime(q["quote_ts"], utc=True)
        q["expiration"] = pd.to_datetime(q["expiration"]).dt.date
        q["feed"] = "historical:" + q["source"]
        for c in ("gamma", "theta", "vega"):
            q[c] = None
        q[["volume", "open_interest", "bid_size", "ask_size"]] = q[["volume", "open_interest", "bid_size", "ask_size"]].fillna(0)
        return Fetched(q[CHAIN_COLS], Provenance("import", "option_chain", "historical", q["quote_ts"].max().to_pydatetime(), utcnow()))
