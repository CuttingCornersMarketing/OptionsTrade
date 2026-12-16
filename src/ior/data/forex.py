"""Forex adapter (Twelve Data time_series, hourly). Used for macro context and model inputs only.

Twelve Data returns at most 5,000 bars per request, so long ranges are fetched in consecutive windows
(WINDOW of calendar time, < 5,000 hourly bars each) and stitched together. A window with no data
(e.g. a weekend) is normal; any other error marks that pair as failed and the result as PARTIAL.
"""
from __future__ import annotations

import time as _time
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional

import pandas as pd

from ..calendar import UTC
from ..config import secret
from ..provenance import Provenance, SourceStatus, utcnow
from ..safety import ProviderUnavailable, ReadOnlyHttp
from .base import FX_COLS, Fetched, empty

MAX_BARS = 5000
# 205 days x 24h = 4,920 hourly bars max (fewer, since FX closes on weekends). The live report's ~400 days then fit in
# two windows, so its 4 pairs need 8 requests: exactly one minute's allowance, with no waiting.
WINDOW = timedelta(days=205)


class TwelveDataFx:
    name = "twelvedata"
    URL = "https://api.twelvedata.com/time_series"

    def __init__(self, http: Optional[ReadOnlyHttp] = None, sleep: Callable[[float], None] = _time.sleep,
                 transport=None, rate_per_minute: int = 8):
        key = secret("TWELVEDATA_API_KEY")
        self.configured = key is not None
        # key travels in a header, never in the URL
        self.http = http or ReadOnlyHttp(headers={"Authorization": f"apikey {key.reveal()}"} if key else {},
                                         rate_per_minute=rate_per_minute, transport=transport, sleep=sleep)
        self.sleep = sleep
        self._waits = 1

    @staticmethod
    def windows(start: datetime, end: datetime) -> List[tuple]:
        out, cur = [], start
        while cur < end:
            nxt = min(cur + WINDOW, end)
            out.append((cur, nxt))
            cur = nxt
        return out

    def _window(self, pair: str, a: datetime, b: datetime) -> Optional[pd.DataFrame]:
        """Returns a frame (possibly empty) or raises ProviderUnavailable on a real error."""
        params = {"symbol": pair, "interval": "1h", "timezone": "UTC", "outputsize": MAX_BARS, "order": "ASC",
                  "start_date": a.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S"),
                  "end_date": b.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")}
        for attempt in range(3):
            try:
                js = self.http.get(self.URL, params)
            except ProviderUnavailable as e:
                if "HTTP 429" not in str(e) or self._waits <= 0:
                    raise
                self._waits -= 1                 # the per-minute limit outlasted the short retries
                self.sleep(61)
                continue
            if js.get("status") == "ok":
                v = pd.DataFrame(js.get("values", []))
                if v.empty:
                    return v
                if len(v) >= MAX_BARS:
                    raise ProviderUnavailable(f"{pair}: window {a:%Y-%m-%d}..{b:%Y-%m-%d} hit the {MAX_BARS}-bar cap")
                return v
            code = js.get("code")
            msg = str(js.get("message", "")).lower()
            if code == 400 and "no data" in msg:
                return pd.DataFrame()            # e.g. a window that falls entirely on a weekend
            if code == 429:                      # per-minute credit limit: wait for the next minute
                self.sleep(61)
                continue
            raise ProviderUnavailable(f"{pair}: provider error {code}")
        raise ProviderUnavailable(f"{pair}: rate limited")

    def fx_bars(self, pairs: List[str], start: datetime, end: datetime) -> Fetched:
        if not self.configured:
            return Fetched(empty(FX_COLS), Provenance("twelvedata", "fx_bars_1h", "rest", None, utcnow(), SourceStatus.UNAVAILABLE, "no API key"))
        frames, failed = [], {}
        # One extra minute at most for the short live download, so the report is not held up; long training
        # downloads make many more requests and can afford to wait.
        self._waits = 1 if len(self.windows(start, end)) <= 3 else 10
        for p in pairs:
            parts = []
            try:
                for a, b in self.windows(start, end):
                    v = self._window(p, a, b)
                    if v is not None and len(v):
                        parts.append(v)
            except ProviderUnavailable as e:
                failed[p] = str(e)
                continue
            if not parts:
                failed[p] = "no data"
                continue
            v = pd.concat(parts, ignore_index=True).drop_duplicates("datetime")
            v["ts"] = pd.to_datetime(v["datetime"], utc=True) + pd.Timedelta(hours=1)  # bar END time
            v["pair"] = p
            for c in ("open", "high", "low", "close"):
                v[c] = v[c].astype(float)
            frames.append(v.sort_values("ts")[FX_COLS])
        df = pd.concat(frames, ignore_index=True) if frames else empty(FX_COLS)
        df = df[df["ts"] <= pd.Timestamp(end)].reset_index(drop=True) if len(df) else df
        st = SourceStatus.OK if not failed else (SourceStatus.PARTIAL if frames else SourceStatus.UNAVAILABLE)
        detail = "; ".join(f"{k}: {v}" for k, v in failed.items())
        prov = Provenance("twelvedata", "fx_bars_1h", "rest", df["ts"].max().to_pydatetime() if len(df) else None, utcnow(), st, detail)
        prov.extra["failed_pairs"] = sorted(failed)
        return Fetched(df, prov)
