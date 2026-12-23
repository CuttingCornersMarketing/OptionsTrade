"""Alpaca market-data adapter (read-only).

Endpoints used (all GET):
  data.alpaca.markets  /v2/stocks/bars, /v1beta1/options/snapshots/{underlying}, /v1beta1/news
  api.alpaca.markets   /v2/assets, /v2/options/contracts   (reference lists only; see safety.py)
There is no order, position or account code anywhere in this project, and the HTTP client refuses
those paths and any non-GET request.

Not provided by Alpaca, supplied by CSV import or another adapter (status 'unavailable' otherwise):
earnings calendar, macro calendar, point-in-time index membership, market capitalisation.
Alpaca historical option data has no historical bid/ask quotes, so contract-level backtests need an
imported quote history (see `ior import-option-quotes`).
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..calendar import ET, UTC, session
from ..config import secret
from ..provenance import Provenance, SourceStatus, utcnow
from ..safety import ProviderUnavailable, ReadOnlyHttp
from .base import CHAIN_COLS, Fetched, NewsItem, empty

log = logging.getLogger(__name__)
DATA = "https://data.alpaca.markets"
REF = "https://api.alpaca.markets"
DELAYED_SIP = "delayed_sip"
SIP_DELAY = timedelta(minutes=16)             # the free plan refuses full-market bars newer than 15 minutes
PREMARKET_LAG = timedelta(minutes=20)         # premarket prices stop this long before the cutoff, live and in training
REF_PAPER = "https://paper-api.alpaca.markets"   # paper-account keys authenticate only here (reference reads, GET only)


def _iso(d) -> str:
    if isinstance(d, datetime):
        return d.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return d.isoformat()


_NON_COMMON = re.compile(
    r"\b(ETF|ETN|ETP|FUND|ISHARES|SPDR|PROSHARES|DIREXION|VANECK|INVESCO|GLOBAL X|WISDOMTREE|GRANITESHARES|"
    r"INDEX|TRUST,? SERIES|SERIES 1|ADR|ADS|AMERICAN DEPOSITARY|DEPOSITARY|PREFERRED|PFD|WARRANTS?|RIGHTS?|"
    r"UNITS?|NOTES?|DEBENTURES?|BONDS?|LIMITED PARTNERSHIP|L\.P\.|ACQUISITION CORP)\b", re.I)


def classify_asset(name: str, exchange: str) -> str:
    """Alpaca has no security-type field, so this is a name/exchange heuristic: exchange-listed names are
    treated as common stock unless they carry fund/ETF/ADR/preferred/unit/SPAC wording. NYSE Arca and
    Cboe BZX listings are mostly ETPs and need an explicit 'Common Stock'. Foreign issuers that trade as
    ADRs without saying so cannot be detected here: override with data/fundamentals.csv (asset_type)."""
    n = name.upper()
    if _NON_COMMON.search(n):
        return "other"
    if exchange in ("ARCA", "BATS") and "COMMON STOCK" not in n:
        return "other"
    if exchange in ("NYSE", "NASDAQ", "AMEX", "BATS", "ARCA"):
        return "common"
    return "other"


class AlpacaData:
    """stock_feed: 'iex' (one exchange, live), 'sip' (all exchanges, live; paid plan) or 'delayed_sip' (all exchanges
    once 16 minutes old, which the free plan includes; requests that reach closer to now use IEX instead)."""
    name = "alpaca"

    def __init__(self, stock_feed: str = "iex", options_feed: str = "indicative", http: Optional[ReadOnlyHttp] = None,
                 csv_dir: str = "./data"):
        key, sec = secret("ALPACA_API_KEY_ID"), secret("ALPACA_API_SECRET_KEY")
        self.configured = bool(key and sec)
        headers = {"APCA-API-KEY-ID": key.reveal(), "APCA-API-SECRET-KEY": sec.reveal()} if self.configured else {}
        self.http = http or ReadOnlyHttp(headers=headers, rate_per_minute=190)
        self.stock_feed, self.options_feed = stock_feed, options_feed
        self.csv_dir = Path(csv_dir)
        self.ref = REF

    def _ref_get(self, path: str, params: Dict) -> object:
        """GET a reference list; if the key is a paper-account key (401 on the live host), use the paper host."""
        try:
            return self.http.get(f"{self.ref}{path}", params)
        except ProviderUnavailable as e:
            if "401" in str(e) and self.ref == REF:
                self.ref = REF_PAPER
                return self.http.get(f"{self.ref}{path}", params)
            raise

    @property
    def premarket_lag(self) -> timedelta:
        """How long before the data cutoff premarket prices stop, so training sees only what a live run can see."""
        return PREMARKET_LAG if self.stock_feed == DELAYED_SIP else timedelta(0)

    def _feed_for(self, end: datetime) -> str:
        if self.stock_feed != DELAYED_SIP:
            return self.stock_feed
        return "sip" if end <= utcnow() - SIP_DELAY else "iex"

    def _prov(self, dataset, feed, as_of=None, status=SourceStatus.OK, detail=""):
        return Provenance("alpaca", dataset, feed, as_of, utcnow(), status, detail)

    def _paged(self, url: str, params: Dict, key: str) -> List:
        out, tok = [], None
        while True:
            p = dict(params)
            if tok:
                p["page_token"] = tok
            js = self.http.get(url, p)
            chunk = js.get(key) or ([] if isinstance(out, list) else {})
            if isinstance(chunk, dict):
                out.append(chunk)
            else:
                out.extend(chunk)
            tok = js.get("next_page_token")
            if not tok:
                return out

    # ---------------------------------------------------------------- reference
    def assets(self, as_of: date, include_inactive: bool = False) -> Fetched:
        if not self.configured:
            return Fetched(empty(["symbol"]), self._prov("assets", "reference", status=SourceStatus.UNAVAILABLE, detail="no API key"))
        rows = []
        try:
            for status in (["active", "inactive"] if include_inactive else ["active"]):
                for a in self._ref_get("/v2/assets", {"status": status, "asset_class": "us_equity"}):
                    if a.get("exchange") not in ("NASDAQ", "NYSE", "ARCA", "AMEX", "BATS"):
                        continue
                    rows.append({
                        "symbol": a["symbol"], "name": a.get("name", ""), "exchange": a.get("exchange"),
                        "asset_type": classify_asset(a.get("name") or "", a.get("exchange") or ""),
                        "optionable": "has_options" in (a.get("attributes") or []),
                        "listed_from": date(1900, 1, 1), "delisted_at": None if status == "active" else as_of,
                        "shares_out": np.nan, "sector": "",
                    })
        except ProviderUnavailable as e:
            return Fetched(empty(["symbol"]), self._prov("assets", "reference", status=SourceStatus.UNAVAILABLE, detail=str(e)))
        df = pd.DataFrame(rows)
        fpath = self.csv_dir / "fundamentals.csv"     # optional: symbol, shares_out, sector
        if fpath.exists() and len(df):
            f = pd.read_csv(fpath)
            over = [c for c in ("shares_out", "sector", "asset_type") if c in f.columns]
            df = df.drop(columns=over).merge(f[["symbol"] + over], on="symbol", how="left")
            for c in ("shares_out", "sector", "asset_type"):
                if c not in df.columns:
                    df[c] = np.nan if c == "shares_out" else ""
        return Fetched(df, self._prov("assets", "reference", datetime.combine(as_of, time(0), UTC),
                                      detail="Alpaca does not supply delisting dates; inactive names marked delisted as of request"))

    def index_membership(self, as_of: date) -> Fetched:
        fpath = self.csv_dir / "index_membership.csv"   # symbol,index_name,start_date,end_date
        if not fpath.exists():
            return Fetched(pd.DataFrame(columns=["symbol", "index_name"]),
                           self._prov("index_membership", "csv", status=SourceStatus.UNAVAILABLE, detail="no membership file"))
        m = pd.read_csv(fpath, parse_dates=["start_date", "end_date"])
        live = m[(m["start_date"].dt.date <= as_of) & (m["end_date"].isna() | (m["end_date"].dt.date > as_of))]
        return Fetched(live[["symbol", "index_name"]], self._prov("index_membership", "csv"))

    # ---------------------------------------------------------------- bars
    def _bars(self, symbols: List[str], tf: str, start: datetime, end: datetime, feed: str) -> pd.DataFrame:
        frames = []
        for i in range(0, len(symbols), 100):
            pages = self._paged(f"{DATA}/v2/stocks/bars", {
                "symbols": ",".join(symbols[i:i + 100]), "timeframe": tf, "start": _iso(start), "end": _iso(end),
                "limit": 10000, "adjustment": "all", "feed": feed}, "bars")
            for page in pages:
                for sym, bars in page.items():
                    if bars:
                        b = pd.DataFrame(bars)
                        b["symbol"] = sym
                        frames.append(b)
        if not frames:
            return pd.DataFrame(columns=["symbol", "t", "o", "h", "l", "c", "v"])
        return pd.concat(frames, ignore_index=True)

    def daily_bars(self, symbols: List[str], start: date, end: date) -> Fetched:
        feed, until = self.stock_feed, datetime.combine(end + timedelta(days=1), time(0), UTC)
        if feed == DELAYED_SIP:                 # never mix feeds within a daily series: volumes differ about 30-fold
            feed, until = "sip", min(until, utcnow() - SIP_DELAY)
        try:
            b = self._bars(symbols, "1Day", datetime.combine(start, time(0), UTC), until, feed)
        except ProviderUnavailable as e:
            return Fetched(empty(["symbol", "date"]), self._prov("stock_bars_1d", feed, status=SourceStatus.UNAVAILABLE, detail=str(e)))
        if b.empty:
            return Fetched(empty(["symbol", "date", "open", "high", "low", "close", "volume"]), self._prov("stock_bars_1d", feed, status=SourceStatus.EMPTY))
        b["date"] = pd.to_datetime(b["t"], utc=True).dt.tz_convert(ET).dt.date
        df = b.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})[
            ["symbol", "date", "open", "high", "low", "close", "volume"]]
        df = df[df["date"] <= end]
        last = df["date"].max()
        return Fetched(df, self._prov("stock_bars_1d", feed, session(last).close_utc))

    def intraday_bars(self, symbols: List[str], day: date, start_utc: datetime, end_utc: datetime) -> Fetched:
        feed = self._feed_for(end_utc)
        try:
            b = self._bars(symbols, "5Min", start_utc - timedelta(minutes=5), end_utc, feed)
        except ProviderUnavailable as e:
            return Fetched(empty(["symbol", "ts"]), self._prov("stock_bars_5m", feed, status=SourceStatus.UNAVAILABLE, detail=str(e)))
        if b.empty:
            return Fetched(empty(["symbol", "ts", "open", "high", "low", "close", "volume"]), self._prov("stock_bars_5m", feed, status=SourceStatus.EMPTY))
        b["ts"] = pd.to_datetime(b["t"], utc=True) + pd.Timedelta(minutes=5)   # Alpaca stamps bar START; we use END
        df = b.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        df = df[(df["ts"] > pd.Timestamp(start_utc)) & (df["ts"] <= pd.Timestamp(end_utc))]
        return Fetched(df[["symbol", "ts", "open", "high", "low", "close", "volume"]].reset_index(drop=True),
                       self._prov("stock_bars_5m", feed, df["ts"].max().to_pydatetime() if len(df) else None))

    def intraday_bars_range(self, symbols: List[str], start_utc: datetime, end_utc: datetime) -> pd.DataFrame:
        """5-minute bars over a date range (for studies). ts = bar END, UTC. Raises ProviderUnavailable."""
        b = self._bars(symbols, "5Min", start_utc, end_utc, self._feed_for(end_utc))
        if b.empty:
            return pd.DataFrame(columns=["symbol", "ts", "open", "high", "low", "close", "volume"])
        b["ts"] = pd.to_datetime(b["t"], utc=True) + pd.Timedelta(minutes=5)
        return b.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})[
            ["symbol", "ts", "open", "high", "low", "close", "volume"]]

    # ---------------------------------------------------------------- options
    def option_chain(self, underlying: str, as_of: datetime) -> Fetched:
        """LATEST snapshot only (Alpaca serves no historical quotes). Never use for past `as_of`."""
        if as_of < utcnow() - timedelta(minutes=30):
            return Fetched(empty(CHAIN_COLS), self._prov("option_chain", self.options_feed, status=SourceStatus.UNAVAILABLE,
                                                          detail="historical option quotes are not available from Alpaca"))
        try:
            today = as_of.astimezone(ET).date()
            snaps = self._paged(f"{DATA}/v1beta1/options/snapshots/{underlying}", {
                "feed": self.options_feed, "limit": 1000, "expiration_date_gte": today.isoformat(),
                "expiration_date_lte": (today + timedelta(days=45)).isoformat()}, "snapshots")
            if not getattr(self, "_ref_resolved", False):
                self._ref_get("/v2/options/contracts", {"underlying_symbols": underlying, "limit": 1})  # picks live/paper host once
                self._ref_resolved = True
            contracts = self._paged(f"{self.ref}/v2/options/contracts", {
                "underlying_symbols": underlying, "expiration_date_gte": today.isoformat(),
                "expiration_date_lte": (today + timedelta(days=45)).isoformat(), "limit": 10000}, "option_contracts")
        except ProviderUnavailable as e:
            return Fetched(empty(CHAIN_COLS), self._prov("option_chain", self.options_feed, status=SourceStatus.UNAVAILABLE, detail=str(e)))
        oi = {c["symbol"]: c for c in contracts}
        rows = []
        for page in snaps:
            for occ, s in page.items():
                q = s.get("latestQuote") or {}
                g = s.get("greeks") or {}
                c = oi.get(occ, {})
                rows.append([occ, underlying, pd.Timestamp(c.get("expiration_date") or f"20{occ[-15:-9]}").date(),
                             float(c.get("strike_price") or int(occ[-8:]) / 1000), occ[-9], q.get("bp"), q.get("ap"), q.get("bs"), q.get("as"),
                             (s.get("dailyBar") or {}).get("v", 0), int(c.get("open_interest") or 0), s.get("impliedVolatility"),
                             g.get("delta"), g.get("gamma"), g.get("theta"), g.get("vega"),
                             pd.Timestamp(q["t"]) if q.get("t") else None, self.options_feed])
        df = pd.DataFrame(rows, columns=CHAIN_COLS)
        last = df["quote_ts"].max() if len(df) else None
        return Fetched(df, self._prov("option_chain", self.options_feed, last.to_pydatetime() if last is not None else None))

    def option_liquidity(self, symbols: List[str], day: date) -> Fetched:
        rows = []
        if day < utcnow().astimezone(ET).date() or utcnow() >= session(day).close_utc:
            # Alpaca has no historical chains: a session that has closed cannot be verified. Today's chain after the close
            # is not used either: after-hours spreads are wide, and a session built the same evening would then keep
            # different names than the same session rebuilt on a later day.
            return Fetched(pd.DataFrame({"symbol": symbols, "atm_oi": np.nan, "atm_spread_pct": np.nan, "status": "no_history"}),
                           self._prov("option_liquidity", self.options_feed, status=SourceStatus.EMPTY, detail="no historical chains"))
        for sym in symbols:
            ch = self.option_chain(sym, utcnow())
            if ch.prov.status != SourceStatus.OK or ch.data.empty:
                rows.append({"symbol": sym, "atm_oi": np.nan, "atm_spread_pct": np.nan, "status": "no_history"})
                continue
            c = ch.data.dropna(subset=["bid", "ask", "delta"])
            near = c[(c["delta"].abs() > 0.3) & (c["delta"].abs() < 0.7)]
            mid = (near["bid"] + near["ask"]) / 2
            rows.append({"symbol": sym, "atm_oi": float(near["open_interest"].sum()),
                         "atm_spread_pct": float(((near["ask"] - near["bid"]) / mid).median()) if len(near) else np.nan, "status": "ok"})
        return Fetched(pd.DataFrame(rows, columns=["symbol", "atm_oi", "atm_spread_pct", "status"]), self._prov("option_liquidity", self.options_feed))

    # ---------------------------------------------------------------- news & calendars
    def news(self, symbols: List[str], start: datetime, end: datetime) -> Fetched:
        received = utcnow()
        items: List[NewsItem] = []
        try:
            for i in range(0, len(symbols), 50):
                for n in self._paged(f"{DATA}/v1beta1/news", {"symbols": ",".join(symbols[i:i + 50]), "start": _iso(start),
                                                                "end": _iso(end), "limit": 50, "sort": "asc"}, "news"):
                    pub = pd.Timestamp(n["created_at"]).to_pydatetime()
                    items.append(NewsItem(
                        item_id=f"alpaca-{n['id']}", source=n.get("source", "alpaca"), url=n.get("url", ""),
                        headline=n.get("headline", ""), summary=n.get("summary", ""), published_at=pub,
                        # For live runs this is the true first-seen time. For history pulled later we only know the
                        # publish time; received_at is set to publish time and flagged in provenance.
                        received_at=min(received, pub + timedelta(minutes=1)) if end < received - timedelta(hours=1) else received,
                        symbols=n.get("symbols", []), kind="company",
                        updated_at=pd.Timestamp(n["updated_at"]).to_pydatetime() if n.get("updated_at") else None,
                    ))
        except ProviderUnavailable as e:
            return Fetched([], self._prov("news", "benzinga_via_alpaca", status=SourceStatus.UNAVAILABLE, detail=str(e)))
        return Fetched(items, self._prov("news", "benzinga_via_alpaca", end, SourceStatus.OK if items else SourceStatus.EMPTY,
                                         detail="historical received_at estimated as publish time + 1 min"))

    def _csv(self, name: str, cols: List[str]) -> Optional[pd.DataFrame]:
        p = self.csv_dir / name
        return pd.read_csv(p, parse_dates=["date"]).assign(date=lambda x: x["date"].dt.date) if p.exists() else None

    def earnings(self, symbols: List[str], start: date, end: date) -> Fetched:
        df = self._csv("earnings.csv", ["symbol", "date", "time"])  # time: bmo | amc
        if df is None:
            return Fetched(pd.DataFrame(columns=["symbol", "date", "time"]), self._prov("earnings", "csv", status=SourceStatus.UNAVAILABLE, detail="no earnings calendar configured"))
        return Fetched(df[df["symbol"].isin(symbols) & (df["date"] >= start) & (df["date"] <= end)], self._prov("earnings", "csv"))

    def macro_events(self, start: date, end: date) -> Fetched:
        df = self._csv("macro_events.csv", ["event", "date", "time_et"])
        if df is None:
            return Fetched(pd.DataFrame(columns=["event", "date", "time_et"]), self._prov("macro_calendar", "csv", status=SourceStatus.UNAVAILABLE))
        return Fetched(df[(df["date"] >= start) & (df["date"] <= end)], self._prov("macro_calendar", "csv"))
