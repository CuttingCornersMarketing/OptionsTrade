"""Searchable instrument catalog: stable ids, aliases, fuzzy matching and market status.

US stocks and ETFs come from the Alpaca asset list (refreshed daily). Index and forex entries are a fixed list. London
listings are recognized from the way people write them (VOD.L, LON:VOD) but no configured provider covers them, so they
are reported as unsupported instead of being guessed. Ids are `US:<exchange>:<symbol>`, `FX:<pair>`, `IDX:<code>` and
`UK:LSE:<symbol>`, so the same ticker on two exchanges can never be confused.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from .calendar import ET, UTC, is_trading_day, session
from .db import Database
from .provenance import utcnow

LONDON = ZoneInfo("Europe/London")
EXCHANGE_NAMES = {"NASDAQ": "NASDAQ", "NYSE": "NYSE", "ARCA": "NYSE Arca", "AMEX": "NYSE American", "BATS": "Cboe BZX"}

# Renamed or retired tickers -> current ticker. Only well-documented changes; extend as needed.
ALIASES = {
    "QQQQ": "QQQ",      # Nasdaq-100 ETF, ticker changed 2011
    "FB": "META",       # Meta Platforms, 2022
    "ANTM": "ELV",      # Elevance Health (Anthem), 2022
    "FISV": "FI",       # Fiserv, 2023
    "SQ": "XYZ",        # Block, 2025
    "TOT": "TTE",       # TotalEnergies, 2021
    "RDS.A": "SHEL",    # Shell, 2022
    "RDS.B": "SHEL",
}

US_ETF_WORDS = re.compile(r"\b(ETF|ETN|FUND|TRUST|ISHARES|SPDR|PROSHARES|DIREXION|VANECK|INVESCO|GLOBAL X|WISDOMTREE|"
                          r"VANGUARD|SCHWAB|INDEX)\b", re.I)
ADR_WORDS = re.compile(r"\b(ADR|ADS|AMERICAN DEPOSITARY|DEPOSITARY)\b", re.I)

INDICES = [
    ("SPX", "S&P 500 index", "SPY"), ("DJI", "Dow Jones Industrial Average", "DIA"),
    ("NDX", "Nasdaq-100 index", "QQQ"), ("RUT", "Russell 2000 index", "IWM"),
    ("VIX", "Cboe Volatility Index", None),
]
UK_INDICES = [("UKX", "FTSE 100 index"), ("MCX", "FTSE 250 index")]
FX_PAIRS = ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "AUD/USD", "USD/CAD", "NZD/USD", "EUR/GBP", "GBP/JPY",
            "EUR/JPY", "EUR/CHF", "AUD/JPY", "EUR/AUD", "GBP/CHF", "USD/MXN", "USD/SGD", "USD/HKD", "USD/CNH"]
CCY_NAMES = {"EUR": "Euro", "USD": "US dollar", "GBP": "British pound", "JPY": "Japanese yen", "CHF": "Swiss franc",
             "AUD": "Australian dollar", "CAD": "Canadian dollar", "NZD": "New Zealand dollar", "MXN": "Mexican peso",
             "SGD": "Singapore dollar", "HKD": "Hong Kong dollar", "CNH": "Chinese yuan (offshore)"}
UK_PATTERN = re.compile(r"^(?:(?:LON|LSE):([A-Z0-9.]{1,6})|([A-Z0-9]{1,5})\.(?:L|LN|LON))$")
NO_UK = ("No configured data provider covers the London Stock Exchange. Prices would be quoted in GBX (pence) for most "
         "shares and GBP for some ETFs; nothing is shown rather than guessed.")


@dataclass
class Instrument:
    instrument_id: str
    symbol: str
    name: str
    instrument_type: str
    exchange: str
    country: str
    currency: str
    optionable: bool = False
    active: bool = True
    supported: str = "data_only"       # model | data_only | unsupported
    coverage_note: str = ""
    proxy_symbol: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize(q: str) -> str:
    """Upper-case and unify share-class separators (BRK-B, BRK/B, BRK B -> BRK.B)."""
    s = re.sub(r"\s+", " ", (q or "").strip().upper())
    m = re.fullmatch(r"([A-Z]{1,5})[-/ ]([A-Z])", s)
    return f"{m.group(1)}.{m.group(2)}" if m else s


def us_type(name: str, exchange: str) -> str:
    if ADR_WORDS.search(name):
        return "adr"
    if US_ETF_WORDS.search(name) or (exchange in ("ARCA", "BATS") and "COMMON STOCK" not in name.upper()):
        return "etf"
    return "stock"


def static_instruments(fx_available: bool = True) -> List[Instrument]:
    out = [Instrument(f"IDX:{c}", c, n, "index", "Index", "US", "USD", supported="data_only", proxy_symbol=p,
                      coverage_note=("No index data feed is configured; research uses " + p + ", the ETF that tracks it.")
                      if p else "No index data feed is configured and no ETF tracks this index directly.")
           for c, n, p in INDICES]
    out += [Instrument(f"IDX:{c}", c, n, "index", "London Stock Exchange", "GB", "GBP", supported="unsupported",
                       coverage_note=NO_UK) for c, n in UK_INDICES]
    for p in FX_PAIRS:
        b, q = p.split("/")
        out.append(Instrument(f"FX:{b}{q}", p, f"{CCY_NAMES.get(b, b)} / {CCY_NAMES.get(q, q)}", "forex", "Forex (OTC)", "",
                              q, supported="data_only" if fx_available else "unsupported",
                              coverage_note=("Hourly prices from Twelve Data. No forecasting model has been validated for "
                                             "currencies, so no direction or probability is given.") if fx_available
                              else "No forex data key is configured."))
    return out


def refresh_catalog(db: Database, md, fx_available: bool = True, as_of=None) -> Dict[str, int]:
    """Rebuild the catalog from the Alpaca asset list plus the fixed entries. Returns counts by type."""
    now = utcnow().isoformat()
    items = static_instruments(fx_available)
    a = md.assets(as_of or utcnow().astimezone(ET).date(), include_inactive=False).data
    for _, r in a.iterrows() if len(a) else []:
        name, exch = str(r.get("name") or ""), str(r.get("exchange") or "")
        t = us_type(name, exch)
        items.append(Instrument(f"US:{exch}:{r['symbol']}", r["symbol"], name, t, EXCHANGE_NAMES.get(exch, exch), "US", "USD",
                                bool(r.get("optionable")), True, "model" if t == "stock" else "data_only"))
    with db.tx() as c:
        for it in items:
            c.execute("INSERT OR REPLACE INTO instruments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (it.instrument_id, it.symbol, it.name, it.instrument_type, it.exchange, it.country, it.currency,
                       int(it.optionable), int(it.active), it.supported, it.coverage_note, it.proxy_symbol, now))
    counts: Dict[str, int] = {}
    for it in items:
        counts[it.instrument_type] = counts.get(it.instrument_type, 0) + 1
    return counts


def catalog_age_hours(db: Database) -> Optional[float]:
    r = db.conn.execute("SELECT MAX(updated_at) FROM instruments WHERE country='US' AND instrument_type!='index'").fetchone()[0]
    return None if r is None else (utcnow() - datetime.fromisoformat(r)).total_seconds() / 3600


def _row(r) -> Instrument:
    return Instrument(r["instrument_id"], r["symbol"], r["name"], r["instrument_type"], r["exchange"], r["country"],
                      r["currency"], bool(r["optionable"]), bool(r["active"]), r["supported"], r["coverage_note"] or "",
                      r["proxy_symbol"])


def get(db: Database, instrument_id: str) -> Optional[Instrument]:
    r = db.conn.execute("SELECT * FROM instruments WHERE instrument_id=?", (instrument_id,)).fetchone()
    if r is not None:
        return _row(r)
    m = re.fullmatch(r"UK:LSE:([A-Z0-9.]{1,6})", instrument_id or "")
    return uk_listing(m.group(1)) if m else None


def uk_listing(sym: str) -> Instrument:
    return Instrument(f"UK:LSE:{sym}", sym, f"{sym} (London Stock Exchange listing)", "stock", "London Stock Exchange", "GB",
                      "GBX", supported="unsupported", coverage_note=NO_UK)


def search(db: Database, query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Ranked matches for a ticker, company or fund name (partial or misspelled), index, pair, or old ticker."""
    q = normalize(query)
    if not q:
        return []
    out: Dict[str, Dict[str, Any]] = {}

    def add(it: Instrument, score: float, why: str) -> None:
        cur = out.get(it.instrument_id)
        if cur is None or score > cur["score"]:
            out[it.instrument_id] = {**it.to_dict(), "score": round(score, 3), "match": why}

    m = UK_PATTERN.match(q)
    if m:
        add(uk_listing(m.group(1) or m.group(2)), 100, "London listing format")
    sym = ALIASES.get(q)
    if sym:
        for r in db.conn.execute("SELECT * FROM instruments WHERE symbol=?", (sym,)):
            add(_row(r), 97, f"former ticker {q} is now {sym}")
    compact = q.replace("/", "").replace(" ", "")
    if re.fullmatch(r"[A-Z]{6}", compact):
        for r in db.conn.execute("SELECT * FROM instruments WHERE instrument_id=?", (f"FX:{compact}",)):
            add(_row(r), 99, "currency pair")
    for r in db.conn.execute("SELECT * FROM instruments WHERE symbol=?", (q,)):
        add(_row(r), 100 if r["instrument_type"] != "index" else 98, "ticker")
    like = q.replace("%", "").replace("_", "")
    for r in db.conn.execute("SELECT * FROM instruments WHERE symbol LIKE ? AND symbol != ? LIMIT 40", (like + "%", q)):
        add(_row(r), 80 - 2 * (len(r["symbol"]) - len(q)), "ticker starts with")
    for r in db.conn.execute("SELECT * FROM instruments WHERE UPPER(name) LIKE ? LIMIT 200", (f"%{like}%",)):
        name = r["name"].upper()
        sc = 75 if name.startswith(q) else 68 if re.search(r"\b" + re.escape(q), name) else 55
        add(_row(r), sc - min(10, len(name) / 20), "name")
    if len(out) < limit and len(q) >= 3:        # misspellings: compare with the first words of every name
        names = {r["instrument_id"]: r for r in db.conn.execute("SELECT * FROM instruments")}
        firsts = {k: " ".join(v["name"].upper().split()[:max(1, len(q.split()))]) for k, v in names.items()}
        for k in difflib.get_close_matches(q, list(firsts.values()), n=limit * 3, cutoff=0.75):
            for iid, f in firsts.items():
                if f == k:
                    add(_row(names[iid]), 50 * difflib.SequenceMatcher(None, q, f).ratio(), "similar name")
    order = {"stock": 0, "etf": 1, "adr": 1, "index": 2, "forex": 2}
    res = sorted(out.values(), key=lambda x: (-x["score"], order.get(x["instrument_type"], 3), x["symbol"]))[:limit]
    for x in res:
        x["market_status"] = market_status(x["instrument_type"], x["exchange"])
    return res


def market_status(instrument_type: str, exchange: str, now: Optional[datetime] = None) -> str:
    now = now or utcnow()
    if instrument_type == "forex":
        et = now.astimezone(ET)
        wd, h = et.weekday(), et.hour
        closed = wd == 5 or (wd == 4 and h >= 17) or (wd == 6 and h < 17)
        return "closed (weekend)" if closed else "open (24-hour market)"
    if exchange == "London Stock Exchange":
        lt = now.astimezone(LONDON)
        if lt.weekday() >= 5:
            return "closed (weekend)"
        return "open" if time(8) <= lt.time() < time(16, 30) else "closed (London hours 08:00-16:30; holidays not checked)"
    d = now.astimezone(ET).date()
    if not is_trading_day(d):
        return "closed (weekend or holiday)"
    s = session(d)
    pre = datetime.combine(d, time(4), ET)
    post = datetime.combine(d, time(20), ET)
    if now < pre.astimezone(UTC):
        return "closed (premarket from 4:00 a.m. ET)"
    if now < s.open_utc:
        return "premarket"
    if now < s.close_utc:
        return "open" + (" (early close 1:00 p.m. ET)" if s.early_close else "")
    if now < post.astimezone(UTC):
        return "after hours"
    return "closed"
