"""Deterministic synthetic market used for the offline demo, tests and backtest-engine dry runs.

Everything here is SYNTHETIC. Tickers, companies, prices, news and option quotes are generated;
results computed on them say nothing about real markets. The generator is built so that every
data contract (timestamps, feeds, gaps, outages, delistings, syndicated news, late article
updates, partial option-quote coverage) is exercised the way real providers behave.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ..calendar import ET, UTC, session, trading_days
from ..labels import label_paths
from ..pricing import MINUTES_PER_YEAR, bs_delta, bs_price
from ..provenance import Provenance, SourceStatus, utcnow
from .base import CHAIN_COLS, Fetched, NewsItem, empty

SECTORS = ["Technology", "Healthcare", "Financials", "Consumer", "Energy", "Industrials", "Communications", "Materials"]
_SYL = ["Al", "Bor", "Cel", "Dun", "Ever", "Fal", "Gran", "Hal", "Ion", "Jas", "Kel", "Lum", "Mer", "Nor",
        "Or", "Pel", "Quin", "Ros", "Sol", "Tar", "Ul", "Ver", "Wex", "Xan", "Yor", "Zel"]
_SUF = ["Systems", "Labs", "Holdings", "Therapeutics", "Networks", "Energy", "Dynamics", "Bancorp", "Robotics", "Foods"]
POS_HEADLINES = [
    "{c} raises full-year guidance after strong quarter",
    "{c} beats earnings and revenue estimates",
    "Analyst upgrades {c} to Buy, lifts price target",
    "{c} wins multi-year contract with major customer",
    "{c} announces $2B share buyback program",
]
NEG_HEADLINES = [
    "{c} cuts outlook citing weaker demand",
    "{c} misses earnings estimates as margins shrink",
    "Analyst downgrades {c} to Sell on valuation",
    "{c} faces regulatory probe over sales practices",
    "{c} announces secondary stock offering",
]
NEUTRAL_HEADLINES = [
    "{c} to present at industry conference next week",
    "{c} names new chief financial officer",
    "{c} files quarterly report with SEC",
]
SOURCES = ["Benzinga", "GlobeNewswire", "BusinessWire", "PRNewswire", "MarketWatch"]
FX_PAIRS = ["EUR/USD", "USD/JPY", "GBP/USD", "USD/CAD"]
N_BARS = 78  # 5-minute bars in a full regular session


def _h(*parts) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


@dataclass
class SymbolSpec:
    idx: int
    symbol: str
    name: str
    sector: str
    exchange: str
    asset_type: str
    sigma: float
    beta: float
    price0: float
    shares_out: float
    adv_shares: float
    optionable: bool
    oi_base: float
    spread_pct: float
    gap_beta: float
    news_beta: float
    fx_beta: float
    listed_from: date
    delisted_at: Optional[date]


class SyntheticWorld:
    def __init__(
        self,
        seed: int = 7,
        n_symbols: int = 200,
        start: date = date(2012, 1, 3),
        end: date = date(2026, 12, 31),
        options_from: date = date(2020, 1, 2),
        outage_days: Optional[Dict[str, Set[date]]] = None,
    ):
        self.seed = seed
        self.start, self.end = start, end
        self.options_from = options_from
        if outage_days is None:   # deterministic simulated provider outages (a few days per year per feed)
            orng = np.random.default_rng([seed, 4242])
            all_days = trading_days(start, end)
            outage_days = {k: set(orng.choice(all_days, size=max(1, len(all_days) // 250 * n), replace=False).tolist())
                           for k, n in (("news", 3), ("fx", 2))}
        self.outage_days = outage_days
        self.days: List[date] = trading_days(start, end)
        self.day_pos = {d: i for i, d in enumerate(self.days)}
        self.n_bars = np.array([session(d).minutes // 5 for d in self.days])
        rng = np.random.default_rng(seed)
        self.specs = self._make_specs(rng, n_symbols)
        self.by_symbol = {s.symbol: s for s in self.specs}
        self._make_fx(rng)
        self._make_market(rng)
        self._news_cache: Dict[int, List[NewsItem]] = {}
        self.frames: Dict[str, pd.DataFrame] = {}
        for s in self.specs:
            self.frames[s.symbol] = self._make_symbol(s)
        self._make_membership(rng)

    # ------------------------------------------------------------------ construction
    def _make_specs(self, rng: np.random.Generator, n: int) -> List[SymbolSpec]:
        specs, used = [], set()
        all_specs = [("SPY", "Synthetic Broad Market ETF", "etf"), ("QQQ", "Synthetic Growth Index ETF", "etf")]
        for i in range(n):
            while True:
                t = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXZ"), size=int(rng.integers(3, 5))))
                if t not in used and t not in ("SPY", "QQQ"):
                    used.add(t)
                    break
            nm = f"{rng.choice(_SYL)}{rng.choice(['a','o','ex','is','on'])} {rng.choice(_SUF)} (synthetic)"
            all_specs.append((t, nm, "common"))
        for i, (t, nm, at) in enumerate(all_specs):
            etf = at == "etf"
            sigma = 0.16 if etf else float(np.clip(rng.lognormal(np.log(0.38), 0.45), 0.12, 1.2))
            listed = self.start
            if not etf and rng.random() < 0.15:
                listed = self.days[int(rng.integers(min(100, len(self.days) // 4), max(len(self.days) - 300, len(self.days) // 2)))]
            delisted = None
            if not etf and rng.random() < 0.08:
                lo = max(self.day_pos.get(listed, 0) + 300, 400)
                if lo < len(self.days) - 50:
                    delisted = self.days[int(rng.integers(lo, len(self.days) - 20))]
            price0 = 300.0 if etf else float(np.exp(rng.uniform(np.log(7), np.log(450))))
            shares = float(np.exp(rng.uniform(np.log(5e7), np.log(5e9))))
            specs.append(SymbolSpec(
                idx=i, symbol=t, name=nm, sector="ETF" if etf else str(rng.choice(SECTORS)),
                exchange="NASDAQ" if (t == "QQQ" or (not etf and rng.random() < 0.5)) else "NYSE",
                asset_type=at, sigma=sigma, beta=1.0 if etf else float(rng.uniform(0.5, 1.8)),
                price0=price0, shares_out=shares,
                adv_shares=float(shares * (0.02 if etf else rng.uniform(0.004, 0.025))),
                optionable=etf or rng.random() < 0.9,
                oi_base=float(np.exp(rng.uniform(np.log(150), np.log(30000)))),
                spread_pct=float(rng.uniform(0.02, 0.18)),
                gap_beta=0.0 if etf else float(rng.choice([-0.7, 0.7]) * rng.uniform(0.4, 1.0)),
                news_beta=0.0 if etf else float(rng.uniform(0.006, 0.016)),
                fx_beta=float(rng.normal(0, 1.2)),
                listed_from=listed, delisted_at=delisted,
            ))
        return specs

    def _make_fx(self, rng: np.random.Generator) -> None:
        start = datetime.combine(self.days[0] - timedelta(days=7), time(0), UTC)
        end = datetime.combine(self.days[-1] + timedelta(days=1), time(0), UTC)
        hours = pd.date_range(start, end, freq="1h", tz="UTC")
        # FX trades Sun 17:00 ET -> Fri 17:00 ET; drop the weekend gap
        et = hours.tz_convert(ET)
        wk = et.dayofweek
        open_mask = ~((wk == 5) | ((wk == 4) & (et.hour >= 17)) | ((wk == 6) & (et.hour < 17)))
        hours = hours[open_mask]
        base = {"EUR/USD": 1.15, "USD/JPY": 115.0, "GBP/USD": 1.35, "USD/CAD": 1.28}
        vol = {"EUR/USD": 0.0012, "USD/JPY": 0.0013, "GBP/USD": 0.0014, "USD/CAD": 0.0010}
        usd = rng.normal(0, 0.0009, len(hours))  # common USD factor
        frames = []
        for p in FX_PAIRS:
            sign = 1.0 if p.startswith("USD/") else -1.0
            r = sign * usd + rng.normal(0, vol[p] * 0.6, len(hours))
            close = base[p] * np.exp(np.cumsum(r))
            openp = np.concatenate([[base[p]], close[:-1]])
            wig = np.abs(rng.normal(0, vol[p] * 0.4, len(hours)))
            frames.append(pd.DataFrame({
                "pair": p, "ts": hours + pd.Timedelta(hours=1), "open": openp,
                "high": np.maximum(openp, close) * np.exp(wig), "low": np.minimum(openp, close) * np.exp(-wig),
                "close": close,
            }))
        self.fx = pd.concat(frames, ignore_index=True)
        # Overnight USD move per trading day: prior 16:00 ET -> 08:25 ET (knowable before cutoff).
        usd_idx = self.fx_usd_index()
        fac = []
        for i, d in enumerate(self.days):
            prev = self.days[i - 1] if i else d - timedelta(days=1)
            a = usd_idx.asof(pd.Timestamp(datetime.combine(prev, time(16), ET)))
            b = usd_idx.asof(pd.Timestamp(datetime.combine(d, time(8, 25), ET)))
            fac.append(np.log(b / a) if a and b and not np.isnan(a) and not np.isnan(b) else 0.0)
        self.fx_factor = np.array(fac)

    def fx_usd_index(self) -> pd.Series:
        piv = self.fx.pivot_table(index="ts", columns="pair", values="close")
        idx = np.exp((-np.log(piv["EUR/USD"]) + np.log(piv["USD/JPY"]) - np.log(piv["GBP/USD"]) + np.log(piv["USD/CAD"])) / 4)
        return idx.sort_index()

    def _make_market(self, rng: np.random.Generator) -> None:
        D = len(self.days)
        regime = lfilter([1.0], [1, -0.995], rng.normal(0, 0.03, D))
        self.mkt_vol = 0.008 * np.exp(0.6 * np.tanh(regime))
        trend = lfilter([1.0], [1, -0.97], rng.normal(0, 0.0004, D))
        self.mkt_on = rng.normal(0, 0.004, D) * self.mkt_vol / 0.008 - 0.6 * self.fx_factor
        self.mkt_id = trend - 1.5 * self.fx_factor + rng.normal(0, 1, D) * self.mkt_vol

    @lru_cache(maxsize=64)
    def _shocks(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = np.random.default_rng([self.seed, idx, 99])
        D = len(self.days)
        return r.normal(0, 1, (D, N_BARS)), np.abs(r.normal(0, 1, (D, N_BARS))), r.normal(0, 1, (D, 66))

    def _news_flags(self, s: SymbolSpec, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        D = len(self.days)
        has = rng.random(D) < (0.0 if s.asset_type == "etf" else 0.07)
        sent = np.where(has, rng.choice([-1.0, 0.0, 1.0], size=D, p=[0.4, 0.2, 0.4]), 0.0)
        return has, sent

    def _earnings_days(self, s: SymbolSpec) -> Dict[int, str]:
        if s.asset_type == "etf":
            return {}
        off = _h(s.symbol, "earn") % 40 + 15
        return {i: ("bmo" if _h(s.symbol, i) % 2 else "amc") for i in range(off, len(self.days), 63)}

    def _make_symbol(self, s: SymbolSpec) -> pd.DataFrame:
        rng = np.random.default_rng([self.seed, s.idx, 1])
        D = len(self.days)
        daily_sig = s.sigma / np.sqrt(252) * (self.mkt_vol / 0.008)
        latent = lfilter([1.0], [1, -0.95], rng.normal(0, 0.0022, D)) * (s.asset_type != "etf")
        has_news, sent = self._news_flags(s, rng)
        earn = self._earnings_days(s)
        earn_mult = np.ones(D)
        for i, when in earn.items():
            j = i if when == "bmo" else min(i + 1, D - 1)
            earn_mult[j] = 3.0
        gap = s.beta * self.mkt_on + rng.normal(0, 1, D) * daily_sig * 0.45 * earn_mult + sent * 0.01 * earn_mult
        drift = (
            s.beta * self.mkt_id
            + s.gap_beta * gap
            + s.news_beta * sent
            + s.fx_beta * (-1.0) * self.fx_factor * 0.8
            + latent
        )
        bar_sig = daily_sig * 0.8 / np.sqrt(N_BARS)
        Z, W, _ = self._shocks(s.idx)
        nb = self.n_bars
        mask = np.arange(N_BARS)[None, :] < nb[:, None]
        incr = (drift / nb)[:, None] + bar_sig[:, None] * Z
        incr = np.where(mask, incr, 0.0)
        # prices chained: open_d = close_{d-1} * exp(gap_d)
        id_ret = incr.sum(axis=1)
        logc = np.log(s.price0) + np.cumsum(gap + id_ret)
        close = np.exp(logc)
        openp = close * np.exp(-id_ret)
        cum = np.cumsum(incr, axis=1)
        bar_close = openp[:, None] * np.exp(cum)
        bar_open = np.concatenate([openp[:, None], bar_close[:, :-1]], axis=1)
        wick = W * bar_sig[:, None] * 0.6
        bar_high = np.maximum(bar_open, bar_close) * np.exp(wick)
        bar_low = np.minimum(bar_open, bar_close) * np.exp(-W[:, ::-1] * bar_sig[:, None] * 0.6)
        prof = 1.0 + 1.5 * (np.linspace(-1, 1, N_BARS) ** 2)
        vol_day = s.adv_shares * rng.lognormal(0, 0.35, D) * (1 + 1.5 * (earn_mult > 1))
        bar_vol = np.where(mask, prof[None, :], 0.0)
        bar_vol = bar_vol / bar_vol.sum(axis=1, keepdims=True) * vol_day[:, None]
        hi = np.where(mask, bar_high, -np.inf).max(axis=1)
        lo = np.where(mask, bar_low, np.inf).min(axis=1)
        lab = label_paths(openp, bar_close, bar_high, bar_low, bar_vol, nb)
        entry_i, exit_i = 2, nb - 4  # bar ending 9:45 / bar ending 15:45 (12:45 on early close)
        px_entry = bar_close[np.arange(D), entry_i]
        px_exit = bar_close[np.arange(D), exit_i]
        iv = np.clip(s.sigma * (self.mkt_vol / 0.008) ** 0.7 * rng.lognormal(0, 0.08, D) * (1 + 0.6 * (earn_mult > 1)), 0.08, 2.5)
        df = pd.DataFrame({
            "symbol": s.symbol, "date": self.days, "open": openp, "high": hi, "low": lo, "close": close,
            "volume": vol_day, "gap_ret": gap, "drift": drift, "bar_sig": bar_sig,
            "oc_ret": lab["oc_ret"], "vwap_frac_above": lab["frac_above"], "vwap_frac_below": lab["frac_below"], "label": lab["label"],
            "px_entry": px_entry, "px_exit": px_exit, "iv": iv, "news_sent": sent, "has_news": has_news,
        })
        live = (df["date"] >= s.listed_from) & ((df["date"] < s.delisted_at) if s.delisted_at else True)
        df = df[live].reset_index(drop=True)
        df["date"] = pd.to_datetime(df["date"]).dt.date
        return df

    def _make_membership(self, rng: np.random.Generator) -> None:
        rows = []
        commons = [s for s in self.specs if s.asset_type == "common"]
        mc = sorted(commons, key=lambda s: -s.shares_out * s.price0)
        for rank, s in enumerate(mc):
            if rank < int(len(mc) * 0.55):
                st = s.listed_from
                en = s.delisted_at
                if rng.random() < 0.15:   # joined later
                    st = self.days[int(rng.integers(self.day_pos[st], len(self.days) - 1))]
                rows.append((s.symbol, "SP500", st, en))
            if s.exchange == "NASDAQ" and rank < int(len(mc) * 0.7):
                rows.append((s.symbol, "NDX", s.listed_from, s.delisted_at))
        self.membership = pd.DataFrame(rows, columns=["symbol", "index_name", "start_date", "end_date"])

    # ------------------------------------------------------------------ helpers
    def _prov(self, dataset: str, as_of: Optional[datetime], status: SourceStatus = SourceStatus.OK,
              detail: str = "", feed: str = "synthetic") -> Provenance:
        return Provenance("fixtures", dataset, feed, as_of, utcnow(), status, detail)

    def _down(self, dataset: str, d: date) -> bool:
        return d in self.outage_days.get(dataset, set())

    def market_cap(self, symbol: str, d: date) -> float:
        s = self.by_symbol[symbol]
        f = self.frames[symbol]
        row = f[f["date"] <= d].tail(1)
        return float(row["close"].iloc[0] * s.shares_out) if len(row) else float("nan")

    # ------------------------------------------------------------------ MarketData interface
    name = "fixtures"

    def assets(self, as_of: date, include_inactive: bool = False) -> Fetched:
        """Point-in-time listing intervals. include_inactive returns delisted names too (survivorship-free)."""
        rows = []
        for s in self.specs:
            if s.listed_from > as_of:
                continue
            if not include_inactive and s.delisted_at and s.delisted_at <= as_of:
                continue
            rows.append({
                "symbol": s.symbol, "name": s.name, "exchange": s.exchange, "asset_type": s.asset_type,
                "optionable": s.optionable, "listed_from": s.listed_from, "delisted_at": s.delisted_at,
                "shares_out": s.shares_out, "sector": s.sector,
            })
        return Fetched(pd.DataFrame(rows), self._prov("assets", datetime.combine(as_of, time(0), UTC)))

    def premarket_snapshot(self, symbols: List[str], days: List[date], cutoffs: Dict[date, datetime]) -> Fetched:
        """Last premarket price and cumulative premarket volume using bars that END at or before each cutoff."""
        out = []
        for sym in symbols:
            s = self.by_symbol.get(sym)
            f = self.frames.get(sym)
            if s is None or f is None:
                continue
            _, _, P = self._shocks(s.idx)
            pos = {d: k for k, d in enumerate(f["date"])}
            cols = {c: f[c].to_numpy() for c in ("open", "gap_ret", "bar_sig", "volume")}
            for d in days:
                k = pos.get(d)
                if k is None or self._down("intraday_bars", d):
                    continue
                r = {c: v[k] for c, v in cols.items()}
                i = self.day_pos[d]
                start = datetime.combine(d, time(4, 0), ET).astimezone(UTC)
                nb = int((cutoffs[d] - start).total_seconds() // 300)
                if nb <= 0:
                    continue
                nb = min(nb, 66)
                pm_t = np.linspace(0, 1, 67)[1:]
                noise = (P[i, :66] - P[i, :66].mean()) * r["bar_sig"] * 0.3
                prev_close = r["open"] / np.exp(r["gap_ret"])
                pm_c = prev_close * np.exp(r["gap_ret"] * pm_t ** 0.5 + noise * (1 - pm_t))
                pm_c[-1] = r["open"]
                vol = (r["volume"] * 0.002 * (1 + 4 * pm_t))[:nb].sum()
                out.append({"symbol": sym, "date": d, "pm_last": float(pm_c[nb - 1]), "pm_volume": float(vol),
                            "pm_ts": start + timedelta(minutes=5 * nb)})
        df = pd.DataFrame(out, columns=["symbol", "date", "pm_last", "pm_volume", "pm_ts"])
        last = df["pm_ts"].max() if len(df) else None
        return Fetched(df, self._prov("premarket_5m", last))

    def option_liquidity(self, symbols: List[str], day: date) -> Fetched:
        """Near-the-money liquidity summary as of the prior session close (for universe screening)."""
        rows = []
        for sym in symbols:
            s = self.by_symbol.get(sym)
            if s is None:
                continue
            if not s.optionable:
                rows.append({"symbol": sym, "atm_oi": 0, "atm_spread_pct": np.nan, "status": "not_optionable"})
            elif day < self.options_from:
                rows.append({"symbol": sym, "atm_oi": np.nan, "atm_spread_pct": np.nan, "status": "no_history"})
            else:
                rows.append({"symbol": sym, "atm_oi": s.oi_base * 6, "atm_spread_pct": s.spread_pct, "status": "ok"})
        return Fetched(pd.DataFrame(rows, columns=["symbol", "atm_oi", "atm_spread_pct", "status"]),
                       self._prov("option_liquidity", None))

    def index_membership(self, as_of: date) -> Fetched:
        m = self.membership
        live = m[(m["start_date"] <= as_of) & (m["end_date"].isna() | (m["end_date"].map(lambda x: x is None or x > as_of)))]
        return Fetched(live[["symbol", "index_name"]].reset_index(drop=True),
                       self._prov("index_membership", datetime.combine(as_of, time(0), UTC)))

    def daily_bars(self, symbols: List[str], start: date, end: date) -> Fetched:
        if self._down("daily_bars", end):
            return Fetched(empty(["symbol", "date", "open", "high", "low", "close", "volume"]),
                           self._prov("stock_bars_1d", None, SourceStatus.UNAVAILABLE, "simulated outage"))
        parts = [self.frames[s][(self.frames[s]["date"] >= start) & (self.frames[s]["date"] <= end)]
                 for s in symbols if s in self.frames]
        df = pd.concat(parts, ignore_index=True) if parts else empty(["symbol", "date"])
        df = df[["symbol", "date", "open", "high", "low", "close", "volume"]]
        last = df["date"].max() if len(df) else None
        return Fetched(df, self._prov("stock_bars_1d", session(last).close_utc if last else None))

    def truth(self, symbols: List[str], start: date, end: date) -> pd.DataFrame:
        """Outcome columns (labels, entry/exit prices). Only the backtester's label step may read this."""
        parts = [self.frames[s][(self.frames[s]["date"] >= start) & (self.frames[s]["date"] <= end)] for s in symbols if s in self.frames]
        return pd.concat(parts, ignore_index=True)

    def intraday_bars(self, symbols: List[str], day: date, start_utc: datetime, end_utc: datetime) -> Fetched:
        if self._down("intraday_bars", day):
            return Fetched(empty(["symbol", "ts"]), self._prov("stock_bars_5m", None, SourceStatus.UNAVAILABLE, "simulated outage"))
        i = self.day_pos[day]
        sess = session(day)
        out = []
        for sym in symbols:
            s = self.by_symbol.get(sym)
            f = self.frames.get(sym)
            if s is None or f is None:
                continue
            row = f[f["date"] == day]
            if row.empty:
                continue
            r = row.iloc[0]
            Z, W, P = self._shocks(s.idx)
            nb = self.n_bars[i]
            # regular session
            incr = r["drift"] / nb + r["bar_sig"] * Z[i, :nb]
            c = r["open"] * np.exp(np.cumsum(incr))
            o = np.concatenate([[r["open"]], c[:-1]])
            wick = W[i, :nb] * r["bar_sig"] * 0.6
            ts = [sess.open_utc + timedelta(minutes=5 * (k + 1)) for k in range(nb)]
            prof = 1.0 + 1.5 * (np.linspace(-1, 1, N_BARS) ** 2)
            v = prof[:nb] / prof[:nb].sum() * r["volume"]
            reg = pd.DataFrame({"ts": ts, "open": o, "high": np.maximum(o, c) * np.exp(wick),
                                "low": np.minimum(o, c) * np.exp(-W[i, ::-1][:nb] * r["bar_sig"] * 0.6), "close": c, "volume": v})
            # premarket 04:00-09:30 ET: path from prior close to the open (gap realised gradually)
            prev_close = r["open"] / np.exp(r["gap_ret"])
            npm = 66
            pm_t = np.linspace(0, 1, npm + 1)[1:]
            noise = (P[i, :npm] - P[i, :npm].mean()) * r["bar_sig"] * 0.3
            pm_c = prev_close * np.exp(r["gap_ret"] * pm_t ** 0.5 + noise * (1 - pm_t))
            pm_c[-1] = r["open"]
            pm_o = np.concatenate([[prev_close], pm_c[:-1]])
            pm_ts = [datetime.combine(day, time(4, 0), ET).astimezone(UTC) + timedelta(minutes=5 * (k + 1)) for k in range(npm)]
            pm = pd.DataFrame({"ts": pm_ts, "open": pm_o, "high": np.maximum(pm_o, pm_c), "low": np.minimum(pm_o, pm_c),
                               "close": pm_c, "volume": r["volume"] * 0.002 * (1 + 4 * pm_t)})
            both = pd.concat([pm, reg], ignore_index=True)
            both["symbol"] = sym
            out.append(both)
        df = pd.concat(out, ignore_index=True) if out else empty(["symbol", "ts", "open", "high", "low", "close", "volume"])
        if len(df):
            df = df[(df["ts"] > start_utc) & (df["ts"] <= end_utc)]
        last = df["ts"].max() if len(df) else None
        return Fetched(df[["symbol", "ts", "open", "high", "low", "close", "volume"]].reset_index(drop=True),
                       self._prov("stock_bars_5m", last.to_pydatetime() if last is not None else None))

    def _spot_at(self, sym: str, ts: datetime) -> Tuple[Optional[float], Optional[float], Optional[date]]:
        f = self.frames[sym]
        d_et = ts.astimezone(ET)
        d = d_et.date()
        row = f[f["date"] <= d].tail(2)
        if row.empty:
            return None, None, None
        last = row.iloc[-1]
        if last["date"] == d:
            sess = session(d)
            if ts < sess.open_utc:
                prev = row.iloc[0] if len(row) == 2 else last
                return float(prev["close"]), float(prev["iv"]), prev["date"]
            if ts >= sess.close_utc:
                return float(last["close"]), float(last["iv"]), d
            k = int((ts - sess.open_utc).total_seconds() // 300)
            bars = self.intraday_bars([sym], d, sess.open_utc, sess.close_utc).data
            k = min(max(k - 1, 0), len(bars) - 1)
            return float(bars["close"].iloc[k]), float(last["iv"]), d
        return float(last["close"]), float(last["iv"]), last["date"]

    def option_chain(self, underlying: str, as_of: datetime) -> Fetched:
        """Synthetic *historical-style* quotes: each quote carries its own timestamp (`quote_ts`)."""
        s = self.by_symbol.get(underlying)
        d = as_of.astimezone(ET).date()
        if s is None or not s.optionable:
            return Fetched(empty(CHAIN_COLS), self._prov("option_chain", None, SourceStatus.EMPTY, "not optionable"))
        if d < self.options_from:
            return Fetched(empty(CHAIN_COLS), self._prov("option_chain", None, SourceStatus.EMPTY,
                                                          f"no historical option quotes before {self.options_from}"))
        if self._down("option_chain", d) or _h(self.seed, underlying, d, "optgap") % 100 < 2:
            return Fetched(empty(CHAIN_COLS), self._prov("option_chain", None, SourceStatus.UNAVAILABLE, "quotes missing for this date"))
        spot, iv, quote_day = self._spot_at(underlying, as_of)
        if spot is None:
            return Fetched(empty(CHAIN_COLS), self._prov("option_chain", None, SourceStatus.EMPTY, "no underlying price"))
        # Quote time: the actual as-of time during a session, otherwise the prior session's last quote (15:59:59)
        sess_d = session(quote_day)
        if sess_d.open_utc <= as_of < sess_d.close_utc:
            qts = as_of
        else:
            qts = min(as_of, sess_d.close_utc - timedelta(seconds=1))
        inc = 1.0 if spot < 50 else (2.5 if spot < 200 else 5.0)
        strikes = np.arange(np.floor(spot * 0.85 / inc) * inc, spot * 1.15 + inc, inc)
        strikes = strikes[strikes > 0]
        expiries = []
        cur = d
        while len(expiries) < 5:
            if cur.weekday() == 4:
                expiries.append(cur)
            cur += timedelta(days=1)
        rows = []
        rng = np.random.default_rng([self.seed, s.idx, _h(qts.isoformat())])
        for exp in expiries:
            exp_close = datetime.combine(exp, time(16), ET).astimezone(UTC)
            T = max((exp_close - qts).total_seconds() / 60.0, 1.0) / MINUTES_PER_YEAR
            for right in ("C", "P"):
                mny = np.log(strikes / spot)
                sk_iv = iv * (1 + 0.8 * mny ** 2 * 10 - (0.15 * mny if right == "P" else 0))
                mid = bs_price(spot, strikes, T, sk_iv, right)
                delta = bs_delta(spot, strikes, T, sk_iv, right)
                half = np.maximum(0.01, s.spread_pct * mid / 2 + 0.005 * rng.random(len(strikes)))
                bid = np.maximum(0.0, np.round(mid - half, 2))
                ask = np.round(mid + half, 2)
                oi = np.round(s.oi_base * np.exp(-np.abs(mny) * 12) * rng.lognormal(0, 0.4, len(strikes))).astype(int)
                vol = np.round(oi * rng.uniform(0.05, 0.6, len(strikes))).astype(int)
                for k, K in enumerate(strikes):
                    occ = f"{underlying}{exp:%y%m%d}{right}{int(round(K * 1000)):08d}"
                    rows.append([occ, underlying, exp, float(K), right, float(bid[k]), float(ask[k]), 10, 10,
                                 int(vol[k]), int(oi[k]), float(sk_iv[k]), float(delta[k]), None, None, None, qts, "synthetic"])
        df = pd.DataFrame(rows, columns=CHAIN_COLS)
        return Fetched(df, self._prov("option_chain", qts))

    def _news_for_day(self, i: int) -> List[NewsItem]:
        if i in self._news_cache:
            return self._news_cache[i]
        d = self.days[i]
        prev = self.days[i - 1] if i else d - timedelta(days=1)
        items: List[NewsItem] = []
        if not hasattr(self, "_rowpos"):
            self._rowpos = {sym: {dd: k for k, dd in enumerate(f["date"])} for sym, f in self.frames.items()}
            self._newscols = {sym: (f["has_news"].to_numpy(), f["news_sent"].to_numpy()) for sym, f in self.frames.items()}
        for s in self.specs:
            k = self._rowpos[s.symbol].get(d)
            if k is None:
                continue
            hn, ns = self._newscols[s.symbol]
            r = {"has_news": hn[k], "news_sent": ns[k]}
            # pre-open story that drives the forecast-relevant move
            if r["has_news"]:
                sent = r["news_sent"]
                tmpl = POS_HEADLINES if sent > 0 else NEG_HEADLINES if sent < 0 else NEUTRAL_HEADLINES
                h = tmpl[_h(s.symbol, d) % len(tmpl)].format(c=s.name.replace(" (synthetic)", ""))
                pub = datetime.combine(prev, time(16, 5), ET) + timedelta(minutes=_h(s.symbol, d, "t") % 900)
                pub = pub.astimezone(UTC)
                kind = "analyst" if "nalyst" in h else ("earnings" if "earnings" in h or "guidance" in h else "company")
                it = NewsItem(
                    item_id=f"fx-{s.symbol}-{d:%Y%m%d}-a", source=SOURCES[_h(s.symbol, d, "s") % len(SOURCES)],
                    url=f"https://example.invalid/news/{s.symbol}/{d:%Y%m%d}/a", headline=h,
                    summary=f"Synthetic story about {s.symbol}.", published_at=pub,
                    received_at=pub + timedelta(seconds=_h(s.symbol, d, "lag") % 90), symbols=[s.symbol], kind=kind,
                )
                if _h(s.symbol, d, "upd") % 100 < 5:
                    it.updated_at = datetime.combine(d, time(12, 0), ET).astimezone(UTC)
                items.append(it)
                if _h(s.symbol, d, "dup") % 100 < 30:  # syndicated copy
                    items.append(NewsItem(
                        item_id=f"fx-{s.symbol}-{d:%Y%m%d}-a-syn", source=SOURCES[(_h(s.symbol, d, "s") + 1) % len(SOURCES)],
                        url=f"https://example.invalid/wire/{s.symbol}/{d:%Y%m%d}", headline=h + " ",
                        summary="Syndicated copy.", published_at=pub + timedelta(minutes=3),
                        received_at=pub + timedelta(minutes=3, seconds=20), symbols=[s.symbol], kind=kind,
                    ))
            # an intraday story (after the cutoff) -- must never reach a premarket forecast
            if _h(s.symbol, d, "late") % 100 < 4:
                pub = datetime.combine(d, time(11, 0), ET).astimezone(UTC)
                items.append(NewsItem(
                    item_id=f"fx-{s.symbol}-{d:%Y%m%d}-late", source="MarketWatch",
                    url=f"https://example.invalid/news/{s.symbol}/{d:%Y%m%d}/late",
                    headline=f"{s.name.replace(' (synthetic)', '')} shares move sharply midday",
                    summary="Intraday story.", published_at=pub, received_at=pub + timedelta(seconds=30),
                    symbols=[s.symbol], kind="company",
                ))
        self._news_cache[i] = items
        return items

    def news(self, symbols: List[str], start: datetime, end: datetime) -> Fetched:
        d_end = end.astimezone(ET).date()
        d_start = start.astimezone(ET).date()
        if d_start == d_end or (d_end - d_start).days <= 3:
            if self._down("news", d_end):
                return Fetched([], self._prov("news", None, SourceStatus.UNAVAILABLE, "simulated news feed outage"))
        down = sorted(d for d in self.outage_days.get("news", set()) if d_start <= d <= d_end)
        want = set(symbols)
        out = []
        d0 = start.astimezone(ET).date() - timedelta(days=1)
        for d in trading_days(d0, d_end + timedelta(days=1)):
            if d not in self.day_pos:
                continue
            for it in self._news_for_day(self.day_pos[d]):
                if want & set(it.symbols) and start <= it.published_at <= end and it.received_at.astimezone(ET).date() not in down:
                    out.append(it)
        st = SourceStatus.OK if out else SourceStatus.EMPTY
        prov = self._prov("news", end, st, f"{len(down)} outage day(s) in range" if down else "")
        prov.extra["unavailable_days"] = down
        return Fetched(out, prov)

    def earnings(self, symbols: List[str], start: date, end: date) -> Fetched:
        rows = []
        for sym in symbols:
            s = self.by_symbol.get(sym)
            if not s:
                continue
            for i, when in self._earnings_days(s).items():
                if start <= self.days[i] <= end:
                    rows.append({"symbol": sym, "date": self.days[i], "time": when})
        return Fetched(pd.DataFrame(rows, columns=["symbol", "date", "time"]), self._prov("earnings", None))

    def macro_events(self, start: date, end: date) -> Fetched:
        rows = []
        cur = date(start.year, start.month, 1)
        while cur <= end:
            for name, day, t in (("CPI", 12, "08:30"), ("Nonfarm Payrolls", None, "08:30")):
                if day is None:
                    dd = cur + timedelta(days=(4 - cur.weekday()) % 7)
                else:
                    dd = cur.replace(day=day)
                if start <= dd <= end:
                    rows.append({"event": name, "date": dd, "time_et": t})
            if cur.month in (1, 3, 5, 6, 7, 9, 11, 12):
                dd = cur.replace(day=min(28, 18 + cur.month % 7))
                if start <= dd <= end:
                    rows.append({"event": "FOMC rate decision", "date": dd, "time_et": "14:00"})
            cur = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
        return Fetched(pd.DataFrame(rows, columns=["event", "date", "time_et"]), self._prov("macro_calendar", None))

    # ------------------------------------------------------------------ FxData interface
    def fx_bars(self, pairs: List[str], start: datetime, end: datetime) -> Fetched:
        if (end - start) <= timedelta(days=3) and self._down("fx", end.astimezone(ET).date()):
            return Fetched(empty(["pair", "ts"]), self._prov("fx_bars_1h", None, SourceStatus.UNAVAILABLE, "simulated outage"))
        f = self.fx
        out_days = self.outage_days.get("fx", set())
        if out_days:
            f = f[~f["ts"].dt.tz_convert(ET).dt.date.isin(out_days)]
        df = f[(f["pair"].isin(pairs)) & (f["ts"] > pd.Timestamp(start)) & (f["ts"] <= pd.Timestamp(end))]
        last = df["ts"].max() if len(df) else None
        return Fetched(df.reset_index(drop=True), self._prov("fx_bars_1h", last.to_pydatetime() if last is not None else None))


_WORLDS: Dict[tuple, SyntheticWorld] = {}


def get_world(**kw) -> SyntheticWorld:
    key = tuple(sorted((k, str(v)) for k, v in kw.items()))
    if key not in _WORLDS:
        _WORLDS[key] = SyntheticWorld(**kw)
    return _WORLDS[key]
