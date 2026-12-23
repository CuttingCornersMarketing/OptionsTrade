"""Build the point-in-time decision panel for one or many sessions (shared by live pipeline and backtest)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import strategies as strat_mod
from .calendar import ET, UTC, prev_trading_day, session, trading_days
from .config import Settings
from .data.base import NewsItem
from .features import (asof_join, add_derived, assert_no_leakage, cutoff_for, daily_features, strategy_panel)
from .filings import FILING_FEATURES, LOOKBACK_DAYS, filing_features
from .news import dedupe, news_features, point_in_time, score_items
from .provenance import Provenance, SourceStatus, explain_unavailable
from .technical import PRIOR_COLS, session_shapes, technical_panel

log = logging.getLogger(__name__)
CONTEXT_SYMBOLS = ["SPY", "QQQ"]


@dataclass
class PanelResult:
    panel: pd.DataFrame
    warnings: List[str] = field(default_factory=list)
    provenance: List[Provenance] = field(default_factory=list)
    news_by_key: Dict[tuple, list] = field(default_factory=dict)       # (symbol, date) -> scored news
    news_status: Dict[date, SourceStatus] = field(default_factory=dict)
    sec_missing: List[str] = field(default_factory=list)               # names whose SEC filings could not be refreshed
    fx_status: Dict[date, SourceStatus] = field(default_factory=dict)
    premarket_down: List[date] = field(default_factory=list)           # sessions whose premarket request failed
    macro: pd.DataFrame = field(default_factory=pd.DataFrame)
    strategy_states: Dict[tuple, dict] = field(default_factory=dict)
    universe_counts: Dict[date, dict] = field(default_factory=dict)


def _premarket_generic(md, symbols: Dict[date, List[str]], days: List[date], cutoffs: Dict[date, datetime]):
    """Fallback for adapters without a bulk premarket method: use extended-hours 5m bars. symbols: names wanted per day.
    A feed that arrives late (premarket_lag) stops that much before the cutoff, in training as well as live."""
    lag = getattr(md, "premarket_lag", timedelta(0))
    rows, provs = [], []
    for d in days:
        start = datetime.combine(d, time(4, 0), ET).astimezone(UTC)
        end = cutoffs[d] - lag
        if end <= start:
            continue
        f = md.intraday_bars(symbols.get(d, []), d, start, end)
        provs.append(f.prov)
        for sym, g in f.data.groupby("symbol"):
            g = g[g["ts"] <= end].sort_values("ts")
            if len(g):
                rows.append({"symbol": sym, "date": d, "pm_last": g["close"].iloc[-1], "pm_volume": g["volume"].sum(),
                             "pm_ts": g["ts"].iloc[-1]})
    return pd.DataFrame(rows, columns=["symbol", "date", "pm_last", "pm_volume", "pm_ts"]), provs


def build_panel(md, fxsrc, days: List[date], cfg: Settings, strategy_names: Optional[List[str]] = None,
                with_news: bool = True, with_fx: bool = True, warmup_days: int = 400,
                only_symbols: Optional[List[str]] = None, cutoff_at: Optional[datetime] = None,
                pool_only: bool = False) -> PanelResult:
    """Point-in-time features for `days`.

    only_symbols: build just these instruments (any listed type) plus the market-context symbols. The model inputs of
        one stock do not depend on other stocks, so its values equal those of the full build; the volatility rank does
        depend on the universe and is not meaningful in such a build.
    cutoff_at: use an earlier data cutoff than the scheduled one (an on-demand request before the scheduled cutoff).
    pool_only: stop after the volatility screen (no premarket, news, options or SEC requests)."""
    res = PanelResult(pd.DataFrame())
    days = sorted(days)
    first, last = days[0], days[-1]
    hist_start = first - timedelta(days=warmup_days)
    hist_end = prev_trading_day(last)
    cutoffs = {d: cutoff_for(d, cfg.schedule.publish_minutes_before_open) for d in days}
    if cutoff_at is not None:
        cutoffs = {d: min(c, cutoff_at) for d, c in cutoffs.items()}

    # 1. Point-in-time listings (incl. names delisted later) ----------------------------------
    assets = md.assets(last, include_inactive=True)
    res.provenance.append(assets.prov)
    a = assets.data
    if assets.prov.status == SourceStatus.UNAVAILABLE or a.empty or "asset_type" not in a.columns:
        res.warnings.append("CRITICAL: " + explain_unavailable(assets.prov, "the stock list")
                            + " -- cannot rank or forecast")
        return res
    # Only optionable common stocks can ever be eligible; SPY/QQQ are kept for market context.
    if only_symbols is not None:
        a = a[a["symbol"].isin(set(only_symbols) | set(CONTEXT_SYMBOLS))]
    else:
        a = a[((a["asset_type"] == "common") & a["optionable"].fillna(False).astype(bool)) | a["symbol"].isin(CONTEXT_SYMBOLS)]
    symbols = a["symbol"].tolist()

    # 2. Daily bars through the last COMPLETED session before `last` --------------------------
    bars = md.daily_bars(symbols, hist_start, hist_end)
    res.provenance.append(bars.prov)
    if bars.prov.status == SourceStatus.UNAVAILABLE or bars.data.empty:
        why = (explain_unavailable(bars.prov, "daily price history") if bars.prov.status == SourceStatus.UNAVAILABLE
               else "daily equity bars came back empty")
        res.warnings.append(f"CRITICAL: {why} -- cannot rank or forecast")
        return res
    daily = bars.data

    strats = strat_mod.build(cfg.strategies, only=strategy_names)
    per_bar = []
    fx_df = None
    if with_fx:
        fx_f = fxsrc.fx_bars(cfg.fx_pairs, datetime.combine(hist_start, time(0), UTC), max(cutoffs.values()))
        res.provenance.append(fx_f.prov)
        fx_df = fx_f.data if fx_f.prov.status != SourceStatus.UNAVAILABLE else None
        if fx_f.prov.status == SourceStatus.PARTIAL:
            res.warnings.append("FX data incomplete (" + ", ".join(fx_f.prov.extra.get("failed_pairs", [])) + " missing); the "
                                "average dollar move is left blank rather than computed from fewer pairs")
        if fx_df is None:
            res.warnings.append("FX data unavailable: " + explain_unavailable(fx_f.prov, "forex data")
                                + "; forex context and FX features missing (imputed)")

    # FX overnight move per session date (prior close -> cutoff), used for features AND per-name FX beta.
    fx_rows = []
    all_sessions = trading_days(hist_start, last)
    if fx_df is not None and len(fx_df):
        fx_sorted = {p: g.sort_values("ts") for p, g in fx_df.groupby("pair")}
        sgn = {"EUR/USD": -1, "GBP/USD": -1, "USD/JPY": 1, "USD/CAD": 1}
        need = [p for p in cfg.fx_pairs if p in sgn]
        for i, d in enumerate(all_sessions[1:], 1):
            prev = all_sessions[i - 1]
            t0 = pd.Timestamp(datetime.combine(prev, time(16), ET).astimezone(UTC))
            t1 = pd.Timestamp(cutoffs.get(d) or cutoff_for(d, cfg.schedule.publish_minutes_before_open))
            chg = {}
            last_ts = None
            for p, g in fx_sorted.items():
                ts = g["ts"].values
                i0 = np.searchsorted(ts, t0.to_datetime64(), side="right") - 1
                i1 = np.searchsorted(ts, t1.to_datetime64(), side="right") - 1
                if i0 >= 0 and i1 > i0 and (t1 - g["ts"].iat[i1]) <= pd.Timedelta(hours=3) and (t0 - g["ts"].iat[i0]) <= pd.Timedelta(hours=72):
                    chg[p] = float(np.log(g["close"].iat[i1] / g["close"].iat[i0]))
                    last_ts = max(last_ts, g["ts"].iat[i1]) if last_ts is not None else g["ts"].iat[i1]
            # Every pair or nothing: an average over fewer pairs is a different quantity, and it would pass as normal.
            vals = [sgn[p] * chg[p] for p in need] if all(p in chg for p in need) else []
            fx_rows.append({"date": d, "fx_usd_on": np.mean(vals) if vals else np.nan,
                            "fx_eurusd_on": chg.get("EUR/USD", np.nan), "fx_usdjpy_on": chg.get("USD/JPY", np.nan),
                            "_ts_fx": last_ts})
    fx_day = pd.DataFrame(fx_rows, columns=["date", "fx_usd_on", "fx_eurusd_on", "fx_usdjpy_on", "_ts_fx"])
    for d in days:
        res.fx_status[d] = SourceStatus.OK if (len(fx_day) and d in set(fx_day["date"]) and
                                               not np.isnan(fx_day.set_index("date").loc[d, "fx_usd_on"])) else SourceStatus.UNAVAILABLE

    for sym, g in daily.groupby("symbol"):
        f = daily_features(g)
        if len(fx_day):
            f = f.merge(fx_day[["date", "fx_usd_on"]].rename(columns={"fx_usd_on": "_fxon"}), on="date", how="left")
            x, y = f["_fxon"], f["_oc"]
            cov = (x * y).rolling(120, min_periods=40).mean() - x.rolling(120, min_periods=40).mean() * y.rolling(120, min_periods=40).mean()
            f["fx_beta_est"] = (cov / x.rolling(120, min_periods=40).var()).clip(-3, 3)
            f = f.drop(columns=["_fxon"])
        else:
            f["fx_beta_est"] = np.nan
        f["symbol"] = sym
        per_bar.append(f)
    per_bar_df = pd.concat(per_bar, ignore_index=True)

    # 3. Decision rows: every listed symbol on every requested session ------------------------
    dec = []
    for d in days:
        live = a[(a["listed_from"] <= d) & (a["delisted_at"].isna() | a["delisted_at"].map(lambda x: x is None or pd.isna(x) or x > d))]
        for sym in live["symbol"]:
            dec.append((sym, d, cutoffs[d]))
    decisions = pd.DataFrame(dec, columns=["symbol", "date", "cutoff"])
    keep = [c for c in per_bar_df.columns if c not in ("open", "high", "low", "volume", "_gap", "_oc")]
    right = per_bar_df[keep].rename(columns={"date": "bar_date"})
    panel = asof_join(decisions, right)
    panel["_ts_daily"] = panel["knowable_at"]
    panel = panel.merge(a[["symbol", "name", "exchange", "asset_type", "optionable", "sector", "shares_out"]], on="symbol", how="left")
    panel["market_cap"] = panel["close"] * panel["shares_out"]
    # stale bars: the last bar must be the immediately preceding session
    panel["prev_session"] = panel["date"].map(lambda d: prev_trading_day(d))
    panel["bars_current"] = panel["bar_date"] == panel["prev_session"]

    # 3b. Volatility score over ALL stock-eligible names (prior-session data only), then keep the top
    #     `candidate_pool` per session (+ context symbols) for the expensive per-name fetches below.
    panel["ineligible_reason"] = stock_checks(panel, cfg)
    panel["vol_score"] = np.nan
    for d, idx in panel.groupby("date").groups.items():
        g = panel.loc[idx]
        elig = g["ineligible_reason"] == ""
        score = sum(w * g.loc[elig, comp].rank(pct=True) for comp, w in cfg.universe.score_components.items())
        panel.loc[g.index[elig], "vol_score"] = score / max(1e-9, sum(cfg.universe.score_components.values()))
        res.universe_counts[d] = {"listed_optionable_common": int((g["asset_type"] == "common").sum()), "stock_eligible": int(elig.sum())}
    pre_rank = panel.groupby("date")["vol_score"].rank(ascending=False, method="first")
    if only_symbols is None:          # a restricted build keeps what it was asked for, eligible or not
        panel = panel[(pre_rank <= cfg.universe.candidate_pool) | panel["symbol"].isin(CONTEXT_SYMBOLS)].reset_index(drop=True)
    if pool_only:
        res.panel = panel
        return res

    # 3c. Strategy states are slow to compute and play no part in the screen, so only surviving names get them.
    pool = daily[daily["symbol"].isin(set(panel["symbol"]))]
    sp = [strategy_panel(g, strats).drop(columns=["knowable_at"]).assign(symbol=s, bar_date=g["date"].sort_values().to_numpy())
          for s, g in pool.groupby("symbol")]        # strategy_panel returns one row per bar, in date order
    if sp:
        panel = panel.merge(pd.concat(sp, ignore_index=True), on=["symbol", "bar_date"], how="left")

    # 4. Premarket -------------------------------------------------------------------------------
    syms = sorted(panel["symbol"].unique().tolist())
    if hasattr(md, "premarket_snapshot"):
        pm_f = md.premarket_snapshot(syms, days, cutoffs)
        pm, provs = pm_f.data, [pm_f.prov]
    else:
        pm, provs = _premarket_generic(md, {d: sorted(g) for d, g in panel.groupby("date")["symbol"]}, days, cutoffs)
        res.premarket_down = [d for d, p in zip(days, provs) if p.status == SourceStatus.UNAVAILABLE] if len(provs) == len(days) else []
        if res.premarket_down:
            res.warnings.append(f"Premarket prices could not be loaded for {len(res.premarket_down)} session(s)")
    res.provenance.extend(provs)
    panel = panel.merge(pm, on=["symbol", "date"], how="left")
    panel["_ts_pm"] = panel["pm_ts"]
    panel["premarket_ok"] = panel["pm_last"].notna()
    panel["pm_last"] = panel["pm_last"].fillna(panel["close"])   # no premarket print -> no gap info (flagged)
    panel["pm_volume"] = panel["pm_volume"].fillna(0.0)

    # 4b. Candidate technical indicators (completed bars only; unused by a model until they pass the admission test)
    panel = panel.merge(technical_panel(daily, syms), on=["symbol", "bar_date"], how="left")
    shapes = []
    for d in days if cfg.research.prior_session_bars else []:
        prev = session(prev_trading_day(d))
        f = md.intraday_bars(panel.loc[panel["date"] == d, "symbol"].tolist(), prev.day, prev.open_utc, prev.close_utc)
        if len(f.data):
            shapes.append(session_shapes(f.data, prev.open_utc).assign(date=d))
    panel = panel.merge(pd.concat(shapes, ignore_index=True) if shapes else pd.DataFrame(columns=["symbol", "date"] + PRIOR_COLS),
                        on=["symbol", "date"], how="left")
    for c in PRIOR_COLS:
        panel[c] = panel[c].astype(float)

    # 5. FX ------------------------------------------------------------------------------------
    panel = panel.merge(fx_day, on="date", how="left")

    # 6. Earnings & macro calendars (scheduled, known in advance) -------------------------------
    earn = md.earnings(syms, first - timedelta(days=5), last).data
    res.provenance.append(Provenance(md.name, "earnings", "calendar", None, datetime.now(tz=UTC)))
    panel["earn_today"] = 0.0
    panel["earn_prev_amc"] = 0.0
    panel["earn_today_amc"] = 0.0
    if len(earn):
        e = earn.copy()
        bmo = set(zip(e.loc[e["time"] == "bmo", "symbol"], e.loc[e["time"] == "bmo", "date"]))
        amc = set(zip(e.loc[e["time"] == "amc", "symbol"], e.loc[e["time"] == "amc", "date"]))
        keys = list(zip(panel["symbol"], panel["date"]))
        prevk = list(zip(panel["symbol"], panel["prev_session"]))
        panel["earn_today"] = [1.0 if k in bmo else 0.0 for k in keys]
        panel["earn_today_amc"] = [1.0 if k in amc else 0.0 for k in keys]
        panel["earn_prev_amc"] = [1.0 if k in amc else 0.0 for k in prevk]
    # 6b. SEC filing index (accepted before the cutoff only). Optional: blank when no contact address is configured.
    sec = getattr(md, "sec", None)
    if sec is not None and sec.configured:
        # A single-day (live) build refreshes the highest-ranked names first and stops after a fixed time, so a slow
        # SEC site cannot hold up the report. Names not refreshed stay blank.
        order = panel.sort_values("vol_score", ascending=False, na_position="last")["symbol"].drop_duplicates()
        sf = sec.filings([s for s in order if s not in CONTEXT_SYMBOLS], min(cutoffs.values()) - timedelta(days=LOOKBACK_DAYS + 5),
                         max(cutoffs.values()), cfg.research.sec_budget_seconds if len(days) == 1 else None)
        res.provenance.append(sf.prov)
        blank = set(sf.prov.extra["missing"]) | set(sf.prov.extra.get("not_sec_filers", [])) | set(CONTEXT_SYMBOLS)
        feats = filing_features(sf.data, panel[["symbol", "date", "prev_session", "cutoff"]], set(syms) - blank)
        panel = pd.concat([panel, feats], axis=1)
        res.sec_missing = sf.prov.extra["missing"]
        if res.sec_missing:
            res.warnings.append(f"SEC filings not loaded for {len(res.sec_missing)} of {len(syms)} screened names; "
                                "earnings and filing notes may be missing for them")
    else:
        for c in FILING_FEATURES:
            panel[c] = np.nan
    res.macro = md.macro_events(first, last + timedelta(days=1)).data

    # 7. News (received <= cutoff only) -------------------------------------------------------
    for c in ("news_score", "news_abs", "news_count"):
        panel[c] = 0.0
    panel["_ts_news"] = pd.NaT
    if with_news:
        # Novelty looks back 7 days before the cutoff, so a short run must fetch that much too or its scores would differ
        # from the ones the model was trained on.
        nf = md.news(syms, datetime.combine(first - timedelta(days=8), time(0), UTC), max(cutoffs.values()))
        res.provenance.append(nf.prov)
        items: List[NewsItem] = dedupe(nf.data) if nf.prov.status != SourceStatus.UNAVAILABLE else []
        by_sym: Dict[str, List[NewsItem]] = {}
        for it in items:
            for s in it.symbols:
                by_sym.setdefault(s, []).append(it)
        idx = {(s, d): i for i, (s, d) in enumerate(zip(panel["symbol"], panel["date"]))}
        down_days = set(nf.prov.extra.get("unavailable_days", []))
        for d in days:
            res.news_status[d] = SourceStatus.UNAVAILABLE if (nf.prov.status == SourceStatus.UNAVAILABLE or d in down_days) else SourceStatus.OK
        if down_days & set(days) and nf.prov.status != SourceStatus.UNAVAILABLE:
            res.warnings.append(f"News feed unavailable on {len(down_days & set(days))} session(s); flagged, never back-filled")
        if nf.prov.status == SourceStatus.UNAVAILABLE:
            res.warnings.append("News feed unavailable: news features set to neutral and flagged")
        sc_cols = {c: panel[c].to_numpy().copy() for c in ("news_score", "news_abs", "news_count")}
        ts_col = [pd.NaT] * len(panel)
        import bisect
        for s, its in by_sym.items():
            its = sorted(its, key=lambda x: x.received_at)
            rts = [it.received_at for it in its]
            for d in days:
                k = idx.get((s, d))
                if k is None:
                    continue
                c = cutoffs[d]
                hi = bisect.bisect_right(rts, c)
                lo = bisect.bisect_right(rts, c - timedelta(hours=40))
                win = point_in_time(its[lo:hi], c)
                if not win:
                    continue
                hist = its[bisect.bisect_left(rts, c - timedelta(days=7)):hi]
                scored = score_items(win, s, c, hist)
                res.news_by_key[(s, d)] = scored
                for kk, v in news_features(scored).items():
                    sc_cols[kk][k] = v
                ts_col[k] = pd.Timestamp(max(it.received_at for it in win))
        for kk, v in sc_cols.items():
            panel[kk] = v
        panel["_ts_news"] = pd.to_datetime(pd.Series(ts_col, index=panel.index, dtype="object"), utc=True)
    panel["news_available"] = panel["date"].map(lambda d: res.news_status.get(d) == SourceStatus.OK) if with_news else False

    # 8. Market context (SPY) -------------------------------------------------------------------
    spy = panel[panel["symbol"] == "SPY"][["date", "pm_last", "close", "ret_5d", "rv20", "ret_20d"]]
    spy = spy.rename(columns={"ret_5d": "mkt_ret5", "rv20": "mkt_rv20", "ret_20d": "mkt_ret20"})
    spy["mkt_gap"] = spy["pm_last"] / spy["close"] - 1
    panel = panel.merge(spy[["date", "mkt_gap", "mkt_ret5", "mkt_rv20", "mkt_ret20"]], on="date", how="left")

    panel["rs_spy_5d"] = panel["ret_5d"] - panel["mkt_ret5"]
    panel["rs_spy_20d"] = panel["ret_20d"] - panel["mkt_ret20"]

    panel = add_derived(panel)
    assert_no_leakage(panel)

    # 9. Index tags (point-in-time membership) --------------------------------------------------
    tags = {}
    for d in days:
        m = md.index_membership(d).data
        for sym, g in m.groupby("symbol"):
            tags[(sym, d)] = sorted(g["index_name"].unique().tolist())
    panel["index_tags"] = [tags.get((s, d), []) for s, d in zip(panel["symbol"], panel["date"])]
    panel["large_cap"] = panel["market_cap"] >= cfg.universe.large_cap_min_market_cap

    # 10. Strategy states retained for reporting ---------------------------------------------------
    res.panel = panel.reset_index(drop=True)
    return res


def stock_checks(p: pd.DataFrame, cfg: Settings) -> pd.Series:
    """Stock-level eligibility, identical for every company. '' = eligible, else the reasons."""
    u = cfg.universe
    checks = [
        (p["asset_type"] != "common", "not common stock"),
        (~p["optionable"].fillna(False).astype(bool), "no listed options"),
        (p["n_hist"].fillna(0) < u.min_history_sessions, "insufficient history"),
        (~(p["close"].fillna(0) >= u.min_price), "price below minimum"),
        (~(p["adv20_dollar"].fillna(0) >= u.min_avg_dollar_volume), "stock liquidity below minimum"),
        (~p["bars_current"].fillna(False).astype(bool), "stale or missing daily bars"),
    ]
    reasons = pd.Series("", index=p.index)
    for mask, why in checks:
        reasons = reasons.where(~mask, reasons.where(reasons == "", reasons + "; ") + why)
    return reasons


def screen_and_rank(panel: pd.DataFrame, md, cfg: Settings) -> pd.DataFrame:
    """Rank stock-eligible names by the volatility score, then check options liquidity in rank order (in
    batches) until top_n names pass. Names never reached are marked 'not_checked' and are not in the top."""
    u = cfg.universe
    p = panel.copy()
    p["ineligible_reason"] = stock_checks(p, cfg)
    out = []
    for d, g in p.groupby("date"):
        g = g.copy()
        elig = g["ineligible_reason"] == ""
        if "vol_score" not in g or g.loc[elig, "vol_score"].isna().all():
            score = sum(w * g.loc[elig, comp].rank(pct=True) for comp, w in u.score_components.items())
            g["vol_score"] = np.nan
            g.loc[elig, "vol_score"] = score / max(1e-9, sum(u.score_components.values()))
        g.loc[~elig, "vol_score"] = np.nan
        g["options_liquidity"] = np.where(elig, "not_checked", "n/a")
        g["atm_oi"], g["atm_spread_pct"] = np.nan, np.nan
        order = g[elig].sort_values("vol_score", ascending=False).index.tolist()
        passed, k = 0, 0
        while passed < u.top_n and k < len(order):
            batch = order[k:k + max(u.top_n, 10)]
            k += len(batch)
            liq = md.option_liquidity(g.loc[batch, "symbol"].tolist(), d).data.set_index("symbol")
            for i in batch:
                sym = g.at[i, "symbol"]
                if sym not in liq.index:
                    g.at[i, "options_liquidity"] = "unknown"
                    passed += 1
                    continue
                r = liq.loc[sym]
                g.at[i, "atm_oi"], g.at[i, "atm_spread_pct"] = r["atm_oi"], r["atm_spread_pct"]
                st = r["status"]
                if st == "not_optionable":
                    g.at[i, "options_liquidity"], g.at[i, "ineligible_reason"] = "n/a", "no listed options"
                elif st == "ok" and (r["atm_oi"] < u.min_option_open_interest or r["atm_spread_pct"] > u.max_option_spread_pct):
                    g.at[i, "options_liquidity"], g.at[i, "ineligible_reason"] = "insufficient", "options liquidity below minimum"
                else:
                    g.at[i, "options_liquidity"] = "ok" if st == "ok" else "unverified"
                    passed += 1
        ranked = (g["ineligible_reason"] == "") & (g["options_liquidity"] != "not_checked")
        g["vol_rank"] = g["vol_score"].where(ranked).rank(ascending=False, method="first")
        g["in_top"] = ranked & (g["vol_rank"] <= u.top_n)
        out.append(g)
    return pd.concat(out, ignore_index=True)
