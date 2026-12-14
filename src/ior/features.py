"""Point-in-time feature panel.

Row (symbol, D) uses only:
  * daily bars of sessions < D (knowable at their close, joined with merge_asof on knowable time <= cutoff)
  * premarket activity with bar end <= cutoff(D)
  * FX bars with end <= cutoff(D)
  * news RECEIVED <= cutoff(D)
  * scheduled calendars (earnings dates, macro events), which are known in advance
Every row records `max_input_ts`; `assert_no_leakage` verifies max_input_ts <= cutoff.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .calendar import ET, UTC, session
from .strategies import run_all

FEATURE_GROUPS: Dict[str, List[str]] = {
    "price": ["ret_1d", "ret_5d", "ret_20d", "rv20", "atr14_pct", "dist_hi20", "dist_lo20", "vol_ratio",
              "gap_pct", "gap_z", "pm_vol_ratio", "gap_x_gapbeta", "gap_beta_est", "earn_today", "earn_prev_amc",
              "mkt_gap", "mkt_ret5"],
    "fx": ["fx_usd_on", "fx_x_beta", "fx_eurusd_on", "fx_usdjpy_on"],
    "news": ["news_score", "news_abs", "news_count"],
}
STRATEGY_FEATURES = {
    "ict": ["sig_ict", "str_ict"], "fvg": ["sig_fvg"], "ifvg": ["sig_ifvg"],
    "ema_stack": ["sig_ema_stack", "cross_ema_stack"], "tema": ["sig_tema"], "fractals": ["sig_fractals"],
}


class LeakageError(AssertionError):
    pass


def cutoff_for(d: date, minutes_before_open: int = 60, buffer_minutes: int = 5) -> datetime:
    """Data cutoff: publication time minus a processing buffer (e.g. 08:25 ET for an 08:30 publish)."""
    return (session(d).open_et - timedelta(minutes=minutes_before_open + buffer_minutes)).astimezone(UTC)


def daily_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Per-bar rolling features for one symbol, stamped with knowable_at = that session's close."""
    d = daily.sort_values("date").reset_index(drop=True).copy()
    d["knowable_at"] = [session(x).close_utc for x in d["date"]]
    c = d["close"]
    lr = np.log(c).diff()
    d["ret_1d"] = c.pct_change()
    d["ret_5d"] = c.pct_change(5)
    d["ret_20d"] = c.pct_change(20)
    d["rv20"] = lr.rolling(20).std() * np.sqrt(252)
    pc = c.shift(1)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    d["atr14_pct"] = tr.rolling(14).mean() / c
    d["dist_hi20"] = c / d["high"].rolling(20).max() - 1
    d["dist_lo20"] = c / d["low"].rolling(20).min() - 1
    d["adv20_shares"] = d["volume"].rolling(20).mean()
    d["adv20_dollar"] = (d["volume"] * c).rolling(20).mean()
    d["vol_ratio"] = d["volume"] / d["adv20_shares"]
    d["n_hist"] = np.arange(1, len(d) + 1)
    # Past-only estimates of how this name's open->close move relates to its gap and to the overnight USD move.
    gap = d["open"] / pc - 1
    oc = c / d["open"] - 1
    d["_gap"], d["_oc"] = gap, oc
    cov = (gap * oc).rolling(60, min_periods=30).mean() - gap.rolling(60, min_periods=30).mean() * oc.rolling(60, min_periods=30).mean()
    d["gap_beta_est"] = (cov / gap.rolling(60, min_periods=30).var()).clip(-2, 2)
    return d


def fx_overnight(fx: pd.DataFrame, d: date, prev: date, cutoff: datetime) -> Dict[str, float]:
    out = {"fx_usd_on": np.nan, "fx_eurusd_on": np.nan, "fx_usdjpy_on": np.nan, "_fx_ts": None}
    if fx is None or fx.empty:
        return out
    start = datetime.combine(prev, time(16), ET).astimezone(UTC)
    w = fx[(fx["ts"] <= pd.Timestamp(cutoff))]
    if w.empty:
        return out
    chg = {}
    for p, g in w.groupby("pair"):
        g = g.sort_values("ts")
        a = g[g["ts"] <= pd.Timestamp(start)]
        if a.empty:
            continue
        chg[p] = np.log(g["close"].iloc[-1] / a["close"].iloc[-1])
    if chg:
        sgn = {"EUR/USD": -1, "GBP/USD": -1, "USD/JPY": 1, "USD/CAD": 1}
        vals = [sgn[p] * v for p, v in chg.items() if p in sgn]
        out["fx_usd_on"] = float(np.mean(vals)) if vals else np.nan
        out["fx_eurusd_on"] = chg.get("EUR/USD", np.nan)
        out["fx_usdjpy_on"] = chg.get("USD/JPY", np.nan)
        out["_fx_ts"] = w["ts"].max()
    return out


def strategy_panel(daily: pd.DataFrame, strats) -> pd.DataFrame:
    """Strategy states per daily bar for one symbol, with knowable_at."""
    bars = daily.sort_values("date").reset_index(drop=True)
    bars = bars.assign(ts=[session(x).close_utc for x in bars["date"]])
    res = run_all(strats, bars)
    out = pd.DataFrame({"knowable_at": bars["ts"]})
    for name, r in res.items():
        sig = r["signal"].to_numpy()
        if name in ("fvg", "ifvg"):  # event-style: keep active for 3 bars
            sig = r["signal"].replace(0, np.nan).ffill(limit=3).fillna(0).astype(int).to_numpy()
        out[f"sig_{name}"] = sig
        out[f"str_{name}"] = r["strength"].to_numpy()
        out[f"anchor_{name}"] = r["anchor"].to_numpy()
        out[f"event_{name}"] = r["event"].to_numpy()
        if "cross" in r:
            out[f"cross_{name}"] = r["cross"].rolling(3, min_periods=1).sum().clip(-1, 1).to_numpy()
    # knowable_at for fractal-based modules already accounts for the +2 bar confirmation internally.
    return out


def asof_join(decisions: pd.DataFrame, per_bar: pd.DataFrame, by: str = "symbol") -> pd.DataFrame:
    """For each decision row (cutoff), attach the latest per-bar row with knowable_at <= cutoff."""
    left = decisions.sort_values("cutoff")
    right = per_bar.sort_values("knowable_at")
    left = left.assign(cutoff=pd.to_datetime(left["cutoff"], utc=True))
    right = right.assign(knowable_at=pd.to_datetime(right["knowable_at"], utc=True))
    return pd.merge_asof(left, right, left_on="cutoff", right_on="knowable_at", by=by, direction="backward",
                         allow_exact_matches=True)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df["gap_pct"] = df["pm_last"] / df["close"] - 1          # 'close' here = last completed session close
    df["gap_z"] = df["gap_pct"] / (df["rv20"] / np.sqrt(252)).replace(0, np.nan)
    df["pm_vol_ratio"] = df["pm_volume"] / df["adv20_shares"]
    df["gap_x_gapbeta"] = df["gap_pct"] * df["gap_beta_est"].fillna(0)
    if "fx_beta_est" in df:
        df["fx_x_beta"] = df["fx_usd_on"] * df["fx_beta_est"].fillna(0)
    return df


def assert_no_leakage(panel: pd.DataFrame) -> None:
    cols = [c for c in panel.columns if c.startswith("_ts_")]
    for c in cols:
        bad = panel[panel[c].notna() & (pd.to_datetime(panel[c], utc=True) > pd.to_datetime(panel["cutoff"], utc=True))]
        if len(bad):
            raise LeakageError(f"{c}: {len(bad)} rows use inputs after the cutoff, e.g. {bad.iloc[0][['symbol', 'date', c, 'cutoff']].to_dict()}")


def all_feature_columns(strategy_names: List[str], groups: Optional[List[str]] = None) -> List[str]:
    cols: List[str] = []
    for g in groups or list(FEATURE_GROUPS):
        cols += FEATURE_GROUPS[g]
    for s in strategy_names:
        cols += STRATEGY_FEATURES.get(s, [])
    return cols
