"""Technical indicators on several timeframes, built only from completed bars.

Daily, weekly-length and monthly-length indicators use daily bars through the previous session. Short-timeframe
indicators use the previous session's 5-minute bars. Nothing here reads the session being forecast.

These are CANDIDATE inputs: computing them does not make any model use them. Each group must first improve
out-of-sample forecasts when added to the current inputs (attribution.run_admission), because adding dozens of
correlated indicators mostly adds noise.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .filings import FILING_LABELS, FILING_SOURCES

CANDIDATES: Dict[str, List[str]] = {
    "ta_momentum": ["rsi14", "stochrsi", "macd_hist", "roc10", "rsi_divergence"],
    "ta_trend": ["adx14", "di_diff", "dist_sma50", "dist_sma200", "ema_gap"],
    "ta_bands": ["bb_pctb", "bb_width", "keltner_squeeze"],
    "ta_volume": ["obv_slope", "mfi14", "vol_accel", "dist_vwap20"],
    "ta_price_action": ["close_location", "candle_body", "breakout20", "price_accel"],
    "ta_weekly_monthly": ["rsi_weekly", "macd_weekly", "ret_63d", "ret_126d"],
    "relative_strength": ["rs_spy_5d", "rs_spy_20d"],
    "prior_session_intraday": ["pi_first30", "pi_last60", "pi_close_vwap", "pi_rsi_5m", "pi_rsi_30m", "pi_late_volume"],
    **FILING_SOURCES,                                   # computed in filings.py
}
CANDIDATE_LABELS = {
    "ta_momentum": "Indicators: momentum (RSI, MACD, ROC)", "ta_trend": "Indicators: trend (ADX, moving averages)",
    "ta_bands": "Indicators: bands (Bollinger, Keltner)", "ta_volume": "Indicators: volume (OBV, MFI, VWAP)",
    "ta_price_action": "Indicators: price action (candles, breakouts)", "ta_weekly_monthly": "Indicators: weekly and monthly trend",
    "relative_strength": "Strength relative to SPY", "prior_session_intraday": "Previous session's 5- and 30-minute bars",
    **FILING_LABELS,
}
DAILY_COLS = [c for g, cols in CANDIDATES.items() if g.startswith("ta_") for c in cols]
PRIOR_COLS = CANDIDATES["prior_session_intraday"]


def candidate_columns() -> List[str]:
    return [c for cols in CANDIDATES.values() for c in cols]


def _wilder(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up, dn = _wilder(d.clip(lower=0), n), _wilder(-d.clip(upper=0), n)
    return (100 * up / (up + dn).replace(0, np.nan)).rename(None)


def _ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def daily_indicators(daily: pd.DataFrame) -> pd.DataFrame:
    """One symbol's indicators, one row per completed session (column `date` is the session the values are known after)."""
    d = daily.sort_values("date").reset_index(drop=True)
    o, h, l, c, v = (d[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = _wilder(tr, 14)
    rng = (h - l).replace(0, np.nan)
    out = pd.DataFrame({"date": d["date"]})
    r = rsi(c)
    lo, hi = r.rolling(14).min(), r.rolling(14).max()
    out["rsi14"] = r
    out["stochrsi"] = (r - lo) / (hi - lo).replace(0, np.nan)
    macd = _ema(c, 12) - _ema(c, 26)
    out["macd_hist"] = (macd - _ema(macd, 9)) / atr
    out["roc10"] = c.pct_change(10)
    # Divergence: price and RSI moving in opposite directions over 10 sessions (positive = RSI stronger than price)
    out["rsi_divergence"] = r.diff(10) / 100 - (c.diff(10) / (atr * np.sqrt(10))).clip(-3, 3) / 10
    up_mv, dn_mv = h.diff(), -l.diff()
    pdm = _wilder(up_mv.where((up_mv > dn_mv) & (up_mv > 0), 0.0), 14) / atr * 100
    ndm = _wilder(dn_mv.where((dn_mv > up_mv) & (dn_mv > 0), 0.0), 14) / atr * 100
    out["adx14"] = _wilder(100 * (pdm - ndm).abs() / (pdm + ndm).replace(0, np.nan), 14)
    out["di_diff"] = pdm - ndm
    out["dist_sma50"] = c / c.rolling(50).mean() - 1
    out["dist_sma200"] = c / c.rolling(200).mean() - 1
    out["ema_gap"] = (_ema(c, 9) - _ema(c, 21)) / atr
    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    out["bb_pctb"] = (c - (ma - 2 * sd)) / (4 * sd).replace(0, np.nan)
    out["bb_width"] = 4 * sd / ma
    out["keltner_squeeze"] = 2 * sd / (1.5 * atr)                 # below 1: Bollinger bands inside the Keltner channel
    vma = v.rolling(20).mean().replace(0, np.nan)
    out["obv_slope"] = (np.sign(c.diff()) * v).rolling(20).sum() / (20 * vma)
    tp = (h + l + c) / 3
    mf, dtp = tp * v, tp.diff()
    pos, neg = mf.where(dtp > 0, 0.0).rolling(14).sum(), mf.where(dtp < 0, 0.0).rolling(14).sum()
    out["mfi14"] = 100 * pos / (pos + neg).replace(0, np.nan)
    out["vol_accel"] = v.rolling(5).mean() / vma
    out["dist_vwap20"] = c / (mf.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)) - 1
    out["close_location"] = (2 * c - h - l) / rng
    out["candle_body"] = (c - o) / rng
    ph, pl = h.shift(1).rolling(20).max(), l.shift(1).rolling(20).min()
    out["breakout20"] = np.where(c > ph, 1.0, np.where(c < pl, -1.0, 0.0))
    out["price_accel"] = c.pct_change(5) - c.pct_change(5).shift(5)
    # Plain averages here: exponential ones this long would depend on how much history was downloaded, so a live
    # run (about 275 sessions) and the training data (years) would disagree.
    chg = c.diff()
    up, dn = chg.clip(lower=0).rolling(70).mean(), -chg.clip(upper=0).rolling(70).mean()
    out["rsi_weekly"] = 100 * up / (up + dn).replace(0, np.nan)             # 14 weeks of sessions
    out["macd_weekly"] = (c.rolling(60).mean() - c.rolling(130).mean()) / atr   # 12 and 26 weeks
    out["ret_63d"], out["ret_126d"] = c.pct_change(63), c.pct_change(126)
    return out[["date"] + DAILY_COLS].replace([np.inf, -np.inf], np.nan)


def technical_panel(daily: pd.DataFrame, symbols) -> pd.DataFrame:
    sel = daily[daily["symbol"].isin(set(symbols))]
    parts = [daily_indicators(g).assign(symbol=s) for s, g in sel.groupby("symbol")]
    if not parts:
        return pd.DataFrame(columns=["symbol", "bar_date"] + DAILY_COLS)
    return pd.concat(parts, ignore_index=True).rename(columns={"date": "bar_date"})


def session_shape(bars: pd.DataFrame, open_utc) -> Dict[str, float]:
    """Short-timeframe behaviour of one finished session from its regular-hours 5-minute bars (ts = bar end)."""
    b = bars.sort_values("ts")
    nan = {k: np.nan for k in PRIOR_COLS}
    if len(b) < 24:
        return nan
    mins = (pd.to_datetime(b["ts"], utc=True) - pd.Timestamp(open_utc)).dt.total_seconds().to_numpy() / 60
    c, v = b["close"].to_numpy(dtype=float), b["volume"].to_numpy(dtype=float)
    o = float(b["open"].iloc[0])
    late = mins > mins[-1] - 60
    tp = (b["high"].to_numpy(dtype=float) + b["low"].to_numpy(dtype=float) + c) / 3
    early = c[mins <= 30]
    s5, s30 = pd.Series(c), pd.Series(c[::-1][::6][::-1])
    before = c[~late]
    return {"pi_first30": early[-1] / o - 1 if len(early) else np.nan,
            "pi_last60": c[-1] / before[-1] - 1 if len(before) else np.nan,
            "pi_close_vwap": c[-1] / ((tp * v).sum() / v.sum()) - 1 if v.sum() > 0 else np.nan,
            "pi_rsi_5m": float(rsi(s5).iloc[-1]), "pi_rsi_30m": float(rsi(s30, 6).iloc[-1]) if len(s30) > 7 else np.nan,
            "pi_late_volume": v[late].sum() / v.sum() if v.sum() > 0 else np.nan}


def session_shapes(bars: pd.DataFrame, open_utc) -> pd.DataFrame:
    rows = [{"symbol": s, **session_shape(g, open_utc)} for s, g in bars.groupby("symbol")] if len(bars) else []
    return pd.DataFrame(rows, columns=["symbol"] + PRIOR_COLS)
