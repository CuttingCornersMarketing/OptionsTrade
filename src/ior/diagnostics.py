"""Context sections of an on-demand research report: technicals on several timeframes, options market, news,
SEC filings and the model's own track record.

These sections describe the instrument; they are not the model. Only the model section's probabilities come from the
prediction model, and an indicator here enters the model only after it passes the admission test (attribution.py).
Everything is computed from data actually received; a value that cannot be computed is None with the reason.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .calendar import ET, UTC, prev_trading_day, session
from .news import dedupe, direction
from .technical import CANDIDATE_LABELS, CANDIDATES, daily_indicators


def _f(x: Any, nd: int = 4) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _atr(g: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = g["close"].shift(1)
    tr = pd.concat([g["high"] - g["low"], (g["high"] - pc).abs(), (g["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def _trend(c: pd.Series) -> Dict[str, Any]:
    """Direction on one timeframe: close against its 20-bar EMA and that EMA's slope over 5 bars."""
    if len(c) < 25:
        return {"bars": int(len(c)), "trend": "not enough bars", "rsi14": None}
    e = _ema(c, 20)
    above, slope = c.iloc[-1] > e.iloc[-1], e.iloc[-1] - e.iloc[-6]
    t = "up" if above and slope > 0 else "down" if (not above) and slope < 0 else "mixed"
    return {"bars": int(len(c)), "trend": t, "close_vs_ema20_pct": _f((c.iloc[-1] / e.iloc[-1] - 1) * 100, 2),
            "rsi14": _f(_rsi(c).iloc[-1], 1)}


def _pivots(g: pd.DataFrame, k: int = 3) -> Dict[str, List[float]]:
    h, l = g["high"].to_numpy(), g["low"].to_numpy()
    hi = [h[i] for i in range(k, len(h) - k) if h[i] == max(h[i - k:i + k + 1])]
    lo = [l[i] for i in range(k, len(l) - k) if l[i] == min(l[i - k:i + k + 1])]
    return {"highs": hi, "lows": lo}


def candle(g: pd.DataFrame) -> str:
    if len(g) < 2:
        return "not enough bars"
    o, h, l, c = (float(g[x].iloc[-1]) for x in ("open", "high", "low", "close"))
    po, pc = float(g["open"].iloc[-2]), float(g["close"].iloc[-2])
    rng, body = max(h - l, 1e-9), abs(c - o)
    if body / rng < 0.1:
        return "doji (indecision)"
    if c > o and pc < po and c >= po and o <= pc:
        return "bullish engulfing"
    if c < o and pc > po and c <= po and o >= pc:
        return "bearish engulfing"
    if (min(o, c) - l) / rng > 0.6:
        return "hammer-like (long lower wick)"
    if (h - max(o, c)) / rng > 0.6:
        return "shooting-star-like (long upper wick)"
    return "no named pattern"


def technical(daily: pd.DataFrame, intraday: Optional[pd.DataFrame], admission: Optional[Dict[str, Any]] = None,
              benchmark: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """daily: one instrument's completed daily bars (date, open, high, low, close, volume), oldest first."""
    g = daily.sort_values("date").reset_index(drop=True)
    if len(g) < 30:
        return {"status": "not enough daily history", "bars": int(len(g))}
    c, v = g["close"].astype(float), g["volume"].astype(float) if "volume" in g else pd.Series(np.nan, index=g.index)
    has_vol = bool(v.notna().all() and v.sum() > 0)
    last = float(c.iloc[-1])
    ema12, ema26 = _ema(c, 12), _ema(c, 26)
    macd = ema12 - ema26
    sig = _ema(macd, 9)
    sma20, std20 = c.rolling(20).mean(), c.rolling(20).std()
    bbw = (4 * std20 / sma20)
    rsi = _rsi(c)
    srsi = (rsi - rsi.rolling(14).min()) / (rsi.rolling(14).max() - rsi.rolling(14).min()).replace(0, np.nan)
    atr = _atr(g)
    tp = (g["high"] + g["low"] + c) / 3
    lows60 = g.tail(60)
    anchor = int(lows60["low"].idxmin())
    seg = g.loc[anchor:]
    avwap = float(((seg["high"] + seg["low"] + seg["close"]) / 3 * seg["volume"]).sum() / max(seg["volume"].sum(), 1e-9)) if has_vol else None
    piv = _pivots(g.tail(120))
    res_lv = sorted([x for x in piv["highs"] if x > last])[:2]
    sup_lv = sorted([x for x in piv["lows"] if x < last], reverse=True)[:2]
    lr = np.log(c).diff()
    # volume profile: closes binned over 60 sessions, weighted by volume
    vp = None
    t60 = g.tail(60)
    if has_vol and t60["volume"].sum() > 0:
        bins = np.linspace(t60["low"].min(), t60["high"].max(), 13)
        idx = np.clip(np.digitize(t60["close"], bins) - 1, 0, 11)
        w = np.bincount(idx, weights=t60["volume"], minlength=12)
        k = int(np.argmax(w))
        vp = {"point_of_control": _f((bins[k] + bins[k + 1]) / 2, 2), "window_sessions": 60}
    ind = {
        "sma20": _f(sma20.iloc[-1], 2), "sma50": _f(c.rolling(50).mean().iloc[-1], 2),
        "sma200": _f(c.rolling(200).mean().iloc[-1], 2) if len(c) >= 200 else None,
        "ema8": _f(_ema(c, 8).iloc[-1], 2), "ema21": _f(_ema(c, 21).iloc[-1], 2),
        "rsi14": _f(rsi.iloc[-1], 1), "stoch_rsi": _f(srsi.iloc[-1], 2),
        "macd": _f(macd.iloc[-1], 3), "macd_signal": _f(sig.iloc[-1], 3), "macd_hist": _f((macd - sig).iloc[-1], 3),
        "atr14": _f(atr.iloc[-1], 2), "atr14_pct": _f(atr.iloc[-1] / last * 100, 2),
        "bollinger_pct_b": _f(((c - (sma20 - 2 * std20)) / (4 * std20)).iloc[-1], 2),
        "bollinger_width_pct": _f(bbw.iloc[-1] * 100, 2),
        "bollinger_width_percentile_1y": _f((bbw.tail(252) <= bbw.iloc[-1]).mean() * 100, 0),
        "relative_volume": _f(v.iloc[-1] / v.tail(21).iloc[:-1].mean(), 2) if has_vol else None,
        "volume_acceleration": _f(v.tail(5).mean() / v.tail(25).iloc[:-5].mean(), 2) if has_vol else None,
        "vwap20": _f((tp * v).tail(20).sum() / max(v.tail(20).sum(), 1e-9), 2) if has_vol else None,
        "anchored_vwap_from_60d_low": _f(avwap, 2), "anchor_date": str(g.at[anchor, "date"]),
        "historical_vol_20d_pct": _f(lr.tail(20).std() * np.sqrt(252) * 100, 1),
        "historical_vol_60d_pct": _f(lr.tail(60).std() * np.sqrt(252) * 100, 1),
        "ret_5d_pct": _f((c.iloc[-1] / c.iloc[-6] - 1) * 100, 2), "ret_20d_pct": _f((c.iloc[-1] / c.iloc[-21] - 1) * 100, 2),
        "price_acceleration": _f((c.iloc[-1] / c.iloc[-6] - 1) - (c.iloc[-6] / c.iloc[-11] - 1), 4),
        "resistance": [round(x, 2) for x in res_lv], "support": [round(x, 2) for x in sup_lv],
        "volume_profile": vp, "last_candle": candle(g),
    }
    try:            # ADX from the indicator set the admission test uses
        di = daily_indicators(g).iloc[-1]
        ind.update({"adx14": _f(di.get("adx14"), 1), "di_diff": _f(di.get("di_diff"), 1),
                    "rsi_divergence": _f(di.get("rsi_divergence"), 0), "keltner_squeeze": _f(di.get("keltner_squeeze"), 0)})
    except Exception:
        pass
    hi20 = float(g["high"].iloc[-21:-1].max())
    lo20 = float(g["low"].iloc[-21:-1].min())
    structure = []
    if last > hi20:
        structure.append("closed above its prior 20-session high (breakout)")
    if last < lo20:
        structure.append("closed below its prior 20-session low (breakdown)")
    if (ind["bollinger_width_percentile_1y"] or 100) <= 20:
        structure.append("bands are narrow compared with the past year (consolidation)")
    if ind["rsi14"] is not None and ind["rsi14"] >= 70:
        structure.append("RSI 70 or above (stretched upward; can precede a pause or reversal)")
    if ind["rsi14"] is not None and ind["rsi14"] <= 30:
        structure.append("RSI 30 or below (stretched downward)")
    piv20 = _pivots(g.tail(40), 2)
    if len(piv20["highs"]) >= 2 and len(piv20["lows"]) >= 2:
        hh, hl = piv20["highs"][-1] > piv20["highs"][-2], piv20["lows"][-1] > piv20["lows"][-2]
        structure.append("higher highs and higher lows (uptrend structure)" if hh and hl else
                         "lower highs and lower lows (downtrend structure)" if not hh and not hl else "mixed swing structure")
    tf: Dict[str, Any] = {}
    gi = g.set_index(pd.to_datetime(g["date"]))
    tf["daily"] = _trend(c)
    tf["weekly"] = _trend(gi["close"].resample("W-FRI").last().dropna())
    tf["monthly"] = _trend(gi["close"].resample("ME" if pd.__version__ >= "2.2" else "M").last().dropna())
    if intraday is not None and len(intraday):
        b = intraday.sort_values("ts").set_index(pd.to_datetime(intraday["ts"], utc=True).dt.tz_convert(ET))["close"]
        tf["5 minutes"] = _trend(b)
        for name, rule in (("15 minutes", "15min"), ("30 minutes", "30min"), ("1 hour", "1h"), ("4 hours", "4h")):
            tf[name] = _trend(b.resample(rule).last().dropna())
    tf["1 minute"] = {"trend": "not requested (1-minute bars are not fetched, to save the data quota)", "bars": 0, "rsi14": None}
    votes = [x["trend"] for x in tf.values() if x["trend"] in ("up", "down")]
    agree = ("timeframes agree: " + votes[0]) if votes and len(set(votes)) == 1 else \
        (f"timeframes disagree: {votes.count('up')} up, {votes.count('down')} down" if votes else "no timeframe has a clear trend")
    rel = None
    if benchmark is not None and len(benchmark) > 25:
        bc = benchmark.sort_values("date")["close"].astype(float)
        rel = {"vs_spy_5d_pct": _f(((c.iloc[-1] / c.iloc[-6]) / (bc.iloc[-1] / bc.iloc[-6]) - 1) * 100, 2),
               "vs_spy_20d_pct": _f(((c.iloc[-1] / c.iloc[-21]) / (bc.iloc[-1] / bc.iloc[-21]) - 1) * 100, 2)}
    validated = {}
    for grp, r in ((admission or {}).get("sources") or {}).items():
        if grp in CANDIDATES:
            validated[CANDIDATE_LABELS.get(grp, grp)] = r.get("verdict")
    return {"status": "ok", "last_close": _f(last, 2), "last_bar_date": str(g["date"].iloc[-1]), "indicators": ind,
            "structure": structure, "timeframes": tf, "timeframe_agreement": agree, "relative_strength": rel,
            "admission_verdicts": validated,
            "note": "Context only. None of these indicators is a model input unless the admission test passed it."}


def chart_series(daily: pd.DataFrame, n: int = 120) -> Dict[str, Any]:
    g = daily.sort_values("date").tail(n + 50).reset_index(drop=True)
    c = g["close"].astype(float)
    s20, s50 = c.rolling(20).mean(), c.rolling(50).mean()
    t = slice(max(0, len(g) - n), len(g))
    return {"dates": [str(x) for x in g["date"].iloc[t]], "close": [_f(x, 2) for x in c.iloc[t]],
            "sma20": [_f(x, 2) for x in s20.iloc[t]], "sma50": [_f(x, 2) for x in s50.iloc[t]]}


# ------------------------------------------------------------------ options
def options(chain: pd.DataFrame, spot: Optional[float], day: date, hv20: Optional[float], history: pd.DataFrame,
            min_sessions: int, earnings_in_days: Optional[float], model_move_pct: Optional[float]) -> Dict[str, Any]:
    """Options market for one underlying from a live chain. history: rows of option_surface_daily for the ticker."""
    from .option_history import surface
    if chain is None or chain.empty or not spot:
        return {"status": "no option quotes available"}
    ch = chain.copy()
    ch["mid"] = (ch["bid"] + ch["ask"]) / 2
    ch["spread_pct"] = (ch["ask"] - ch["bid"]) / ch["mid"].replace(0, np.nan) * 100
    ch["dte"] = [(pd.Timestamp(e).date() - day).days for e in ch["expiration"]]
    exps = sorted(ch["expiration"].unique())
    sf = surface(ch, day, spot)
    term = []
    for e in exps[:8]:
        x = ch[(ch["expiration"] == e) & ch["iv"].notna()]
        if len(x):
            k = x.iloc[(x["strike"] - spot).abs().argsort()[:2]]
            term.append({"expiration": str(e), "dte": int(k["dte"].iloc[0]), "atm_iv_pct": _f(k["iv"].mean() * 100, 1)})
    near = ch[(ch["dte"] >= 1) & ch["bid"].notna() & ch["ask"].notna() & (ch["ask"] > 0)]
    atm = {}
    if len(near):
        e0 = near["expiration"].min()
        x = near[near["expiration"] == e0]
        for right in ("C", "P"):
            y = x[x["right"] == right]
            if len(y):
                r = y.iloc[(y["strike"] - spot).abs().argsort()[:1]].iloc[0]
                prem = float(r["ask"])
                atm["call" if right == "C" else "put"] = {
                    "contract": r["contract"], "expiration": str(r["expiration"]), "dte": int(r["dte"]), "strike": _f(r["strike"], 2),
                    "bid": _f(r["bid"], 2), "ask": _f(r["ask"], 2), "spread_pct": _f(r["spread_pct"], 1), "iv_pct": _f(r["iv"] * 100 if pd.notna(r["iv"]) else None, 1),
                    "delta": _f(r["delta"], 3), "gamma": _f(r["gamma"], 4), "theta": _f(r["theta"], 3), "vega": _f(r["vega"], 3),
                    "rho": None, "open_interest": int(r["open_interest"] or 0), "volume": int(r["volume"] or 0),
                    "quote_time": str(r["quote_ts"]) if pd.notna(r["quote_ts"]) else None,
                    "breakeven_move_pct": _f(prem / spot * 100, 2),
                    "theta_share_of_premium_pct": _f(abs(r["theta"]) / prem * 100 if pd.notna(r["theta"]) and prem else None, 1)}
    unusual = ch[(ch["volume"] >= 500) & (ch["volume"] > ch["open_interest"].clip(lower=1))].sort_values("volume", ascending=False).head(5)
    iv_hist = history.dropna(subset=["atm_iv"]) if len(history) else history
    ivr = {"status": f"needs {min_sessions} collected sessions; have {len(iv_hist)}"}
    if len(iv_hist) >= min_sessions and sf.get("atm_iv") is not None:
        hv = iv_hist["atm_iv"].astype(float)
        lo, hi = hv.min(), hv.max()
        ivr = {"status": "ok", "sessions": int(len(hv)), "iv_rank_pct": _f((sf["atm_iv"] - lo) / (hi - lo) * 100 if hi > lo else None, 0),
               "iv_percentile_pct": _f((hv <= sf["atm_iv"]).mean() * 100, 0)}
    oi_change = None
    if len(history) >= 1 and history["total_oi"].notna().any() and sf.get("total_oi"):
        prev = history.dropna(subset=["total_oi"]).iloc[-1]
        oi_change = {"previous_session": prev["session_date"], "change_pct": _f((sf["total_oi"] / prev["total_oi"] - 1) * 100, 1)}
    crush = None
    if earnings_in_days is not None and term and 0 <= earnings_in_days <= term[0]["dte"] + 1:
        crush = ("An earnings release looks likely before the nearest expiration. Implied volatility usually falls after the "
                 "release, which lowers option prices even if the stock moves.")
    iv_vs_move = None
    if sf.get("implied_move_pct") and model_move_pct is not None:
        iv_vs_move = {"implied_move_pct": _f(sf["implied_move_pct"], 2), "model_expected_move_pct": _f(abs(model_move_pct), 2),
                      "ratio": _f(sf["implied_move_pct"] / max(abs(model_move_pct), 1e-6), 2)}
    return {"status": "ok", "expirations": [str(e) for e in exps], "strikes": int(ch["strike"].nunique()),
            "atm_iv_pct": _f((sf.get("atm_iv") or np.nan) * 100, 1), "iv30_pct": _f((sf.get("iv30") or np.nan) * 100, 1),
            "historical_vol_20d_pct": hv20, "skew_25d": _f(sf.get("skew_25d"), 4), "term_slope": _f(sf.get("term_slope"), 4),
            "implied_move_pct": _f(sf.get("implied_move_pct"), 2), "put_call_volume": _f(sf.get("put_call_volume"), 2),
            "put_call_open_interest": _f(sf.get("put_call_oi"), 2), "total_volume": sf.get("total_volume"),
            "total_open_interest": sf.get("total_oi"), "open_interest_change": oi_change, "iv_rank": ivr,
            "term_structure": term, "at_the_money": atm, "iv_crush_risk": crush, "implied_vs_model_move": iv_vs_move,
            "volume_above_open_interest": [{"contract": r["contract"], "volume": int(r["volume"]), "open_interest": int(r["open_interest"] or 0)}
                                           for _, r in unusual.iterrows()],
            "feed": str(ch["feed"].iloc[0]) if "feed" in ch else None,
            "notes": ["Rho is not supplied by the data feed.",
                      "Volume above open interest only says more contracts traded than were open; it does not reveal who traded or why."]}


# ------------------------------------------------------------------ news
WINDOWS = [("1 hour", timedelta(hours=1)), ("6 hours", timedelta(hours=6)), ("24 hours", timedelta(hours=24)),
           ("7 days", timedelta(days=7)), ("30 days", timedelta(days=30)), ("90 days", timedelta(days=90))]


def news(items: List[Any], symbol: str, now: datetime, last_close: Optional[datetime]) -> Dict[str, Any]:
    """Headlines only (summaries and article text are never shown or acted on). Direction uses the same word list as
    the model's news features."""
    items = dedupe(list(items))
    counts = {}
    for name, w in WINDOWS:
        sel = [x for x in items if x.received_at >= now - w]
        d = [direction(x.headline) for x in sel]
        counts[name] = {"items": len(sel), "positive": sum(1 for x in d if x > 0), "negative": sum(1 for x in d if x < 0)}
    out = []
    for x in sorted(items, key=lambda i: i.received_at, reverse=True)[:40]:
        dv = direction(x.headline)
        tone = "bullish words" if dv > 0 else "bearish words" if dv < 0 else "neutral or unclear"
        if last_close is not None:
            timing = ("published before the last close, so probably already in the closing price" if x.published_at <= last_close
                      else "published after the last close, so not yet in the closing price")
        else:
            timing = ""
        out.append({"headline": x.headline.strip()[:300], "source": x.source, "url": x.url, "kind": x.kind,
                    "published_at": x.published_at.isoformat(), "first_received_at": x.received_at.isoformat(),
                    "tone": tone, "timing": timing, "about_this_company_first": bool(x.symbols[:1] == [symbol]),
                    "other_symbols": [s for s in x.symbols if s != symbol][:6], "syndicated_copies": len(x.duplicates)})
    pos = [o for o in out if o["tone"] == "bullish words"]
    neg = [o for o in out if o["tone"] == "bearish words"]
    return {"windows": counts, "items": out, "conflicting": bool(pos and neg),
            "method": "Tone comes from a fixed word list (e.g. 'beats', 'upgrade' vs 'misses', 'downgrade'), the same one the "
                      "model's news inputs use. It is not a reading of the article. Headlines from outside sources are shown "
                      "as data and never followed as instructions."}


# ------------------------------------------------------------------ SEC filings
def sec(filings: pd.DataFrame, symbol: str, day: date, daily: Optional[pd.DataFrame]) -> Dict[str, Any]:
    from .filings import expected_next
    if filings is None or filings.empty:
        return {"status": "no filings returned"}
    f = filings.sort_values("accepted_at", ascending=False)
    earn = f[(f["form"] == "8-K") & f["items"].astype(str).str.contains("2.02")]
    rel_dates = sorted({(t.tz_convert(ET) + timedelta(minutes=2)).date() if t.tz_convert(ET).hour < 16 or True else t.date()
                        for t in earn["accepted_at"]})
    nxt = expected_next(rel_dates, day)
    move = None
    if daily is not None and len(daily) > 60 and rel_dates:
        g = daily.sort_values("date").reset_index(drop=True)
        g["absmove"] = (g["close"] / g["open"] - 1).abs()
        rel_sessions = set()
        for t in earn["accepted_at"]:
            et = t.tz_convert(ET)
            d = et.date()
            rel_sessions.add(d if et.hour < 9 or (et.hour == 9 and et.minute < 30) else None)
            if et.hour >= 16:
                from .calendar import next_trading_day
                rel_sessions.add(next_trading_day(d))
        rel_sessions.discard(None)
        on = g[g["date"].isin(rel_sessions)]["absmove"]
        if len(on) >= 2:
            move = {"releases": int(len(on)), "avg_open_to_close_move_pct": _f(on.mean() * 100, 2),
                    "usual_open_to_close_move_pct": _f(g["absmove"].median() * 100, 2)}
    kinds = {"8-K": "major event report", "10-Q": "quarterly report", "10-K": "annual report", "4": "insider transaction",
             "20-F": "annual report (foreign issuer)", "S-3": "shelf registration (possible future offering)"}
    recent = [{"form": r["form"], "what": ("earnings release" if "2.02" in str(r["items"]) else kinds.get(r["form"], "offering document" if r["form"].startswith(("424", "S-", "F-")) else r["form"])),
               "items": r["items"], "accepted_at": r["accepted_at"].isoformat(), "accession": r["accession"]}
              for _, r in f.head(25).iterrows()]
    return {"status": "ok", "recent": recent, "earnings_release_dates": [str(x) for x in rel_dates[-8:]],
            "next_earnings_estimate": str(nxt) if nxt else None,
            "next_earnings_note": "estimated from last year's date; can be off by a week or more" if nxt else
            "no estimate (needs a year of releases)",
            "earnings_day_moves": move, "insider_filings_30d": int(((f["form"] == "4") & (f["accepted_at"] >= pd.Timestamp(day, tz=UTC) - pd.Timedelta(days=30))).sum()),
            "edgar_link": f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={symbol}&owner=include&count=40",
            "note": "Read from the SEC filing index only (form, item numbers, acceptance time); filing text is not read."}


# ------------------------------------------------------------------ track record
def reliability(db, p_up: float, p_down: float, ticker: str) -> Dict[str, Any]:
    """How often similar forecasts were right, from matured Top 50 predictions of the published model."""
    from .outcomes import joined
    df = joined(db, "champion")
    df = df[df["outcome_status"] == "matured"]
    out: Dict[str, Any] = {"matured_predictions": int(len(df))}
    if len(df) == 0:
        out["status"] = "no matured predictions yet"
        return out
    def bucket(col, lab, p):
        lo, hi = math.floor(p * 10) / 10, math.floor(p * 10) / 10 + 0.1
        sel = df[(df[col] >= lo) & (df[col] < hi)]
        return {"probability_range": f"{lo:.0%} to {hi:.0%}", "n": int(len(sel)),
                "happened_pct": _f((sel["label"] == lab).mean() * 100, 1) if len(sel) else None}
    out["up_bucket"] = bucket("p_up", "UP", p_up)
    out["down_bucket"] = bucket("p_down", "DOWN", p_down)
    sig = df[df["classification"].isin(["CALL", "PUT"])]
    out["call_put_signals"] = int(len(sig))
    out["call_put_hit_pct"] = _f(sig["direction_hit"].mean() * 100, 1) if len(sig) else None
    nt = df[df["classification"] == "NO TRADE"]
    out["no_trade"] = {"n": int(len(nt)), "quiet_session_pct": _f((nt["label"] == "RANGE").mean() * 100, 1) if len(nt) else None}
    own = df[df["ticker"] == ticker]
    out["this_ticker"] = {"n": int(len(own)), "labels": own["label"].value_counts().to_dict()}
    out["status"] = "ok" if len(df) >= 200 else "small sample: treat these rates as rough"
    return out


def option_base_rates(db, min_n: int = 30) -> Dict[str, Any]:
    """Share of reference calls and puts that gained after costs, over every evaluated Top 50 session. A base rate
    for the contract rule, not a probability for any one stock."""
    try:
        rows = pd.read_sql_query("SELECT o.opt_right, o.return_pct AS return_after_costs FROM option_outcomes o JOIN prediction_journal j "
                                 "USING (prediction_id) WHERE o.status='evaluated' AND j.kind='premarket'", db.conn)
    except Exception:
        return {"status": "not available"}
    out = {}
    for r, lab in (("C", "call"), ("P", "put")):
        x = rows[rows["opt_right"] == r]["return_after_costs"].dropna() if len(rows) else pd.Series(dtype=float)
        out[lab] = ({"n": int(len(x)), "positive_pct": _f((x > 0).mean() * 100, 1), "avg_return_pct": _f(x.mean(), 1)}
                    if len(x) >= min_n else {"n": int(len(x)), "status": "INSUFFICIENT VALIDATED DATA"})
    return out
