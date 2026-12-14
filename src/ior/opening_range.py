"""Opening-range check for the post-open update, plus a breakout-vs-fade study on intraday bars.

Opening range (OR) = high/low of the regular-session bars ending at or before open + `minutes` (default 9:40 ET).
Bars are stamped at their END time (a 5-minute bar stamped 9:35 covers 9:30-9:35), so everything read at
`asof` uses only bars that had closed by then.

After the OR, the FIRST bar that trades outside it decides the event:
  break_up / break_down   bar CLOSES beyond the OR high / low
  sweep_high / sweep_low  bar trades beyond the OR high / low but closes back inside (a failed break)
An outside bar that closes inside is a sweep of whichever side it pushed further.

Four competing rules read that event (they disagree by design; the study decides which, if any, works):
  breakout_fvg    break, then a same-direction fair value gap whose middle candle is the break bar or later,
                  completed within `fvg_window_bars`; direction = break; entry at the gap's third bar close
  breakout_close  break; direction = break; entry at the break bar's close
  fade_break      break; direction = AGAINST the break; entry at the break bar's close
  sweep_reversal  sweep; direction = against the swept side (sweep_high -> down); entry at the sweep bar close
Entries later than open + `latest_entry_minutes_after_open` are ignored.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .calendar import ET, Session
from .config import OpeningRangeConfig

RULES = ("breakout_fvg", "breakout_close", "fade_break", "sweep_reversal")


def _fvg_after(b: pd.DataFrame, j: int, side: int, window: int, last: int) -> Optional[int]:
    """Index k of the third candle of the first `side` FVG with middle candle >= j and k <= j + window."""
    hi, lo = b["high"].to_numpy(), b["low"].to_numpy()
    for k in range(max(j + 1, 2), min(j + window, last) + 1):
        if side > 0 and lo[k] > hi[k - 2]:
            return k
        if side < 0 and hi[k] < lo[k - 2]:
            return k
    return None


def analyze(bars: pd.DataFrame, sess: Session, cfg: OpeningRangeConfig, asof: datetime) -> Dict[str, object]:
    """bars: one symbol's intraday bars (ts = bar end, UTC). Uses only bars with ts <= asof."""
    or_end = sess.open_utc + timedelta(minutes=cfg.minutes)
    latest = sess.open_utc + timedelta(minutes=cfg.latest_entry_minutes_after_open)
    if bars is None or bars.empty:
        return {"status": "no_bars", "readings": {}}
    b = bars[(bars["ts"] > pd.Timestamp(sess.open_utc)) & (bars["ts"] <= pd.Timestamp(min(asof, sess.close_utc)))]
    b = b.sort_values("ts").reset_index(drop=True).copy()
    orb = b[b["ts"] <= pd.Timestamp(or_end)]
    if asof < or_end or orb.empty or orb["ts"].max() < pd.Timestamp(or_end) - pd.Timedelta(minutes=5):
        return {"status": "forming" if asof < or_end else "incomplete_range", "readings": {}}
    hi, lo = float(orb["high"].max()), float(orb["low"].min())
    out: Dict[str, object] = {"status": "inside", "or_high": hi, "or_low": lo,
                              "or_range_pct": round((hi - lo) / ((hi + lo) / 2) * 100, 3), "event": None,
                              "event_ts": None, "readings": {}, "as_of": asof.isoformat()}
    b["ts"] = pd.to_datetime(b["ts"], utc=True)
    last = int((b["ts"] <= pd.Timestamp(latest)).sum()) - 1
    start = len(orb)
    for j in range(start, last + 1):
        r = b.iloc[j]
        up, dn = r["high"] > hi, r["low"] < lo
        if not (up or dn):
            continue
        if r["close"] > hi:
            ev, side = "break_up", 1
        elif r["close"] < lo:
            ev, side = "break_down", -1
        else:
            ev = "sweep_high" if (r["high"] - hi) >= (lo - r["low"]) else "sweep_low"
            side = 1 if ev == "sweep_high" else -1
        ts = pd.Timestamp(r["ts"]).to_pydatetime()
        out.update(status="event", event=ev, event_ts=ts.isoformat())
        rd: Dict[str, Dict[str, object]] = {}
        entry = {"entry_ts": ts.isoformat(), "entry_px": float(r["close"])}

        def stop(d: int, ref: int) -> float:
            # protective stop beyond the reference bar: its low for longs, its high for shorts
            return float(b.iloc[ref]["low"] if d > 0 else b.iloc[ref]["high"])

        if ev.startswith("break"):
            rd["breakout_close"] = {"direction": side, **entry, "stop": stop(side, j)}
            rd["fade_break"] = {"direction": -side, **entry, "stop": stop(-side, j)}
            k = _fvg_after(b, j, side, cfg.fvg_window_bars, last)
            if k is not None:
                rd["breakout_fvg"] = {"direction": side, "entry_ts": pd.Timestamp(b.iloc[k]["ts"]).isoformat(),
                                      "entry_px": float(b.iloc[k]["close"]), "stop": stop(side, k - 2)}
            else:
                out["fvg_note"] = f"no {'bullish' if side > 0 else 'bearish'} FVG within {cfg.fvg_window_bars} bars of the break (as of {asof.astimezone(ET):%H:%M} ET)"
        else:
            rd["sweep_reversal"] = {"direction": -side, **entry, "stop": stop(-side, j)}
        out["readings"] = rd
        break
    return out


def judge(forecast: str, res: Dict[str, object], cfg: OpeningRangeConfig) -> Dict[str, object]:
    """Compare a frozen CALL/PUT forecast with the opening-range readings.
    Returns {'agreement': {rule: 'agrees'|'conflicts'}, 'veto': bool, 'note': str}."""
    want = 1 if forecast == "CALL" else -1 if forecast == "PUT" else 0
    agreement = {rule: ("agrees" if r["direction"] == want else "conflicts") for rule, r in (res.get("readings") or {}).items()}
    veto = bool(cfg.veto_on_conflict and cfg.mode in RULES and agreement.get(cfg.mode) == "conflicts")
    if res.get("status") != "event":
        note = {"inside": "price still inside the opening range", "forming": "opening range still forming",
                "no_bars": "no intraday bars", "incomplete_range": "opening range bars incomplete"}.get(str(res.get("status")), "")
    else:
        note = f"{res['event']} of the {cfg.minutes}-min range ({res['or_low']:.2f}-{res['or_high']:.2f})"
        if agreement:
            note += ": " + ", ".join(f"{k} {v}" for k, v in agreement.items())
    if veto:
        note += f" -> vetoed by the {cfg.mode} rule"
    elif cfg.mode == "report_only" and agreement:
        note += " (report only, no effect on the signal)"
    return {"agreement": agreement, "veto": veto, "note": note}


# ---------------------------------------------------------------------- study
EXITS = ("hold", "stop_2r", "stop_level")


def simulate_exit(b: pd.DataFrame, entry_ts, entry_px: float, d: int, stop: Optional[float], target: Optional[float],
                  t_exit) -> Optional[Dict[str, object]]:
    """Walk the bars after entry. Stop/target fill at their price, or at the bar's open if it gaps through
    (a gap through the stop fills worse, a gap through the target fills at the open). If one bar touches both,
    the STOP is assumed first (conservative). Otherwise exit at the close of the last bar ending by t_exit."""
    after = b[(b["ts"] > pd.Timestamp(entry_ts)) & (b["ts"] <= pd.Timestamp(t_exit))]
    if after.empty:
        return None
    for _, r in after.iterrows():
        o, h, l = float(r["open"]), float(r["high"]), float(r["low"])
        if stop is not None and ((d > 0 and l <= stop) or (d < 0 and h >= stop)):
            px = min(o, stop) if d > 0 else max(o, stop)
            return {"exit_px": px, "exit_reason": "stop", "exit_ts": r["ts"]}
        if target is not None and ((d > 0 and h >= target) or (d < 0 and l <= target)):
            px = max(o, target) if d > 0 else min(o, target)
            return {"exit_px": px, "exit_reason": "target", "exit_ts": r["ts"]}
    return {"exit_px": float(after["close"].iloc[-1]), "exit_reason": "time", "exit_ts": after["ts"].iloc[-1]}


def study(get_bars: Callable[[List[str], object], pd.DataFrame], symbols: List[str], sessions: Iterable[Session],
          cfg: OpeningRangeConfig, exit_minutes_before_close: int = 15, exits: Iterable[str] = EXITS) -> pd.DataFrame:
    """One row per (symbol, session, rule, exit). `get_bars(symbols, sess)` returns all symbols' bars for that
    session (ts = bar end, UTC). Exits:
      hold        no stop or target; exit at close - exit_minutes (3:45 p.m.)
      stop_2r     stop beyond the setup bar (reading's `stop`), target = entry + 2 x risk (1:2 risk/reward)
      stop_level  same stop, target = the previous session's high (longs) / low (shorts) when it lies beyond the
                  entry; readings without such a level are skipped for this exit
    All exits are forced at 3:45 p.m. if neither stop nor target was hit."""
    rows = []
    prev: Dict[str, Dict[str, float]] = {}
    for sess in sessions:
        allb = get_bars(symbols, sess)
        if allb is None or allb.empty:
            prev = {}
            continue
        t_exit = sess.close_utc - timedelta(minutes=exit_minutes_before_close)
        today: Dict[str, Dict[str, float]] = {}
        for sym, b in allb.groupby("symbol"):
            b = b.sort_values("ts").copy()
            b["ts"] = pd.to_datetime(b["ts"], utc=True)
            reg = b[(b["ts"] > pd.Timestamp(sess.open_utc)) & (b["ts"] <= pd.Timestamp(sess.close_utc))]
            if len(reg):
                today[sym] = {"high": float(reg["high"].max()), "low": float(reg["low"].min())}
            res = analyze(b, sess, cfg, sess.close_utc)
            if res.get("status") != "event":
                continue
            for rule, r in res["readings"].items():
                if pd.Timestamp(r["entry_ts"]) >= pd.Timestamp(t_exit):
                    continue
                d, e = r["direction"], r["entry_px"]
                risk = (e - r["stop"]) * d
                for ex in exits:
                    if ex == "hold":
                        stop, target = None, None
                    else:
                        if not risk > 0:
                            continue          # stop on the wrong side of the entry: no defined risk
                        stop = r["stop"]
                        if ex == "stop_2r":
                            target = e + d * 2 * risk
                        else:
                            lvl = (prev.get(sym) or {}).get("high" if d > 0 else "low")
                            if lvl is None or (lvl - e) * d <= 0:
                                continue
                            target = lvl
                    x = simulate_exit(reg, r["entry_ts"], e, d, stop, target, t_exit)
                    if x is None:
                        continue
                    gross = d * (x["exit_px"] / e - 1) * 1e4
                    et = pd.Timestamp(r["entry_ts"]).tz_convert(ET)
                    rows.append({"date": sess.day, "symbol": sym, "rule": rule, "exit": ex, "event": res["event"],
                                 "direction": d, "entry_et": et.strftime("%H:%M"),
                                 "entry_min": int((pd.Timestamp(r["entry_ts"]) - pd.Timestamp(sess.open_utc)).total_seconds() // 60),
                                 "entry_px": e, "stop": stop, "target": target, "exit_px": x["exit_px"],
                                 "exit_reason": x["exit_reason"], "risk_bps": risk / e * 1e4 if risk > 0 else None,
                                 "r_multiple": (x["exit_px"] - e) * d / risk if risk > 0 else None,
                                 "or_range_pct": res["or_range_pct"], "gross_bps": gross, "net_bps": gross - cfg.cost_bps})
        prev = today
    return pd.DataFrame(rows)


def summarize(trades: pd.DataFrame) -> Dict[str, object]:
    """Stats per rule and exit (key 'rule|exit')."""
    if trades.empty:
        return {"rules": {}}

    def stats(x: pd.DataFrame) -> Dict[str, object]:
        n = len(x)
        m, sd = float(x["net_bps"].mean()), float(x["net_bps"].std(ddof=1)) if n > 1 else float("nan")
        d: Dict[str, object] = {"n": n, "hit_rate": round(float((x["net_bps"] > 0).mean()), 4), "mean_net_bps": round(m, 2),
             "median_net_bps": round(float(x["net_bps"].median()), 2),
             "t_stat": round(m / (sd / math.sqrt(n)), 2) if n > 1 and sd > 0 else None,
             "avg_win_bps": round(float(x.loc[x["net_bps"] > 0, "net_bps"].mean()), 2) if (x["net_bps"] > 0).any() else None,
             "avg_loss_bps": round(float(x.loc[x["net_bps"] <= 0, "net_bps"].mean()), 2) if (x["net_bps"] <= 0).any() else None}
        if "exit_reason" in x:
            d["exit_mix"] = {k: round(float(v), 3) for k, v in x["exit_reason"].value_counts(normalize=True).items()}
        if "r_multiple" in x and x["r_multiple"].notna().any():
            d["mean_r"] = round(float(x["r_multiple"].mean()), 3)
            d["median_risk_bps"] = round(float(x["risk_bps"].median()), 1)
        return d

    if "exit" not in trades:
        trades = trades.assign(exit="hold")
    buckets = [(0, 20, "by 9:50"), (20, 60, "9:50-10:30"), (60, 10_000, "after 10:30")]
    out: Dict[str, object] = {"rules": {}}
    for rule in RULES:
        for ex in EXITS:
            x = trades[(trades["rule"] == rule) & (trades["exit"] == ex)]
            if x.empty:
                continue
            d = stats(x)
            d["by_entry_time"] = {lbl: stats(x[(x["entry_min"] > a) & (x["entry_min"] <= b_)])
                                  for a, b_, lbl in buckets if len(x[(x["entry_min"] > a) & (x["entry_min"] <= b_)])}
            d["by_year"] = {str(y): stats(g) for y, g in x.groupby(pd.to_datetime(x["date"]).dt.year)}
            out["rules"][f"{rule}|{ex}"] = d
    out["sessions"] = int(trades["date"].nunique())
    out["symbols"] = int(trades["symbol"].nunique())
    return out


def render_markdown(summary: Dict[str, object], title: str, caveats: List[str]) -> str:
    L = [f"# {title}", "", f"Sessions: {summary.get('sessions', 0)}, symbols: {summary.get('symbols', 0)}. "
         "Returns are on the UNDERLYING, in basis points, net of the cost setting. Direction only, not option P&L. "
         "Exits: hold = to 3:45 p.m.; stop_2r = stop beyond the setup bar, target 2x risk; stop_level = same stop, "
         "target at the previous session's high/low. Stops and targets are forced out at 3:45 p.m.", "",
         "| Rule | Exit | Trades | Hit rate | Mean net (bps) | Median | t-stat | Avg win | Avg loss | Mean R | Median risk (bps) | Stop / target / time |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, d in summary.get("rules", {}).items():
        rule, ex = key.split("|")
        mix = d.get("exit_mix") or {}
        L.append(f"| {rule} | {ex} | {d['n']} | {d['hit_rate']:.1%} | {d['mean_net_bps']:+.1f} | {d['median_net_bps']:+.1f} | "
                 f"{d['t_stat']} | {d['avg_win_bps']} | {d['avg_loss_bps']} | {d.get('mean_r', '')} | {d.get('median_risk_bps', '')} | "
                 f"{mix.get('stop', 0):.0%} / {mix.get('target', 0):.0%} / {mix.get('time', 0):.0%} |")
    L += ["", "## By entry time", "", "| Rule | Exit | Window | Trades | Hit rate | Mean net (bps) | t-stat |", "|---|---|---|---|---|---|---|"]
    for key, d in summary.get("rules", {}).items():
        rule, ex = key.split("|")
        for w, s_ in d["by_entry_time"].items():
            L.append(f"| {rule} | {ex} | {w} | {s_['n']} | {s_['hit_rate']:.1%} | {s_['mean_net_bps']:+.1f} | {s_['t_stat']} |")
    L += ["", "## By year", "", "| Rule | Exit | Year | Trades | Hit rate | Mean net (bps) | t-stat |", "|---|---|---|---|---|---|---|"]
    for key, d in summary.get("rules", {}).items():
        rule, ex = key.split("|")
        for y, s_ in d["by_year"].items():
            L.append(f"| {rule} | {ex} | {y} | {s_['n']} | {s_['hit_rate']:.1%} | {s_['mean_net_bps']:+.1f} | {s_['t_stat']} |")
    L += ["", "## Caveats", ""] + [f"- {c}" for c in caveats]
    return "\n".join(L) + "\n"
