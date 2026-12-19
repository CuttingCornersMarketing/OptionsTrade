"""Collect option quotes on every session, and score reference contracts from them.

Twice a session (after the open, before the close) the chains of the published names are read once. Stored:
  * reference contracts: for each name, a call and a put at two delta levels, chosen by a fixed rule at the entry
    reading, before any outcome exists. The exit reading looks up those same contracts; it never picks new ones.
  * a daily summary of the chain (IV, skew, term structure, put/call ratios), which builds the history IV rank needs.

Every published name is scored in both directions, including NO TRADE names. That gives a baseline (what a random
call or put on the same names returned) and shows missed opportunities.

Limits: the free feed is Alpaca's 'indicative' feed. Its quotes are delayed and are not the exchanges' official
best bid and ask, so every result carries the feed name and must not be read as an achievable fill.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .calendar import ET, session
from .db import Database
from .provenance import SourceStatus, utcnow

log = logging.getLogger(__name__)
RIGHTS = ("C", "P")


def _num(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def rule_text(cfg) -> str:
    h = cfg.option_history
    return (f"nearest listed expiration to {h.target_dte} days within {h.min_dte}-{h.max_dte} days; delta nearest "
            f"{'/'.join(str(x) for x in h.delta_groups)}; bid > 0, spread <= {h.max_spread_pct:.0%} of mid, quoted after that "
            f"session's open; buy at the ask, sell at the bid, ${cfg.options.commission_per_contract:.2f} commission each way")


def select_reference(chain: pd.DataFrame, day: date, cfg) -> List[Dict[str, Any]]:
    """The contracts used to judge this session, by a rule fixed in advance."""
    h = cfg.option_history
    if chain.empty:
        return []
    c = chain.dropna(subset=["bid", "ask", "delta"]).copy()
    opened = pd.Timestamp(session(day).open_utc)             # a quote from before the open is not a price you could get
    c["dte"] = c["expiration"].map(lambda e: (e - day).days)
    mid = (c["bid"] + c["ask"]) / 2
    fresh = c["quote_ts"].map(lambda t: pd.notna(t) and opened <= pd.Timestamp(t) and pd.Timestamp(t).tz_convert(ET).date() == day)
    c = c[(c["bid"] > 0) & (c["ask"] >= c["bid"]) & ((c["ask"] - c["bid"]) <= h.max_spread_pct * mid)
          & c["dte"].between(h.min_dte, h.max_dte) & fresh.astype(bool)]
    out = []
    for r in RIGHTS:
        g = c[c["right"] == r]
        if g.empty:
            continue
        dte = min(g["dte"].unique(), key=lambda x: (abs(x - h.target_dte), x))
        g = g[g["dte"] == dte]
        for target in h.delta_groups:
            gap = (g["delta"].astype(float).abs() - target).abs()
            if gap.min() > h.max_delta_gap:
                continue
            pick = g.assign(_gap=gap).sort_values(["_gap", "strike"]).iloc[0]
            out.append({"right": r, "group": f"d{int(round(target * 100))}", "row": pick})
    return out


def _atm_iv(g: pd.DataFrame) -> Optional[float]:
    v = []
    for r in RIGHTS:
        x = g[g["right"] == r]
        if len(x):
            v.append(float(x.loc[(x["delta"].abs() - 0.5).abs().idxmin(), "iv"]))
    return float(np.mean(v)) if v else None


def surface(chain: pd.DataFrame, day: date, spot: Optional[float]) -> Dict[str, Any]:
    """Summary of one chain. Values that cannot be computed stay None."""
    out: Dict[str, Any] = {k: None for k in ("atm_iv", "iv30", "skew_25d", "term_slope", "implied_move_pct",
                                              "put_call_volume", "put_call_oi", "total_volume", "total_oi")}
    if chain.empty:
        return out
    for col, key, tot in (("volume", "put_call_volume", "total_volume"), ("open_interest", "put_call_oi", "total_oi")):
        s = chain[col].fillna(0).groupby(chain["right"]).sum()
        calls, puts = float(s.get("C", 0)), float(s.get("P", 0))
        out[tot] = int(calls + puts)
        out[key] = puts / calls if calls > 0 else None
    c = chain.dropna(subset=["iv", "delta"])
    c = c[(c["iv"] > 0) & (c["delta"].abs().between(0.1, 0.9))].astype({"iv": float, "delta": float})
    by_dte = {}
    for e, g in c.groupby("expiration"):
        dte = (e - day).days
        iv = _atm_iv(g)
        if dte >= 1 and iv:
            by_dte[dte] = (iv, g, e)
    if not by_dte:
        return out
    days = sorted(by_dte)
    out["atm_iv"] = by_dte[days[0]][0]
    lo, hi = [d for d in days if d <= 30], [d for d in days if d >= 30]
    if lo and hi:
        a, b = lo[-1], hi[0]
        va, vb = by_dte[a][0] ** 2 * a, by_dte[b][0] ** 2 * b
        w = 0.0 if a == b else (30 - a) / (b - a)
        out["iv30"] = float(np.sqrt((va + w * (vb - va)) / 30))
        out["term_slope"] = out["iv30"] - out["atm_iv"]
    near30 = by_dte[min(days, key=lambda d: abs(d - 30))][1]
    wing = {}
    for r in RIGHTS:
        x = near30[near30["right"] == r]
        if len(x) and (x["delta"].abs() - 0.25).abs().min() <= 0.08:
            wing[r] = float(x.loc[(x["delta"].abs() - 0.25).abs().idxmin(), "iv"])
    if len(wing) == 2:
        out["skew_25d"] = wing["P"] - wing["C"]
    if spot:
        g = chain[(chain["expiration"] == by_dte[days[0]][2]) & (chain["bid"] > 0) & (chain["ask"] > 0)]
        both = set(g.loc[g["right"] == "C", "strike"]) & set(g.loc[g["right"] == "P", "strike"])
        if both:
            k = min(both, key=lambda s: abs(s - spot))
            x = g[g["strike"] == k]
            out["implied_move_pct"] = float(((x["bid"] + x["ask"]) / 2).sum() / spot * 100)
    return out


def collect(db: Database, md, cfg, day: date, slot: str, now: datetime, clock=utcnow) -> Dict[str, int]:
    """Read and store the chains of today's published names. Safe to repeat: stored rows are kept, gaps are filled."""
    ticks = [r[0] for r in db.conn.execute(
        "SELECT DISTINCT ticker FROM prediction_journal WHERE session_date=? AND role='champion' AND kind='premarket' "
        "ORDER BY vol_rank", (str(day),))]
    # On-demand predictions made before the open are scored with the same reference contracts.
    ticks += [r[0] for r in db.conn.execute(
        "SELECT DISTINCT j.ticker FROM prediction_journal j JOIN manual_predictions m ON m.prediction_id=j.prediction_id "
        "WHERE j.session_date=? AND j.role='manual' AND m.learning_eligible=1 ORDER BY j.ticker", (str(day),)) if r[0] not in ticks]
    done = {r[0] for r in db.conn.execute("SELECT ticker FROM option_surface_daily WHERE session_date=? AND slot=?", (str(day), slot))}
    stats = {"names": len(ticks), "stored": 0, "contracts": 0, "unavailable": 0}
    todo = [t for t in ticks if t not in done]
    if not todo:
        return stats
    s = session(day)
    bars = md.intraday_bars(todo, day, s.open_utc, now).data
    spots = {k: float(g.sort_values("ts")["close"].iloc[-1]) for k, g in bars.groupby("symbol")} if len(bars) else {}
    for t in todo:
        at = max(now, clock()) if cfg.data_mode != "fixtures" else now
        ch = md.option_chain(t, at)
        if ch.prov.status != SourceStatus.OK or ch.data.empty:
            stats["unavailable"] += 1
            continue
        chain, spot, feed = ch.data, spots.get(t), str(ch.data["feed"].iloc[0])
        if slot == "entry":
            refs = select_reference(chain, day, cfg)
        else:
            refs = []
            byc = chain.drop_duplicates("contract").set_index("contract", drop=False)
            for q in db.conn.execute("SELECT opt_right, delta_group, contract FROM option_quotes_collected "
                                     "WHERE session_date=? AND slot='entry' AND ticker=?", (str(day), t)):
                if q["contract"] in byc.index:
                    refs.append({"right": q["opt_right"], "group": q["delta_group"], "row": byc.loc[q["contract"]]})
        f = surface(chain, day, spot)
        stamp = at.isoformat()
        with db.tx() as c:
            for r in refs:
                x = r["row"]
                c.execute("INSERT OR IGNORE INTO option_quotes_collected(session_date, slot, captured_at, ticker, opt_right, "
                          "delta_group, contract, expiration, strike, spot, bid, ask, iv, delta, volume, open_interest, "
                          "quote_ts, feed) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                          (str(day), slot, stamp, t, r["right"], r["group"], x["contract"], str(x["expiration"]),
                           float(x["strike"]), spot, _num(x["bid"]), _num(x["ask"]), _num(x["iv"]), _num(x["delta"]),
                           int(_num(x["volume"]) or 0), int(_num(x["open_interest"]) or 0),
                           pd.Timestamp(x["quote_ts"]).isoformat() if pd.notna(x["quote_ts"]) else None, feed))
            c.execute("INSERT OR IGNORE INTO option_surface_daily(session_date, slot, captured_at, ticker, spot, atm_iv, iv30, "
                      "skew_25d, term_slope, implied_move_pct, put_call_volume, put_call_oi, total_volume, total_oi, feed) "
                      "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (str(day), slot, stamp, t, spot, f["atm_iv"], f["iv30"], f["skew_25d"], f["term_slope"],
                       f["implied_move_pct"], f["put_call_volume"], f["put_call_oi"], f["total_volume"], f["total_oi"], feed))
        stats["stored"] += 1
        stats["contracts"] += len(refs)
    return stats


def evaluate(db: Database, cfg, now: Optional[datetime] = None) -> Dict[str, int]:
    """Score reference contracts for published predictions whose session has closed. Anything that could not be
    read is stored as missing with the reason, so gaps stay visible in the averages' sample sizes."""
    now = now or utcnow()
    groups = [f"d{int(round(t * 100))}" for t in cfg.option_history.delta_groups]
    start = db.conn.execute("SELECT MIN(session_date) FROM option_surface_daily").fetchone()[0]
    stats = {"evaluated": 0, "missing": 0}
    if start is None:
        return stats
    pend = db.conn.execute(
        "SELECT prediction_id, session_date, ticker FROM prediction_journal j WHERE ((role='champion' AND kind='premarket') "
        "OR (role='manual' AND kind='manual')) "
        "AND session_date >= ? AND NOT EXISTS (SELECT 1 FROM option_outcomes o WHERE o.prediction_id=j.prediction_id)", (start,)).fetchall()
    fee, rule = cfg.options.commission_per_contract, rule_text(cfg)
    rows = []
    for p in pend:
        if now < session(date.fromisoformat(p["session_date"])).close_utc + timedelta(minutes=cfg.research.outcome_delay_minutes_after_close):
            continue
        q = {(r["slot"], r["opt_right"], r["delta_group"]): r for r in db.conn.execute(
            "SELECT * FROM option_quotes_collected WHERE session_date=? AND ticker=?", (p["session_date"], p["ticker"]))}
        read = {r[0] for r in db.conn.execute("SELECT slot FROM option_surface_daily WHERE session_date=? AND ticker=?",
                                              (p["session_date"], p["ticker"]))}
        for r in RIGHTS:
            for g in groups:
                a, b = q.get(("entry", r, g)), q.get(("exit", r, g))
                why = None
                if a is None:
                    why = "no contract met the entry rule" if "entry" in read else "entry quotes were not collected"
                elif b is None:
                    why = "contract not quoted at the exit reading" if "exit" in read else "exit quotes were not collected"
                elif b["bid"] is None or not b["quote_ts"] or not a["quote_ts"] or b["quote_ts"] <= a["quote_ts"]:
                    why = "no newer quote at the exit reading"
                ret = None
                if why is None:
                    ret = ((b["bid"] - a["ask"]) * 100 - 2 * fee) / (a["ask"] * 100 + fee) * 100
                stats["missing" if why else "evaluated"] += 1
                rows.append((p["prediction_id"], r, g, utcnow().isoformat(), "missing" if why else "evaluated", why,
                             a["contract"] if a else None, a["ask"] if a else None, a["quote_ts"] if a else None,
                             b["bid"] if b else None, b["quote_ts"] if b else None, ret,
                             (b["iv"] - a["iv"]) if not why and a["iv"] is not None and b["iv"] is not None else None,
                             a["feed"] if a else None, rule))
    with db.tx() as c:
        c.executemany("INSERT INTO option_outcomes(prediction_id, opt_right, delta_group, evaluated_at, status, reason, contract, "
                      "entry_ask, entry_quote_ts, exit_bid, exit_quote_ts, return_pct, iv_change, feed, rule) "
                      "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    return stats


def iv_rank(db: Database, ticker: str, upto: str, min_days: int = 60, window: int = 252) -> Dict[str, Any]:
    """Where the latest 30-day IV sits in its own collected history. Reported only once there is enough of it."""
    v = [r[0] for r in db.conn.execute(
        "SELECT iv30 FROM option_surface_daily WHERE ticker=? AND slot='exit' AND iv30 IS NOT NULL AND session_date<=? "
        "ORDER BY session_date DESC LIMIT ?", (ticker, upto, window))]
    if len(v) < min_days:
        return {"days": len(v), "needed": min_days, "rank": None, "percentile": None}
    lo, hi = min(v), max(v)
    return {"days": len(v), "needed": min_days, "rank": (v[0] - lo) / (hi - lo) * 100 if hi > lo else None,
            "percentile": float(np.mean([x < v[0] for x in v[1:]]) * 100)}


def summary(db: Database) -> Dict[str, Any]:
    """Average hypothetical returns: contracts matching the forecast, against the same contracts on every name."""
    from .stats import block_bootstrap_mean
    df = pd.read_sql_query(
        "SELECT o.*, j.session_date, j.ticker, j.classification, j.direction_signal FROM option_outcomes o "
        "JOIN prediction_journal j USING (prediction_id) WHERE j.kind='premarket'", db.conn)
    out: Dict[str, Any] = {"days_collected": db.conn.execute("SELECT COUNT(DISTINCT session_date) FROM option_surface_daily").fetchone()[0],
                           "evaluated": int((df["status"] == "evaluated").sum()), "missing": int((df["status"] == "missing").sum()),
                           "feeds": sorted(df["feed"].dropna().unique().tolist()), "groups": [],
                           "missing_reasons": df.loc[df["status"] == "missing", "reason"].value_counts().to_dict()}
    ok = df[df["status"] == "evaluated"]
    for (r, g), x in ok.groupby(["opt_right", "delta_group"]):
        for name, sub in (("all names (baseline)", x), ("forecast agreed", x[x["classification"] == ("CALL" if r == "C" else "PUT")])):
            if sub.empty:
                continue
            daily = sub.groupby("session_date")["return_pct"].mean()
            b = block_bootstrap_mean(daily.to_numpy(), 1000)
            out["groups"].append({"contract": ("call " if r == "C" else "put ") + g, "set": name, "n": int(len(sub)), "days": int(len(daily)),
                                  "mean": float(sub["return_pct"].mean()), "median": float(sub["return_pct"].median()),
                                  "won": float((sub["return_pct"] > 0).mean()), "ci95": [b["lo"], b["hi"]]})
    return out
