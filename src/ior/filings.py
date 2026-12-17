"""Inputs from the SEC filing index: earnings timing and recent filings, as known at the data cutoff.

An earnings release is an 8-K with item 2.02, timed by the SEC's acceptance stamp. Companies usually file it within
minutes of the press release but may take up to four business days, so a few releases are seen late, never early.
The SEC publishes no future dates; the next release is ESTIMATED from the company's own dates a year earlier.
Foreign issuers report on form 6-K without item numbers, so their earnings timing is unknown (blank), not "none".

Like the technical candidates, no model uses these until they pass the admission test.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .calendar import ET, session
from .data.edgar import INSIDER_FORMS, OFFERING_FORMS, PERIODIC_FORMS

FILING_SOURCES: Dict[str, List[str]] = {
    "sec_earnings": ["earn_released_on", "earn_days_since", "earn_days_next"],
    "sec_filings": ["sec_8k_on", "sec_8k_5d", "sec_offering_10d", "sec_insider_30d", "sec_periodic_on"],
}
FILING_LABELS = {"sec_earnings": "Earnings timing (SEC 8-K)", "sec_filings": "SEC filings (8-K, offerings, insiders)"}
FILING_FEATURES = [c for v in FILING_SOURCES.values() for c in v]
LOOKBACK_DAYS = 400
VISIBLE_AFTER = pd.Timedelta(minutes=2)      # acceptance to public availability
SAME_RELEASE_DAYS = 20                       # a second 2.02 this soon is a follow-up, not the next quarter


def release_days(ts: List[pd.Timestamp]) -> List[date]:
    out: List[date] = []
    for t in ts:
        d = t.tz_convert(ET).date()
        if not out or (d - out[-1]).days > SAME_RELEASE_DAYS:
            out.append(d)
    return out


def expected_next(released: List[date], asof: date) -> Optional[date]:
    """Estimated next release: the first date, 52 weeks after a past release, that is a new quarter after the last one.

    364 days keeps the weekday. Without a year of history there is no estimate."""
    if not released or (asof - released[-1]).days > 200:
        return None
    cand = [r + timedelta(days=364) for r in released if (r + timedelta(days=364) - released[-1]).days > 45]
    nxt = min(cand) if cand else None
    return nxt if nxt and (nxt - released[-1]).days <= 140 else None


def filing_features(filings: pd.DataFrame, keys: pd.DataFrame, known: set) -> pd.DataFrame:
    """One row per row of `keys` (symbol, date, prev_session, cutoff). Symbols outside `known` stay blank."""
    n = len(keys)
    out = {c: np.full(n, np.nan) for c in FILING_FEATURES}
    last_ts: List = [pd.NaT] * n
    f = filings.assign(visible=filings["accepted_at"] + VISIBLE_AFTER) if len(filings) else filings
    groups = {s: g.sort_values("accepted_at") for s, g in f.groupby("symbol")} if len(f) else {}
    closes = {d: pd.Timestamp(session(d).close_utc) for d in keys["prev_session"].unique()}
    pos: Dict[str, List[int]] = {}
    for i, s in enumerate(keys["symbol"]):
        pos.setdefault(s, []).append(i)
    cut, prev = pd.to_datetime(keys["cutoff"], utc=True).tolist(), keys["prev_session"].tolist()
    days = keys["date"].tolist()
    day = pd.Timedelta(days=1)
    for s, idx in pos.items():
        if s not in known:
            continue
        g = groups.get(s)
        if g is None:
            vis, form, earn = np.array([], dtype="datetime64[ns]"), np.array([]), np.array([], dtype=bool)
        else:
            vis = g["visible"].dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
            form = g["form"].to_numpy()
            earn = (form == "8-K") & g["items"].str.contains("2.02", regex=False).to_numpy()
        is8k = (form == "8-K") & ~earn
        offer, insider, periodic = np.isin(form, OFFERING_FORMS), np.isin(form, INSIDER_FORMS), np.isin(form, PERIODIC_FORMS)
        for i in idx:
            c, pc = cut[i], closes[prev[i]]
            hi = np.searchsorted(vis, c.tz_localize(None).to_datetime64(), side="right")

            def since(t: pd.Timestamp) -> slice:
                return slice(np.searchsorted(vis, t.tz_localize(None).to_datetime64(), side="right"), hi)

            on = since(pc)
            out["earn_released_on"][i] = float(earn[on].any())
            out["sec_8k_on"][i] = float(is8k[on].any())
            out["sec_periodic_on"][i] = float(periodic[on].any())
            out["sec_8k_5d"][i] = float(is8k[since(c - 5 * day)].sum())
            out["sec_offering_10d"][i] = float(offer[since(c - 10 * day)].any())
            out["sec_insider_30d"][i] = float(np.log1p(insider[since(c - 30 * day)].sum()))
            w = since(c - LOOKBACK_DAYS * day)
            rel = [pd.Timestamp(t, tz="UTC") for t in vis[w][earn[w]]]
            if rel:
                rd = release_days(rel)
                out["earn_days_since"][i] = float(min((days[i] - rel[-1].tz_convert(ET).date()).days, 120))
                nx = expected_next(rd, days[i])
                if nx is not None:
                    out["earn_days_next"][i] = float(np.clip((nx - days[i]).days, -15, 100))
            else:
                out["earn_released_on"][i] = np.nan                  # never files 2.02: timing unknown, not "no earnings"
            if hi:
                last_ts[i] = pd.Timestamp(vis[hi - 1], tz="UTC")
    res = pd.DataFrame(out, index=keys.index)
    res["_ts_sec"] = pd.to_datetime(pd.Series(last_ts, index=keys.index, dtype="object"), utc=True)
    return res


def estimate_accuracy(filings: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """How far off would each release's estimate have been, made the day after the release before it?"""
    rows = []
    e = filings[(filings["form"] == "8-K") & filings["items"].str.contains("2.02", regex=False)].sort_values("accepted_at")
    for s, g in e.groupby("symbol"):
        rd = release_days(g["accepted_at"].tolist())
        for k in range(1, len(rd)):
            past = [r for r in rd[:k] if (rd[k - 1] - r).days < LOOKBACK_DAYS]
            nx = expected_next(past, rd[k - 1] + timedelta(days=1))
            rows.append({"symbol": s, "actual": rd[k], "estimate": nx, "error_days": (rd[k] - nx).days if nx else np.nan})
    df = pd.DataFrame(rows, columns=["symbol", "actual", "estimate", "error_days"])
    a = df["error_days"].dropna().abs()
    return df, {"releases": int(len(df)), "estimated": int(len(a)), **{f"within_{k}d": float((a <= k).mean()) if len(a) else float("nan")
                                                                     for k in (0, 1, 3, 7, 14)}}


def filing_notes(r, d: date) -> List[str]:
    """Plain-language report notes for one row. Estimated dates always say they are estimates."""
    v = {c: r.get(c) for c in FILING_FEATURES}
    if all(pd.isna(x) for x in v.values()):
        return []
    out = []
    if v["earn_released_on"] == 1:
        out.append("earnings released since the prior close (SEC filing)")
    elif pd.notna(v["earn_days_next"]) and -3 <= v["earn_days_next"] <= 5 and v["earn_days_since"] > 45:
        due = d + timedelta(days=int(v["earn_days_next"]))
        out.append(f"earnings probably due around {due:%b} {due.day} (estimate from last year's date, can be off by a week or more)")
    if v["sec_8k_on"] == 1:
        out.append("company filed a major-event report (8-K) since the prior close")
    if v["sec_offering_10d"] == 1:
        out.append("stock or debt offering paperwork filed in the past 10 days")
    return out
