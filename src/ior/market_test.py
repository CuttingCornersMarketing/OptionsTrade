"""Can the direction of the whole market (SPY, open to close) be predicted before the open, on selected days?

Stock-level tests found no stock-picking skill; the most confident forecasts were mostly the market moving together.
So the honest sample is market DAYS, not stocks. This test uses consolidated (SIP) history from 2016, which the free
Alpaca plan serves once it is 15 minutes old. Premarket prices stop at 8:00 a.m. ET, so the same inputs would be
available on the free plan before an 8:30 report.

Rules, fixed and committed before the first run on real data:
  * Outcome: SPY's close above its open (up) or below it (down).
  * Forecast: average of a regularised logistic model and a shallow tree model (5 seeds). Walk-forward: at least
    MIN_TRAIN sessions of past data, refitted every REFIT sessions, always one session of embargo.
  * Strong day: |P(up) - 0.5| is in the top 15% of the forecasts made BEFORE that day.
  * Pass (all): at least 100 strong days; the whole 95% interval of the hit rate is above 50% and also above
    the base rate, which is how often always calling "up" is right over ALL scored days (picking the good days is
    skill, a rising market is not); the average move in the called direction exceeds COST; the hit rate is above 50%
    in at least 4 of 5 equal slices of the period.
  * Sessions from HOLDOUT_FROM on are locked. They are scored once, only if the rules above pass, and that result is
    kept. Rerunning never scores them again.
  * QQQ, each model alone and other strong-day shares are reported for context and cannot change the verdict.
Nothing here feeds the report or any CALL/PUT decision.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .calendar import ET, UTC
from .db import Database
from .provenance import utcnow

START = date(2016, 1, 4)
HOLDOUT_FROM = date(2025, 12, 18)
MIN_TRAIN, REFIT, EMBARGO = 750, 63, 1
STRONG, MIN_PRIOR, MIN_STRONG_DAYS = 0.15, 100, 100
COST = 0.0002                       # 0.02% of price: spread and slippage on a very liquid ETF, both ways
KIND = "market_direction_test"
OTHERS = ["QQQ", "IWM", "TLT", "HYG", "UUP", "GLD", "USO", "VIXY", "EFA", "EEM", "SMH"]
SECTORS = ["XLK", "XLF", "XLE"]
SYMBOLS = ["SPY"] + OTHERS + SECTORS
PRE = ["SPY", "QQQ", "IWM", "TLT", "VIXY"]
PRE_CUTOFF = time(8, 0)


# ------------------------------------------------------------------ data
def download(md, end: date) -> Dict[str, pd.DataFrame]:
    """Daily bars and the last price at or before 8:00 a.m. ET, from the consolidated feed."""
    daily = md.daily_bars(SYMBOLS, START, end).data

    def year(y: int) -> pd.DataFrame:
        a = datetime(y, 1, 1, tzinfo=UTC)
        b = min(datetime(y + 1, 1, 1, tzinfo=UTC), datetime.combine(end + timedelta(days=1), time(0), UTC))
        return premarket_last(md._bars(PRE, "30Min", a, b, {}))
    with ThreadPoolExecutor(4) as ex:
        pre = pd.concat(list(ex.map(year, range(START.year, end.year + 1))), ignore_index=True)
    return {"daily": daily, "pre": pre}


def premarket_last(b: pd.DataFrame) -> pd.DataFrame:
    """Last close of 30-minute bars that START at 4:00 or later and END by 8:00 a.m. ET (Alpaca stamps the start)."""
    if b.empty:
        return pd.DataFrame(columns=["symbol", "date", "pre"])
    t = pd.to_datetime(b["t"], utc=True).dt.tz_convert(ET)
    mins = t.dt.hour * 60 + t.dt.minute
    k = (mins >= 240) & (mins + 30 <= PRE_CUTOFF.hour * 60 + PRE_CUTOFF.minute)
    x = b[k].assign(date=t[k].dt.date, ts=t[k]).sort_values("ts")
    return x.groupby(["symbol", "date"], as_index=False).agg(pre=("c", "last"))


def load(md, cfg, end: date, refresh: bool = False) -> Dict[str, pd.DataFrame]:
    p = Path(cfg.db_path).parent / "market_history.pkl.gz"
    if p.exists() and not refresh:
        h = pd.read_pickle(p, compression="gzip")
        if h["end"] >= end:
            return h
    h = {**download(md, end), "end": end}
    tmp = p.with_suffix(".tmp")
    pd.to_pickle(h, tmp, compression="gzip")
    tmp.replace(p)
    return h


# ------------------------------------------------------------------ inputs
def build(daily: pd.DataFrame, pre: pd.DataFrame, target: str = "SPY") -> Tuple[pd.DataFrame, List[str]]:
    """One row per session. Everything except the outcome is known by 8:00 a.m. ET that day: daily values are
    shifted one session, and the premarket price is compared with the previous close."""
    days = sorted(daily.loc[daily["symbol"] == target, "date"].unique())
    P = {c: daily.pivot(index="date", columns="symbol", values=c).reindex(days).astype(float) for c in ("open", "high", "close")}
    o, c = P["open"], P["close"]
    q = pre.pivot(index="date", columns="symbol", values="pre").reindex(days).astype(float) if len(pre) else pd.DataFrame(index=days)
    s = c[target]
    r, oc = s.pct_change(fill_method=None), s / o[target] - 1
    y: Dict[str, pd.Series] = {                                     # values known after session t's close
        "ret1": r, "ret5": s.pct_change(5, fill_method=None), "ret20": s.pct_change(20, fill_method=None), "oc_prev": oc,
        "oc5": oc.rolling(5).sum(), "rv5": r.rolling(5).std(), "rv20": r.rolling(20).std(),
        "rv_ratio": r.rolling(5).std() / r.rolling(20).std(), "dist_hi20": s / P["high"][target].rolling(20).max() - 1,
        "dist_sma200": s / s.rolling(200).mean() - 1,
        "breadth": (c[SECTORS] > c[SECTORS].rolling(20).mean()).mean(axis=1),
    }
    for k in OTHERS:
        if k == target:
            continue
        z = c[k].pct_change(fill_method=None)
        rel = k in ("QQQ", "IWM", "EFA", "EEM", "SMH")
        y[f"{k}_1"] = z - r if rel else z
        z5 = c[k].pct_change(5, fill_method=None)
        y[f"{k}_5"] = z5 - y["ret5"] if rel else z5
    X = pd.DataFrame(y).shift(1)
    prev = c.shift(1)
    X["gap"] = q[target] / prev[target] - 1 if target in q else np.nan
    X["gap_z"] = X["gap"] / X["rv20"]
    for k in PRE:
        if k != target:
            g = q[k] / prev[k] - 1 if k in q else np.nan
            X[f"{k}_gap"] = g - X["gap"] if k in ("QQQ", "IWM", "SPY") else g
    wd = pd.Series([d.weekday() for d in days], index=days)
    X["monday"], X["friday"] = (wd == 0).astype(float), (wd == 4).astype(float)
    feats = list(X.columns)
    X["oc"] = oc
    X["date"] = days
    X = X[X["dist_sma200"].notna() & X["oc"].notna() & (X["oc"] != 0)].reset_index(drop=True)
    X["up"] = (X["oc"] > 0).astype(int)
    return X, feats


# ------------------------------------------------------------------ forecasts
def _predict(tr: pd.DataFrame, te: pd.DataFrame, feats: List[str]) -> Dict[str, np.ndarray]:
    a = tr[feats].replace([np.inf, -np.inf], np.nan)
    med = a.median().fillna(0.0)
    lo, hi = a.quantile(0.005), a.quantile(0.995)
    f = lambda d: d[feats].replace([np.inf, -np.inf], np.nan).fillna(med).clip(lo, hi, axis=1).to_numpy()
    A, B, y = f(tr), f(te), tr["up"].to_numpy()
    lg = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)).fit(A, y).predict_proba(B)[:, 1]
    t = np.mean([HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=60, min_samples_leaf=60,
                                                l2_regularization=10.0, early_stopping=False, max_features=0.5,
                                                random_state=s).fit(A, y).predict_proba(B)[:, 1] for s in range(5)], axis=0)
    return {"logistic": lg, "tree": t, "p": (lg + t) / 2}


def walk_forward(d: pd.DataFrame, feats: List[str], first: Optional[int] = None) -> pd.DataFrame:
    """Out-of-sample forecasts for rows from `first` (default MIN_TRAIN + EMBARGO) to the end."""
    out = []
    with threadpool_limits(1):            # tiny data: extra threads only slow each fit down
        for i in range(first if first is not None else MIN_TRAIN + EMBARGO, len(d), REFIT):
            te = d.iloc[i:i + REFIT]
            out.append(te[["date", "oc", "up"]].assign(**_predict(d.iloc[:i - EMBARGO], te, feats)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def strong_days(p: pd.Series, share: float = STRONG) -> pd.Series:
    """True when the forecast is stronger than (1 - share) of the forecasts made before that day."""
    k = (p - 0.5).abs()
    return k > k.shift(1).expanding(min_periods=MIN_PRIOR).quantile(1 - share)


def _ci(v: np.ndarray, n: int = 4000, block: int = 5) -> List[float]:
    v = np.asarray(v, dtype=float)
    if len(v) < 2 * block:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(0)
    k = int(np.ceil(len(v) / block))
    ix = (rng.integers(0, len(v) - block + 1, size=(n, k))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :len(v)]
    m = v[ix].mean(axis=1)
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def score(f: pd.DataFrame, col: str = "p", share: float = STRONG, days=None) -> Dict[str, Any]:
    """Hit rate on strong days. `days` limits scoring (not the threshold history) to a set of dates."""
    s = strong_days(f[col], share)
    use = f["date"].isin(days) if days is not None else pd.Series(True, index=f.index)
    all_ = f[use]
    g = f[s & use]
    out: Dict[str, Any] = {"days_scored": int(len(all_)), "always_up_all_days": round(float(all_["up"].mean()), 4) if len(all_) else None,
                           "hit_all_days": round(float(((all_[col] > 0.5) == (all_["up"] == 1)).mean()), 4) if len(all_) else None,
                           "strong_days": int(len(g))}
    if len(g) < 10:
        return out
    call = np.where(g[col] > 0.5, 1, -1)
    hit = (call == np.where(g["up"] == 1, 1, -1)).astype(float)
    move = call * g["oc"].to_numpy()
    span = np.minimum((np.searchsorted(all_["date"].to_numpy(), g["date"].to_numpy()) * 5) // max(len(all_), 1), 4)
    sl = [round(float(hit[span == i].mean()), 3) if (span == i).any() else None for i in range(5)]
    out.update({"hit": round(float(hit.mean()), 4), "hit_ci95": _ci(hit), "up_calls": round(float((call > 0).mean()), 3),
                "always_up_same_days": round(float(g["up"].mean()), 4), "gain_over_base": round(float(hit.mean() - max(0.5, all_["up"].mean())), 4),
                "avg_move_pct": round(float(move.mean() * 100), 4),
                "avg_move_ci95_pct": [round(x * 100, 4) for x in _ci(move)], "slices": sl})
    return out


def checks(r: Dict[str, Any]) -> Dict[str, bool]:
    if "hit" not in r:
        return {"enough strong days": False}
    return {"enough strong days": r["strong_days"] >= MIN_STRONG_DAYS, "hit rate reliably above 50%": r["hit_ci95"][0] > 0.5,
            "reliably above the market's own up rate": r["hit_ci95"][0] > r["always_up_all_days"], "average move covers cost": r["avg_move_pct"] / 100 > COST,
            "above 50% in 4 of 5 periods": sum(1 for x in r["slices"] if x is not None and x > 0.5) >= 4}


# ------------------------------------------------------------------ the test
def latest(db: Database, holdout_only: bool = False) -> Optional[Dict[str, Any]]:
    from .attribution import latest_runs
    for r in latest_runs(db, KIND, 100):
        if not holdout_only or r["results"].get("holdout"):
            return r["results"]
    return None


def run(db: Database, h: Dict[str, pd.DataFrame], store: bool = True, synthetic: bool = False,
        holdout_from: date = HOLDOUT_FROM) -> Dict[str, Any]:
    d, feats = build(h["daily"], h["pre"])
    dev = d[d["date"] < holdout_from].reset_index(drop=True)
    f = walk_forward(dev, feats)
    prim = score(f)
    ch = checks(prim)
    res: Dict[str, Any] = {
        "kind": KIND, "created_at": utcnow().isoformat(), "target": "SPY open to close", "inputs": len(feats),
        "history": [str(d["date"].min()), str(dev["date"].max())], "scored": [str(f["date"].min()), str(f["date"].max())],
        "holdout_from": str(holdout_from), "premarket_coverage": round(float(dev["gap"].notna().mean()), 4),
        "primary": prim, "checks": ch, "passed_development": all(ch.values()),
        "context": {"logistic alone": score(f, "logistic"), "tree alone": score(f, "tree"),
                    "strongest 5%": score(f, share=0.05), "strongest 30%": score(f, share=0.30)},
        "holdout": None, "rule": "See ior/market_test.py; fixed before the first run on real data."}
    dq, fq = build(h["daily"], h["pre"], "QQQ")
    res["context"]["QQQ, same rules"] = score(walk_forward(dq[dq["date"] < holdout_from].reset_index(drop=True), fq))
    if res["passed_development"]:
        old = latest(db, holdout_only=True)
        if old:
            res["holdout"], res["holdout_reused"] = old["holdout"], True
        else:
            ho = set(d.loc[d["date"] >= holdout_from, "date"])
            first = int((d["date"] < holdout_from).sum())
            both = pd.concat([f, walk_forward(d, feats, first)], ignore_index=True)
            x = score(both, days=ho)
            x["confirmed"] = bool(x.get("hit", 0) > 0.5 and x.get("gain_over_base", -1) > 0 and x.get("avg_move_pct", -1) / 100 > COST)
            res["holdout"] = x
    res["verdict"] = ("no reliable market-direction skill" if not res["passed_development"] else
                      "passed, and confirmed on the locked year" if res["holdout"]["confirmed"] else "passed at first, but failed on the locked year")
    if store:
        res["run_id"] = f"mkt-{utcnow().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
        sha = lambda s: hashlib.sha1(s).hexdigest()[:16]
        db.conn.execute("INSERT INTO source_attribution_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (res["run_id"], res["created_at"], KIND, json.dumps(res["history"]),
                         sha(json.dumps([feats, MIN_TRAIN, REFIT, STRONG, COST, str(holdout_from)]).encode()),
                         sha(pd.util.hash_pandas_object(dev[feats + ["oc"]]).to_numpy().tobytes()), "logistic + tree",
                         int(len(dev)), int(len(f)), json.dumps(res, default=str), int(synthetic)))
    return res


def plain(r: Dict[str, Any]) -> str:
    p = r["primary"]
    if "hit" not in p:
        return f"{r['verdict'].capitalize()}: only {p['strong_days']} strong days."
    t = (f"{r['verdict'].capitalize()}: right on {p['hit']:.1%} of {p['strong_days']} strong days (95% interval {p['hit_ci95'][0]:.1%} to "
         f"{p['hit_ci95'][1]:.1%}); always calling up is right on {p['always_up_all_days']:.1%} of all days.")
    if r.get("holdout"):
        x = r["holdout"]
        t += f" Locked year: {x.get('hit', float('nan')):.1%} of {x['strong_days']} strong days."
    return t
