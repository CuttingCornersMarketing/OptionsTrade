"""Does the model's move-size forecast beat what option prices already expect?

For each multi-session horizon forecast (role 'horizon', Top 50 only), compare two probabilities that the stock makes
a "big move" (|return| above the horizon's label threshold, the same rule the horizon models are trained and scored on):

* model:   P(up) + P(down) from the horizon model, made before the open;
* options: the chance of a move that large if returns are normal with the volatility the options imply (30-day IV,
           collected by this server about 15 minutes after the open, which gives the options a small head start).

Threshold over the horizon: 0.4 x rv20 x sqrt(share/252). Implied spread over the same window: IV x sqrt(share/252).
So the options' probability is 2 x (1 - Phi(0.4 x rv20 / IV)).

Scores (decided before any result was seen): Brier score per day, block bootstrap over days, is the verdict for the
5-session horizon; log loss and ranking (AUC, which ignores calibration, so a normal-distribution assumption cannot
handicap the options) are reported alongside. No verdict until `min_sessions` sessions and `min_rows` matured
forecasts with option data exist; until then the result says how much is collected.

Historical option quotes are not available from the data feed, so this test can only use quotes collected live
(option_surface_daily) and grows with every session.
"""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .db import Database
from .horizons import HORIZONS, MOVE, TITLES
from .provenance import utcnow
from .stats import block_bootstrap_mean

PRIMARY = "open_to_5d"
DAY_HORIZONS = [h for h, (k, _, _) in HORIZONS.items() if k == "day"]


def _phi(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def implied_big_move(iv: np.ndarray, rv20: np.ndarray) -> np.ndarray:
    """P(|r| > 0.4 rv20 sqrt(T)) when r ~ N(0, IV^2 T). T cancels out."""
    iv, rv = np.asarray(iv, dtype=float), np.asarray(rv20, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = MOVE * rv / iv
    out = 2 * (1 - _phi(z))
    out[~(np.isfinite(z) & (iv > 0))] = np.nan
    return out


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """Probability that a random big-move case gets a higher score than a random quiet one (ties count half)."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=int)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def dataset(db: Database) -> pd.DataFrame:
    """Matured Top 50 horizon forecasts joined to the option data collected for that stock and session."""
    q = """SELECT j.prediction_id, j.session_date, j.ticker, j.horizon, j.p_up, j.p_down, j.p_range, j.features,
                  o.label, o.oc_ret, s.iv30, s.atm_iv, s.implied_move_pct, s.captured_at AS iv_captured_at, s.feed AS iv_feed
           FROM prediction_journal j
           JOIN prediction_outcomes o ON o.prediction_id = j.prediction_id
             AND o.revision = (SELECT MAX(revision) FROM prediction_outcomes o2 WHERE o2.prediction_id = j.prediction_id)
           LEFT JOIN option_surface_daily s ON s.session_date = j.session_date AND s.ticker = j.ticker AND s.slot = 'entry'
           WHERE j.role = 'horizon' AND j.kind = 'premarket' AND o.status = 'matured'"""
    df = pd.read_sql_query(q, db.conn)
    if df.empty:
        return df
    df["rv20"] = [json.loads(f or "{}").get("rv20") for f in df["features"]]
    df["iv"] = df["iv30"].where(df["iv30"].notna(), df["atm_iv"])
    df["y"] = df["label"].isin(["UP", "DOWN"]).astype(int)
    df["p_model"] = (df["p_up"] + df["p_down"]).clip(1e-6, 1 - 1e-6)
    df["p_options"] = implied_big_move(df["iv"].to_numpy(), df["rv20"].to_numpy())
    return df.drop(columns=["features"])


def _boot_auc_diff(g: pd.DataFrame, n: int = 500, seed: int = 0) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    days = g["session_date"].unique()
    by = {d: x for d, x in g.groupby("session_date")}
    diffs = []
    for _ in range(n):
        s = pd.concat([by[d] for d in rng.choice(days, len(days))])
        diffs.append(auc(s["p_model"], s["y"]) - auc(s["p_options"], s["y"]))
    a = np.array([d for d in diffs if np.isfinite(d)])
    return {"lo": float(np.quantile(a, 0.025)), "hi": float(np.quantile(a, 0.975))} if len(a) else {"lo": float("nan"), "hi": float("nan")}


def compare(df: pd.DataFrame, horizon: str, min_sessions: int, min_rows: int) -> Dict[str, Any]:
    all_h = df[df["horizon"] == horizon] if len(df) else df
    g = all_h.dropna(subset=["p_options", "rv20"]) if len(all_h) else all_h
    out: Dict[str, Any] = {"horizon": horizon, "title": TITLES.get(horizon, horizon), "matured": int(len(all_h)),
                           "with_option_data": int(len(g)), "sessions": int(g["session_date"].nunique()) if len(g) else 0,
                           "needed_sessions": min_sessions, "needed_rows": min_rows}
    if len(g) < 2:
        out["verdict"] = "collecting data"
        return out
    pm, po, y = g["p_model"].to_numpy(), g["p_options"].clip(1e-6, 1 - 1e-6).to_numpy(), g["y"].to_numpy()
    bm, bo = (pm - y) ** 2, (po - y) ** 2
    lm, lo_ = -(y * np.log(pm) + (1 - y) * np.log(1 - pm)), -(y * np.log(po) + (1 - y) * np.log(1 - po))
    daily = pd.DataFrame({"d": g["session_date"], "v": bo - bm}).groupby("d")["v"].mean()
    b = block_bootstrap_mean(daily.to_numpy(), 2000, 5)
    out.update({
        "big_move_rate": round(float(y.mean()), 4), "mean_p_model": round(float(pm.mean()), 4), "mean_p_options": round(float(po.mean()), 4),
        "brier_model": round(float(bm.mean()), 5), "brier_options": round(float(bo.mean()), 5),
        "logloss_model": round(float(lm.mean()), 5), "logloss_options": round(float(lo_.mean()), 5),
        "auc_model": round(auc(pm, y), 4), "auc_options": round(auc(po, y), 4),
        "brier_gain": {"mean": b["mean"], "ci95": [b["lo"], b["hi"]], "p_model_better": b["p_gt0"]},
    })
    out["auc_diff_ci95"] = list(_boot_auc_diff(g).values()) if g["session_date"].nunique() >= 5 else None
    if out["sessions"] < min_sessions or len(g) < min_rows:
        out["verdict"] = "collecting data"
    elif b["lo"] > 0:
        out["verdict"] = "model beats option prices"
    elif b["hi"] < 0:
        out["verdict"] = "option prices beat the model"
    else:
        out["verdict"] = "no clear difference"
    return out


def run(db: Database, rc, store: bool = False) -> Dict[str, Any]:
    df = dataset(db)
    rows = [compare(df, h, rc.implied_test_min_sessions, rc.implied_test_min_rows) for h in DAY_HORIZONS]
    prim = next(r for r in rows if r["horizon"] == PRIMARY)
    pend = db.conn.execute("SELECT COUNT(*) FROM prediction_journal j JOIN option_surface_daily s ON s.session_date=j.session_date "
                           "AND s.ticker=j.ticker AND s.slot='entry' WHERE j.role='horizon' AND j.kind='premarket' AND j.horizon=? "
                           "AND NOT EXISTS (SELECT 1 FROM prediction_outcomes o WHERE o.prediction_id=j.prediction_id)", (PRIMARY,)).fetchone()[0]
    res = {"kind": "implied_move_test", "primary": PRIMARY, "verdict": prim["verdict"], "rows": rows,
           "waiting_to_mature": int(pend), "created_at": utcnow().isoformat(),
           "rule": "Verdict on the 5-session horizon: Brier score per day, block bootstrap over days, 95% interval entirely above "
                   "zero (model better) or below (options better). Other horizons are reported, not judged.",
           "caveats": ["Option data is collected about 15 minutes after the open, after the model's forecast, which favours the options.",
                       "Implied volatility comes from Alpaca's indicative (delayed) feed.",
                       "Only Top 50 names are compared, because only they have collected option data every day."]}
    if store and len(df):
        dates = sorted(df["session_date"].unique())
        res["run_id"] = f"imp-{utcnow().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
        db.conn.execute("INSERT INTO source_attribution_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (res["run_id"], utcnow().isoformat(), "implied_move_test", json.dumps([dates[0], dates[-1]]),
                         hashlib.sha1(json.dumps([rc.implied_test_min_sessions, rc.implied_test_min_rows]).encode()).hexdigest()[:16],
                         hashlib.sha1(",".join(sorted(df["prediction_id"])).encode()).hexdigest()[:16], "horizon models",
                         int(len(df)), len(dates), json.dumps(res, default=str), 0))
    return res


def plain(res: Dict[str, Any]) -> str:
    p = next(r for r in res["rows"] if r["horizon"] == res["primary"])
    if p["verdict"] == "collecting data":
        return (f"Collecting data: {p['with_option_data']} matured 5-session forecasts with option prices over {p['sessions']} sessions "
                f"(needs {p['needed_rows']} over {p['needed_sessions']}); {res['waiting_to_mature']} more are waiting for their week to end.")
    return (f"{p['verdict'].capitalize()}: Brier {p['brier_model']} for the model against {p['brier_options']} for option prices "
            f"(lower is better) on {p['with_option_data']} forecasts over {p['sessions']} sessions; ranking AUC {p['auc_model']} vs {p['auc_options']}.")
