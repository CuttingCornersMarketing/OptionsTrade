"""Forward performance metrics from the journal and matured outcomes.

Every number comes with its sample size. Pending and missing outcomes are reported separately and are never
treated as wins or dropped quietly. Probability quality uses proper scoring rules (log loss, Brier), which cannot be
improved by abstaining, and is compared with simple baselines on the same predictions. One horizon per report:
metrics are never pooled across different prediction horizons.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .labels import CLASSES, DOWN, RANGE, UP
from .stats import block_bootstrap_mean, expected_calibration_error, wilson

LN3 = float(np.log(3))


def _rate(k: int, n: int) -> Dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": (k / n) if n else None, "ci95": [lo, hi]}


def summarize(df: pd.DataFrame, top_ks=(5, 10, 25, 50)) -> Dict[str, Any]:
    """df: outcomes.joined() rows for ONE role and ONE horizon."""
    out: Dict[str, Any] = {"n_predictions": int(len(df))}
    if df.empty:
        return out
    horizons = sorted(df["horizon"].unique())
    if len(horizons) > 1:
        raise ValueError(f"refusing to pool horizons {horizons}; summarize one horizon at a time")
    out["horizon"] = horizons[0]
    st = df["outcome_status"].fillna("pending")
    out["outcomes"] = {"matured": int((st == "matured").sum()), "missing": int((st == "missing").sum()),
                       "pending": int((st == "pending").sum())}
    out["sessions"] = int(df["session_date"].nunique())
    out["classification_counts"] = {k: int((df["classification"] == k).sum()) for k in ("CALL", "PUT", "NO TRADE")}
    m = df[st == "matured"].copy()
    out["n_matured_sessions"] = int(m["session_date"].nunique()) if len(m) else 0
    if m.empty:
        return out
    lab = m["label"]
    out["label_mix"] = {c: int((lab == c).sum()) for c in CLASSES}
    calls, puts = m[m["classification"] == "CALL"], m[m["classification"] == "PUT"]
    out["call_precision"] = _rate(int((calls["label"] == UP).sum()), len(calls))
    out["put_precision"] = _rate(int((puts["label"] == DOWN).sum()), len(puts))
    sig = m[m["classification"].isin(["CALL", "PUT"])]
    out["directional_accuracy"] = _rate(int(sig["direction_hit"].fillna(0).sum()), len(sig))
    wrong = int(((sig["classification"] == "CALL") & (sig["label"] == DOWN)).sum()
                + ((sig["classification"] == "PUT") & (sig["label"] == UP)).sum())
    out["wrong_way_rate"] = _rate(wrong, len(sig))
    out["coverage"] = _rate(len(sig), len(m))
    nt = m[m["classification"] == "NO TRADE"]
    out["no_trade"] = {"abstained_on_range": _rate(int((nt["label"] == RANGE).sum()), len(nt)),
                       "base_range_rate": _rate(int((lab == RANGE).sum()), len(m)),
                       "missed_moves": int(nt["label"].isin([UP, DOWN]).sum())}
    # Confusion: classification x realised label
    out["confusion"] = {c: {l: int(((m["classification"] == c) & (lab == l)).sum()) for l in CLASSES}
                        for c in ("CALL", "PUT", "NO TRADE")}
    # Probability quality vs baselines, on all matured predictions
    P = m[["p_up", "p_down", "p_range"]].to_numpy(dtype=float)
    P = P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
    y = lab.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    ll_rows = -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))
    freq = np.bincount(y, minlength=3) / len(y)
    clim_rows = -np.log(np.clip(freq[y], 1e-12, 1))
    oh = np.eye(3)[y]
    out["probability"] = {
        "log_loss": float(ll_rows.mean()), "brier": float(np.mean(np.sum((P - oh) ** 2, axis=1))),
        "baseline_uniform_log_loss": LN3,
        "baseline_climatology_log_loss": float(clim_rows.mean()),
        "climatology_note": "label frequencies of these same outcomes (in-sample, so it flatters the baseline)",
        "ece": expected_calibration_error(P, y),
    }
    daily = (pd.DataFrame({"d": m["session_date"].to_numpy(), "v": ll_rows - LN3}).groupby("d")["v"].mean())
    out["probability"]["vs_uniform_daily_bootstrap"] = block_bootstrap_mean(daily.to_numpy(), n_boot=1000)
    from .regimes import breakdown
    reg = {d: json.loads(a or "{}").get("market_regime", "unknown") for d, a in zip(m["session_date"], m["assumptions"])} \
        if "assumptions" in m else {}
    out["by_regime"] = breakdown((daily + LN3).to_dict(), reg)
    # Calibration table for the directional probabilities
    bins = [0, .3, .4, .5, .6, 1.0]
    cal = []
    for col, cls in (("p_up", UP), ("p_down", DOWN)):
        cut = pd.cut(m[col], bins, include_lowest=True)
        for b, g in m.groupby(cut, observed=True):
            cal.append({"prob": col, "bin": str(b), "n": int(len(g)), "mean_p": float(g[col].mean()),
                        "observed": float((g["label"] == cls).mean())})
    out["calibration"] = cal
    # Magnitude
    me = m["magnitude_error"].dropna()
    out["magnitude_mae_pct"] = float(me.mean()) if len(me) else None
    # Ranking quality: does a better volatility rank mean bigger, labelled moves?
    rk = []
    for k in top_ks:
        g = m[m["vol_rank"] <= k]
        s = g[g["classification"].isin(["CALL", "PUT"])]
        rk.append({"top": k, "n": int(len(g)), "labelled_move_rate": _rate(int(g["label"].isin([UP, DOWN]).sum()), len(g)),
                   "mean_abs_move_pct": float(g["oc_ret"].abs().mean() * 100) if len(g) else None,
                   "directional_accuracy": _rate(int(s["direction_hit"].fillna(0).sum()), len(s))})
    out["ranking"] = rk
    out["by_data_quality"] = {str(q): _rate(int(g["direction_hit"].fillna(0).sum()), int(g["classification"].isin(["CALL", "PUT"]).sum()))
                              for q, g in m.groupby(m["data_quality"].fillna("unknown"))}
    out["by_model_version"] = {v: {"n": int(len(g)), "log_loss": float((-np.log(np.clip(
        g[["p_up", "p_down", "p_range"]].to_numpy(dtype=float)[np.arange(len(g)), g["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()],
        1e-12, 1))).mean())} for v, g in m.groupby("model_version")}
    causes: Dict[str, int] = {}
    for c in m["likely_causes"].dropna():
        for t in (json.loads(c) if isinstance(c, str) else []):
            causes[t] = causes.get(t, 0) + 1
    out["likely_causes"] = dict(sorted(causes.items(), key=lambda kv: -kv[1]))
    opt = df["option_status"].fillna("pending").value_counts().to_dict()
    out["options_outcomes"] = {k: int(v) for k, v in opt.items()}
    return out


def compare_roles(df: pd.DataFrame, champion: str, challenger: str) -> Dict[str, Any]:
    """Champion vs one challenger on the SAME matured names and sessions (shadow comparison)."""
    m = df[df["outcome_status"] == "matured"]
    a = m[(m["role"] == "champion") & (m["model_version"] == champion)]
    b = m[(m["role"] == "challenger") & (m["model_version"] == challenger)]
    k = ["session_date", "ticker"]
    j = a.merge(b, on=k, suffixes=("_a", "_b"))
    if j.empty:
        return {"n": 0, "sessions": 0}
    y = j["label_a"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()

    def ll(sfx):
        P = j[[f"p_up{sfx}", f"p_down{sfx}", f"p_range{sfx}"]].to_numpy(dtype=float)
        return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))

    diff = pd.DataFrame({"d": j["session_date"], "v": ll("_b") - ll("_a")}).groupby("d")["v"].mean()
    return {"n": int(len(j)), "sessions": int(j["session_date"].nunique()),
            "logloss_champion": float(ll("_a").mean()), "logloss_challenger": float(ll("_b").mean()),
            "diff_daily": block_bootstrap_mean(diff.to_numpy(), n_boot=1000)}
