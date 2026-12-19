"""Champion / challenger promotion with predeclared rules (config: research.*).

A retrain never replaces the published model directly. It registers challengers, which run in shadow (their
predictions are journaled but not published). At the next retrain, last week's challengers are compared with the
champion on the newest locked holdout sessions, which no model was fitted, calibrated or tuned on, using the same
rows, timestamps and labels. A challenger is promoted only if every rule passes; each decision is stored in
model_events with the numbers it used. Rollback re-promotes the previous champion; nothing is deleted.
"""
from __future__ import annotations

import json
from datetime import date
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .labels import CLASSES
from .model import FittedModel, decide, encode
from .stats import block_bootstrap_mean, expected_calibration_error, per_day_log_loss

LN3 = float(np.log(3))


def holdout_scores(m: FittedModel, ho: pd.DataFrame) -> Dict[str, Any]:
    y = encode(ho["label"])
    p = m.predict_proba(ho)
    daily = per_day_log_loss(p, y, ho["date"].to_numpy())
    sig = decide(p, m.min_prob, m.min_margin) != "NO TRADE"
    return {"daily": daily, "log_loss": float(np.mean(list(daily.values()))) if daily else float("nan"),
            "ece": expected_calibration_error(p, y), "coverage": float(sig.mean()) if len(sig) else 0.0,
            "rows": int(len(ho)), "days": len(daily)}


def _data_end(m: FittedModel) -> str:
    return str(m.metrics.get("data_end") or m.metrics.get("val_end") or m.train_end)


def decide_promotion(champion: Optional[FittedModel], challengers: List[FittedModel], holdout: pd.DataFrame,
                     rc, session_date: date, shadow: Optional[Dict[str, Dict[str, Any]]] = None,
                     manual: Optional[Dict[str, Dict[str, Any]]] = None, oc=None) -> List[Dict[str, Any]]:
    """Return one decision per challenger: {"version", "promote": bool, "rules": {...}, "metrics": {...}}.
    At most one challenger is promoted (the best holdout log loss among those that pass)."""
    ho = holdout.dropna(subset=["label"])
    ho = ho[ho["label"].isin(CLASSES)]
    shadow = shadow or {}
    out = []
    champ_s = holdout_scores(champion, ho) if champion is not None and len(ho) else None
    for ch in challengers:
        s = holdout_scores(ch, ho) if len(ho) else None
        rules: Dict[str, Any] = {}
        metrics: Dict[str, Any] = {"challenger": {k: v for k, v in (s or {}).items() if k != "daily"}}
        rules["enough_holdout"] = bool(s and s["days"] >= rc.min_holdout_days and s["rows"] >= rc.min_holdout_rows)
        if champion is None:
            rules["beats_uniform"] = bool(s and s["log_loss"] < LN3)
            promote = rules["enough_holdout"] and rules["beats_uniform"]
            out.append({"version": ch.version, "promote": promote, "rules": rules, "metrics": metrics,
                        "basis": "no champion: challenger must beat a uniform forecast on the holdout"})
            continue
        metrics["champion"] = {k: v for k, v in champ_s.items() if k != "daily"}
        common = sorted(set(s["daily"]) & set(champ_s["daily"])) if s else []
        diff = [s["daily"][d] - champ_s["daily"][d] for d in common]
        # Several challengers get several chances to look better by luck: widen the interval to compensate (Bonferroni).
        b = block_bootstrap_mean(diff, rc.attribution_bootstrap, rc.attribution_block_days, alpha=0.05 / len(challengers))
        metrics["challengers_compared"] = len(challengers)
        metrics["logloss_diff_daily"] = b
        age = (session_date - date.fromisoformat(_data_end(champion)[:10])).days
        metrics["champion_age_days"] = age
        stale = age > rc.max_champion_age_days
        rules["significantly_better"] = bool(b["n"] and b["hi"] < -rc.promotion_margin)
        rules["noninferior_and_champion_stale"] = bool(stale and b["n"] and b["hi"] < rc.noninferiority_margin)
        rules["calibration_ok"] = bool(s["ece"] <= champ_s["ece"] + rc.max_ece_increase)
        rules["coverage_ok"] = bool(champ_s["coverage"] == 0 or s["coverage"] >= rc.min_coverage_ratio * champ_s["coverage"])
        sh = shadow.get(ch.version, {})
        metrics["shadow"] = sh
        if rc.require_shadow_sessions > 0:
            rules["shadow_sessions_ok"] = bool(sh.get("sessions", 0) >= rc.require_shadow_sessions)
            d = (sh.get("diff_daily") or {}).get("mean")
            rules["shadow_not_worse"] = bool(d is not None and np.isfinite(d) and d <= rc.shadow_max_logloss_increase)
        # On-demand research is a second population. It can only block a promotion, never cause one, and only once
        # enough of it has matured: a challenger that is better on the Top 50 but clearly worse there is not promoted.
        mc = (manual or {}).get(ch.version) or {}
        metrics["manual"] = mc
        if oc is not None and mc.get("n", 0) >= oc.min_manual_for_promotion:
            d = (mc.get("diff_daily") or {}).get("mean")
            rules["manual_not_worse"] = bool(d is not None and np.isfinite(d) and d <= oc.manual_max_logloss_increase)
        promote = (rules["enough_holdout"] and (rules["significantly_better"] or rules["noninferior_and_champion_stale"])
                   and rules["calibration_ok"] and rules["coverage_ok"]
                   and rules.get("shadow_sessions_ok", True) and rules.get("shadow_not_worse", True)
                   and rules.get("manual_not_worse", True))
        out.append({"version": ch.version, "promote": bool(promote), "rules": rules, "metrics": metrics,
                    "basis": "holdout log loss vs champion on identical rows (block bootstrap over days)"})
    winners = [d for d in out if d["promote"]]
    if len(winners) > 1:
        best = min(winners, key=lambda d: d["metrics"]["challenger"]["log_loss"])
        for d in winners:
            if d is not best:
                d["promote"] = False
                d["rules"]["best_of_passing"] = False
    return out


def rollback_due(db, champion_version: str, rc) -> Optional[Dict[str, Any]]:
    """Prospective check of the published champion: roll back if its matured log loss over the last
    rollback_min_sessions sessions is worse than a uniform forecast by more than rollback_margin."""
    from .outcomes import joined
    df = joined(db, "champion")
    df = df[(df["outcome_status"] == "matured") & (df["model_version"] == champion_version)]
    if df["session_date"].nunique() < rc.rollback_min_sessions:
        return None
    last = sorted(df["session_date"].unique())[-rc.rollback_min_sessions:]
    g = df[df["session_date"].isin(last)]
    P = g[["p_up", "p_down", "p_range"]].to_numpy(dtype=float)
    y = g["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    ll = float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())
    if ll > LN3 + rc.rollback_margin:
        return {"log_loss": ll, "uniform": LN3, "sessions": len(last), "rows": int(len(g))}
    return None
