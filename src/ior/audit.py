"""Prediction auditor: looks for recurring problems in matured predictions and says what kind of problem each is.

It separates missing or bad data from model weakness and from ordinary uncertainty, states how much evidence there is,
and proposes an experiment. It never changes code, models or thresholds: fixes go through tests and promotion rules.
A single wrong forecast is not treated as a mistake; findings about the model need at least `MIN_SESSIONS` sessions,
because names on the same day move together."""
from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .db import Database
from .labels import CLASSES
from .outcomes import joined
from .stats import block_bootstrap_mean

MIN_SESSIONS = 10


def _finding(category: str, issue: str, evidence: str, n: int, sessions: int, experiment: str, enough: bool) -> Dict[str, Any]:
    return {"category": category, "issue": issue, "evidence": evidence, "predictions": n, "sessions": sessions,
            "status": "supported" if enough else "too early to tell", "next step": experiment}


def audit(db: Database) -> List[Dict[str, Any]]:
    df = joined(db, "champion")
    out: List[Dict[str, Any]] = []
    done = df[df["outcome_status"].isin(["matured", "missing"])]
    if done.empty:
        return out
    tags = done["likely_causes"].map(lambda x: set(json.loads(x or "[]")))
    for tag, issue, step in (
            ("outcome_data_missing", "Outcome bars were missing", "Check the data feed for these names and sessions"),
            ("degraded_input_data", "Inputs were stale or incomplete when the forecast was made", "Compare results with and without degraded rows"),
            ("features_not_recorded", "Inputs were not saved with the forecast", "Check why the report was rebuilt after a restart")):
        m = tags.map(lambda s: tag in s)
        if m.any():
            out.append(_finding("data quality", issue, f"{m.mean():.0%} of scored predictions", int(m.sum()),
                                int(done.loc[m, "session_date"].nunique()), step, True))
    ok = done[done["outcome_status"] == "matured"]
    if ok.empty:
        return out
    days = int(ok["session_date"].nunique())
    enough = days >= MIN_SESSIONS
    p = ok[["p_up", "p_down", "p_range"]].to_numpy(dtype=float)
    y = ok["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    loss = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)) - np.log(3)
    b = block_bootstrap_mean(pd.Series(loss, index=ok.index).groupby(ok["session_date"]).mean().to_numpy(), 1000)
    if b["mean"] > 0:
        out.append(_finding("model weakness" if enough and b["lo"] > 0 else "statistical uncertainty",
                            "Probabilities are no better than guessing",
                            f"log loss {b['mean']:+.4f} vs a uniform guess (95% CI {b['lo']:+.4f} to {b['hi']:+.4f})",
                            len(ok), days, "Compare challengers on the same sessions", enough and b["lo"] > 0))
    sig = ok[ok["classification"].isin(["CALL", "PUT"])]
    if sig.empty:
        out.append(_finding("model weakness" if enough else "statistical uncertainty", "No CALL or PUT was issued",
                            f"highest directional probability {p[:, :2].max():.2f}", len(ok), days,
                            "Look for inputs that separate up from down days; do not lower the threshold to force signals", enough))
    else:
        conf = float(np.maximum(sig["p_up"], sig["p_down"]).mean())
        dd = (sig["direction_hit"].astype(float) - np.maximum(sig["p_up"], sig["p_down"])).groupby(sig["session_date"]).mean()
        g = block_bootstrap_mean(dd.to_numpy(), 1000)
        s_ok = len(dd) >= MIN_SESSIONS
        if g["mean"] < 0:
            out.append(_finding("model weakness" if s_ok and g["hi"] < 0 else "statistical uncertainty", "Signals are overconfident",
                                f"right {sig['direction_hit'].mean():.0%} of the time, forecast {conf:.0%}", len(sig), len(dd),
                                "Recalibrate in a challenger", s_ok and g["hi"] < 0))
        wrong = sig[sig["direction_hit"] == 0]
        wt = wrong["likely_causes"].map(lambda x: set(json.loads(x or "[]")))
        for tag, issue, step in (("gap_reversed_intraday", "The overnight gap reversed after the open", "Test a gap-reversal feature through source attribution"),
                                 ("move_too_small_or_choppy", "The stock moved too little", "Test an expected-move filter in a challenger")):
            k = int(wt.map(lambda s: tag in s).sum())
            if k:
                nd = int(wrong.loc[wt.map(lambda s: tag in s), "session_date"].nunique())
                out.append(_finding("incorrect assumption", issue, f"{k} of {len(wrong)} wrong signals", k, nd, step, nd >= MIN_SESSIONS))
    veto = ok[(ok["classification"] == "NO TRADE") & ok["direction_signal"].isin(["CALL", "PUT"])]
    if len(veto):
        hit = np.where(veto["direction_signal"] == "CALL", veto["label"] == "UP", veto["label"] == "DOWN").mean()
        out.append(_finding("statistical uncertainty", "Signals blocked by data or liquidity checks",
                            f"{hit:.0%} would have been right about direction", len(veto), int(veto["session_date"].nunique()),
                            "Review the checks only if this stays well above the published hit rate", False))
    return out
