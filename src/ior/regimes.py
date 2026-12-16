"""Market regime labels from SPY data known at the cutoff. Fixed thresholds, set before any result was seen, so the
labels cannot be tuned to make a model look good in hindsight."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .stats import block_bootstrap_mean

TREND = 0.02          # SPY 20-day return beyond +/-2% is a trend
VOL_LOW, VOL_HIGH = 0.12, 0.20     # SPY 20-day realized volatility, annualized


def label(ret20: Optional[float], rv20: Optional[float]) -> str:
    if ret20 is None or rv20 is None or not (np.isfinite(ret20) and np.isfinite(rv20)):
        return "unknown"
    trend = "rising" if ret20 > TREND else "falling" if ret20 < -TREND else "sideways"
    vol = "high vol" if rv20 > VOL_HIGH else "low vol" if rv20 < VOL_LOW else "normal vol"
    return f"{trend}, {vol}"


def by_day(data: pd.DataFrame) -> Dict[Any, str]:
    if not {"mkt_ret20", "mkt_rv20"} <= set(data.columns):
        return {}
    g = data.groupby("date")[["mkt_ret20", "mkt_rv20"]].first()
    return {d: label(r["mkt_ret20"], r["mkt_rv20"]) for d, r in g.iterrows()}


def breakdown(daily_loss: Dict[Any, float], regime: Dict[Any, str], baseline: Optional[Dict[Any, float]] = None,
              min_days: int = 20) -> Dict[str, Dict[str, Any]]:
    """Out-of-sample log loss per regime against a baseline's loss on the same days. skill > 0 is better.

    Pass `baseline` (the usual mix of outcomes, estimated on earlier days) wherever possible. Without it the bar is an
    equal three-way guess, which a model can beat just by knowing that quiet days are common."""
    ln3, groups = float(np.log(3)), {}
    for d in sorted(daily_loss):
        groups.setdefault(regime.get(d, "unknown"), []).append((baseline[d] if baseline else ln3) - daily_loss[d])
    out = {}
    for k, v in groups.items():
        b = block_bootstrap_mean(v, 1000)
        out[k] = {"days": len(v), "skill": b["mean"], "ci95": [b["lo"], b["hi"]],
                  "status": "too few days" if len(v) < min_days else "better than baseline" if b["lo"] > 0
                  else "worse than baseline" if b["hi"] < 0 else "no clear skill"}
    return out
