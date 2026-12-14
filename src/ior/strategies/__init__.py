"""Strategy registry and point-in-time evaluation helpers."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import StrategiesConfig
from .base import Strategy, StrategyUnavailable
from .ema import EmaStack, Tema
from .fractals import Fractals
from .fvg import FairValueGap, InverseFairValueGap
from .ict import IctSweepMss
from .order_flow import OrderFlow

REGISTRY = {
    "ict": IctSweepMss,
    "order_flow": OrderFlow,
    "fvg": FairValueGap,
    "ifvg": InverseFairValueGap,
    "ema_stack": EmaStack,
    "tema": Tema,
    "fractals": Fractals,
}


def build(cfg: StrategiesConfig, only: Optional[List[str]] = None, exclude: Optional[List[str]] = None) -> Dict[str, Strategy]:
    out = {}
    for name, cls in REGISTRY.items():
        t = getattr(cfg, name)
        if not t.enabled:
            continue
        if only is not None and name not in only:
            continue
        if exclude and name in exclude:
            continue
        out[name] = cls(True, **t.params)
    return out


def run_all(strats: Dict[str, Strategy], bars: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    res = {}
    for name, s in strats.items():
        try:
            res[name] = s.run(bars)
        except StrategyUnavailable:
            continue
    return res


def state_at(out: pd.DataFrame, cutoff: datetime, max_age_bars: int = 3) -> Dict[str, object]:
    """Latest state knowable at `cutoff`. Event-type signals (fvg/ifvg) only count if recent."""
    ok = out[out["knowable_at"].notna() & (out["knowable_at"] <= pd.Timestamp(cutoff))]
    if ok.empty:
        return {"signal": 0, "strength": 0.0, "event": "", "anchor": -1, "bar": -1}
    last = ok.iloc[-1]
    return {"signal": int(last["signal"]), "strength": float(last["strength"]), "event": str(last["event"]),
            "anchor": int(last["anchor"]), "bar": int(ok.index[-1])}


def overlap_clusters(states: Dict[str, Dict[str, object]], window: int = 2) -> List[List[str]]:
    """Group firing strategies whose triggering price action (anchor bar) is within `window` bars and
    who agree in direction: they are reacting to the same move and count as one piece of evidence."""
    firing = sorted([(n, s) for n, s in states.items() if s["signal"] != 0], key=lambda x: x[1]["anchor"])
    clusters: List[List[str]] = []
    used = set()
    for i, (n, s) in enumerate(firing):
        if n in used:
            continue
        cl = [n]
        used.add(n)
        for m, t in firing[i + 1:]:
            if m not in used and t["signal"] == s["signal"] and abs(int(t["anchor"]) - int(s["anchor"])) <= window:
                cl.append(m)
                used.add(m)
        clusters.append(cl)
    return clusters


def event_features(out: pd.DataFrame, lookback_bars: int) -> pd.Series:
    """For event-style strategies: signal decays to 0 after `lookback_bars` bars."""
    s = out["signal"].replace(0, np.nan).ffill(limit=lookback_bars).fillna(0)
    return s.astype(int)


__all__ = ["REGISTRY", "build", "run_all", "state_at", "overlap_clusters", "StrategyUnavailable"]
