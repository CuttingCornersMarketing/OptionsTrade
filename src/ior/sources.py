"""Research sources: groups of features that carry one kind of information.

Sources are judged as a whole (leave-one-source-out), so correlated indicators inside one source cannot make it
look useful by duplicating each other, and a new indicator earns influence only by improving out-of-sample
forecasts of its source. Strategy modules are separate sources.
"""
from __future__ import annotations

from typing import Dict, List

from .features import FEATURE_GROUPS, STRATEGY_FEATURES
from .technical import CANDIDATE_LABELS, CANDIDATES

BASE_SOURCES: Dict[str, List[str]] = {
    "momentum": ["ret_1d", "ret_5d", "ret_20d", "dist_hi20", "dist_lo20"],
    "volatility": ["rv20", "atr14_pct"],
    "gap_premarket": ["gap_pct", "gap_z", "pm_vol_ratio", "gap_x_gapbeta", "gap_beta_est"],
    "volume": ["vol_ratio"],
    "earnings_calendar": ["earn_today", "earn_prev_amc"],
    "market_context": ["mkt_gap", "mkt_ret5"],
    "forex": list(FEATURE_GROUPS["fx"]),
    "news": list(FEATURE_GROUPS["news"]),
}

SOURCE_LABELS = {
    "momentum": "Price momentum", "volatility": "Volatility", "gap_premarket": "Gap and premarket activity",
    "volume": "Volume", "earnings_calendar": "Earnings calendar", "market_context": "Market context (SPY)",
    "forex": "Forex", "news": "News",
}


def all_sources() -> Dict[str, List[str]]:
    out = {k: list(v) for k, v in BASE_SOURCES.items()}
    for name, cols in STRATEGY_FEATURES.items():
        out[f"strategy:{name}"] = list(cols)
    out.update({k: list(v) for k, v in CANDIDATES.items()})
    return out


def sources_for(features: List[str]) -> Dict[str, List[str]]:
    """Sources restricted to the given feature list; features not in any source go to 'other'."""
    fs = set(features)
    out = {k: [c for c in v if c in fs] for k, v in all_sources().items()}
    out = {k: v for k, v in out.items() if v}
    covered = {c for v in out.values() for c in v}
    other = [f for f in features if f not in covered]
    if other:
        out["other"] = other
    return out


def label(source: str) -> str:
    if source.startswith("strategy:"):
        return "Strategy: " + source.split(":", 1)[1]
    return SOURCE_LABELS.get(source) or CANDIDATE_LABELS.get(source, source)


def drop_sources(features: List[str], drop: List[str]) -> List[str]:
    gone = {c for s in drop for c in all_sources().get(s, [])}
    return [f for f in features if f not in gone]
