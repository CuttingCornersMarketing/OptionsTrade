"""News: dedupe syndicated stories, score, point-in-time filter, per-stock summaries."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

from .data.base import NewsItem
from .provenance import SourceStatus

POS = {
    "beats": 1.0, "beat": 1.0, "raises": 0.8, "raised": 0.8, "upgrade": 0.9, "upgrades": 0.9, "wins": 0.6,
    "buyback": 0.6, "record": 0.4, "approval": 0.8, "approved": 0.8, "surges": 0.5, "lifts": 0.5, "strong": 0.3,
}
NEG = {
    "misses": -1.0, "miss": -1.0, "cuts": -0.8, "downgrade": -0.9, "downgrades": -0.9, "probe": -0.7,
    "investigation": -0.7, "lawsuit": -0.6, "offering": -0.6, "recall": -0.7, "weaker": -0.4, "shrink": -0.3,
    "delay": -0.5, "halts": -0.6, "plunges": -0.5, "guidance cut": -0.9,
}
KIND_WEIGHT = {"earnings": 1.0, "analyst": 0.8, "sec_filing": 0.6, "company": 0.7, "sector": 0.4, "macro": 0.3}
_TOK = re.compile(r"[a-z0-9$]+")


def _tokens(s: str) -> set:
    return set(_TOK.findall(s.lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / max(1, len(ta | tb))


def dedupe(items: List[NewsItem], threshold: float = 0.8, window: timedelta = timedelta(hours=48)) -> List[NewsItem]:
    """Collapse syndicated copies: the earliest-published item is kept as the original; copies are recorded
    in `duplicates` with their source and link."""
    out: List[NewsItem] = []
    start = 0
    for it in sorted(items, key=lambda x: (x.published_at, x.received_at)):
        while start < len(out) and it.published_at - out[start].published_at > window:
            start += 1
        match = None
        syms = set(it.symbols)
        for o in out[start:]:
            if syms & set(o.symbols) and jaccard(it.headline, o.headline) >= threshold:
                match = o
                break
        if match is None:
            out.append(it)
        else:
            match.duplicates.append({"source": it.source, "url": it.url, "published_at": it.published_at.isoformat()})
    return out


def point_in_time(items: List[NewsItem], cutoff: datetime) -> List[NewsItem]:
    """Only items this system had RECEIVED by the cutoff. Later edits to an article are ignored: a snapshot
    keeps the content as first received (`updated_at` after cutoff does not change what we use)."""
    return [it for it in items if it.received_at <= cutoff and it.published_at <= cutoff]


def direction(headline: str) -> float:
    h = headline.lower()
    score = 0.0
    for w, v in {**POS, **NEG}.items():
        if (" " in w and w in h) or (w in _tokens(h)):
            score += v
    return max(-1.0, min(1.0, score))


@dataclass
class ScoredNews:
    item: NewsItem
    recency: float
    relevance: float
    novelty: float
    direction: float
    impact: float      # signed: direction * recency * relevance * novelty * kind weight


def score_items(items: List[NewsItem], symbol: str, now: datetime, history: Optional[List[NewsItem]] = None,
                half_life_hours: float = 12.0) -> List[ScoredNews]:
    history = history or []
    out = []
    for it in items:
        age_h = max(0.0, (now - it.published_at).total_seconds() / 3600)
        rec = 0.5 ** (age_h / half_life_hours)
        rel = 1.0 if symbol in it.symbols[:1] else (0.6 if symbol in it.symbols else 0.3)
        if symbol.lower() in _tokens(it.headline):
            rel = min(1.0, rel + 0.2)
        prior = [h for h in history if h.published_at < it.published_at - timedelta(hours=1)]
        nov = 1.0 - max([jaccard(it.headline, h.headline) for h in prior], default=0.0)
        d = direction(it.headline)
        out.append(ScoredNews(it, rec, rel, nov, d, d * rec * rel * nov * KIND_WEIGHT.get(it.kind, 0.5)))
    return sorted(out, key=lambda s: -abs(s.impact))


def news_features(scored: List[ScoredNews]) -> Dict[str, float]:
    return {
        "news_score": float(sum(s.impact for s in scored)),
        "news_abs": float(sum(abs(s.impact) for s in scored)),
        "news_count": float(len(scored)),
    }


def summarize(scored: List[ScoredNews], forecast_dir: int, feed_status: SourceStatus,
              scheduled: List[str]) -> Dict[str, object]:
    """forecast_dir: +1 up, -1 down, 0 none. Explicitly distinguishes 'no material news' from 'feed unavailable'."""
    if feed_status == SourceStatus.UNAVAILABLE:
        status = "news feed unavailable"
    elif not [s for s in scored if abs(s.impact) >= 0.05]:
        status = "no material news found"
    else:
        status = "material news found"

    def link(s: ScoredNews) -> Dict[str, object]:
        return {
            "headline": s.item.headline.strip(), "source": s.item.source, "url": s.item.url,
            "published_at": s.item.published_at.isoformat(), "first_received_at": s.item.received_at.isoformat(),
            "impact": round(s.impact, 3), "kind": s.item.kind, "syndicated_copies": len(s.item.duplicates),
        }

    sup = [link(s) for s in scored if forecast_dir and s.direction * forecast_dir > 0 and abs(s.impact) >= 0.05]
    con = [link(s) for s in scored if forecast_dir and s.direction * forecast_dir < 0 and abs(s.impact) >= 0.05]
    neu = [link(s) for s in scored if not forecast_dir or s.direction == 0]
    return {"status": status, "supporting": sup[:5], "contradicting": con[:5], "other": neu[:5],
            "scheduled_events": scheduled}
