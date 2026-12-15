"""Statistics used by validation, attribution and promotion: day-level block bootstrap, Holm correction,
Wilson intervals, calibration error. Resampling is over trading days, not rows, because rows on the same day
share market-wide shocks and are not independent."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def block_bootstrap_mean(x: Sequence[float], n_boot: int = 2000, block: int = 5, seed: int = 0,
                         alpha: float = 0.05) -> Dict[str, float]:
    """Moving-block bootstrap of the mean of a day-ordered series. Returns mean, CI and one-sided p-values."""
    a = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    n = len(a)
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_gt0": float("nan"),
                "p_lt0": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    b = max(1, min(block, n))
    starts_max = n - b + 1
    k = int(np.ceil(n / b))
    means = np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, starts_max, size=k)
        idx = (st[:, None] + np.arange(b)[None, :]).ravel()[:n]
        means[i] = a[idx].mean()
    m = float(a.mean())
    centered = means - means.mean()                 # null distribution centred at zero
    return {"mean": m, "lo": float(np.quantile(means, alpha / 2)), "hi": float(np.quantile(means, 1 - alpha / 2)),
            "p_gt0": float((centered >= m).mean()) if n > 1 else 1.0,
            "p_lt0": float((centered <= m).mean()) if n > 1 else 1.0, "n": n}


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values (family-wise error control across sources)."""
    items = sorted(((p if np.isfinite(p) else 1.0, k) for k, p in pvals.items()))
    m = len(items)
    out, running = {}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return None, None
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Top-label ECE for multi-class probabilities."""
    if len(y) == 0:
        return float("nan")
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def per_day_log_loss(p: np.ndarray, y: np.ndarray, days: Sequence) -> Dict[object, float]:
    ll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))
    out: Dict[object, List[float]] = {}
    for d, v in zip(days, ll):
        out.setdefault(d, []).append(float(v))
    return {d: float(np.mean(v)) for d, v in sorted(out.items())}
