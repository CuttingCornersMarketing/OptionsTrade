"""Three-class direction model: multinomial logistic baseline + gradient-boosted trees, temperature-calibrated.

Classes are fixed to [UP, DOWN, RANGE]. Thresholds for CALL/PUT are tuned on a validation window
that comes strictly after the training window; the test window is never seen during fitting/tuning.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .labels import CLASSES, DOWN, RANGE, UP
from .sources import sources_for


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    oh = np.eye(p.shape[1])[y]
    return float(np.mean(np.sum((p - oh) ** 2, axis=1)))


class SourceWeightedEstimator:
    """Ensemble in which each research source is seen by a share of the members equal to its weight.

    Tree models have no feature weights, and rescaling logistic inputs is undone by larger coefficients, so influence
    is applied through membership: a source with weight 0.3 is an input to 30% of the members. The others are fitted
    without it, and predictions are averaged. Weight 0 removes the source; any positive weight keeps at least one
    member, so its contribution can still be measured on later predictions."""

    def __init__(self, members: List[Tuple[List[int], object]], membership: Dict[str, int]):
        self.members = members              # (column indexes, fitted estimator)
        self.membership = membership        # source -> number of members using it

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.mean([e.predict_proba(X[:, cols]) for cols, e in self.members], axis=0)


def assign_members(sources: Dict[str, List[str]], weights: Dict[str, float], n_members: int,
                   seed: int = 0) -> List[List[str]]:
    """Which sources each ensemble member may use. Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    members: List[List[str]] = [[] for _ in range(n_members)]
    for s in sorted(sources):
        w = float(np.clip(weights.get(s, 1.0), 0.0, 1.0))
        if w <= 0:
            continue
        for i in rng.permutation(n_members)[:max(1, int(round(w * n_members)))]:
            members[i].append(s)
    used = [s for s in sorted(sources) if weights.get(s, 1.0) > 0]
    if not used:
        raise ValueError("every source has zero weight")
    top = max(used, key=lambda s: weights.get(s, 1.0))
    return [m or [top] for m in members]


@dataclass
class FittedModel:
    kind: str
    features: List[str]
    medians: Dict[str, float]
    scaler: Optional[StandardScaler]
    est: object
    temperature: float = 1.0
    min_prob: float = 0.45
    min_margin: float = 0.10
    class_oc_mean: Dict[str, float] = field(default_factory=dict)   # mean open->close return per class, in daily-vol units
    metrics: Dict[str, float] = field(default_factory=dict)
    train_start: str = ""
    train_end: str = ""
    source_weights: Optional[Dict[str, float]] = None    # set only for source-weighted ensembles
    horizon: Optional[str] = None                        # None = the published open-to-close forecast

    @property
    def version(self) -> str:
        parts = [self.kind, self.features, self.train_start, self.train_end,
                 round(self.temperature, 4), self.min_prob, self.min_margin]
        if self.source_weights:
            parts.append(sorted(self.source_weights.items()))
        if self.horizon:
            parts.append(self.horizon)
        h = hashlib.sha1(json.dumps(parts).encode()).hexdigest()[:8]
        return f"{self.kind}-{self.train_end}-{h}"

    def _X(self, df: pd.DataFrame) -> np.ndarray:
        X = df.reindex(columns=self.features).astype(float)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(self.medians)
        X = X.fillna(0.0).to_numpy()
        return self.scaler.transform(X) if self.scaler is not None else X

    def raw_logits(self, X: np.ndarray) -> np.ndarray:
        p = self.est.predict_proba(X)
        return np.log(np.clip(p, 1e-9, 1))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros((0, 3))
        return _softmax(self.raw_logits(self._X(df)) / self.temperature)

    def explain(self, df: pd.DataFrame, top_k: int = 3) -> List[Dict[str, List[Tuple[str, float]]]]:
        """Model-agnostic local attribution: effect on (P(up) - P(down)) of resetting each feature to its
        training median. Positive -> pushes toward UP."""
        if len(df) == 0:
            return []
        base = self.predict_proba(df)
        base_edge = base[:, 0] - base[:, 1]
        effects = np.zeros((len(df), len(self.features)))
        for j, f in enumerate(self.features):
            d2 = df.copy()
            d2[f] = self.medians.get(f, 0.0)
            p = self.predict_proba(d2)
            effects[:, j] = base_edge - (p[:, 0] - p[:, 1])
        out = []
        for i in range(len(df)):
            order = np.argsort(-effects[i])
            pos = [(self.features[j], float(effects[i, j])) for j in order[:top_k] if effects[i, j] > 1e-4]
            neg = [(self.features[j], float(effects[i, j])) for j in order[::-1][:top_k] if effects[i, j] < -1e-4]
            out.append({"toward_up": pos, "toward_down": neg})
        return out

    def source_contributions(self, df: pd.DataFrame, sources: Dict[str, List[str]]) -> List[Dict[str, float]]:
        """Per row and research source: change in (P(up) - P(down)) caused by the source, measured by resetting
        all of the source's features to their training medians. Positive pushes toward UP."""
        if len(df) == 0:
            return []
        base = self.predict_proba(df)
        edge = base[:, 0] - base[:, 1]
        out = [dict() for _ in range(len(df))]
        for s, cols in sources.items():
            cols = [c for c in cols if c in self.features]
            if not cols:
                continue
            d2 = df.copy()
            for c in cols:
                d2[c] = self.medians.get(c, 0.0)
            p = self.predict_proba(d2)
            eff = edge - (p[:, 0] - p[:, 1])
            for i in range(len(df)):
                out[i][s] = round(float(eff[i]), 5)
        return out

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "FittedModel":
        with open(path, "rb") as f:
            return pickle.load(f)


def encode(labels: pd.Series) -> np.ndarray:
    return labels.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()


def _estimator(kind: str, seed: int):
    if kind == "logistic":
        return LogisticRegression(C=0.3, max_iter=2000)
    if kind == "tree":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120, l2_regularization=1.0,
                                              min_samples_leaf=200, random_state=seed)
    raise ValueError(kind)


def fit(kind: str, train: pd.DataFrame, features: List[str], seed: int = 0,
        source_weights: Optional[Dict[str, float]] = None, n_members: int = 10) -> FittedModel:
    """Fit one model, or a source-weighted ensemble when source_weights (source -> 0..1) is given."""
    y = encode(train["label"])
    Xdf = train.reindex(columns=features).astype(float).replace([np.inf, -np.inf], np.nan)
    med = Xdf.median().fillna(0.0).to_dict()
    X = Xdf.fillna(med).fillna(0.0).to_numpy()
    sc = StandardScaler().fit(X) if kind == "logistic" else None
    Z = sc.transform(X) if sc is not None else X
    if source_weights:
        srcs = sources_for(features)
        groups = assign_members(srcs, source_weights, n_members, seed)
        members = []
        for i, names in enumerate(groups):
            cols = sorted(features.index(c) for s in names for c in srcs[s])
            members.append((cols, _estimator(kind, seed + i).fit(Z[:, cols], y)))
        est = SourceWeightedEstimator(members, {s: sum(s in g for g in groups) for s in srcs})
    else:
        est = _estimator(kind, seed).fit(Z, y)
    m = FittedModel(kind, features, med, sc, est)
    if source_weights:
        m.source_weights = {s: round(float(source_weights.get(s, 1.0)), 3) for s in srcs}
    vol = (train["rv20"] / np.sqrt(252)).replace(0, np.nan)
    norm = train["oc_ret"] / vol
    m.class_oc_mean = {c: float(norm[train["label"] == c].mean()) for c in CLASSES}
    m.train_start, m.train_end = str(train["date"].min()), str(train["date"].max())
    return m


def calibrate(m: FittedModel, val: pd.DataFrame) -> FittedModel:
    y = encode(val["label"])
    L = m.raw_logits(m._X(val))
    r = minimize_scalar(lambda t: log_loss(_softmax(L / t), y), bounds=(0.3, 5.0), method="bounded")
    m.temperature = float(r.x)
    return m


def decide(p: np.ndarray, min_prob: float, min_margin: float) -> np.ndarray:
    """Vectorised directional rule (before data-quality / liquidity vetoes)."""
    up, dn = p[:, 0], p[:, 1]
    return np.where((up >= min_prob) & (up - dn >= min_margin), "CALL",
                    np.where((dn >= min_prob) & (dn - up >= min_margin), "PUT", "NO TRADE"))


def directional_hit(signal: np.ndarray, label: np.ndarray) -> np.ndarray:
    return np.where(signal == "CALL", label == UP, np.where(signal == "PUT", label == DOWN, False))


def tune_thresholds(m: FittedModel, val: pd.DataFrame, prob_grid: List[float], margin_grid: List[float],
                    min_coverage: float) -> FittedModel:
    p = m.predict_proba(val)
    lab = val["label"].to_numpy()
    best = None
    for t in prob_grid:
        for mg in margin_grid:
            s = decide(p, t, mg)
            sig = s != "NO TRADE"
            cov = sig.mean()
            if cov < min_coverage or sig.sum() < 30:
                continue
            hit = directional_hit(s, lab)[sig].mean()
            wrong_way = (np.where(s == "CALL", lab == DOWN, np.where(s == "PUT", lab == UP, False))[sig]).mean()
            score = hit - wrong_way   # net directional edge per signal
            key = (score, cov)
            if best is None or key > best[0]:
                best = (key, t, mg, hit, cov)
    if best is None:
        m.min_prob, m.min_margin = max(prob_grid), max(margin_grid)
        m.metrics.update({"val_hit_rate": float("nan"), "val_coverage": 0.0, "threshold_note": "no grid point met coverage"})
    else:
        _, m.min_prob, m.min_margin, hit, cov = best
        m.metrics.update({"val_hit_rate": float(hit), "val_coverage": float(cov)})
    return m


def train_select(train: pd.DataFrame, val: pd.DataFrame, features: List[str], cfg_signals, kind: str = "auto",
                 seed: int = 0, source_weights: Optional[Dict[str, float]] = None,
                 n_members: int = 10) -> Tuple[FittedModel, Dict[str, Dict[str, float]]]:
    """Fit the baseline (logistic) and the tree model, calibrate both on validation, keep the tree only if
    it beats the baseline's validation log loss. Returns the chosen model and both models' metrics."""
    report: Dict[str, Dict[str, float]] = {}
    cands = {}
    kinds = ["logistic", "tree"] if kind == "auto" else [kind]
    yv = encode(val["label"])
    for k in kinds:
        m = calibrate(fit(k, train, features, seed, source_weights, n_members), val)
        pv = m.predict_proba(val)
        m.metrics.update({"val_log_loss": log_loss(pv, yv), "val_brier": brier(pv, yv)})
        m = tune_thresholds(m, val, cfg_signals.threshold_grid, cfg_signals.margin_grid, cfg_signals.min_validation_coverage)
        report[k] = dict(m.metrics)
        cands[k] = m
    if kind == "auto" and "tree" in cands and cands["tree"].metrics["val_log_loss"] < cands["logistic"].metrics["val_log_loss"] - 0.001:
        chosen = cands["tree"]
    else:
        chosen = cands[kinds[0]]
    return chosen, report


def expected_move(m: FittedModel, p: np.ndarray, rv20: np.ndarray) -> np.ndarray:
    """Probability-weighted expected open->close return, using class means scaled by the name's daily vol."""
    mu = np.array([m.class_oc_mean.get(c, 0.0) for c in CLASSES])
    mu = np.nan_to_num(mu)
    return (p @ mu) * (np.nan_to_num(rv20) / np.sqrt(252))
