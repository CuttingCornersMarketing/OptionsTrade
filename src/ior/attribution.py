"""Which research sources actually improve forecasts, and how much influence each deserves.

Backtest ablation (out-of-sample):
  * Purged walk-forward folds over trading days: train on earlier days, skip an embargo gap, test on the next block.
    Medians, scaling and temperature calibration are fitted inside each training fold (calibration on the last
    part of the fold's own training days, also purged), never on test days.
  * Full model vs the same model refitted without one source (leave-one-source-out). The source's contribution on a
    test day is the increase in mean log loss when it is removed. Log loss is a proper scoring rule, so a source
    cannot look useful by making the model abstain.
  * Daily contributions from all folds are pooled (folds test disjoint days), resampled with a moving-block
    bootstrap over days, and adjusted for testing many sources at once (Holm).
  * Verdicts: helps / hurts / no_evidence. evidence_score is the bootstrap confidence that the source helps (0-1);
    influence is evidence_score scaled so unhelpful sources get little or none. The weekly retrain turns influence
    into a source-weighted challenger (see source_weights); it never edits the published model.
  * A source with real data on fewer days than one training window (e.g. no earnings calendar configured, or a news
    feed that only goes back a few months) is `not_measurable`. That is a data gap, not a finding about the source,
    and it is left out of the multiple-testing family.

Prospective check (forward, no hindsight): every journaled prediction stores how much each source pushed it toward
UP or DOWN. Once outcomes mature, a source's pushes are scored against what happened. This is reported separately
from the backtest because it uses only predictions made before their outcomes existed.

Runs are stored with their data window and a configuration hash; an identical configuration on identical data is
not re-run.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .db import Database
from .labels import CLASSES, DOWN, RANGE, UP
from .model import calibrate, encode, fit
from .provenance import utcnow
from .regimes import breakdown
from .regimes import by_day as regimes_by_day
from .sources import label as source_label
from .sources import sources_for
from .stats import block_bootstrap_mean, holm, per_day_log_loss


def purged_folds(days: Sequence, n_folds: int, min_train: int, embargo: int = 1,
                 max_train: Optional[int] = None) -> List[Tuple[list, list]]:
    """Expanding (or rolling if max_train) walk-forward folds over sorted unique days.
    Every training day is at least `embargo` days before the first test day of its fold."""
    days = sorted(days)
    n = len(days)
    if n < min_train + embargo + n_folds:
        raise ValueError(f"need at least {min_train + embargo + n_folds} days for {n_folds} folds, have {n}")
    test_start = min_train + embargo
    edges = np.linspace(test_start, n, n_folds + 1).astype(int)
    folds = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        tr_end = a - embargo
        tr_start = 0 if not max_train else max(0, tr_end - max_train)
        folds.append((days[tr_start:tr_end], days[a:b]))
    return folds


def _fit_calibrated(kind: str, train: pd.DataFrame, feats: List[str], embargo: int, seed: int = 0):
    """Fit on the first 80% of the fold's training days, calibrate on the last 20% (purged by `embargo`)."""
    tdays = sorted(train["date"].unique())
    cut = int(len(tdays) * 0.8)
    fit_days, cal_days = set(tdays[:max(1, cut - embargo)]), set(tdays[cut:])
    tr, cal = train[train["date"].isin(fit_days)], train[train["date"].isin(cal_days)]
    m = fit(kind, tr, feats, seed)
    if len(cal) and cal["label"].nunique() > 1:
        m = calibrate(m, cal)
    return m


def mean_daily_loss(kind: str, tr: pd.DataFrame, te: pd.DataFrame, feats: List[str], embargo: int, seed: int, repeats: int) -> Dict[Any, float]:
    """Per-day test loss, averaged over `repeats` trainings with different seeds.

    The tree model decides when to stop from a random tenth of its rows, so one training can look better or worse by
    luck, by about as much as a useful source adds. The day-level bootstrap cannot see that, so it is averaged out here."""
    y, d = encode(te["label"]), te["date"].to_numpy()
    runs = [per_day_log_loss(_fit_calibrated(kind, tr, feats, embargo, seed + r).predict_proba(te), y, d)
            for r in range(repeats if kind == "tree" else 1)]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def data_hash(data: pd.DataFrame, feats: List[str]) -> str:
    h = hashlib.sha1()
    h.update(json.dumps([len(data), str(data["date"].min()), str(data["date"].max()),
                         data["label"].value_counts().sort_index().to_dict(), sorted(feats)], default=str).encode())
    num = data.reindex(columns=feats).astype(float).replace([np.inf, -np.inf], np.nan)
    h.update(np.round(np.nan_to_num(num.sum().to_numpy()), 4).tobytes())
    return h.hexdigest()[:16]


def days_with_data(data: pd.DataFrame, cols: List[str]) -> int:
    """Days on which any of the columns departs from its usual (most common) value, i.e. the source said something."""
    active = pd.Series(False, index=data.index)
    for c in cols:
        if c in data and data[c].notna().any():
            active |= data[c].notna() & (data[c] != data[c].mode().iloc[0])
    return int(data.loc[active, "date"].nunique())


def run_ablation(data: pd.DataFrame, feats: List[str], cfg_research, embargo: int = 1, kind: Optional[str] = None,
                 db: Optional[Database] = None, synthetic: bool = False, seed: int = 0,
                 max_train: Optional[int] = None) -> Dict[str, Any]:
    """Leave-one-source-out ablation on purged walk-forward folds. `data` must NOT include the locked holdout."""
    kind = kind or cfg_research.attribution_model
    if kind == "champion":        # callers resolve this with pipeline.attribution_kind; alone, use the fast baseline
        kind = "logistic"
    data = data.dropna(subset=["label"]).copy()
    data = data[data["label"].isin(CLASSES)]
    srcs = sources_for(feats)
    cfg_blob = {"method": 5, "repeats": cfg_research.attribution_repeats, "kind": kind, "folds": cfg_research.attribution_folds, "min_train": cfg_research.attribution_min_train_sessions,
                "embargo": embargo, "boot": cfg_research.attribution_bootstrap, "block": cfg_research.attribution_block_days,
                "alpha": cfg_research.attribution_alpha, "sources": srcs, "max_train": max_train, "seed": seed}
    chash = hashlib.sha1(json.dumps(cfg_blob, sort_keys=True).encode()).hexdigest()[:16]
    dhash = data_hash(data, feats)
    if db is not None:
        prev = db.conn.execute("SELECT * FROM source_attribution_runs WHERE config_hash=? AND data_hash=? AND kind='backtest_ablation'",
                               (chash, dhash)).fetchone()
        if prev is not None:
            res = json.loads(prev["results"])
            res["reused_run"] = prev["run_id"]
            return res
    days = sorted(data["date"].unique())
    folds = purged_folds(days, cfg_research.attribution_folds, cfg_research.attribution_min_train_sessions,
                         embargo, max_train)
    n_active = {s: days_with_data(data, cols) for s, cols in srcs.items()}
    no_data = {s for s, n in n_active.items() if n < cfg_research.attribution_min_train_sessions}
    deltas: Dict[str, Dict[Any, float]] = {s: {} for s in srcs}
    fold_means: Dict[str, List[float]] = {s: [] for s in srcs}
    full_daily: Dict[Any, float] = {}
    usual_daily: Dict[Any, float] = {}          # always forecasting the usual mix of up, down and range days
    for tr_days, te_days in folds:
        tr = data[data["date"].isin(set(tr_days))]
        te = data[data["date"].isin(set(te_days))]
        if tr["label"].nunique() < 3 or te.empty:
            continue
        y = encode(te["label"])
        base = mean_daily_loss(kind, tr, te, feats, embargo, seed, cfg_research.attribution_repeats)
        full_daily.update(base)
        freq = np.bincount(encode(tr["label"]), minlength=3) / len(tr)        # known before the test days
        usual_daily.update(per_day_log_loss(np.tile(freq, (len(te), 1)), y, te["date"].to_numpy()))
        for s, cols in srcs.items():
            keep = [f for f in feats if f not in set(cols)]
            if not keep or s in no_data:
                continue
            dl = mean_daily_loss(kind, tr, te, keep, embargo, seed, cfg_research.attribution_repeats)
            d = {k: dl[k] - base[k] for k in base}
            deltas[s].update(d)
            fold_means[s].append(float(np.mean(list(d.values()))))
    boots = {s: block_bootstrap_mean([deltas[s][k] for k in sorted(deltas[s])], cfg_research.attribution_bootstrap,
                                     cfg_research.attribution_block_days, seed, cfg_research.attribution_alpha)
             for s in srcs}
    p_help = {**{s: 1.0 for s in srcs}, **holm({s: b["p_gt0"] for s, b in boots.items() if s not in no_data})}
    p_hurt = {**{s: 1.0 for s in srcs}, **holm({s: b["p_lt0"] for s, b in boots.items() if s not in no_data})}
    a = cfg_research.attribution_alpha
    results = {}
    for s in srcs:
        b = boots[s]
        if s in no_data:
            verdict = "not_measurable"
        elif b["n"] == 0:
            verdict = "not_tested"
        elif p_help[s] < a and b["lo"] > 0:
            verdict = "helps"
        elif p_hurt[s] < a and b["hi"] < 0:
            verdict = "hurts"
        else:
            verdict = "no_evidence"
        ev = float(1 - b["p_gt0"]) if b["n"] else 0.0
        results[s] = {"label": source_label(s), "features": srcs[s], "verdict": verdict,
                      "mean_logloss_gain": b["mean"] if b["n"] else 0.0,
                      "ci95": [b["lo"], b["hi"]] if b["n"] else [0.0, 0.0],
                      "p_helps_holm": p_help[s], "p_hurts_holm": p_hurt[s], "test_days": b["n"],
                      "days_with_data": n_active[s],
                      "folds_positive": int(sum(1 for v in fold_means[s] if v > 0)), "folds": len(fold_means[s]),
                      "evidence_score": round(ev, 3)}
    top = max([r["evidence_score"] for r in results.values()] + [1e-9])
    for r in results.values():
        r["influence"] = round(0.0 if r["verdict"] == "hurts" else r["evidence_score"] / top if r["verdict"] == "helps"
                               else 0.5 * r["evidence_score"] / top, 3)
    out = {
        "kind": "backtest_ablation", "model_kind": kind, "config_hash": chash, "data_hash": dhash,
        "data_window": [str(days[0]), str(days[-1])], "n_rows": int(len(data)), "n_days": len(days),
        "folds": [[str(t[0]), str(t[-1]), str(e[0]), str(e[-1])] for t, e in folds],
        "full_model_test_logloss": float(np.mean(list(full_daily.values()))) if full_daily else None,
        "uniform_logloss": float(np.log(3)), "synthetic": synthetic, "sources": results,
        "usual_mix_logloss": float(np.mean(list(usual_daily.values()))) if usual_daily else None,
        "vs_usual_mix": breakdown(full_daily, {d: "all days" for d in full_daily}, usual_daily).get("all days"),
        "by_regime": breakdown(full_daily, regimes_by_day(data), usual_daily),
        "summary": {v: sorted(s for s, r in results.items() if r["verdict"] == v)
                    for v in ("helps", "no_evidence", "hurts", "not_measurable", "not_tested")},
    }
    if db is not None:
        run_id = f"abl-{utcnow().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
        db.conn.execute("INSERT INTO source_attribution_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (run_id, utcnow().isoformat(), "backtest_ablation", json.dumps(out["data_window"]), chash, dhash,
                         kind, out["n_rows"], out["n_days"], json.dumps(out, default=str), int(synthetic)))
        out["run_id"] = run_id
    return out


def run_admission(data: pd.DataFrame, feats: List[str], candidates: Dict[str, List[str]], rc, embargo: int = 1,
                  kind: str = "logistic", db: Optional[Database] = None, synthetic: bool = False, seed: int = 0) -> Dict[str, Any]:
    """Does adding a candidate source to the current inputs improve out-of-sample forecasts?

    Same folds, loss and corrections as run_ablation, in the other direction (add one source in). Also tests all
    candidates together, which shows whether piling them in helps or only adds noise. `data` must exclude the holdout."""
    kind = "logistic" if kind == "champion" else kind
    data = data[data["label"].isin(CLASSES)]
    feats = list(feats)
    cand = {s: [c for c in cols if c in data and c not in feats] for s, cols in candidates.items()}
    n_active = {s: days_with_data(data, cols) for s, cols in cand.items()}
    tests = {s: c for s, c in cand.items() if c and n_active[s] >= rc.attribution_min_train_sessions}
    if len(tests) > 1:
        tests["all_candidates"] = [c for cols in tests.values() for c in cols]
    days = sorted(data["date"].unique())
    delta: Dict[str, Dict[Any, float]] = {s: {} for s in tests}
    folds_up = {s: 0 for s in tests}
    folds = purged_folds(days, rc.attribution_folds, rc.attribution_min_train_sessions, embargo) if tests else []
    for tr_days, te_days in folds:
        tr, te = data[data["date"].isin(set(tr_days))], data[data["date"].isin(set(te_days))]
        base = mean_daily_loss(kind, tr, te, feats, embargo, seed, rc.attribution_repeats)
        for s, cols in tests.items():
            plus = mean_daily_loss(kind, tr, te, feats + cols, embargo, seed, rc.attribution_repeats)
            g = {k: base[k] - plus[k] for k in base}
            delta[s].update(g)
            folds_up[s] += int(np.mean(list(g.values())) > 0)
    b = {s: block_bootstrap_mean([v[k] for k in sorted(v)], rc.attribution_bootstrap, rc.attribution_block_days, seed,
                                 rc.attribution_alpha) for s, v in delta.items()}
    up, dn = holm({s: x["p_gt0"] for s, x in b.items()}), holm({s: x["p_lt0"] for s, x in b.items()})
    res: Dict[str, Any] = {}
    for s in list(cand) + [x for x in tests if x not in cand]:
        x = b.get(s)
        verdict = "not_measurable" if x is None else "helps" if up[s] < rc.attribution_alpha and x["lo"] > 0 else \
            "hurts" if dn[s] < rc.attribution_alpha and x["hi"] < 0 else "no_evidence"
        res[s] = {"label": "All candidates together" if s == "all_candidates" else source_label(s), "features": tests.get(s, cand.get(s, [])),
                  "verdict": verdict, "gain": x["mean"] if x else 0.0, "ci95": [x["lo"], x["hi"]] if x else [0.0, 0.0],
                  "p_holm": up[s] if x else 1.0, "folds_positive": folds_up.get(s, 0), "folds": len(folds) if x else 0}
    out = {"kind": "admission", "model_kind": kind, "base_features": len(feats), "repeats": rc.attribution_repeats, "data_window": [str(days[0]), str(days[-1])],
           "n_rows": int(len(data)), "n_days": len(days), "synthetic": synthetic, "sources": res,
           "admitted": sorted(s for s, r in res.items() if r["verdict"] == "helps" and s != "all_candidates")}
    if db is not None:
        out["run_id"] = f"adm-{utcnow().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
        db.conn.execute("INSERT INTO source_attribution_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (out["run_id"], utcnow().isoformat(), "admission", json.dumps(out["data_window"]),
                         hashlib.sha1(json.dumps([kind, feats, tests, rc.attribution_repeats]).encode()).hexdigest()[:16], data_hash(data, feats), kind,
                         out["n_rows"], out["n_days"], json.dumps(out, default=str), int(synthetic)))
    return out


def prospective(db: Database, role: str = "champion", min_days: int = 20, store: bool = False,
                n_boot: int = 1000) -> Dict[str, Any]:
    """Forward skill of each source's pushes on journaled predictions with matured outcomes.

    For a prediction, a source's push c (change in P(up)-P(down) it caused) is scored against the realised
    direction r (+1 UP, -1 DOWN, 0 RANGE): score = c * r. Positive mean = the source pushed the right way.
    """
    from .outcomes import joined
    df = joined(db, role)
    df = df[df["outcome_status"] == "matured"]
    res: Dict[str, Any] = {"kind": "prospective", "role": role, "n_predictions": int(len(df)),
                           "n_days": int(df["session_date"].nunique()) if len(df) else 0, "sources": {}}
    if df.empty:
        res["note"] = "no matured predictions yet"
        return res
    r = df["label"].map({UP: 1.0, DOWN: -1.0, RANGE: 0.0}).to_numpy()
    contrib = [json.loads(x or "{}") for x in df["source_contrib"]]
    names = sorted({k for c in contrib for k in c})
    for s in names:
        c = np.array([cc.get(s, np.nan) for cc in contrib], dtype=float)
        ok = np.isfinite(c)
        if not ok.any():
            continue
        sc = pd.DataFrame({"d": df["session_date"].to_numpy()[ok], "v": (c * r)[ok], "a": np.abs(c[ok])})
        daily = sc.groupby("d")["v"].mean()
        b = block_bootstrap_mean(daily.to_numpy(), n_boot=n_boot)
        big = sc["a"] >= max(0.01, sc["a"].quantile(0.5))
        agree = (np.sign(c[ok]) == np.sign(r[ok]))[big.to_numpy()]
        nonzero = (r[ok] != 0)[big.to_numpy()]
        res["sources"][s] = {
            "label": source_label(s), "n": int(ok.sum()), "days": int(daily.size),
            "mean_score": b["mean"], "ci95": [b["lo"], b["hi"]], "mean_abs_push": float(sc["a"].mean()),
            "direction_agreement_when_pushing": (float(agree[nonzero].mean()) if nonzero.any() else None),
            "status": "insufficient_data" if daily.size < min_days else
                      ("right_way" if b["lo"] > 0 else "wrong_way" if b["hi"] < 0 else "inconclusive"),
        }
    if store:
        run_id = f"pro-{utcnow().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
        win = [str(df["session_date"].min()), str(df["session_date"].max())]
        db.conn.execute("INSERT INTO source_attribution_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (run_id, utcnow().isoformat(), "prospective", json.dumps(win), role, f"n{len(df)}", role,
                         int(len(df)), res["n_days"], json.dumps(res, default=str), 0))
        res["run_id"] = run_id
    return res


def latest_runs(db: Database, kind: str = "backtest_ablation", limit: int = 10) -> List[Dict[str, Any]]:
    rows = db.conn.execute("SELECT run_id, created_at, data_window, n_rows, n_days, synthetic, results FROM source_attribution_runs "
                           "WHERE kind=? ORDER BY created_at DESC LIMIT ?", (kind, limit)).fetchall()
    return [{**{k: r[k] for k in ("run_id", "created_at", "n_rows", "n_days", "synthetic")},
             "data_window": json.loads(r["data_window"]), "results": json.loads(r["results"])} for r in rows]


def pruned_sources(result: Dict[str, Any], prune_no_evidence: bool = False) -> List[str]:
    """Sources a pruned challenger should drop: those that hurt, plus no-evidence ones if configured."""
    drop = []
    for s, r in (result.get("sources") or {}).items():
        if r["verdict"] == "hurts" or (prune_no_evidence and r["verdict"] == "no_evidence"):
            drop.append(s)
    return sorted(drop)


def source_weights(result: Dict[str, Any], floor: float = 0.1) -> Dict[str, float]:
    """Influence turned into training weights for the source-weighted challenger (0..1, strongest source = 1).
    Sources shown to hurt get 0. Others never drop below `floor`: weak evidence lowers a source's weight but does not
    remove it, so it can still be measured. Sources that could not be measured get the floor: untested is not a reason
    for influence. Returns {} when there is nothing to base weights on."""
    src = result.get("sources") or {}
    top = max([r["influence"] for r in src.values()] + [0.0])
    if top <= 0:
        return {}
    return {s: 0.0 if r["verdict"] == "hurts" else round(max(floor, r["influence"] / top), 3) for s, r in src.items()}
