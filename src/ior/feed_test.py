"""Does the full-market price feed forecast better than the single-exchange (IEX) feed?

Rules, fixed before the first run on real data:
  * Same stocks, same days, same answers. Both models are scored only on stock-days present in both histories, against
    outcomes measured on full-market prices. The locked holdout of both histories is removed first and stays unopened.
  * Same recipe: the published model type and inputs, purged walk-forward folds, 5 trainings averaged. Each model learns
    from all of its own feed's rows, as it would in use.
      old    trained and read on IEX
      new    trained and read on the full market (premarket prices stop 20 minutes before the cutoff, as they do live)
      carry  the old model reading full-market inputs, i.e. switching the feed without retraining
  * Switch only if all pass:
      premarket_present   at least 90% of the new history's rows have a premarket price
      not_worse           95% interval of the daily log-loss difference (new - old) lies below the project's existing
                          non-inferiority margin (research.noninferiority_margin)
      calibration_ok      calibration error no more than research.max_ece_increase above the old model's
  * "Forecasts better" is claimed only if that whole interval is below zero.
  * "Predicts direction" is claimed only if, on the 10% of stock-days with the strongest lean, the 95% interval of the
    direction hit rate is above both 50% and the hit rate of always taking the more common direction.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .attribution import _fit_calibrated, data_hash, purged_folds
from .db import Database
from .labels import CLASSES
from .model import encode
from .provenance import utcnow
from .stats import block_bootstrap_mean, expected_calibration_error, per_day_log_loss

KIND = "feed_comparison"
MIN_PREMARKET = 0.90
STRONG = 0.10
ARMS = ("old", "new", "carry")


def _hits(p: np.ndarray, te: pd.DataFrame, boot: int, block: int, share: float = STRONG) -> Dict[str, Any]:
    """Direction right on the strongest leans. Days are resampled in blocks; a day counts by its number of picks."""
    lean, oc = p[:, 0] - p[:, 1], te["oc_ret"].to_numpy(dtype=float)
    k = np.abs(lean) >= np.quantile(np.abs(lean), 1 - share)
    g = pd.DataFrame({"d": te["date"].to_numpy()[k], "hit": (np.sign(lean[k]) == np.sign(oc[k])).astype(float)}).groupby("d")["hit"]
    s, n = g.sum().to_numpy(), g.size().to_numpy()
    rng, m, b = np.random.default_rng(0), len(n), min(block, len(n))
    rates = []
    for _ in range(boot):
        i = (rng.integers(0, m - b + 1, size=int(np.ceil(m / b)))[:, None] + np.arange(b)[None, :]).ravel()[:m]
        rates.append(s[i].sum() / n[i].sum())
    lo, hi = np.quantile(rates, [0.025, 0.975])
    up = float((oc[k] > 0).mean())
    return {"picks": int(n.sum()), "days": int(m), "hit_rate": float(s.sum() / n.sum()), "lo": float(lo), "hi": float(hi),
            "calls_share": float((lean[k] > 0).mean()), "always_common": max(up, 1 - up)}


def _rows(blob: Dict[str, Any], locked: set) -> pd.DataFrame:
    d = blob["data"].dropna(subset=["label"])
    d = d[d["label"].isin(CLASSES)].copy()
    d["date"] = pd.to_datetime(d["date"]).dt.date
    return d[~d["date"].astype(str).isin(locked)]


def compare(old_blob: Dict[str, Any], new_blob: Dict[str, Any], feats: List[str], kind: str, rc,
            embargo: int = 1) -> Dict[str, Any]:
    locked = {str(x) for b in (old_blob, new_blob) for x in b["windows"]["holdout"]}
    old, new = _rows(old_blob, locked), _rows(new_blob, locked)
    key = ["symbol", "date"]
    both = old[key].merge(new[key], on=key)
    days = sorted(set(both["date"]))
    out: Dict[str, List] = {a: [] for a in ARMS}
    truth = []
    for tr_days, te_days in purged_folds(days, rc.attribution_folds, rc.attribution_min_train_sessions, embargo):
        lo, hi, te = min(tr_days), max(tr_days), both[both["date"].isin(set(te_days))]
        x_old, x_new = te.merge(old, on=key), te.merge(new, on=key)
        reps = rc.attribution_repeats if kind == "tree" else 1
        fit = lambda d, r: _fit_calibrated(kind, d[(d["date"] >= lo) & (d["date"] <= hi)], feats, embargo, r)
        mo, mn = [fit(old, r) for r in range(reps)], [fit(new, r) for r in range(reps)]
        out["old"].append(np.mean([m.predict_proba(x_old) for m in mo], axis=0))
        out["carry"].append(np.mean([m.predict_proba(x_new) for m in mo], axis=0))
        out["new"].append(np.mean([m.predict_proba(x_new) for m in mn], axis=0))
        truth.append(x_new[["symbol", "date", "label", "oc_ret"]])
    te = pd.concat(truth, ignore_index=True)
    y, P = encode(te["label"]), {a: np.vstack(out[a]) for a in ARMS}
    daily = {a: per_day_log_loss(P[a], y, te["date"].to_numpy()) for a in ARMS}
    order = sorted(daily["old"])
    diff = {a: block_bootstrap_mean([daily[a][d] - daily["old"][d] for d in order], rc.attribution_bootstrap,
                                    rc.attribution_block_days) for a in ("new", "carry")}
    arms = {a: {"log_loss": float(np.mean(list(daily[a].values()))), "ece": expected_calibration_error(P[a], y),
                "strong": _hits(P[a], te, rc.attribution_bootstrap, rc.attribution_block_days)} for a in ARMS}
    present = {"old": float(old["premarket_ok"].mean()), "new": float(new["premarket_ok"].mean())}
    rules = {"premarket_present": present["new"] >= MIN_PREMARKET,
             "not_worse": diff["new"]["hi"] < rc.noninferiority_margin,
             "calibration_ok": arms["new"]["ece"] <= arms["old"]["ece"] + rc.max_ece_increase}
    s = arms["new"]["strong"]
    return {"kind": KIND, "model_kind": kind, "features": feats, "window": [str(order[0]), str(order[-1])],
            "days": len(order), "rows": int(len(te)), "rows_old": int(len(old)), "rows_new": int(len(new)),
            "premarket_share": present, "labels_agree": float((te.merge(old[key + ["label"]], on=key)["label_x"]
                                                                == te.merge(old[key + ["label"]], on=key)["label_y"]).mean()),
            "arms": arms, "diff_vs_old": diff, "rules": rules, "switch": all(rules.values()),
            "better": diff["new"]["hi"] < 0, "direction_skill": s["lo"] > max(0.5, s["always_common"]),
            "margins": {"noninferiority": rc.noninferiority_margin, "ece": rc.max_ece_increase, "premarket": MIN_PREMARKET}}


def store(db: Database, res: Dict[str, Any], new_blob: Dict[str, Any]) -> str:
    run_id = f"feed-{utcnow().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    ch = hashlib.sha1(json.dumps([res["model_kind"], res["features"], res["margins"]]).encode()).hexdigest()[:16]
    db.conn.execute("INSERT INTO source_attribution_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, utcnow().isoformat(), KIND, json.dumps(res["window"]), ch,
                     data_hash(new_blob["data"].dropna(subset=["label"]), res["features"]), res["model_kind"], res["rows"],
                     res["days"], json.dumps(res, default=str), int(bool(new_blob.get("synthetic")))))
    return run_id


def latest(db: Database) -> Optional[Dict[str, Any]]:
    r = db.conn.execute("SELECT * FROM source_attribution_runs WHERE kind=? ORDER BY created_at DESC LIMIT 1", (KIND,)).fetchone()
    return {**json.loads(r["results"]), "run_id": r["run_id"], "created_at": r["created_at"]} if r else None


def plain(r: Dict[str, Any]) -> Tuple[str, List[str]]:
    d, a = r["diff_vs_old"]["new"], r["arms"]
    head = ("The full-market feed forecasts better than the IEX feed." if r["better"] else
            "The full-market feed is not worse, but not shown to forecast better." if r["rules"]["not_worse"] else
            "The full-market feed could not be shown to be as good as the IEX feed.")
    pct = lambda s: f"{s['hit_rate']:.1%} ({s['lo']:.1%} to {s['hi']:.1%}) of {s['picks']:,} picks"
    return head, [
        f"Rows with a premarket price: {r['premarket_share']['old']:.1%} before, {r['premarket_share']['new']:.1%} now",
        f"Forecast error (log loss, lower is better): {a['old']['log_loss']:.4f} before, {a['new']['log_loss']:.4f} now; "
        f"difference {d['mean']:+.4f} (95% interval {d['lo']:+.4f} to {d['hi']:+.4f}) over {r['days']} days",
        f"Direction right on the strongest 10%: before {pct(a['old']['strong'])}, now {pct(a['new']['strong'])}; "
        f"always taking the more common direction {a['new']['strong']['always_common']:.1%}",
        "Direction skill shown" if r["direction_skill"] else "Direction skill not shown",
        "Rules: " + ", ".join(f"{k} {'passed' if v else 'FAILED'}" for k, v in r["rules"].items())]
