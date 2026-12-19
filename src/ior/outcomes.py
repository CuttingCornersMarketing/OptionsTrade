"""Automated outcome evaluation for matured predictions.

For each journaled prediction whose session has closed, fetch that session's regular-hours bars and record what
happened under the same label rule the model was trained on. Outcomes are append-only; a re-evaluation is a new
revision. A prediction with no usable bars gets status='missing' so it is counted, never silently dropped.

Options: reference calls and puts are scored in option_outcomes from quotes collected during the session
(option_history.py). Without collected quotes an option outcome is 'not_evaluable' with the reason, never estimated
from theoretical prices and presented as observed.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .calendar import UTC, session
from .db import Database
from .labels import DOWN, RANGE, UP, label_session
from .provenance import utcnow

OPTION_NOT_EVALUABLE = ("historical option bid/ask quotes are not available from the configured data feed; "
                        "a long-option outcome needs the entry ask after issuance and the exit bid, so it is not "
                        "computed from model prices")


def _pending(db: Database, upto: date, reevaluate: bool = False) -> pd.DataFrame:
    q = """SELECT j.* FROM prediction_journal j
           WHERE j.session_date <= ? AND j.kind IN ('premarket', 'manual') AND j.role != 'horizon'"""
    if not reevaluate:
        q += " AND NOT EXISTS (SELECT 1 FROM prediction_outcomes o WHERE o.prediction_id = j.prediction_id)"
    return pd.read_sql_query(q, db.conn, params=[str(upto)])


def _causes(j: pd.Series, out: Dict[str, Any], min_abs: float) -> List[str]:
    tags = []
    if j["data_quality"] not in (None, "ok"):
        tags.append("degraded_input_data")
    feats = json.loads(j["features"] or "{}")
    if "_note" in feats:
        tags.append("features_not_recorded")
    if out["status"] != "matured":
        return tags + ["outcome_data_missing"]
    cls = j["classification"]
    pmax = max(j["p_up"] or 0, j["p_down"] or 0)
    if cls in ("CALL", "PUT") and not out["direction_hit"]:
        if pmax < 0.45:
            tags.append("low_confidence_signal")
        if out["label"] == RANGE:
            tags.append("move_too_small_or_choppy")
        else:
            tags.append("wrong_direction")
        g = out.get("gap_ret")
        if g is not None and np.isfinite(g) and abs(g) >= min_abs and np.sign(g) != np.sign(out["oc_ret"]):
            tags.append("gap_reversed_intraday")
    if cls == "NO TRADE" and out["label"] in (UP, DOWN):
        tags.append("missed_move" if j["direction_signal"] == "NO TRADE" else "vetoed_signal")
    return tags


def evaluate(db: Database, md, cfg, now: Optional[datetime] = None, reevaluate: bool = False) -> Dict[str, int]:
    """Evaluate every pending prediction whose session closed at least the configured delay ago."""
    now = now or utcnow()
    delay = timedelta(minutes=cfg.research.outcome_delay_minutes_after_close)
    pend = _pending(db, now.astimezone(UTC).date(), reevaluate)
    stats = {"evaluated": 0, "missing": 0, "skipped_not_closed": 0}
    if pend.empty:
        return stats
    min_abs, min_frac = cfg.labels.min_abs_return, cfg.labels.min_vwap_side_fraction
    for d_str, grp in pend.groupby("session_date"):
        d = date.fromisoformat(d_str)
        s = session(d)
        if now < s.close_utc + delay:
            stats["skipped_not_closed"] += len(grp)
            continue
        syms = sorted(grp["ticker"].unique())
        fetched = md.intraday_bars(syms, d, s.open_utc, s.close_utc)
        bars = fetched.data if fetched is not None else pd.DataFrame()
        prov_note = f"{fetched.prov.source}/{fetched.prov.feed} status={fetched.prov.status.value}" if fetched else "none"
        by_sym = {k: g.sort_values("ts") for k, g in bars.groupby("symbol")} if len(bars) else {}
        rows = []
        for _, j in grp.iterrows():
            b = by_sym.get(j["ticker"])
            out: Dict[str, Any] = {"status": "missing", "missing_reason": None, "label": None, "oc_ret": None,
                                   "gap_ret": None, "mfe": None, "mae": None, "realized_vol": None,
                                   "direction_hit": None, "abstain_correct": None, "magnitude_error": None}
            if b is None or b.empty:
                out["missing_reason"] = f"no regular-session bars returned ({prov_note})"
            elif len(b) < 0.5 * (s.close_utc - s.open_utc).total_seconds() / 300:
                out["missing_reason"] = f"incomplete session: {len(b)} five-minute bars ({prov_note})"
            else:
                lab = label_session(b, min_abs, min_frac)
                o = float(b["open"].iloc[0])
                hi, lo = float(b["high"].max()), float(b["low"].min())
                lr = np.diff(np.log(b["close"].to_numpy(dtype=float)))
                up_x, dn_x = hi / o - 1, lo / o - 1
                sign = -1 if j["classification"] == "PUT" or (j["classification"] == "NO TRADE" and j["direction_signal"] == "PUT") else 1
                out.update({
                    "status": "matured", "label": str(lab["label"]), "oc_ret": float(lab["oc_ret"]),
                    "gap_ret": (o / j["prior_close"] - 1) if j["prior_close"] else None,
                    "mfe": up_x if sign > 0 else -dn_x, "mae": dn_x if sign > 0 else -up_x,
                    "realized_vol": float(np.std(lr) * np.sqrt(78 * 252)) if len(lr) > 2 else None,
                })
                cls = j["classification"]
                if cls == "CALL":
                    out["direction_hit"] = int(out["label"] == UP)
                elif cls == "PUT":
                    out["direction_hit"] = int(out["label"] == DOWN)
                else:
                    out["abstain_correct"] = int(out["label"] == RANGE)
                if j["expected_move_pct"] is not None and np.isfinite(j["expected_move_pct"]):
                    out["magnitude_error"] = abs(float(j["expected_move_pct"]) - out["oc_ret"] * 100)
            snap = json.loads(j["option_snapshot"]) if j["option_snapshot"] else None
            if j["role"] not in ("champion", "manual"):
                opt_status, opt_detail = "not_applicable", "shadow prediction (no contract selected)"
            elif not snap or not snap.get("legs"):
                opt_status, opt_detail = "no_contract", (snap or {}).get("reason") or "no evaluation contract selected"
            else:
                opt_status, opt_detail = "not_evaluable", OPTION_NOT_EVALUABLE
            if j["role"] in ("champion", "manual") and db.conn.execute(
                    "SELECT 1 FROM option_outcomes WHERE prediction_id=? AND status='evaluated' LIMIT 1", (j["prediction_id"],)).fetchone():
                opt_status = "reference_evaluated"
                opt_detail = "reference call and put scored from collected quotes; see option_outcomes"
            rev = db.conn.execute("SELECT COALESCE(MAX(revision), 0) FROM prediction_outcomes WHERE prediction_id=?",
                                  (j["prediction_id"],)).fetchone()[0] + 1
            rows.append((j["prediction_id"], rev, utcnow().isoformat(), out["status"], out["missing_reason"],
                         out["label"], out["oc_ret"], out["gap_ret"], out["mfe"], out["mae"], out["realized_vol"],
                         out["direction_hit"], out["abstain_correct"], out["magnitude_error"], opt_status, opt_detail,
                         json.dumps(_causes(j, out, min_abs)), json.dumps({"bars_source": prov_note})))
            stats["evaluated" if out["status"] == "matured" else "missing"] += 1
        with db.tx() as c:
            c.executemany(
                "INSERT INTO prediction_outcomes(prediction_id, revision, evaluated_at, status, missing_reason, label, "
                "oc_ret, gap_ret, mfe, mae, realized_vol, direction_hit, abstain_correct, magnitude_error, "
                "option_status, option_detail, likely_causes, details) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows)
    return stats


def joined(db: Database, role: Optional[str] = None, kind: str = "premarket") -> pd.DataFrame:
    """Journal rows with their latest outcome revision (outcome columns are NaN while pending). kind='premarket' is the
    Top 50 population; kind='manual' is on-demand research, kept apart."""
    q = """SELECT j.*, o.status AS outcome_status, o.missing_reason, o.label, o.oc_ret, o.gap_ret, o.mfe, o.mae,
                  o.realized_vol, o.direction_hit, o.abstain_correct, o.magnitude_error, o.option_status,
                  o.likely_causes, o.revision
           FROM prediction_journal j
           LEFT JOIN prediction_outcomes o ON o.prediction_id = j.prediction_id
             AND o.revision = (SELECT MAX(revision) FROM prediction_outcomes o2 WHERE o2.prediction_id = j.prediction_id)
           WHERE j.kind = ?"""
    args: List[Any] = [kind]
    if role:
        q += " AND j.role = ?"
        args.append(role)
    return pd.read_sql_query(q + " ORDER BY j.session_date, j.vol_rank", db.conn, params=args)
