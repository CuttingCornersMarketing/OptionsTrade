"""Permanent prediction journal.

Written when a report is published, before any outcome exists. Rows are never changed: the tables are
append-only (SQLite triggers reject UPDATE/DELETE). A correction is a new row in journal_corrections linked to the
original prediction. Challenger models' predictions are journaled with role='challenger' (shadow, never published),
so champion and challengers are compared on identical names, timestamps and data.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .db import Database
from .provenance import utcnow


def _clean(v: Any) -> Any:
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def prediction_id(report_id: str, ticker: str, role: str, model_version: str) -> str:
    return hashlib.sha1(f"{report_id}|{ticker}|{role}|{model_version}".encode()).hexdigest()[:20]


def _option_snapshot(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    opt = row.get("options") or {}
    c = opt.get("candidate")
    if not c:
        return {"decision": opt.get("decision"), "reason": opt.get("reason"), "contract": None}
    return {"decision": opt.get("decision"), "structure": c.get("structure"), "legs": c.get("legs"),
            "entry_debit": c.get("entry_debit"), "max_loss": c.get("max_loss"), "expected_pnl": c.get("expected_pnl"),
            "actionable": c.get("actionable"), "iv_check": opt.get("iv_check"),
            "selection_rule": "contract chosen by options.choose() before the outcome; entry at ask, exit at bid"}


def _news(row: Dict[str, Any]) -> Dict[str, Any]:
    n = row.get("news") or {}
    return {"status": n.get("status"),
            "links": [{"url": x.get("url"), "headline": x.get("headline"), "received_at": x.get("received_at")}
                      for x in (n.get("supporting", []) + n.get("contradicting", []))][:10]}


def record(db: Database, report: Dict[str, Any], features: Optional[pd.DataFrame], feature_cols: List[str],
           contributions: Optional[Dict[str, List[Dict[str, float]]]] = None,
           shadow: Optional[List[Dict[str, Any]]] = None, horizon: str = "session_open_to_close",
           assumptions: Optional[Dict[str, Any]] = None, horizons: Optional[List[Dict[str, Any]]] = None,
           main_role: str = "champion") -> int:
    """Journal every row of a published premarket report (CALL, PUT and NO TRADE), plus challenger shadow rows.
    On-demand research passes kind='manual' reports and main_role='manual', so its rows never mix with the Top 50.

    features: DataFrame aligned with report["rows"] (same order), holding the model's input columns.
    contributions: {"champion": [per-row source dict], "<challenger version>": [...]}
    shadow: [{"version", "rows": [{"ticker", "classification", "direction_signal", "p_up", "p_down", "p_range",
              "expected_move_pct"}], "features": [...] }]
    """
    rows = report.get("rows") or []
    now = utcnow().isoformat()
    contributions = contributions or {}
    n = 0
    base_assume = {"label_rule": "UP/DOWN if |open->close| >= min_abs_return and closes stay on one side of VWAP",
                   **(assumptions or {})}

    def _insert(c, role, version, r, feats, contrib, cls, dsig, pu, pdn, prg, emove, horizon=horizon):
        payload = {
            "report_id": report["report_id"], "session_date": report["session_date"], "kind": report["kind"],
            "role": role, "horizon": horizon, "ticker": r["ticker"], "classification": cls,
            "direction_signal": dsig, "p": [pu, pdn, prg], "model_version": version, "features": feats,
            "cutoff": report["data_cutoff"],
        }
        h = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
        cur = c.execute(
            "INSERT OR IGNORE INTO prediction_journal VALUES (" + ",".join(["?"] * 27) + ")",
            (prediction_id(report["report_id"], r["ticker"], role, version), report["report_id"],
             report["session_date"], report["kind"], role, horizon, now, report["data_cutoff"], r["ticker"],
             r.get("vol_rank"), r.get("premarket_last"), r.get("prior_close"), cls, dsig, pu, pdn, prg, emove,
             version, r.get("data_quality"), r.get("reason") if role in ("champion", "manual") else None,
             json.dumps(feats, default=str), json.dumps(contrib or {}, default=str),
             json.dumps(_option_snapshot(r), default=str) if role in ("champion", "manual") else None,
             json.dumps(_news(r), default=str), json.dumps(base_assume, default=str), h))
        return cur.rowcount

    feat_records: List[Dict[str, Any]] = []
    if features is not None and len(features) == len(rows):
        sub = features.reindex(columns=feature_cols)
        feat_records = [{k: _clean(v) for k, v in rec.items()} for rec in sub.to_dict("records")]
    with db.tx() as c:
        champ = contributions.get("champion") or [{} for _ in rows]
        for i, r in enumerate(rows):
            feats = feat_records[i] if feat_records else {"_note": "features unavailable (report rebuilt after restart)"}
            n += _insert(c, main_role, report["model_version"], r, feats, champ[i] if i < len(champ) else {},
                         r["signal"], r["direction_signal"], r["prob_up"], r["prob_down"], r["prob_range"],
                         r.get("expected_move_pct"))
        by_ticker = {r["ticker"]: (i, r) for i, r in enumerate(rows)}
        for sh in shadow or []:
            sc = contributions.get(sh["version"]) or []
            for j, s in enumerate(sh["rows"]):
                i, r = by_ticker[s["ticker"]]
                feats = feat_records[i] if feat_records else {}
                n += _insert(c, "challenger", sh["version"], r, feats, sc[j] if j < len(sc) else {},
                             s["classification"], s["direction_signal"], s["p_up"], s["p_down"], s["p_range"],
                             s.get("expected_move_pct"))
        for hz in horizons or []:
            for j, s in enumerate(hz["rows"]):
                i, r = by_ticker[s["ticker"]]
                n += _insert(c, "horizon", hz["version"], r, feat_records[i] if feat_records else {}, hz["contrib"][j],
                             s["classification"], s["direction_signal"], s["p_up"], s["p_down"], s["p_range"],
                             s["expected_move_pct"], horizon=hz["horizon"])
    return n


def record_funnel(db: Database, report_id: str, session_date: str, ranked: pd.DataFrame,
                  published: List[str], universe_counts: Optional[Dict[str, int]] = None) -> int:
    """Every candidate that reached the ranking stage, with how far it got and why it stopped."""
    if ranked is None or ranked.empty:
        return 0
    now = utcnow().isoformat()
    pub = set(published)
    n = 0
    with db.tx() as c:
        for _, r in ranked.iterrows():
            sym = r["symbol"]
            reason = str(r.get("ineligible_reason") or "")
            liq = str(r.get("options_liquidity") or "")
            if sym in pub:
                stage, passed, why = 4, 1, f"published at volatility rank {int(r['vol_rank'])}"
            elif reason:
                stage, passed, why = (3 if liq in ("insufficient", "n/a") else 2), 0, reason
            elif liq == "not_checked":
                stage, passed, why = 2, 0, "eligible but outside the options-check pool (lower volatility score)"
            else:
                stage, passed, why = 3, 0, "options checked but ranked below the published top N"
            c.execute("INSERT INTO candidate_funnel(report_id, session_date, ticker, stage, passed, reason, vol_score, "
                      "recorded_at) VALUES (?,?,?,?,?,?,?,?)",
                      (report_id, session_date, sym, stage, passed, why,
                       _clean(r.get("vol_score")), now))
            n += 1
        if universe_counts:
            c.execute("INSERT INTO candidate_funnel(report_id, session_date, ticker, stage, passed, reason, vol_score, "
                      "recorded_at) VALUES (?,?,?,?,?,?,?,?)",
                      (report_id, session_date, "_UNIVERSE_", 1, 1, json.dumps(universe_counts), None, now))
    return n


def add_correction(db: Database, pred_id: str, reason: str, payload: Dict[str, Any]) -> int:
    if db.conn.execute("SELECT 1 FROM prediction_journal WHERE prediction_id=?", (pred_id,)).fetchone() is None:
        raise KeyError(f"no prediction {pred_id}")
    cur = db.conn.execute("INSERT INTO journal_corrections(prediction_id, created_at, reason, payload) VALUES (?,?,?,?)",
                          (pred_id, utcnow().isoformat(), reason, json.dumps(payload, default=str)))
    return int(cur.lastrowid)


def load(db: Database, role: Optional[str] = None, since: Optional[str] = None,
         until: Optional[str] = None) -> pd.DataFrame:
    q, args = "SELECT * FROM prediction_journal WHERE 1=1", []
    if role:
        q += " AND role=?"
        args.append(role)
    if since:
        q += " AND session_date>=?"
        args.append(since)
    if until:
        q += " AND session_date<=?"
        args.append(until)
    return pd.read_sql_query(q + " ORDER BY session_date, role, vol_rank", db.conn, params=args)
