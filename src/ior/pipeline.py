"""Overnight workflow: ingest -> features -> rank -> forecast -> news -> options -> report -> publish."""
from __future__ import annotations

import json
import logging
import uuid
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import strategies as strat_mod
from .calendar import ET, UTC, prev_trading_day, session, trading_days
from .config import Settings
from .db import Database, DuplicatePublication
from .features import all_feature_columns, cutoff_for
from .labels import CLASSES, apply_rule
from .model import FittedModel, decide, expected_move, train_select
from .news import summarize
from .notify import notify
from .opening_range import analyze as or_analyze, judge as or_judge
from .options import SELECTION_CRITERIA, build_candidates, choose, iv_check
from .panel import PanelResult, build_panel, screen_and_rank
from .provenance import QuoteStatus, SourceStatus, utcnow
from .report import FEATURE_LABELS, times_block, to_csv, to_html, to_json

log = logging.getLogger(__name__)


def attach_labels(md, panel: pd.DataFrame, cfg: Settings) -> pd.DataFrame:
    """Outcome labels from same-day regular-session bars. Used for training/evaluation ONLY."""
    days = sorted(panel["date"].unique())
    syms = sorted(panel["symbol"].unique())
    if hasattr(md, "truth"):
        t = md.truth(syms, days[0], days[-1])[["symbol", "date", "oc_ret", "vwap_frac_above", "vwap_frac_below", "px_entry", "px_exit", "open", "close"]]
        t = t.rename(columns={"open": "sess_open", "close": "sess_close"})
    else:
        from .labels import label_session
        rows = []
        for d in days:
            s = session(d)
            bars = md.intraday_bars(syms, d, s.open_utc, s.close_utc).data
            for sym, g in bars.groupby("symbol"):
                lab = label_session(g, cfg.labels.min_abs_return, cfg.labels.min_vwap_side_fraction)
                rows.append({"symbol": sym, "date": d, "oc_ret": lab["oc_ret"], "vwap_frac_above": lab["frac_above"],
                             "vwap_frac_below": lab["frac_below"], "sess_open": g["open"].iloc[0], "sess_close": g["close"].iloc[-1]})
        t = pd.DataFrame(rows)
    out = panel.merge(t, on=["symbol", "date"], how="left")
    out["label"] = apply_rule(out["oc_ret"], out["vwap_frac_above"], out["vwap_frac_below"],
                              cfg.labels.min_abs_return, cfg.labels.min_vwap_side_fraction)
    out.loc[out["oc_ret"].isna(), "label"] = None
    return out


class ModelStore:
    def __init__(self, root: str, db: Database):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = db

    def latest_before(self, d: date) -> Optional[FittedModel]:
        best = None
        for p in sorted(self.root.glob("*.pkl")):
            m = FittedModel.load(str(p))
            if pd.Timestamp(m.metrics.get("val_end", m.train_end)).date() < d and (best is None or m.metrics.get("val_end", "") > best.metrics.get("val_end", "")):
                best = m
        return best

    def save(self, m: FittedModel) -> str:
        path = self.root / f"{m.version}.pkl"
        m.save(str(path))
        self.db.save_model_version(m.version, m.kind, m.train_start, m.train_end,
                                   {"min_prob": m.min_prob, "min_margin": m.min_margin, "temperature": m.temperature,
                                    "features": m.features, **m.metrics})
        return str(path)


def train_model(md, fxsrc, cfg: Settings, before: date, store: Optional[ModelStore] = None) -> FittedModel:
    """Train on the most recent train+validation sessions that END before `before` (no same-day data)."""
    n_tr, n_val = cfg.backtest.train_sessions, cfg.backtest.validation_sessions
    end = prev_trading_day(before)
    days = trading_days(end - timedelta(days=int((n_tr + n_val) * 1.5) + 10), end)[-(n_tr + n_val):]
    pr = build_panel(md, fxsrc, days, cfg)
    if pr.panel.empty:
        crit = [w.replace("CRITICAL: ", "", 1) for w in pr.warnings if w.startswith("CRITICAL")]
        raise RuntimeError("training data unavailable: " + ("; ".join(crit) or "empty feature panel"))
    ranked = screen_and_rank(pr.panel, md, cfg)
    data = attach_labels(md, ranked[ranked["ineligible_reason"] == ""], cfg).dropna(subset=["label"])
    tr_days, val_days = days[:n_tr], days[n_tr:]
    tr, val = data[data["date"].isin(tr_days)], data[data["date"].isin(val_days)]
    feats = all_feature_columns(list(strat_mod.build(cfg.strategies).keys()))
    m, rep = train_select(tr, val, feats, cfg.signals, cfg.model_kind)
    m.metrics["val_end"] = str(val_days[-1])
    m.metrics["candidates"] = json.dumps(rep)
    if store:
        store.save(m)
    return m


def _market_summary(panel: pd.DataFrame) -> Dict[str, Any]:
    spy = panel[panel["symbol"] == "SPY"]
    if spy.empty:
        return {"text": "market context unavailable"}
    r = spy.iloc[0]
    text = f"SPY premarket {r['gap_pct'] * 100:+.2f}% vs prior close, 5d {r['ret_5d'] * 100:+.1f}%, 20d realized vol {r['rv20'] * 100:.0f}%"
    return {"text": text, "spy_gap_pct": float(r["gap_pct"] * 100), "spy_ret5_pct": float(r["ret_5d"] * 100), "spy_rv20": float(r["rv20"])}


def _strategy_rows(r: pd.Series, names: List[str]) -> List[Dict[str, Any]]:
    out = []
    for n in names:
        if f"sig_{n}" not in r:
            continue
        out.append({"name": n, "signal": int(r[f"sig_{n}"] or 0), "strength": round(float(r.get(f"str_{n}", 0) or 0), 3),
                    "event": str(r.get(f"event_{n}", "") or ""), "anchor_bar": int(r.get(f"anchor_{n}", -1) or -1),
                    "knowable_at": str(r.get("knowable_at")), "timeframe": "1D (completed daily bars)"})
    return out


def _clusters(srows: List[Dict[str, Any]]) -> List[List[str]]:
    states = {s["name"]: {"signal": s["signal"], "anchor": s["anchor_bar"]} for s in srows}
    return strat_mod.overlap_clusters(states)


class Pipeline:
    def __init__(self, cfg: Settings, db: Database, md, fxsrc, model_dir: Optional[str] = None):
        self.cfg, self.db, self.md, self.fx = cfg, db, md, fxsrc
        self.store = ModelStore(model_dir or str(Path(cfg.db_path).parent / "models"), db)

    # -------------------------------------------------------------- jobs
    def post_close_ingest(self, session_date: date, now: Optional[datetime] = None) -> Dict[str, Any]:
        """After the prior session closes: make sure a model trained on data before `session_date` exists and
        warm the caches. Restartable: completed stages are checkpointed in the jobs table."""
        job = "post_close_ingest"
        cp = self.db.acquire_job(job, str(session_date))
        if cp.get("done"):
            return cp
        try:
            if "model" not in cp:
                m = self.store.latest_before(session_date) or train_model(self.md, self.fx, self.cfg, session_date, self.store)
                cp["model"] = m.version
                self.db.checkpoint_job(job, str(session_date), cp)
            self.db.finish_job(job, str(session_date), True)
            return cp
        except Exception as e:
            self.db.finish_job(job, str(session_date), False, f"{type(e).__name__}: {e}")
            raise

    def retrain(self, session_date: date, now: Optional[datetime] = None) -> Dict[str, Any]:
        """Train a fresh model on the most recent sessions before `session_date` (the next session).
        Idempotent per session_date; on failure the previous model stays in use."""
        job = "retrain"
        cp = self.db.acquire_job(job, str(session_date), stale_after=timedelta(hours=12))
        if cp.get("done"):
            return cp
        try:
            m = train_model(self.md, self.fx, self.cfg, session_date, self.store)
            cp = {"model": m.version, "val_end": m.metrics.get("val_end"), "kind": m.kind}
            self.db.checkpoint_job(job, str(session_date), cp)
            self.db.finish_job(job, str(session_date), True)
            log.info("retrained model %s (validated through %s) for session %s", m.version, cp["val_end"], session_date)
            return cp
        except Exception as e:
            self.db.finish_job(job, str(session_date), False, f"{type(e).__name__}: {e}")
            raise

    def premarket(self, session_date: date, now: Optional[datetime] = None, publish: bool = True) -> Dict[str, Any]:
        existing = self.db.publication(str(session_date), "premarket")
        if existing:
            raise DuplicatePublication(f"premarket report for {session_date} already published ({existing['report_id']})")
        job = "premarket"
        cp = self.db.acquire_job(job, str(session_date))
        if cp.get("done") and cp.get("report_id"):
            return self.db.get_report(cp["report_id"])
        try:
            report = self.build_report(session_date, "premarket", now)
            self.db.save_report(report)
            self.db.checkpoint_job(job, str(session_date), {"report_id": report["report_id"]})
            if publish:
                self.publish(report)
            self.db.finish_job(job, str(session_date), True)
            return report
        except Exception as e:
            self.db.finish_job(job, str(session_date), False, f"{type(e).__name__}: {e}")
            raise

    def post_open(self, session_date: date, now: Optional[datetime] = None, publish: bool = True) -> Dict[str, Any]:
        """Second report after the open: re-checks option liquidity/pricing with fresh quotes. The directional
        forecast is copied unchanged from the saved premarket report (with its own timestamp)."""
        pre = self.db.published_report(str(session_date), "premarket")
        if pre is None:
            raise RuntimeError("no published premarket report to verify")
        if self.db.publication(str(session_date), "post_open"):
            raise DuplicatePublication(f"post_open report for {session_date} already published")
        now = now or utcnow()
        sess = session(session_date)
        rep = json.loads(json.dumps(pre))
        rep["report_id"] = f"{session_date}-post_open-{uuid.uuid4().hex[:8]}"
        rep["kind"] = "post_open"
        rep["premarket_report_id"] = pre["report_id"]
        rep["premarket_published_at"] = pre["published_at"]
        rep["created_at"] = now.isoformat()
        rep["title"] = f"Post-open verification — {session_date}"
        rep["note"] = ("Directional forecasts below are the frozen premarket forecasts; option liquidity/pricing were re-checked "
                       "and the opening-range check was added (" + (f"mode {self.cfg.opening_range.mode}" if self.cfg.opening_range.enabled else "disabled") + ").")
        for r in rep["rows"]:
            if r["direction_signal"] not in ("CALL", "PUT"):
                continue
            ch = self.md.option_chain(r["ticker"], now)
            bars = self.md.intraday_bars([r["ticker"]], session_date, sess.open_utc, now).data
            spot = float(bars["close"].iloc[-1]) if len(bars) else None
            orj = None
            if self.cfg.opening_range.enabled:
                orr = or_analyze(bars, sess, self.cfg.opening_range, now)
                orj = or_judge(r["direction_signal"], orr, self.cfg.opening_range)
                r["opening_range"] = {**orr, **orj}
            if ch.prov.status != SourceStatus.OK or spot is None:
                r["options"] = {"decision": "NO TRADE", "reason": f"option quotes unavailable ({ch.prov.detail})", "candidate": None}
                r["signal"] = "NO TRADE"
                r["quote_status"] = QuoteStatus.MISSING.value
                continue
            probs = {"up": r["prob_up"], "down": r["prob_down"], "range": r["prob_range"]}
            cands = build_candidates(ch.data, r["direction_signal"], spot, probs, r["_move_mag"], sess, now, self.cfg.options)
            r["options"] = choose(cands, iv_check(ch.data, spot, r["_move_mag"], sess, self.cfg.options), self.cfg.options)
            r["options"]["verified_at"] = now.isoformat()
            r["quote_status"] = (r["options"].get("candidate") or {}).get("legs", [{}])[0].get("quote_status", "missing")
            r["signal"] = r["direction_signal"] if r["options"]["decision"] in ("TRADE", "PROVISIONAL") else "NO TRADE"
            r["setup_quality"] = (r["options"].get("candidate") or {}).get("quality")
            if orj and orj["veto"] and r["signal"] != "NO TRADE":
                r["signal"] = "NO TRADE"
                r["reason"] = (r.get("reason") or "") + f"; vetoed after the open: {orj['note']}"
        rep["headline"]["counts"] = {k: sum(1 for x in rep["rows"] if x["signal"] == k) for k in ("CALL", "PUT", "NO TRADE")}
        self.db.save_report(rep)
        if publish:
            self.publish(rep)
        return rep

    def publish(self, report: Dict[str, Any]) -> None:
        self.db.publish(report["session_date"], report["kind"], report["report_id"], report["status"])
        out = Path(self.cfg.report_dir) / report["session_date"]
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{report['kind']}"
        (out / f"{stem}.json").write_text(to_json(report))
        (out / f"{stem}.csv").write_text(to_csv(report))
        (out / f"{stem}.html").write_text(to_html(report))
        notify(self.cfg, report)

    # -------------------------------------------------------------- report
    def build_report(self, d: date, kind: str, now: Optional[datetime] = None) -> Dict[str, Any]:
        cfg = self.cfg
        sess = session(d)
        publish_at = sess.publish_time(cfg.schedule.publish_minutes_before_open)
        cutoff = cutoff_for(d, cfg.schedule.publish_minutes_before_open)
        now = now or utcnow()
        warnings: List[str] = []
        rid = f"{d}-{kind}-{uuid.uuid4().hex[:8]}"
        base = {
            "report_id": rid, "session_date": str(d), "kind": kind, "created_at": now.isoformat(),
            "title": f"Intraday options research — {d:%A %b %d, %Y} (premarket)",
            "scheduled_publish_at": publish_at.astimezone(UTC).isoformat(),
            "published_at": max(publish_at, now).astimezone(UTC).isoformat(), **times_block(max(publish_at, now)),
            "late_publication": now > publish_at,
            "data_cutoff": cutoff.isoformat(), "data_cutoff_et": cutoff.astimezone(ET).strftime("%Y-%m-%d %I:%M %p ET"),
            "session_open_et": sess.open_et.strftime("%I:%M %p ET"), "session_close_et": sess.close_et.strftime("%I:%M %p ET"),
            "early_close": sess.early_close, "research_only": True,
        }
        model = self.store.latest_before(d)
        if model is None:
            try:
                model = train_model(self.md, self.fx, cfg, d, self.store)
            except Exception as e:  # pragma: no cover - surfaced in report
                if str(e).startswith("training data unavailable"):
                    warnings.append("CRITICAL: no model available: its training data could not be loaded (see below)")
                else:
                    warnings.append(f"CRITICAL: no model available ({type(e).__name__})")
        if model is not None:
            vend = pd.Timestamp(model.metrics.get("val_end", model.train_end)).date()
            age = (d - vend).days
            base["model_validated_through"] = str(vend)
            if age > cfg.schedule.stale_model_warn_days:
                warnings.append(f"Model is stale: validated through {vend} ({age} days before this session); "
                                "the weekly retrain has not run or failed")
        try:
            pr = build_panel(self.md, self.fx, [d], cfg)
        except Exception as e:
            pr = PanelResult(pd.DataFrame(), [f"CRITICAL: feature build failed ({type(e).__name__}: {e})"])
        warnings += pr.warnings
        for p in pr.provenance:
            self.db.log_provenance(str(d), p)
        if pr.panel.empty or model is None:
            return self._incomplete(base, warnings, model)
        ranked = screen_and_rank(pr.panel, self.md, cfg)
        top = ranked[ranked["in_top"]].sort_values("vol_rank").reset_index(drop=True)
        if top.empty:
            warnings.append("CRITICAL: no symbols passed the data and liquidity checks")
            return self._incomplete(base, warnings, model)
        if len(top) < cfg.universe.top_n:
            warnings.append(f"Only {len(top)} names passed eligibility checks (target {cfg.universe.top_n})")
        p = model.predict_proba(top)
        direction = decide(p, model.min_prob, model.min_margin)
        expl = model.explain(top)
        emove = expected_move(model, p, top["rv20"].to_numpy())
        names = list(strat_mod.build(cfg.strategies).keys())
        macro_today = [f"{e['event']} {e['time_et']} ET" for _, e in pr.macro.iterrows() if e["date"] == d] if len(pr.macro) else []
        news_status = pr.news_status.get(d, SourceStatus.UNAVAILABLE)
        fx_ok = pr.fx_status.get(d) == SourceStatus.OK
        rows = []
        for i, r in top.iterrows():
            pu, pdn, prg = (float(x) for x in p[i])
            dsig = str(direction[i])
            dq, dq_notes = "ok", []
            if not r["bars_current"]:
                dq, dq_notes = "bad", ["daily bars stale"]
            if not r["premarket_ok"]:
                dq = "bad"
                dq_notes.append("no premarket data by cutoff")
            if news_status != SourceStatus.OK:
                dq = "degraded" if dq == "ok" else dq
                dq_notes.append("news feed unavailable")
            if not fx_ok:
                dq = "degraded" if dq == "ok" else dq
                dq_notes.append("forex unavailable")
            reason_bits = []
            signal = dsig
            if dsig == "NO TRADE":
                top_p = max(pu, pdn)
                if top_p < model.min_prob:
                    reason_bits.append(f"weak signal: max(P up, P down) {top_p:.2f} < threshold {model.min_prob:.2f}")
                else:
                    reason_bits.append(f"conflicting signal: |P up − P down| {abs(pu - pdn):.2f} < margin {model.min_margin:.2f}")
            else:
                pp, po = (pu, pdn) if dsig == "CALL" else (pdn, pu)
                reason_bits.append(f"{dsig}: P({'up' if dsig == 'CALL' else 'down'}) {pp:.2f} ≥ {model.min_prob:.2f} and exceeds the opposite by {pp - po:.2f} ≥ {model.min_margin:.2f}")
            if dq == "bad" and signal != "NO TRADE":
                signal = "NO TRADE"
                reason_bits.append("vetoed: stale/missing data (" + ", ".join(dq_notes) + ")")
            if r.get("options_liquidity") == "insufficient" and signal != "NO TRADE":
                signal = "NO TRADE"
                reason_bits.append("vetoed: insufficient options liquidity")
            sup = expl[i]["toward_up"] if dsig != "PUT" else expl[i]["toward_down"]
            opp = expl[i]["toward_down"] if dsig != "PUT" else expl[i]["toward_up"]
            drivers = {"supporting": [FEATURE_LABELS.get(f, f) for f, _ in sup], "opposing": [FEATURE_LABELS.get(f, f) for f, _ in opp]}
            if drivers["supporting"]:
                reason_bits.append("for: " + ", ".join(drivers["supporting"]))
            if drivers["opposing"]:
                reason_bits.append("against: " + ", ".join(drivers["opposing"]))
            # options -----------------------------------------------------------
            move_mag = float(r["rv20"] / np.sqrt(252) * 0.75) if pd.notna(r["rv20"]) else 0.01
            opt: Dict[str, Any] = {"decision": "n/a", "reason": "no directional signal", "candidate": None,
                                   "selection_criteria": SELECTION_CRITERIA}
            qstatus = "n/a"
            if signal in ("CALL", "PUT"):
                ch = self.md.option_chain(r["symbol"], min(now, cutoff))
                self.db.log_provenance(str(d), ch.prov)
                if ch.prov.status != SourceStatus.OK or ch.data.empty:
                    opt = {"decision": "PROVISIONAL", "reason": f"no reference option quotes ({ch.prov.detail or ch.prov.status.value}); "
                           "contract to be selected after the open by the criteria", "candidate": None, "selection_criteria": SELECTION_CRITERIA}
                    qstatus = QuoteStatus.MISSING.value
                else:
                    cands = build_candidates(ch.data, signal, float(r["pm_last"]), {"up": pu, "down": pdn, "range": prg},
                                             move_mag, sess, min(now, cutoff), cfg.options)
                    opt = choose(cands, iv_check(ch.data, float(r["pm_last"]), move_mag, sess, cfg.options), cfg.options)
                    opt["selection_criteria"] = SELECTION_CRITERIA
                    opt["reference_quotes"] = {"feed": ch.prov.feed, "as_of": ch.prov.as_of.isoformat() if ch.prov.as_of else None,
                                               "note": "reference quotes only; fresh real-time quotes required to act"}
                    qstatus = (opt.get("candidate") or (opt.get("alternatives") or [{}])[0] or {}).get("legs", [{}])[0].get("quote_status", "missing") \
                        if (opt.get("candidate") or opt.get("alternatives")) else "missing"
                    if opt["decision"] == "NO TRADE":
                        signal = "NO TRADE"
                        reason_bits.append("contract check failed: " + opt["reason"])
                    else:
                        c = opt["candidate"]
                        reason_bits.append(f"options: {c['structure']} ({opt['decision'].lower()}), est. ${c['expected_pnl']:+.0f} vs max loss ${c['max_loss']:.0f}")
                    ivc = opt.get("iv_check")
                    if ivc:
                        reason_bits.append(f"options priced {ivc['regime']}: implied move {ivc['implied_move_pct']:.2f}% vs expected "
                                           f"{ivc['expected_move_pct']:.2f}% (x{ivc['ratio']:.2f})")
                    if opt.get("iv_tiebreak"):
                        reason_bits.append(opt["iv_tiebreak"])
            srows = _strategy_rows(r, names)
            clusters = _clusters(srows)
            scheduled = list(macro_today)
            risks = []
            if r.get("earn_today_amc"):
                risks.append("earnings after today's close")
                scheduled.append("earnings after close")
            if r.get("earn_today"):
                risks.append("earnings released before the open")
            if abs(r["gap_pct"]) > 3 * r["rv20"] / np.sqrt(252):
                risks.append(f"large premarket gap ({r['gap_pct'] * 100:+.1f}%)")
            if macro_today:
                risks.append("scheduled macro event: " + ", ".join(macro_today))
            if sess.early_close:
                risks.append("early close (1:00 p.m. ET)")
            risks += dq_notes
            fdir = 1 if dsig == "CALL" else -1 if dsig == "PUT" else 0
            news = summarize(pr.news_by_key.get((r["symbol"], d), []), fdir, news_status, scheduled)
            rows.append({
                "vol_rank": int(r["vol_rank"]), "ticker": r["symbol"], "company": r["name"], "exchange": r["exchange"],
                "sector": r["sector"], "index_tags": list(r["index_tags"]), "large_cap": bool(r["large_cap"]),
                "market_cap": float(r["market_cap"]) if pd.notna(r["market_cap"]) else None,
                "signal": signal, "direction_signal": dsig,
                "prob_up": round(pu, 4), "prob_down": round(pdn, 4), "prob_range": round(prg, 4),
                "directional_confidence": round(abs(pu - pdn), 4),
                "expected_move_pct": round(float(emove[i]) * 100, 3), "_move_mag": move_mag,
                "vol_score": round(float(r["vol_score"]), 4), "rv20": round(float(r["rv20"]), 4),
                "atr14_pct": round(float(r["atr14_pct"]) * 100, 3), "premarket_gap_pct": round(float(r["gap_pct"]) * 100, 3),
                "premarket_last": float(r["pm_last"]), "prior_close": float(r["close"]),
                "options_liquidity": r.get("options_liquidity"),
                "strategy_signals": srows, "overlap_clusters": clusters,
                "independent_evidence": sum(1 for c in clusters if c),
                "model_drivers": drivers, "news": news, "options": opt, "quote_status": qstatus,
                "setup_quality": (opt.get("candidate") or {}).get("quality"),
                "data_quality": dq, "major_risks": risks, "reason": "; ".join(reason_bits),
            })
        counts = {k: sum(1 for x in rows if x["signal"] == k) for k in ("CALL", "PUT", "NO TRADE")}
        fx_ctx = {}
        if fx_ok and len(top):
            t0 = top.iloc[0]
            fx_ctx = {"EUR/USD": float(t0["fx_eurusd_on"] * 100) if pd.notna(t0["fx_eurusd_on"]) else None,
                      "USD/JPY": float(t0["fx_usdjpy_on"] * 100) if pd.notna(t0["fx_usdjpy_on"]) else None,
                      "USD index (avg of 4 pairs)": float(t0["fx_usd_on"] * 100) if pd.notna(t0["fx_usd_on"]) else None}
        else:
            warnings.append("Forex context unavailable")
        mkt = _market_summary(pr.panel)
        critical = [w for w in warnings if w.startswith("CRITICAL")]
        rep = {
            **base, "status": "incomplete" if critical else "complete", "model_version": model.version,
            "model": {"kind": model.kind, "min_prob": model.min_prob, "min_margin": model.min_margin,
                      "temperature": round(model.temperature, 3), "train_window": [model.train_start, model.train_end],
                      "validated_through": model.metrics.get("val_end")},
            "headline": {"counts": counts, "market_summary": mkt["text"], "market": mkt, "forex": fx_ctx,
                         "macro_today": macro_today, "universe": {**pr.universe_counts.get(d, {}),
                                      "candidate_pool": int((ranked["symbol"].isin(["SPY", "QQQ"]) == False).sum()),
                                      "options_checked": int(ranked["options_liquidity"].isin(["ok", "unverified", "insufficient", "unknown"]).sum()),
                                      "ranked": int(len(top))}},
            "warnings": warnings, "rows": rows,
            "provenance": [p.to_dict() for p in pr.provenance],
            "strategy_docs": {n: s.describe() for n, s in strat_mod.build(cfg.strategies).items()},
        }
        self.db.log_predictions(str(d), kind, model.version, rows)
        return rep

    def _incomplete(self, base: Dict[str, Any], warnings: List[str], model: Optional[FittedModel]) -> Dict[str, Any]:
        return {**base, "status": "incomplete", "model_version": model.version if model else "none", "model": {},
                "headline": {"counts": {"CALL": 0, "PUT": 0, "NO TRADE": 0}, "market_summary": "unavailable", "forex": {},
                             "macro_today": []},
                "warnings": warnings + ["INCOMPLETE: no picks are shown. Previous sessions' picks are NOT carried forward."],
                "rows": [], "provenance": [], "strategy_docs": {}}
