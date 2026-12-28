"""Overnight workflow: ingest -> features -> rank -> forecast -> news -> options -> report -> publish."""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import uuid
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import regimes
from . import strategies as strat_mod
from .calendar import ET, UTC, is_trading_day, next_trading_day, prev_trading_day, session, trading_days
from .config import Settings
from .db import Database, DuplicatePublication
from .features import all_feature_columns, cutoff_for
from .horizons import HorizonStore, open_returns
from .labels import CLASSES, apply_rule
from .model import FittedModel, decide, expected_move, train_select
from .news import summarize
from .notify import notify
from .opening_range import analyze as or_analyze, judge as or_judge
from .options import SELECTION_CRITERIA, build_candidates, choose, iv_check
from .panel import PanelResult, build_panel, screen_and_rank
from .provenance import QuoteStatus, SourceStatus, utcnow
from .filings import filing_notes
from .technical import CANDIDATES, candidate_columns
from .report import FEATURE_LABELS, publication_times, times_block, to_csv, to_html, to_json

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
            bars = md.intraday_bars(sorted(panel.loc[panel["date"] == d, "symbol"].unique()), d, s.open_utc, s.close_utc).data
            for sym, g in bars.groupby("symbol"):
                lab = label_session(g, cfg.labels.min_abs_return, cfg.labels.min_vwap_side_fraction)
                rows.append({"symbol": sym, "date": d, "oc_ret": lab["oc_ret"], "vwap_frac_above": lab["frac_above"],
                             "vwap_frac_below": lab["frac_below"], "sess_open": g["open"].iloc[0], "sess_close": g["close"].iloc[-1],
                             **open_returns(g, s.open_utc)})
        t = pd.DataFrame(rows)
    out = panel.merge(t, on=["symbol", "date"], how="left")
    out["label"] = apply_rule(out["oc_ret"], out["vwap_frac_above"], out["vwap_frac_below"],
                              cfg.labels.min_abs_return, cfg.labels.min_vwap_side_fraction)
    out.loc[out["oc_ret"].isna(), "label"] = None
    return out


MAX_CHALLENGERS = 5       # one retrain can register: all sources, pruned, weighted, expanded, combined
CHAMPION_EVENTS = ("promoted", "rolled_back", "baseline_champion")


def model_data_end(m: FittedModel) -> date:
    return pd.Timestamp(m.metrics.get("data_end") or m.metrics.get("val_end") or m.train_end).date()


class ModelStore:
    """Model files plus an append-only registry of champion/challenger events (model_events)."""

    def __init__(self, root: str, db: Database):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = db
        self._cache: Dict[str, FittedModel] = {}

    def load(self, version: str) -> Optional[FittedModel]:
        if version not in self._cache:
            p = self.root / f"{version}.pkl"
            if not p.exists():
                return None
            self._cache[version] = FittedModel.load(str(p))
        return self._cache[version]

    def latest_before(self, d: date) -> Optional[FittedModel]:
        """Newest model whose data ends before d (legacy selection, used only before any registry event exists)."""
        best = None
        for p in sorted(self.root.glob("*.pkl")):
            m = FittedModel.load(str(p))
            if model_data_end(m) < d and (best is None or model_data_end(m) > model_data_end(best)):
                best = m
        return best

    def save(self, m: FittedModel) -> str:
        path = self.root / f"{m.version}.pkl"
        m.save(str(path))
        self._cache[m.version] = m
        self.db.save_model_version(m.version, m.kind, m.train_start, m.train_end,
                                   {"min_prob": m.min_prob, "min_margin": m.min_margin, "temperature": m.temperature,
                                    "features": m.features, **m.metrics})
        return str(path)

    # ------------------------------------------------------------------ registry
    def events(self) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.db.conn.execute("SELECT * FROM model_events ORDER BY id")]

    def add_event(self, version: str, event: str, effective_from: Optional[str], detail: Dict[str, Any]) -> None:
        self.db.conn.execute("INSERT INTO model_events(created_at, version, event, effective_from, detail) VALUES (?,?,?,?,?)",
                             (utcnow().isoformat(), version, event, effective_from, json.dumps(detail, default=str)))

    def has_registry(self) -> bool:
        return self.db.conn.execute("SELECT 1 FROM model_events WHERE event IN (?,?,?) LIMIT 1", CHAMPION_EVENTS).fetchone() is not None

    def champion_version_for(self, d: date) -> Optional[str]:
        rows = self.db.conn.execute(
            "SELECT version FROM model_events WHERE event IN (?,?,?) AND COALESCE(effective_from, '') <= ? ORDER BY id DESC",
            (*CHAMPION_EVENTS, str(d))).fetchall()
        for r in rows:
            m = self.load(r["version"])
            if m is not None and model_data_end(m) < d:
                return r["version"]
        return None

    def champion_for(self, d: date) -> Optional[FittedModel]:
        """The published model for session d. Before the registry has any champion event, falls back to the newest
        model (legacy behaviour)."""
        if not self.has_registry():
            return self.latest_before(d)
        v = self.champion_version_for(d)
        return self.load(v) if v else None

    def challengers_for(self, d: date, limit: int = MAX_CHALLENGERS) -> List[FittedModel]:
        """Challengers registered on or before d that were not yet promoted or rejected (run in shadow)."""
        champ = self.champion_version_for(d) if self.has_registry() else None
        ev = self.events()
        decided = {e["version"] for e in ev if e["event"] in ("promoted", "rejected", "rolled_back", "baseline_champion")}
        out = []
        for e in reversed(ev):
            if e["event"] != "registered_challenger" or e["version"] in decided or e["version"] == champ:
                continue
            if (e["effective_from"] or "") > str(d):
                continue
            m = self.load(e["version"])
            if m is not None and model_data_end(m) < d and m.version not in {x.version for x in out}:
                out.append(m)
            if len(out) >= limit:
                break
        return out

    def ensure_baseline(self, d: date) -> Optional[str]:
        """First use of the registry: record the model currently in use as the baseline champion."""
        if self.has_registry():
            return None
        m = self.latest_before(d)
        if m is None:
            return None
        self.add_event(m.version, "baseline_champion", "1900-01-01",
                       {"reason": "model in use when the champion/challenger registry was introduced"})
        return m.version

    def previous_champion(self, d: date) -> Optional[str]:
        cur = self.champion_version_for(d)
        seen = []
        for r in self.db.conn.execute("SELECT version FROM model_events WHERE event IN (?,?,?) ORDER BY id DESC", CHAMPION_EVENTS):
            if r["version"] != cur and r["version"] not in seen and self.load(r["version"]) is not None:
                return r["version"]
            seen.append(r["version"])
        return None

    def rollback(self, d: date, reason: str, detail: Optional[Dict[str, Any]] = None) -> Optional[str]:
        prev = self.previous_champion(d)
        if prev is None:
            return None
        self.add_event(prev, "rolled_back", str(d), {"reason": reason, "replaced": self.champion_version_for(d), **(detail or {})})
        return prev


def training_windows(cfg: Settings, before: date) -> Dict[str, List[date]]:
    """Chronological split ending at the last session before `before`:
    train | embargo | validation (calibration + thresholds) | embargo | locked holdout (never fitted or tuned on)."""
    n_tr, n_val = cfg.backtest.train_sessions, cfg.backtest.validation_sessions
    n_ho, emb = cfg.research.holdout_sessions, max(0, cfg.backtest.embargo_sessions)
    total = n_tr + emb + n_val + (emb + n_ho if n_ho else 0)
    end = prev_trading_day(before)
    days = trading_days(end - timedelta(days=int(total * 1.5) + 10), end)[-total:]
    tr = days[:n_tr]
    val = days[n_tr + emb:n_tr + emb + n_val]
    ho = days[-n_ho:] if n_ho else []
    return {"all": days, "train": tr, "validation": val, "holdout": ho}


def research_asof(now: datetime) -> date:
    """First session that has not finished at `now`. Training data may only use sessions before it."""
    d = now.astimezone(ET).date()
    if is_trading_day(d) and now >= session(d).close_utc + DATA_SETTLE:
        return next_trading_day(d)
    return d if is_trading_day(d) else next_trading_day(d)


DATA_SETTLE = timedelta(minutes=45)      # wait this long after a close before its bars count as final


def _build_days(md, fxsrc, cfg: Settings, days: List[date]) -> Tuple[pd.DataFrame, List[date]]:
    """Labelled rows for `days`, plus the days on which news, FX or premarket prices were down (not safe to reuse)."""
    open_days = [d for d in days if session(d).close_utc > utcnow()]
    if open_days:
        raise ValueError(f"session {open_days[0]} has not closed yet; its outcome labels would be wrong")
    pr = build_panel(md, fxsrc, days, cfg)
    if pr.panel.empty:
        crit = [w.replace("CRITICAL: ", "", 1) for w in pr.warnings if w.startswith("CRITICAL")]
        raise RuntimeError("training data unavailable: " + ("; ".join(crit) or "empty feature panel"))
    ranked = screen_and_rank(pr.panel, md, cfg)
    data = attach_labels(md, ranked[ranked["ineligible_reason"] == ""], cfg).dropna(subset=["label"])
    degraded = [d for d in days if SourceStatus.UNAVAILABLE in (pr.news_status.get(d), pr.fx_status.get(d))
                or d in pr.premarket_down]
    short = short_days(data.groupby("date")["symbol"].count().reindex(days, fill_value=0))
    if short:
        log.warning("sessions with far fewer labelled names than the days before them, marked for rebuilding: %s",
                    ", ".join(str(d) for d in short))
    return data, sorted(set(degraded) | set(short))


def short_days(counts: pd.Series, window: int = 10, ratio: float = 0.6) -> List[date]:
    """Sessions whose labelled-name count is below `ratio` of the median of the `window` sessions before them, which
    points to a partial download rather than a real change. They are kept but rebuilt at the next retrain."""
    c = counts.sort_index()
    med = c.shift(1).rolling(window, min_periods=3).median()
    return [d for d, n, m in zip(c.index, c.to_numpy(), med.to_numpy()) if np.isfinite(m) and n < ratio * m]


def build_training_data(md, fxsrc, cfg: Settings, before: date) -> Tuple[pd.DataFrame, Dict[str, List[date]]]:
    """Point-in-time features and outcome labels for every session in the training windows (full download)."""
    win = training_windows(cfg, before)
    data, _ = _build_days(md, fxsrc, cfg, win["all"])
    return data, win


def dataset_fingerprint(md, cfg: Settings) -> str:
    """Changes whenever saved rows would no longer match freshly built ones: data settings, feature code, CSV inputs."""
    src = Path(__file__).parent
    files = [src / n for n in ("panel.py", "features.py", "labels.py", "news.py", "technical.py", "filings.py")]
    files += sorted((src / "strategies").glob("*.py")) + sorted((src / "data").glob("*.py"))
    csv_dir = getattr(md, "csv_dir", None)
    files += sorted(Path(csv_dir).glob("*.csv")) if csv_dir else []
    c = cfg.to_dict()
    h = hashlib.sha1(json.dumps({
        "mode": cfg.data_mode, "feed": getattr(md, "stock_feed", md.name), "fx_pairs": cfg.fx_pairs,
        "universe": c["universe"], "labels": c["labels"], "strategies": c["strategies"],
        "publish_minutes": cfg.schedule.publish_minutes_before_open,
        "prior_session_bars": cfg.research.prior_session_bars,
        "sec": bool(getattr(getattr(md, "sec", None), "configured", False)),
        "label_code": inspect.getsource(attach_labels) + inspect.getsource(open_returns)}, sort_keys=True, default=str).encode())
    for f in files:
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:16]


def overlap_agreement(old: pd.DataFrame, new: pd.DataFrame, feats: List[str]) -> Dict[str, Any]:
    """Compare saved rows with the same sessions built again: same names, same labels, same feature values?"""
    key = ["symbol", "date"]
    m = old.merge(new, on=key, how="inner", suffixes=("_old", "_new"))
    union = len(old) + len(new) - len(m)
    if not len(m):
        return {"rows": 0, "names": 0.0, "labels": 0.0, "features": {}, "worst_feature": None, "worst": 0.0}
    agree = {}
    for f in feats:
        if f + "_old" not in m or f + "_new" not in m:
            agree[f] = 0.0
            continue
        a, b = m[f + "_old"].astype(float).to_numpy(), m[f + "_new"].astype(float).to_numpy()
        tol = 1e-6 + 0.01 * np.maximum(np.abs(a), np.abs(b))
        agree[f] = float(((np.abs(a - b) <= tol) | (np.isnan(a) & np.isnan(b))).mean())
    worst = min(agree, key=agree.get)
    return {"rows": int(len(m)), "names": len(m) / union, "labels": float((m["label_old"] == m["label_new"]).mean()),
            "features": agree, "worst_feature": worst, "worst": agree[worst]}


OVERLAP_MIN = {"names": 0.95, "labels": 0.98, "worst": 0.95}


def _reusable(blob: Optional[Dict[str, Any]], win: Dict[str, List[date]], fingerprint: str,
              cfg: Settings) -> Tuple[List[date], str]:
    """Saved sessions that can be reused for this window, or ([], reason) when a full rebuild is needed."""
    rc = cfg.research
    if not rc.reuse_dataset:
        return [], "reuse is turned off"
    if not blob:
        return [], "no saved history"
    if blob.get("fingerprint") != fingerprint:
        return [], "settings, feature code or input files changed since the history was saved"
    if utcnow() - pd.Timestamp(blob["full_built_at"]).to_pydatetime() > timedelta(days=rc.dataset_full_refresh_days):
        return [], f"last full download is more than {rc.dataset_full_refresh_days} days old"
    built = pd.Timestamp(blob["built_at"]).to_pydatetime()
    saved = {date.fromisoformat(x) for x in blob["windows"]["all"]}
    recent = set(win["all"][-10:])                       # outages older than this are kept rather than re-downloaded
    bad = {date.fromisoformat(x) for x in blob.get("degraded", [])} & recent
    keep = [d for d in win["all"] if d in saved and d not in bad and session(d).close_utc + DATA_SETTLE <= built]
    if len(keep) <= rc.dataset_overlap_sessions:
        return [], "saved history does not cover this window"
    if [d for d in win["all"] if d not in keep and d < keep[-1] and d not in recent]:
        return [], "saved history has gaps"
    return keep, ""


def load_or_build_training_data(md, fxsrc, cfg: Settings, before: date) -> Tuple[pd.DataFrame, Dict[str, List[date]], Dict[str, Any]]:
    """Training data for sessions before `before`, downloading only what the saved history lacks.

    The last few saved sessions are always rebuilt and compared with the saved rows. If they disagree, the saved
    history is not trusted and everything is downloaded again. The result is saved for the next run."""
    win = training_windows(cfg, before)
    fp = dataset_fingerprint(md, cfg)
    feats = all_feature_columns(list(strat_mod.build(cfg.strategies).keys())) + candidate_columns()
    try:
        blob = load_cached_dataset(cfg)
    except Exception as e:
        log.warning("saved training history is unreadable (%s)", type(e).__name__)
        blob = None
    keep, why = _reusable(blob, win, fp, cfg)
    started = utcnow()
    if keep:
        k = cfg.research.dataset_overlap_sessions
        overlap = keep[-k:] if k else []
        old = blob["data"][blob["data"]["date"].isin(set(keep))]
        todo = [d for d in win["all"] if d not in set(keep)] + overlap
        fresh, degraded = _build_days(md, fxsrc, cfg, sorted(todo)) if todo else (old.iloc[0:0], [])
        agr = overlap_agreement(old[old["date"].isin(set(overlap))], fresh[fresh["date"].isin(set(overlap))], feats) if k else None
        if agr is None or all(agr[m] >= v for m, v in OVERLAP_MIN.items()):
            data = pd.concat([old[~old["date"].isin(set(todo))], fresh], ignore_index=True)
            data = data.sort_values(["date", "symbol"], kind="stable").reset_index(drop=True)
            info = {"mode": "incremental", "reused_sessions": len(keep) - len(overlap), "built_sessions": len(todo),
                    "overlap_check": {x: agr[x] for x in ("rows", "names", "labels", "worst_feature", "worst")} if agr else None}
            older = [x for x in blob.get("degraded", []) if date.fromisoformat(x) not in set(todo)]
            cache_dataset(cfg, data, win, fingerprint=fp, built_at=started, full_built_at=blob["full_built_at"],
                          degraded=older + [str(d) for d in degraded])
            log.info("training history: reused %d sessions, built %d; overlap check %s", info["reused_sessions"],
                     info["built_sessions"], info["overlap_check"])
            return data, win, info
        why = (f"saved sessions no longer match freshly built ones (names {agr['names']:.1%}, labels {agr['labels']:.1%}, "
               f"{agr['worst_feature']} {agr['worst']:.1%})")
    log.info("training history: full download (%s)", why)
    started = utcnow()
    data, degraded = _build_days(md, fxsrc, cfg, win["all"])
    cache_dataset(cfg, data, win, fingerprint=fp, built_at=started, full_built_at=started, degraded=[str(d) for d in degraded])
    return data, win, {"mode": "full", "reason": why, "reused_sessions": 0, "built_sessions": len(win["all"])}


def cache_dataset(cfg: Settings, data: pd.DataFrame, win: Dict[str, List[date]], keep: int = 4, fingerprint: str = "",
                  built_at: Optional[datetime] = None, full_built_at: Any = None,
                  degraded: Optional[List[str]] = None) -> Optional[str]:
    """Save the labelled dataset for reuse. Written to a temporary file first so a crash cannot leave a torn file."""
    try:
        d = Path(cfg.db_path).parent / "datasets"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"dataset-{win['all'][-1]}.pkl.gz"
        built_at = built_at or utcnow()
        tmp = d / f".{path.name}.tmp"
        pd.to_pickle({"data": data, "windows": {k: [str(x) for x in v] for k, v in win.items()},
                      "synthetic": cfg.data_mode == "fixtures", "fingerprint": fingerprint, "built_at": str(built_at),
                      "full_built_at": str(full_built_at or built_at), "degraded": list(degraded or [])}, tmp, compression="gzip")
        tmp.replace(path)
        for old in sorted(d.glob("dataset-*.pkl.gz"))[:-keep]:
            old.unlink()
        return str(path)
    except Exception as e:  # caching is an optimisation; never fail training over it
        log.warning("could not cache training dataset: %s", type(e).__name__)
        return None


def load_cached_dataset(cfg: Settings, path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    d = Path(cfg.db_path).parent / "datasets"
    p = Path(path) if path else (sorted(d.glob("dataset-*.pkl.gz"))[-1] if d.exists() and list(d.glob("dataset-*.pkl.gz")) else None)
    return pd.read_pickle(p, compression="gzip") if p and p.exists() else None


def attribution_kind(cfg: Settings, champion: Optional[FittedModel]) -> str:
    """Model type to measure sources on: the published model's own type unless the config names one."""
    k = cfg.research.attribution_model
    return (champion.kind if champion is not None else "logistic") if k == "champion" else k


def train_model(md, fxsrc, cfg: Settings, before: date, store: Optional[ModelStore] = None,
                features: Optional[List[str]] = None, prepared: Optional[Tuple[pd.DataFrame, Dict[str, List[date]]]] = None,
                note: str = "", source_weights: Optional[Dict[str, float]] = None) -> FittedModel:
    """Fit on the train window, calibrate and tune thresholds on the validation window, and score the locked
    holdout for the record. Uses only sessions that END before `before` (no same-day data)."""
    data, win = prepared if prepared is not None else build_training_data(md, fxsrc, cfg, before)
    tr = data[data["date"].isin(win["train"])]
    val = data[data["date"].isin(win["validation"])]
    feats = features or all_feature_columns(list(strat_mod.build(cfg.strategies).keys()))
    m, rep = train_select(tr, val, feats, cfg.signals, cfg.model_kind, source_weights=source_weights,
                          n_members=cfg.research.weighted_members)
    m.metrics["val_end"] = str(win["validation"][-1])
    m.metrics["data_end"] = str(win["all"][-1])
    m.metrics["holdout_window"] = json.dumps([str(win["holdout"][0]), str(win["holdout"][-1])]) if win["holdout"] else ""
    m.metrics["candidates"] = json.dumps(rep)
    m.metrics["n_features"] = len(feats)
    m.metrics["stock_feed"] = getattr(md, "stock_feed", getattr(md, "name", ""))
    if note:
        m.metrics["note"] = note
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
        self.horizons = HorizonStore(self.store.root)
        self._journal_ctx: Dict[str, Dict[str, Any]] = {}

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
                m = self.champion_or_bootstrap(session_date)
                cp["model"] = m.version
                self.db.checkpoint_job(job, str(session_date), cp)
            self.db.finish_job(job, str(session_date), True)
            return cp
        except Exception as e:
            self.db.finish_job(job, str(session_date), False, f"{type(e).__name__}: {e}")
            raise

    def champion_or_bootstrap(self, d: date) -> FittedModel:
        """The champion for session d; if no model exists at all, train one and record it as the bootstrap champion."""
        m = self.store.champion_for(d)
        if m is not None:
            return m
        m = train_model(self.md, self.fx, self.cfg, d, self.store, note="bootstrap")
        self.store.add_event(m.version, "promoted", "1900-01-01", {"reason": "bootstrap: no model existed"})
        return m

    def retrain(self, session_date: date, now: Optional[datetime] = None) -> Dict[str, Any]:
        """Weekly research cycle for the next session `session_date`:
        1. update the saved labelled dataset with the new sessions (full rebuild if it cannot be trusted);
        2. measure each research source's out-of-sample contribution on the published model's own type (never using
           the locked holdout);
        3. compare last week's shadow challengers with the champion on the locked holdout and promote only if every
           predeclared rule passes;
        4. train new challengers to run in shadow next week: all sources, one without the sources that hurt, one
           that gives each source influence in proportion to its evidence, one that adds any candidate indicators
           that improved out-of-sample forecasts, and one that adds every measurable candidate at once;
        5. retrain and measure the other forecast horizons.
        Idempotent per session_date; on failure the champion stays in use."""
        from . import attribution as attr_mod
        from . import promotion
        from .metrics import compare_roles
        from .outcomes import joined
        from .sources import drop_sources
        job = "retrain"
        rc = self.cfg.research
        cp = self.db.acquire_job(job, str(session_date), stale_after=timedelta(hours=12))
        if cp.get("done"):
            return cp
        try:
            data, win, ds_info = load_or_build_training_data(self.md, self.fx, self.cfg, session_date)
            feats = all_feature_columns(list(strat_mod.build(self.cfg.strategies).keys()))
            self.store.ensure_baseline(session_date)
            champ0 = self.store.champion_for(session_date)
            feats += [f for f in (champ0.features if champ0 else []) if f not in feats]     # keep indicators admitted earlier
            synthetic = self.cfg.data_mode == "fixtures"
            # 2. source attribution on train + validation days only
            attr = None
            if rc.attribution_enabled:
                pre = data[~data["date"].isin(set(win["holdout"]))]
                try:
                    attr = attr_mod.run_ablation(pre, feats, rc, embargo=self.cfg.backtest.embargo_sessions,
                                                 kind=attribution_kind(self.cfg, self.store.champion_for(session_date)),
                                                 db=self.db, synthetic=synthetic)
                except ValueError as e:      # not enough history for the requested folds
                    log.warning("source attribution skipped: %s", e)
                try:
                    attr_mod.prospective(self.db, "champion", store=True)
                except Exception:
                    log.exception("prospective source check failed")
            # 3. promotion decision for last week's challengers
            decisions = []
            champion = self.store.champion_for(session_date)
            prev = self.store.challengers_for(session_date) if rc.challengers_enabled else []
            if prev:
                ho = data[data["date"].isin(set(win["holdout"]))]
                jd = joined(self.db)
                shadow = {c.version: compare_roles(jd, champion.version, c.version) for c in prev} if champion else {}
                manual = {}
                if champion:
                    try:
                        from .ondemand import manual_population
                        mp = manual_population(self.db)
                        if len(mp):
                            mp = mp[(mp["learning_eligible"] == 1) & ~mp["in_top50"]]
                            ch_rows = joined(self.db, "challenger", kind="manual")
                            both = pd.concat([mp.assign(role="champion"), ch_rows], ignore_index=True)
                            manual = {c.version: compare_roles(both, champion.version, c.version) for c in prev}
                    except Exception:
                        log.exception("manual-research comparison failed; promotion uses the Top 50 rules only")
                decisions = promotion.decide_promotion(champion, prev, ho, rc, session_date, shadow, manual,
                                                       self.cfg.ondemand)
                for dcs in decisions:
                    self.store.add_event(dcs["version"], "promoted" if dcs["promote"] else "rejected",
                                         str(session_date) if dcs["promote"] else None, dcs)
            # 4. new challengers
            new = []
            if rc.challengers_enabled or self.store.champion_version_for(session_date) is None:
                m_all = train_model(self.md, self.fx, self.cfg, session_date, self.store, features=feats,
                                    prepared=(data, win), note="all sources")
                new.append((m_all, {"sources": "all"}))
                drop = attr_mod.pruned_sources(attr, rc.prune_no_evidence) if attr else []
                keep = drop_sources(feats, drop)
                if drop and keep:
                    m_pr = train_model(self.md, self.fx, self.cfg, session_date, self.store, features=keep,
                                       prepared=(data, win), note="pruned: " + ", ".join(drop))
                    if m_pr.version != m_all.version:
                        new.append((m_pr, {"sources": "pruned", "dropped": drop}))
                weights = attr_mod.source_weights(attr, rc.weighted_floor) if attr and rc.weighted_challenger else {}
                if len(set(weights.values())) > 1:
                    try:
                        m_w = train_model(self.md, self.fx, self.cfg, session_date, self.store, features=feats,
                                          prepared=(data, win), note="source-weighted", source_weights=weights)
                        new.append((m_w, {"sources": "weighted", "weights": weights}))
                    except Exception:      # an extra candidate must never cost the weekly cycle its other results
                        log.exception("source-weighted challenger failed")
                admission = self._admission(data, win, feats, session_date, synthetic) if rc.admission_enabled else None
                if admission and admission["admitted"]:
                    extra = [c for s in admission["admitted"] for c in admission["sources"][s]["features"]]
                    m_x = train_model(self.md, self.fx, self.cfg, session_date, self.store, features=feats + extra,
                                      prepared=(data, win), note="added: " + ", ".join(admission["admitted"]))
                    new.append((m_x, {"sources": "expanded", "added": admission["admitted"]}))
                if rc.combined_challenger:
                    try:
                        m_c = self._combined_challenger(data, win, feats, session_date)
                        if m_c is not None and m_c[0].version not in {m.version for m, _ in new}:
                            new.append(m_c)
                    except Exception:      # an extra candidate must never cost the weekly cycle its other results
                        log.exception("combined challenger failed")
            for m, info in new:
                self.store.add_event(m.version, "registered_challenger", str(session_date),
                                     {**info, "attribution_run": (attr or {}).get("run_id") or (attr or {}).get("reused_run"), "data_end": m.metrics.get("data_end")})
            if self.store.champion_version_for(session_date) is None and new:
                self.store.add_event(new[0][0].version, "promoted", str(session_date),
                                     {"reason": "bootstrap: no champion existed"})
            champ = self.store.champion_for(session_date)
            cp = {"champion": champ.version if champ else None,
                  "model": champ.version if champ else None,
                  "data_end": str(win["all"][-1]), "val_end": str(win["validation"][-1]),
                  "challengers": [m.version for m, _ in new],
                  "promoted": [d["version"] for d in decisions if d["promote"]],
                  "rejected": [d["version"] for d in decisions if not d["promote"]],
                  "attribution_run": (attr or {}).get("run_id"),
                  "attribution_summary": (attr or {}).get("summary"), "dataset": ds_info}
            if rc.horizons_enabled:
                cp["horizons"] = self.train_horizons(data, win, feats, synthetic)
                try:
                    from . import implied_test
                    cp["implied_move_test"] = implied_test.run(self.db, rc, store=True)["verdict"]
                except Exception:
                    log.exception("implied-move test failed")
            self.db.checkpoint_job(job, str(session_date), cp)
            self.db.finish_job(job, str(session_date), True)
            log.info("research cycle for %s: champion %s, new challengers %s, promoted %s", session_date,
                     cp["champion"], cp["challengers"], cp["promoted"])
            return cp
        except Exception as e:
            self.db.finish_job(job, str(session_date), False, f"{type(e).__name__}: {e}")
            raise

    def _combined_challenger(self, data, win, feats, session_date) -> Optional[Tuple[FittedModel, Dict[str, Any]]]:
        """One model with every candidate source that has enough history, whether or not it passed alone: weak sources
        can help together. Passing nothing beforehand is safe because it only runs in shadow and must beat the
        champion under the same promotion rules as any other challenger."""
        from .attribution import days_with_data
        seen = data[~data["date"].isin(set(win["holdout"]))]
        added = {}
        for src, cols in CANDIDATES.items():
            cols = [c for c in cols if c in seen and c not in feats]
            if cols and days_with_data(seen, cols) >= self.cfg.research.attribution_min_train_sessions:
                added[src] = cols
        if not added:
            return None
        m = train_model(self.md, self.fx, self.cfg, session_date, self.store,
                        features=feats + [c for cols in added.values() for c in cols],
                        prepared=(data, win), note="combined: " + ", ".join(added))
        return m, {"sources": "combined", "added": list(added)}

    def _admission(self, data, win, feats, session_date, synthetic) -> Optional[Dict[str, Any]]:
        from .attribution import run_admission
        try:
            return run_admission(data[~data["date"].isin(set(win["holdout"]))], feats, CANDIDATES, self.cfg.research,
                                 self.cfg.backtest.embargo_sessions, attribution_kind(self.cfg, self.store.champion_for(session_date)),
                                 self.db, synthetic)
        except Exception:              # extra research must never cost the weekly cycle its main results
            log.exception("candidate indicator test failed")
            return None

    def train_horizons(self, data: pd.DataFrame, win: Dict[str, List[date]], feats: List[str], synthetic: bool = False) -> Dict[str, Any]:
        """Retrain one model per extra horizon and measure each horizon's walk-forward skill."""
        from . import horizons as hz
        out: Dict[str, Any] = {"trained": [], "skipped": []}
        try:
            data = hz.with_daily_returns(self.md, data)
        except Exception as e:
            log.warning("longer horizons skipped: %s", e)
        for name in hz.available(data):
            try:
                m = hz.train(data, win, self.cfg, name, feats)
                if m is not None:
                    self.horizons.save(m)
                out["trained" if m is not None else "skipped"].append(name)
            except Exception:
                log.exception("horizon %s could not be trained", name)
                out["skipped"].append(name)
        if self.cfg.research.horizon_study_enabled:
            try:
                st = hz.study(data[~data["date"].isin(set(win["holdout"]))], {"current inputs": feats}, self.cfg.research,
                              ["logistic", "tree"], self.cfg.backtest.embargo_sessions, self.db, synthetic)
                out["study"] = st.get("run_id")
                out["direction_skill"] = sorted({r["horizon"] for r in st["rows"] if r["verdict"] == "direction skill"})
            except Exception:
                log.exception("horizon study failed")
        return out

    def evaluate_outcomes(self, now: Optional[datetime] = None) -> Dict[str, Any]:
        """Score matured predictions and run the champion's prospective health check (auto-rollback)."""
        from . import option_history, outcomes, promotion
        now = now or utcnow()
        try:
            opt = option_history.evaluate(self.db, self.cfg, now)
        except Exception:                       # option scoring must not block the underlying outcomes
            log.exception("option outcome scoring failed")
            opt = {"error": 1}
        stats = outcomes.evaluate(self.db, self.md, self.cfg, now)
        stats["options"] = opt
        try:
            from . import horizons as hz
            stats["horizons"] = hz.evaluate(self.db, self.md, self.cfg, now)
        except Exception:
            log.exception("horizon outcome scoring failed")
        rc = self.cfg.research
        nxt = now.astimezone(ET).date() + timedelta(days=1)
        champ_v = self.store.champion_version_for(nxt) if self.store.has_registry() else None
        if rc.auto_rollback and champ_v:
            why = promotion.rollback_due(self.db, champ_v, rc)
            if why:
                prev = self.store.rollback(nxt, "prospective log loss worse than a uniform forecast", why)
                stats["rolled_back_to"] = prev
                log.warning("champion %s rolled back to %s: %s", champ_v, prev, why)
        return stats

    def collect_options(self, session_date: date, slot: str, now: Optional[datetime] = None) -> Dict[str, Any]:
        """Read and store option quotes for today's published names (slot: entry or exit)."""
        from . import option_history
        job = f"option_quotes_{slot}"
        cp = self.db.acquire_job(job, str(session_date))
        if cp.get("done"):
            return cp
        try:
            st = option_history.collect(self.db, self.md, self.cfg, session_date, slot, now or utcnow())
            if st["names"] and not st["stored"] and st["unavailable"]:
                raise RuntimeError(f"no option chain could be read for {st['unavailable']} names")
            self.db.checkpoint_job(job, str(session_date), st)
            self.db.finish_job(job, str(session_date), True)
            log.info("option quotes (%s) for %s: %s", slot, session_date, st)
            return st
        except Exception as e:
            self.db.finish_job(job, str(session_date), False, f"{type(e).__name__}: {e}")
            raise

    def premarket(self, session_date: date, now: Optional[datetime] = None, publish: bool = True) -> Dict[str, Any]:
        existing = self.db.publication(str(session_date), "premarket")
        if existing:
            raise DuplicatePublication(f"premarket report for {session_date} already published ({existing['report_id']})")
        job = "premarket"
        cp = self.db.acquire_job(job, str(session_date))
        started = utcnow()
        # A report that was built but not published before a restart is sent as it was built, never rebuilt with later data.
        report = self.db.get_report(cp["report_id"]) if cp.get("report_id") else None
        if report is not None:
            log.warning("premarket report %s was built before a restart; using it", report["report_id"])
            if cp.get("done") and not publish:
                return report
        try:
            if report is None:
                report = self.build_report(session_date, "premarket", now)
                self.db.save_report(report)
                self.db.checkpoint_job(job, str(session_date), {"report_id": report["report_id"]})
            if publish:
                at = self._publish_moment(now, started)
                if self.cfg.data_mode == "fixtures":      # simulated clock: the scheduler would have waited until then
                    at = max(at, datetime.fromisoformat(report["scheduled_publish_at"]))
                self.publish(report, at)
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
        started = utcnow()
        now = now or started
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
            self.publish(rep, self._publish_moment(now, started))
        return rep

    def _publish_moment(self, now: Optional[datetime], started: datetime) -> datetime:
        """The real time. Only a synthetic run on a simulated clock counts on from its simulated start."""
        t = utcnow()
        return now + (t - started) if self.cfg.data_mode == "fixtures" and now is not None else t

    def publish(self, report: Dict[str, Any], at: Optional[datetime] = None) -> None:
        """at: the moment of publication (default: now). The report, files and alerts all state this time."""
        at = at or utcnow()
        self.db.publish(report["session_date"], report["kind"], report["report_id"], report["status"], at)
        report.update(publication_times(report, at))
        out = Path(self.cfg.report_dir) / report["session_date"]
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{report['kind']}"
        (out / f"{stem}.json").write_text(to_json(report))
        (out / f"{stem}.csv").write_text(to_csv(report))
        (out / f"{stem}.html").write_text(to_html(report))
        if report["kind"] == "premarket" and self.cfg.research.journal_enabled:
            self._journal(report)
        notify(self.cfg, report)

    def _journal(self, report: Dict[str, Any]) -> None:
        from . import journal
        ctx = self._journal_ctx.pop(report["report_id"], {})
        try:
            journal.record(self.db, report, ctx.get("features"), ctx.get("cols") or [], ctx.get("contrib"),
                           ctx.get("shadow"), self.cfg.research.horizon, ctx.get("assumptions"), ctx.get("horizons"))
            if ctx.get("ranked") is not None:
                journal.record_funnel(self.db, report["report_id"], report["session_date"], ctx["ranked"],
                                      [r["ticker"] for r in report["rows"]], ctx.get("universe"))
        except Exception:
            log.exception("journal write failed for %s", report["report_id"])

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
            "premarket_prices_through_et": (cutoff - getattr(self.md, "premarket_lag", timedelta(0))).astimezone(ET).strftime("%I:%M %p ET"),
            "session_open_et": sess.open_et.strftime("%I:%M %p ET"), "session_close_et": sess.close_et.strftime("%I:%M %p ET"),
            "early_close": sess.early_close, "research_only": True,
        }
        model = None
        try:
            model = self.champion_or_bootstrap(d)
        except Exception as e:  # pragma: no cover - surfaced in report
            if str(e).startswith("training data unavailable"):
                warnings.append("CRITICAL: no model available: its training data could not be loaded (see below)")
            else:
                warnings.append(f"CRITICAL: no model available ({type(e).__name__})")
        if model is not None:
            vend = model_data_end(model)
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
        if kind == "premarket" and cfg.ondemand.enabled:
            try:                     # on-demand research reads who was in the model's population today
                from .ondemand import save_pool
                save_pool(cfg, d, pr.panel, ranked)
            except Exception:
                log.exception("could not save the volatility pool for on-demand research")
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
        ctx = {"names": names, "macro_today": macro_today, "news_status": news_status, "fx_ok": fx_ok,
               "news_by_key": pr.news_by_key, "sess": sess, "now": now, "cutoff": cutoff, "d": d}
        rows = [self._row(r, i, p, direction, expl, emove, model, ctx) for i, r in top.iterrows()]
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
        if kind == "premarket" and cfg.research.journal_enabled:
            self._stash_journal_context(rep, top, model, ranked, pr.universe_counts.get(d))
        return rep

    def _row(self, r: pd.Series, i: int, p: np.ndarray, direction: np.ndarray, expl: List[Dict[str, Any]],
             emove: np.ndarray, model: FittedModel, ctx: Dict[str, Any]) -> Dict[str, Any]:
        """One forecast row: probabilities, decision, vetoes, reference contract, drivers, news and risks. Shared by the
        Top 50 report and on-demand research, so the same inputs and model always give the same row."""
        cfg = self.cfg
        names, macro_today, news_status, fx_ok = ctx["names"], ctx["macro_today"], ctx["news_status"], ctx["fx_ok"]
        sess, now, cutoff, d = ctx["sess"], ctx["now"], ctx["cutoff"], ctx["d"]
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
        notes = filing_notes(r, d)
        risks += notes
        scheduled += [x for x in notes if x.startswith("earnings")]
        if abs(r["gap_pct"]) > 3 * r["rv20"] / np.sqrt(252):
            risks.append(f"large premarket gap ({r['gap_pct'] * 100:+.1f}%)")
        if macro_today:
            risks.append("scheduled macro event: " + ", ".join(macro_today))
        if sess.early_close:
            risks.append("early close (1:00 p.m. ET)")
        risks += dq_notes
        fdir = 1 if dsig == "CALL" else -1 if dsig == "PUT" else 0
        news = summarize(ctx["news_by_key"].get((r["symbol"], d), []), fdir, news_status, scheduled)
        return {
            "vol_rank": int(r["vol_rank"]) if pd.notna(r["vol_rank"]) else None, "ticker": r["symbol"], "company": r["name"], "exchange": r["exchange"],
            "sector": r["sector"], "index_tags": list(r["index_tags"]), "large_cap": bool(r["large_cap"]),
            "market_cap": float(r["market_cap"]) if pd.notna(r["market_cap"]) else None,
            "signal": signal, "direction_signal": dsig,
            "prob_up": round(pu, 4), "prob_down": round(pdn, 4), "prob_range": round(prg, 4),
            "directional_confidence": round(abs(pu - pdn), 4),
            "expected_move_pct": round(float(emove[i]) * 100, 3), "_move_mag": move_mag,
            "vol_score": round(float(r["vol_score"]), 4) if pd.notna(r["vol_score"]) else None, "rv20": round(float(r["rv20"]), 4),
            "atr14_pct": round(float(r["atr14_pct"]) * 100, 3), "premarket_gap_pct": round(float(r["gap_pct"]) * 100, 3),
            "premarket_last": float(r["pm_last"]), "prior_close": float(r["close"]),
            "options_liquidity": r.get("options_liquidity"),
            "strategy_signals": srows, "overlap_clusters": clusters,
            "independent_evidence": sum(1 for c in clusters if c),
            "model_drivers": drivers, "news": news, "options": opt, "quote_status": qstatus,
            "setup_quality": (opt.get("candidate") or {}).get("quality"),
            "data_quality": dq, "major_risks": risks, "reason": "; ".join(reason_bits),
        }

    def _stash_journal_context(self, rep: Dict[str, Any], top: pd.DataFrame, model: FittedModel,
                               ranked: pd.DataFrame, universe_counts: Optional[Dict[str, int]]) -> None:
        """Keep what the journal needs (model inputs, per-source pushes, challenger shadow forecasts) until publish."""
        from .sources import sources_for
        try:
            order = [r["ticker"] for r in rep["rows"]]
            feats_df = top.set_index("symbol").reindex(order).reset_index()
            contrib = {"champion": model.source_contributions(feats_df, sources_for(model.features))}
            shadow = []
            if self.cfg.research.challengers_enabled:
                for ch in self.store.challengers_for(date.fromisoformat(rep["session_date"])):
                    if ch.version == model.version:
                        continue
                    p = ch.predict_proba(feats_df)
                    dsig = decide(p, ch.min_prob, ch.min_margin)
                    em = expected_move(ch, p, feats_df["rv20"].to_numpy())
                    srows = []
                    for i, r in enumerate(rep["rows"]):
                        cls = str(dsig[i])
                        if cls != "NO TRADE" and (r["data_quality"] == "bad" or r.get("options_liquidity") == "insufficient"):
                            cls = "NO TRADE"        # same vetoes as the published forecast
                        srows.append({"ticker": r["ticker"], "classification": cls, "direction_signal": str(dsig[i]),
                                      "p_up": round(float(p[i, 0]), 4), "p_down": round(float(p[i, 1]), 4),
                                      "p_range": round(float(p[i, 2]), 4), "expected_move_pct": round(float(em[i]) * 100, 3)})
                    shadow.append({"version": ch.version, "rows": srows})
                    contrib[ch.version] = ch.source_contributions(feats_df, sources_for(ch.features))
            hz_rows: List[Dict[str, Any]] = []
            if self.cfg.research.horizons_enabled:
                try:
                    from . import horizons as hz
                    hz_rows = hz.forecast(self.horizons.all_latest(date.fromisoformat(rep["session_date"])), feats_df, rep["rows"])
                except Exception:
                    log.exception("horizon forecasts failed")
            cols = sorted(set(model.features) | {"rv20"} | {f for ch in shadow for f in (self.store.load(ch["version"]).features)}
                          | {c for c in candidate_columns() if c in feats_df})
            self._journal_ctx[rep["report_id"]] = {"features": feats_df, "cols": cols, "contrib": contrib,
                                                   "shadow": shadow, "horizons": hz_rows, "ranked": ranked, "universe": universe_counts,
                                                   "assumptions": {"market_regime": regimes.label(
                                                                       *(float(top.iloc[0][c]) if len(top) and c in top else None
                                                                         for c in ("mkt_ret20", "mkt_rv20"))),
                                                                   "min_prob": model.min_prob, "min_margin": model.min_margin,
                                                                   "min_abs_return": self.cfg.labels.min_abs_return,
                                                                   "min_vwap_side_fraction": self.cfg.labels.min_vwap_side_fraction}}
        except Exception:
            log.exception("could not prepare journal context; the journal will record report fields only")

    def _incomplete(self, base: Dict[str, Any], warnings: List[str], model: Optional[FittedModel]) -> Dict[str, Any]:
        return {**base, "status": "incomplete", "model_version": model.version if model else "none", "model": {},
                "headline": {"counts": {"CALL": 0, "PUT": 0, "NO TRADE": 0}, "market_summary": "unavailable", "forex": {},
                             "macro_today": []},
                "warnings": warnings + ["INCOMPLETE: no picks are shown. Previous sessions' picks are NOT carried forward."],
                "rows": [], "provenance": [], "strategy_docs": {}}
