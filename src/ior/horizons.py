"""Forecast horizons besides open-to-close, each with its own labels, model, journal rows and scores.

Every horizon starts at the session's open, the first price available after the 8:30 ET report. Intraday horizons end
15, 30 or 60 minutes later; daily horizons end at the close 1, 3, 5 or 10 sessions later.

A move counts as UP or DOWN only when it is larger than 0.4 of the stock's own usual volatility over that horizon; the
rest is RANGE. The multiples are fixed in advance, which keeps the three outcomes roughly balanced at every horizon.

Horizon forecasts are recorded and scored but not published as CALL or PUT. Scores are never pooled across horizons.
"""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .calendar import next_trading_day, session, trading_days
from .db import Database
from .labels import DOWN, RANGE, UP
from .model import FittedModel, decide, encode, expected_move, train_select
from .provenance import SourceStatus, utcnow
from .stats import block_bootstrap_mean, holm, per_day_log_loss

log = logging.getLogger(__name__)
MOVE = 0.4
# name -> (kind, length, share of a day's variance used to scale the threshold)
HORIZONS: Dict[str, Tuple[str, int, float]] = {
    "open_to_15m": ("min", 15, 0.15), "open_to_30m": ("min", 30, 0.22), "open_to_60m": ("min", 60, 0.33),
    "open_to_1d": ("day", 1, 1.7), "open_to_3d": ("day", 3, 3.7), "open_to_5d": ("day", 5, 5.7), "open_to_10d": ("day", 10, 10.7),
}
TITLES = {"session_open_to_close": "Same day, open to close", "open_to_15m": "First 15 minutes", "open_to_30m": "First 30 minutes",
          "open_to_60m": "First hour", "open_to_1d": "Next close (1 session later)", "open_to_3d": "3 sessions", "open_to_5d": "5 sessions",
          "open_to_10d": "10 sessions"}


def col(name: str) -> str:
    return f"h_{name}"


def sessions_spanned(name: str) -> int:
    k, n, _ = HORIZONS[name]
    return n if k == "day" else 0


def label_for(name: str, ret, rv20) -> np.ndarray:
    r, v = np.asarray(ret, dtype=float), np.asarray(rv20, dtype=float)
    thr = MOVE * v * np.sqrt(HORIZONS[name][2] / 252)
    lab = np.where(r > thr, UP, np.where(r < -thr, DOWN, RANGE)).astype(object)
    lab[~(np.isfinite(r) & np.isfinite(thr) & (thr > 0))] = None
    return lab


def open_returns(bars: pd.DataFrame, open_utc) -> Dict[str, float]:
    """Returns from the open over each intraday horizon. A horizon needs a bar ending in its last 5 minutes."""
    b = bars.sort_values("ts")
    out = {col(h): np.nan for h, (k, _, _) in HORIZONS.items() if k == "min"}
    if b.empty:
        return out
    mins = (pd.to_datetime(b["ts"], utc=True) - pd.Timestamp(open_utc)).dt.total_seconds().to_numpy() / 60
    if mins[0] > 10:                                   # no trade near the open: the starting price is unknown
        return out
    o, c = float(b["open"].iloc[0]), b["close"].to_numpy(dtype=float)
    for h, (k, n, _) in HORIZONS.items():
        if k == "min":
            i = np.where((mins <= n) & (mins > n - 10))[0]
            if len(i):
                out[col(h)] = c[i[-1]] / o - 1
    return out


def add_daily_returns(data: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Open-to-later-close returns. Recomputed on every use, because recent sessions mature after the data is saved."""
    days = trading_days(daily["date"].min(), daily["date"].max())
    op = daily.pivot_table(index="date", columns="symbol", values="open", aggfunc="last").reindex(days)
    cl = daily.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").reindex(days)
    out = data.drop(columns=[col(h) for h, (k, _, _) in HORIZONS.items() if k == "day"], errors="ignore")
    key = pd.MultiIndex.from_arrays([out["date"], out["symbol"]])
    for h, (k, n, _) in HORIZONS.items():
        if k == "day":
            out[col(h)] = (cl.shift(-n) / op - 1).stack(future_stack=True).reindex(key).to_numpy()
    return out


def with_daily_returns(md, data: pd.DataFrame) -> pd.DataFrame:
    syms = sorted(data["symbol"].unique())
    f = md.daily_bars(syms, data["date"].min(), data["date"].max())
    if f.prov.status == SourceStatus.UNAVAILABLE or f.data.empty:
        raise RuntimeError("daily bars for longer horizons are unavailable")
    return add_daily_returns(data, f.data)


def labelled(data: pd.DataFrame, name: str) -> pd.DataFrame:
    """Rows with this horizon's outcome in `label` and `oc_ret`."""
    d = data.copy()
    d["oc_ret"] = d[col(name)] if col(name) in d else np.nan
    d["label"] = label_for(name, d["oc_ret"], d["rv20"])
    return d[d["label"].notna()]


def available(data: pd.DataFrame, min_rows: int = 1) -> List[str]:
    return [h for h in HORIZONS if col(h) in data and data[col(h)].notna().sum() >= min_rows]


# ------------------------------------------------------------------ study
def direction_gain(p: np.ndarray, freq: np.ndarray, y: np.ndarray, days: np.ndarray) -> Dict[Any, float]:
    """Per-day improvement in telling UP from DOWN, on rows that did move. Ignores skill at guessing how much a stock
    moves, which is easier (volatility persists) and no help in choosing between a call and a put."""
    k = y < 2
    up = np.clip(p[k, 0] / (p[k, 0] + p[k, 1]), 1e-12, 1 - 1e-12)
    base = freq[0] / (freq[0] + freq[1])
    hit = y[k] == 0
    g = np.where(hit, np.log(up) - np.log(base), np.log(1 - up) - np.log(1 - base))
    return pd.Series(g).groupby(days[k]).mean().to_dict()


def study(data: pd.DataFrame, feature_sets: Dict[str, List[str]], rc, kinds: List[str], embargo: int = 1,
          db: Optional[Database] = None, synthetic: bool = False, seed: int = 0) -> Dict[str, Any]:
    """Walk-forward skill of each horizon against always forecasting its usual outcome mix.

    Training days whose outcome window overlaps the test period are removed, bootstrap blocks cover at least twice the
    horizon (neighbouring days share returns), and p-values are corrected across every horizon, input set and model."""
    from .attribution import _fit_calibrated, data_hash, purged_folds
    res: Dict[str, Any] = {"kind": "horizon_study", "rows": [], "synthetic": synthetic}
    main = data[data["label"].notna()] if "label" in data else data.iloc[0:0]
    for h in (["session_open_to_close"] if len(main) else []) + available(data, 1000):
        own = main if h == "session_open_to_close" else labelled(data, h)
        n = 0 if h == "session_open_to_close" else sessions_spanned(h)
        days = sorted(own["date"].unique())
        try:
            folds = purged_folds(days, rc.attribution_folds, rc.attribution_min_train_sessions, embargo + n)
        except ValueError:
            continue
        for kind in kinds:
            for fs, feats in feature_sets.items():
                diff: Dict[Any, float] = {}
                dirn: Dict[Any, float] = {}
                for tr_d, te_d in folds:
                    tr, te = own[own["date"].isin(set(tr_d))], own[own["date"].isin(set(te_d))]
                    y, d = encode(te["label"]), te["date"].to_numpy()
                    m = _fit_calibrated(kind, tr, feats, embargo + n, seed)
                    freq = np.bincount(encode(tr["label"]), minlength=3) / len(tr)
                    p = m.predict_proba(te)
                    a = per_day_log_loss(p, y, d)
                    dirn.update(direction_gain(p, freq, y, d))
                    b = per_day_log_loss(np.tile(freq, (len(te), 1)), y, d)
                    diff.update({k: b[k] - a[k] for k in a})
                blk = max(rc.attribution_block_days, 2 * n)
                bs = block_bootstrap_mean([diff[k] for k in sorted(diff)], rc.attribution_bootstrap, blk, seed)
                bd = block_bootstrap_mean([dirn[k] for k in sorted(dirn)], rc.attribution_bootstrap, blk, seed)
                res["rows"].append({"horizon": h, "title": TITLES[h], "model": kind, "inputs": fs, "n_rows": int(len(own)),
                                    "test_days": len(diff), "skill": bs["mean"], "ci95": [bs["lo"], bs["hi"]], "p": bs["p_gt0"],
                                    "direction_skill": bd["mean"], "direction_ci95": [bd["lo"], bd["hi"]], "direction_p": bd["p_gt0"],
                                    "mix": {k: round(float((own["label"] == k).mean()), 3) for k in (UP, DOWN, RANGE)}})
    adj = holm({**{f"{i}": r["p"] for i, r in enumerate(res["rows"])}, **{f"{i}d": r["direction_p"] for i, r in enumerate(res["rows"])}})
    for i, r in enumerate(res["rows"]):
        r["p_holm"], r["direction_p_holm"] = adj[f"{i}"], adj[f"{i}d"]
        overall = r["p_holm"] < rc.attribution_alpha and r["ci95"][0] > 0
        direction = r["direction_p_holm"] < rc.attribution_alpha and r["direction_ci95"][0] > 0
        r["verdict"] = "direction skill" if direction else "move size only" if overall else \
            "worse than baseline" if r["ci95"][1] < 0 else "no measurable skill"
    if db is not None and res["rows"]:
        _store(db, res, data, "horizon_study", ",".join(kinds), data_hash(data, feature_sets[list(feature_sets)[0]]))
    return res


def _store(db: Database, res: Dict[str, Any], data: pd.DataFrame, kind: str, model: str, dhash: str) -> None:
    res["run_id"] = f"{kind[:3]}-{utcnow().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    win = [str(data["date"].min()), str(data["date"].max())]
    res["data_window"] = win
    db.conn.execute("INSERT INTO source_attribution_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (res["run_id"], utcnow().isoformat(), kind, json.dumps(win), hashlib.sha1(kind.encode()).hexdigest()[:16],
                     dhash, model, int(len(data)), int(data["date"].nunique()), json.dumps(res, default=str), int(bool(res.get("synthetic")))))


# ------------------------------------------------------------------ models
class HorizonStore:
    """Horizon models live in their own folders so they can never be picked up as the published model."""

    def __init__(self, root: Path):
        self.root = Path(root) / "horizons"
        self._cache: Dict[str, FittedModel] = {}

    def save(self, m: FittedModel) -> None:
        d = self.root / str(m.horizon)
        d.mkdir(parents=True, exist_ok=True)
        m.save(str(d / f"{m.version}.pkl"))

    def latest(self, name: str, before: date) -> Optional[FittedModel]:
        best = None
        for p in sorted((self.root / name).glob("*.pkl")):
            m = self._cache.setdefault(str(p), FittedModel.load(str(p)))
            end = str(m.metrics["data_end"])
            if end < str(before) and (best is None or end >= str(best.metrics["data_end"])):
                best = m
        return best

    def all_latest(self, before: date) -> List[FittedModel]:
        return [m for m in (self.latest(h, before) for h in HORIZONS) if m is not None]


def train(data: pd.DataFrame, win: Dict[str, List[date]], cfg, name: str, feats: List[str]) -> Optional[FittedModel]:
    """One model for one horizon. Training and validation days whose outcome runs into the next window are dropped."""
    n = sessions_spanned(name)
    d = labelled(data, name)
    cut = lambda days: set(days[:-n] if n else days)
    tr, val = d[d["date"].isin(cut(win["train"]))], d[d["date"].isin(cut(win["validation"]))]
    if tr["label"].nunique() < 3 or val["label"].nunique() < 3 or len(val) < 100:
        return None
    m, _ = train_select(tr, val, feats, cfg.signals, cfg.model_kind)
    m.horizon = name
    m.metrics.update({"data_end": str(win["all"][-1]), "val_end": str(win["validation"][-1])})
    return m


def forecast(models: List[FittedModel], feats_df: pd.DataFrame, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from .sources import sources_for
    out = []
    for m in models:
        p = m.predict_proba(feats_df)
        sig = decide(p, m.min_prob, m.min_margin)
        em = expected_move(m, p, feats_df["rv20"].to_numpy())
        rr = []
        for i, r in enumerate(rows):
            bad = r["data_quality"] == "bad" or r.get("options_liquidity") == "insufficient"
            rr.append({"ticker": r["ticker"], "classification": "NO TRADE" if bad else str(sig[i]), "direction_signal": str(sig[i]),
                       "p_up": round(float(p[i, 0]), 4), "p_down": round(float(p[i, 1]), 4), "p_range": round(float(p[i, 2]), 4),
                       "expected_move_pct": round(float(em[i]) * 100, 3)})
        out.append({"version": m.version, "horizon": m.horizon, "rows": rr, "contrib": m.source_contributions(feats_df, sources_for(m.features))})
    return out


# ------------------------------------------------------------------ outcomes
def matures_at(name: str, day: date, delay_minutes: int) -> datetime:
    d = day
    for _ in range(sessions_spanned(name)):
        d = next_trading_day(d)
    return session(d).close_utc + timedelta(minutes=delay_minutes)


def evaluate(db: Database, md, cfg, now: Optional[datetime] = None) -> Dict[str, int]:
    """Score horizon forecasts whose own window has closed. A feed outage leaves them pending for the next run."""
    now = now or utcnow()
    delay = cfg.research.outcome_delay_minutes_after_close
    pend = pd.read_sql_query("SELECT * FROM prediction_journal j WHERE role='horizon' AND NOT EXISTS "
                             "(SELECT 1 FROM prediction_outcomes o WHERE o.prediction_id=j.prediction_id)", db.conn)
    stats = {"evaluated": 0, "missing": 0, "waiting": 0}
    for (d_str, h), g in pend.groupby(["session_date", "horizon"]):
        day = date.fromisoformat(d_str)
        due = matures_at(h, day, delay)
        if now < due:
            stats["waiting"] += len(g)
            continue
        syms, s = sorted(g["ticker"].unique()), session(day)
        if sessions_spanned(h):
            f = md.daily_bars(syms, day, (due - timedelta(minutes=delay)).date())
            frame = add_daily_returns(pd.DataFrame({"symbol": syms, "date": day}), f.data).set_index("symbol")[col(h)] if len(f.data) else {}
        else:
            f = md.intraday_bars(syms, day, s.open_utc, s.open_utc + timedelta(minutes=65))
            frame = {k: open_returns(b, s.open_utc)[col(h)] for k, b in f.data.groupby("symbol")} if len(f.data) else {}
        if f.prov.status == SourceStatus.UNAVAILABLE:
            stats["waiting"] += len(g)
            continue
        rows = []
        for _, j in g.iterrows():
            ret = frame.get(j["ticker"], np.nan)
            ret = float(ret) if ret is not None else np.nan
            lab = label_for(h, [ret], [json.loads(j["features"]).get("rv20") or np.nan])[0]
            ok = lab is not None
            sig = j["classification"]
            rows.append((j["prediction_id"], 1, utcnow().isoformat(), "matured" if ok else "missing",
                         None if ok else "no usable price at the start or end of the window", lab, ret if ok else None,
                         int(lab == (UP if sig == "CALL" else DOWN)) if ok and sig in ("CALL", "PUT") else None,
                         int(lab == RANGE) if ok and sig == "NO TRADE" else None,
                         abs(float(j["expected_move_pct"]) - ret * 100) if ok and j["expected_move_pct"] is not None else None,
                         "not_applicable", "horizon forecast (no contract selected)", "[]", json.dumps({"source": f.prov.source})))
            stats["evaluated" if ok else "missing"] += 1
        with db.tx() as c:
            c.executemany("INSERT INTO prediction_outcomes(prediction_id, revision, evaluated_at, status, missing_reason, label, oc_ret, "
                          "direction_hit, abstain_correct, magnitude_error, option_status, option_detail, likely_causes, details) "
                          "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    return stats
