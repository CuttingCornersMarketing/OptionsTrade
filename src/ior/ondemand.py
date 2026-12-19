"""On-demand research: queue, deduplication, the diagnostic itself, and its journal entry.

The viewer only queues a request (no network calls there); the scheduler process runs it between scheduled jobs.
The prediction uses the published model through the same row builder as the Top 50 report (Pipeline._row), on
features from the same panel builder, so a stock in today's Top 50 gets the same forecast from both paths when the
data cutoff is the same.

When the model can run
    The model forecasts one session's open-to-close move from data available before the open (training snapshots are
    taken at the scheduled cutoff, 8:25 a.m. ET). A request at or after that cutoff uses exactly that cutoff. A request
    up to `early_snapshot_minutes` before it uses the data available so far (flagged as an early snapshot). Earlier than
    that, there is no valid snapshot yet and the report says when one will be. A request made after the session opened
    still gets the forecast from the 8:25 snapshot, but it is excluded from learning, because a person choosing what to
    search after seeing the morning's moves is a biased sample.

Who counts for learning
    One observation per stock and session: the first request made before the open. Repeats, cached answers and
    requests after the open never add a training or evaluation row. Stocks also in that day's Top 50 are left out of the
    manual population at evaluation time, since they are already counted there.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from . import diagnostics as dg
from . import instruments as ins
from .calendar import ET, UTC, is_trading_day, next_trading_day, prev_trading_day, session
from .db import Database
from .features import cutoff_for
from .provenance import SourceStatus, utcnow

log = logging.getLogger(__name__)

STAGES = ["Identifying the instrument", "Retrieving current market data", "Analyzing price history",
          "Evaluating technical indicators", "Researching recent news", "Analyzing market conditions",
          "Evaluating the options market", "Checking filings and past patterns", "Running the prediction model",
          "Checking conflicting evidence", "Checking how reliable the probabilities have been",
          "Writing the research report", "Recording the prediction for evaluation"]
HORIZONS = ("session_open_to_close", "all")
NOT_TRAINED = {"30_calendar_days": "Next 30 calendar days: no model has been trained or validated for this horizon."}
INSUFFICIENT = "INSUFFICIENT VALIDATED DATA"


class RateLimited(RuntimeError):
    pass


# ------------------------------------------------------------------ timing
def snapshot_plan(now: datetime, cfg) -> Dict[str, Any]:
    """Which session the model can forecast now, and with which data cutoff."""
    today = now.astimezone(ET).date()
    d = today if is_trading_day(today) and now < session(today).close_utc else next_trading_day(today)
    sched = cutoff_for(d, cfg.schedule.publish_minutes_before_open)
    s = session(d)
    base = {"session_date": str(d), "scheduled_cutoff": sched.isoformat(), "session_open": s.open_utc.isoformat(),
            "session_close": s.close_utc.isoformat()}
    if now >= sched:
        return {**base, "mode": "scheduled", "cutoff": sched.isoformat(), "after_open": now >= s.open_utc}
    early_from = sched - timedelta(minutes=cfg.ondemand.early_snapshot_minutes)
    if now >= early_from:
        cut = now.replace(second=0, microsecond=0)
        return {**base, "mode": "early", "cutoff": cut.isoformat(), "after_open": False,
                "minutes_before_scheduled_cutoff": int((sched - cut).total_seconds() // 60)}
    return {**base, "mode": "unavailable", "cutoff": None, "after_open": False, "available_from": early_from.isoformat()}


# ------------------------------------------------------------------ queue (no network; safe in the viewer)
def _req(db: Database, request_id: str) -> Optional[Dict[str, Any]]:
    r = db.conn.execute("SELECT * FROM research_requests WHERE request_id=?", (request_id,)).fetchone()
    if r is None:
        return None
    out = dict(r)
    out["progress"] = json.loads(out["progress"] or "[]")
    return out


def submit(db: Database, cfg, instrument_id: str, origin: str = "manual_search", horizon: str = "all",
           refresh: bool = False, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Queue a diagnostic, or return the one already queued, running, or finished within the cache time."""
    now = now or utcnow()
    oc = cfg.ondemand
    if not oc.enabled:
        raise PermissionError("on-demand research is switched off (ondemand.enabled)")
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}")
    if ins.get(db, instrument_id) is None:
        raise KeyError(f"unknown instrument {instrument_id}")
    key = f"{instrument_id}|{horizon}"
    busy = db.conn.execute("SELECT request_id FROM research_requests WHERE dedupe_key=? AND status IN ('queued','running') "
                           "ORDER BY requested_at DESC LIMIT 1", (key,)).fetchone()
    if busy:
        return {**_req(db, busy[0]), "cached": False, "deduplicated": True}
    if not refresh:
        since = (now - timedelta(minutes=oc.cache_minutes)).isoformat()
        plan = snapshot_plan(now, cfg)
        done = db.conn.execute("SELECT r.request_id FROM research_requests r JOIN research_reports p ON p.request_id=r.request_id "
                               "WHERE r.dedupe_key=? AND r.status='done' AND r.finished_at>=? AND COALESCE(p.session_date,'')=? "
                               "ORDER BY r.finished_at DESC LIMIT 1", (key, since, plan["session_date"])).fetchone()
        if done:
            return {**_req(db, done[0]), "cached": True, "deduplicated": True}
    hour = db.conn.execute("SELECT COUNT(*) FROM research_requests WHERE requested_at>=?", ((now - timedelta(hours=1)).isoformat(),)).fetchone()[0]
    day = db.conn.execute("SELECT COUNT(*) FROM research_requests WHERE requested_at>=?", ((now - timedelta(days=1)).isoformat(),)).fetchone()[0]
    if hour >= oc.max_requests_per_hour or day >= oc.max_requests_per_day:
        raise RateLimited(f"limit reached ({hour} requests in the last hour, {day} in the last day); "
                          "change ondemand.max_requests_per_hour / max_requests_per_day to allow more")
    rid = f"req-{now.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
    prog = [{"stage": s, "status": "pending"} for s in STAGES]
    db.conn.execute("INSERT INTO research_requests(request_id, instrument_id, origin, horizon, dedupe_key, requested_at, status, progress) "
                    "VALUES (?,?,?,?,?,?,?,?)", (rid, instrument_id, origin, horizon, key, now.isoformat(), "queued", json.dumps(prog)))
    return {**_req(db, rid), "cached": False, "deduplicated": False}


def status(db: Database, request_id: str) -> Optional[Dict[str, Any]]:
    return _req(db, request_id)


def next_queued(db: Database, now: Optional[datetime] = None) -> Optional[str]:
    """Oldest queued request; a request left 'running' by a restart is picked up again after 20 minutes."""
    now = now or utcnow()
    r = db.conn.execute("SELECT request_id FROM research_requests WHERE status='queued' OR (status='running' AND started_at<?) "
                        "ORDER BY requested_at LIMIT 1", ((now - timedelta(minutes=20)).isoformat(),)).fetchone()
    return r[0] if r else None


def report(db: Database, research_id: str) -> Optional[Dict[str, Any]]:
    r = db.conn.execute("SELECT body FROM research_reports WHERE research_id=?", (research_id,)).fetchone()
    return json.loads(r[0]) if r else None


def history(db: Database, instrument_id: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
    q = "SELECT research_id, request_id, instrument_id, symbol, created_at, session_date, data_cutoff, model_version, classification FROM research_reports"
    args: List[Any] = []
    if instrument_id:
        q += " WHERE instrument_id=?"
        args.append(instrument_id)
    return [dict(r) for r in db.conn.execute(q + " ORDER BY created_at DESC LIMIT ?", (*args, limit))]


def watchlist(db: Database) -> List[str]:
    return [r[0] for r in db.conn.execute("SELECT instrument_id FROM watchlist WHERE removed_at IS NULL ORDER BY added_at")]


def set_watch(db: Database, instrument_id: str, on: bool) -> None:
    now = utcnow().isoformat()
    if on:
        db.conn.execute("INSERT INTO watchlist(instrument_id, added_at, removed_at) VALUES (?,?,NULL) "
                        "ON CONFLICT(instrument_id) DO UPDATE SET removed_at=NULL", (instrument_id, now))
    else:
        db.conn.execute("UPDATE watchlist SET removed_at=? WHERE instrument_id=?", (now, instrument_id))


# ------------------------------------------------------------------ volatility pool (who the model was trained on)
def pool_path(cfg, d: date) -> Path:
    return Path(cfg.db_path).parent / "pools" / f"{d}.json"


def save_pool(cfg, d: date, panel: pd.DataFrame, ranked: Optional[pd.DataFrame] = None) -> None:
    """Record which names were in the model's population for session d (the most volatile eligible names)."""
    p = pool_path(cfg, d)
    p.parent.mkdir(parents=True, exist_ok=True)
    src = ranked if ranked is not None else panel
    out = {}
    for _, r in src.iterrows():
        out[r["symbol"]] = {"vol_score": None if pd.isna(r.get("vol_score")) else float(r["vol_score"]),
                            "vol_rank": None if pd.isna(r.get("vol_rank", np.nan)) else int(r["vol_rank"]),
                            "in_top": bool(r.get("in_top", False)), "ineligible": str(r.get("ineligible_reason") or "")}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"session_date": str(d), "source": "report" if ranked is not None else "screen", "names": out}))
    tmp.replace(p)


def load_pool(cfg, d: date) -> Optional[Dict[str, Any]]:
    p = pool_path(cfg, d)
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------ forex cache
class CachedFx:
    """Shares one forex download between research requests. The free Twelve Data plan allows 8 requests a minute and
    800 a day, and the morning report needs its share, so research must not download the same hours again. A request
    is served from the cache only if the cache reaches its end time; rows after that end time are never returned."""
    _store: Dict[tuple, Any] = {}

    def __init__(self, fx):
        self.fx = fx
        self.configured = getattr(fx, "configured", True)

    def fx_bars(self, pairs, start, end):
        from .data.base import Fetched
        key = tuple(sorted(pairs))
        hit = self._store.get(key)
        if hit is not None:
            c_start, c_end, f = hit
            if c_start <= start and end <= c_end:
                d = f.data
                d = d[(d["ts"] <= pd.Timestamp(end)) & (d["ts"] >= pd.Timestamp(start) - pd.Timedelta(days=1))] if len(d) else d
                return Fetched(d.reset_index(drop=True), f.prov)
        f = self.fx.fx_bars(pairs, start, end)
        if f.prov.status != SourceStatus.UNAVAILABLE and len(f.data):
            self._store[key] = (start, end, f)
        return f


# ------------------------------------------------------------------ the diagnostic
class Researcher:
    def __init__(self, pipeline):
        self.p = pipeline
        self.cfg, self.db, self.md = pipeline.cfg, pipeline.db, pipeline.md
        self.fx = CachedFx(pipeline.fx)

    def _progress(self, rid: str, prog: List[Dict[str, Any]], i: int, st: str, detail: str = "") -> None:
        prog[i] = {"stage": STAGES[i], "status": st, "detail": detail[:300], "at": utcnow().isoformat()}
        self.db.conn.execute("UPDATE research_requests SET progress=? WHERE request_id=?", (json.dumps(prog), rid))

    def run(self, request_id: str, now: Optional[datetime] = None) -> Dict[str, Any]:
        req = _req(self.db, request_id)
        if req is None:
            raise KeyError(request_id)
        now = now or utcnow()
        self.db.conn.execute("UPDATE research_requests SET status='running', started_at=?, error=NULL WHERE request_id=?",
                             (utcnow().isoformat(), request_id))
        prog = [{"stage": s, "status": "pending"} for s in STAGES]
        try:
            body = self._diagnose(req, now, prog)
            rid = body["research_id"]
            self.db.conn.execute("INSERT INTO research_reports VALUES (?,?,?,?,?,?,?,?,?,?)",
                                 (rid, request_id, req["instrument_id"], body["instrument"]["symbol"], body["generated_at"],
                                  body["timing"].get("session_date"), (body.get("model") or {}).get("data_cutoff"),
                                  (body.get("model") or {}).get("model_version"), body["final"]["classification"],
                                  json.dumps(body, default=str)))
            self.db.conn.execute("UPDATE research_requests SET status='done', finished_at=?, research_id=? WHERE request_id=?",
                                 (utcnow().isoformat(), rid, request_id))
            return body
        except Exception as e:
            log.exception("research request %s failed", request_id)
            self.db.conn.execute("UPDATE research_requests SET status='failed', finished_at=?, error=? WHERE request_id=?",
                                 (utcnow().isoformat(), f"{type(e).__name__}: {e}"[:500], request_id))
            raise

    def _step(self, rid, prog, i, fn, *a, **k):
        self._progress(rid, prog, i, "running")
        try:
            out = fn(*a, **k)
            self._progress(rid, prog, i, "done", (out or {}).get("_detail", "") if isinstance(out, dict) else "")
            return out
        except Exception as e:                       # one failed section must not lose the rest of the report
            log.exception("research stage %s failed", STAGES[i])
            self._progress(rid, prog, i, "failed", f"{type(e).__name__}: {e}")
            return {"status": f"failed: {type(e).__name__}: {e}"}

    def _diagnose(self, req: Dict[str, Any], now: datetime, prog: List[Dict[str, Any]]) -> Dict[str, Any]:
        rid = req["request_id"]
        oc = self.cfg.ondemand
        research_id = f"res-{now.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
        inst = self._step(rid, prog, 0, lambda: ins.get(self.db, req["instrument_id"]))
        body: Dict[str, Any] = {"research_id": research_id, "request_id": rid, "origin": req["origin"], "horizon_requested": req["horizon"],
                                "generated_at": utcnow().isoformat(), "requested_at": req["requested_at"], "research_only": True,
                                "instrument": inst.to_dict(), "market_status": ins.market_status(inst.instrument_type, inst.exchange, now),
                                "missing": [], "sections": {}}
        plan = snapshot_plan(now, self.cfg)
        body["timing"] = plan
        if inst.supported == "unsupported":
            for i in range(1, len(STAGES)):
                self._progress(rid, prog, i, "skipped", "instrument not covered by any configured data source")
            body["final"] = {"classification": INSUFFICIENT, "why": inst.coverage_note}
            body["summary"] = f"{inst.name}: {inst.coverage_note}"
            body["missing"].append(inst.coverage_note)
            return body
        if inst.instrument_type == "forex":
            return self._forex(body, inst, now, prog, rid)
        sym = inst.proxy_symbol or inst.symbol
        if inst.proxy_symbol:
            body["missing"].append(inst.coverage_note)
        mkt = self._step(rid, prog, 1, self._market_data, sym, now)
        daily = mkt.pop("_daily", None)
        spy = mkt.pop("_spy", None)
        intraday = mkt.pop("_intraday", None)
        body["sections"]["market_data"] = mkt
        body["sections"]["price_history"] = self._step(rid, prog, 2, self._history, daily)
        body["chart"] = dg.chart_series(daily) if daily is not None and len(daily) else None
        adm = self._latest("admission")
        body["sections"]["technical"] = self._step(rid, prog, 3, dg.technical, daily, intraday, adm, spy) \
            if daily is not None and len(daily) >= 30 else {"status": "not enough daily history"}
        today = now.astimezone(ET).date()
        last_close = session(prev_trading_day(today, include=is_trading_day(today) and now >= session(today).close_utc)).close_utc
        body["sections"]["news"] = self._step(rid, prog, 4, self._news, sym, now, last_close)
        body["sections"]["market"] = self._step(rid, prog, 5, self._market_context, spy, now)
        model_sec: Dict[str, Any] = {}
        sec_sec = self._step(rid, prog, 7, self._sec, sym, inst, now, daily)
        body["sections"]["filings"] = sec_sec
        model_sec = self._step(rid, prog, 8, self._model, inst, sym, plan, now, req["horizon"])
        body["model"] = model_sec
        row = model_sec.get("row") if isinstance(model_sec, dict) else None
        emove = row.get("expected_move_pct") if row else None
        earn_next = None
        if isinstance(sec_sec, dict) and sec_sec.get("next_earnings_estimate"):
            earn_next = (date.fromisoformat(sec_sec["next_earnings_estimate"]) - now.astimezone(ET).date()).days
        body["sections"]["options"] = self._step(rid, prog, 6, self._options, sym, inst, now, daily, earn_next, emove, row)
        body["sections"]["evidence"] = self._step(rid, prog, 9, self._evidence, body)
        body["sections"]["reliability"] = self._step(rid, prog, 10, self._reliability, sym, row)
        self._step(rid, prog, 11, self._compose, body)
        body["journal"] = self._step(rid, prog, 12, self._record, body, req, now) if model_sec.get("_journal") else \
            {"status": "nothing recorded: no model forecast was made"}
        self._progress(rid, prog, 12, "done" if model_sec.get("_journal") else "skipped", body["journal"].get("status", ""))
        model_sec.pop("_journal", None)
        model_sec.pop("_frame", None)
        return body

    # -------------------------------------------------------------- sections
    @staticmethod
    def _close_today(now: datetime) -> datetime:
        d = now.astimezone(ET).date()
        return session(d).close_utc if is_trading_day(d) else now + timedelta(days=1)

    def _latest(self, kind: str) -> Optional[Dict[str, Any]]:
        from .attribution import latest_runs
        r = latest_runs(self.db, kind, 1)
        return r[0]["results"] if r else None

    def _market_data(self, sym: str, now: datetime) -> Dict[str, Any]:
        today = now.astimezone(ET).date()
        last_done = prev_trading_day(today, include=is_trading_day(today) and now >= session(today).close_utc + timedelta(minutes=45))
        bars = self.md.daily_bars([sym, "SPY"], last_done - timedelta(days=420), last_done)
        d = bars.data
        daily = d[d["symbol"] == sym].sort_values("date").reset_index(drop=True) if len(d) else pd.DataFrame()
        spy = d[d["symbol"] == "SPY"].sort_values("date").reset_index(drop=True) if len(d) else pd.DataFrame()
        days = [x for x in pd.date_range(today - timedelta(days=int(self.cfg.ondemand.intraday_lookback_days * 1.6)), today).date if is_trading_day(x)]
        intr = []
        if hasattr(self.md, "intraday_bars_range") and days:
            try:
                intr = [self.md.intraday_bars_range([sym], session(days[0]).open_utc - timedelta(hours=6), now)]
            except Exception:
                intr = []
        else:
            for x in days[-self.cfg.ondemand.intraday_lookback_days:]:
                s = session(x)
                if s.open_utc < now:
                    intr.append(self.md.intraday_bars([sym], x, s.open_utc, min(now, s.close_utc)).data)
        intraday = pd.concat([x for x in intr if x is not None and len(x)], ignore_index=True) if any(x is not None and len(x) for x in intr) else None
        if intraday is not None:
            intraday = intraday[pd.to_datetime(intraday["ts"], utc=True) <= pd.Timestamp(now)]
        out: Dict[str, Any] = {"daily_feed": f"{bars.prov.source}/{bars.prov.feed}", "daily_bars": int(len(daily)),
                               "last_daily_bar": str(daily["date"].iloc[-1]) if len(daily) else None}
        if len(daily):
            prev_close = float(daily["close"].iloc[-1])
            out["previous_close"] = round(prev_close, 4)
            last, ts = prev_close, str(daily["date"].iloc[-1]) + " close"
            if intraday is not None and len(intraday):
                li = intraday.sort_values("ts").iloc[-1]
                last, ts = float(li["close"]), pd.Timestamp(li["ts"]).isoformat()
            out.update({"last_price": round(last, 4), "last_price_time": ts, "change_pct": round((last / prev_close - 1) * 100, 3),
                        "price_note": "Latest 5-minute bar from the IEX feed (a single exchange; can lag the full market)."})
            age = (now - pd.Timestamp(ts.replace(" close", "")).tz_localize(UTC).to_pydatetime() if " close" in ts else now - pd.Timestamp(ts).to_pydatetime())
            out["data_age_minutes"] = int(age.total_seconds() // 60)
        else:
            out["status"] = "no daily bars returned"
        out["_daily"], out["_spy"], out["_intraday"] = daily, spy, intraday
        out["_detail"] = f"{len(daily)} daily bars" + (f", {len(intraday)} five-minute bars" if intraday is not None else "")
        return out

    def _history(self, daily: Optional[pd.DataFrame]) -> Dict[str, Any]:
        if daily is None or len(daily) < 2:
            return {"status": "no history"}
        c = daily["close"].astype(float)
        lr = np.log(c).diff()
        def ret(n):
            return round((c.iloc[-1] / c.iloc[-n - 1] - 1) * 100, 2) if len(c) > n else None
        gaps = (daily["open"] / daily["close"].shift(1) - 1).dropna()
        oc = (daily["close"] / daily["open"] - 1).dropna()
        return {"returns_pct": {"1d": ret(1), "5d": ret(5), "20d": ret(20), "63d": ret(63), "252d": ret(252)},
                "max_drawdown_1y_pct": round(float((c.tail(252) / c.tail(252).cummax() - 1).min() * 100), 2),
                "volatility_20d_pct": round(float(lr.tail(20).std() * np.sqrt(252) * 100), 1) if len(lr) > 20 else None,
                "typical_gap_pct": round(float(gaps.tail(60).abs().median() * 100), 2) if len(gaps) else None,
                "typical_open_to_close_pct": round(float(oc.tail(60).abs().median() * 100), 2) if len(oc) else None,
                "up_days_60_pct": round(float((oc.tail(60) > 0).mean() * 100), 1) if len(oc) else None}

    def _news(self, sym: str, now: datetime, last_close: Optional[datetime]) -> Dict[str, Any]:
        f = self.md.news([sym], now - timedelta(days=self.cfg.ondemand.news_lookback_days), now)
        if f.prov.status == SourceStatus.UNAVAILABLE:
            return {"status": "news feed unavailable: " + (f.prov.detail or "")}
        out = dg.news(f.data, sym, now, last_close)
        out["source"] = f"{f.prov.source}/{f.prov.feed}"
        out["_detail"] = f"{len(out['items'])} distinct headlines"
        return out

    def _market_context(self, spy: Optional[pd.DataFrame], now: datetime) -> Dict[str, Any]:
        from . import regimes
        if spy is None or len(spy) < 25:
            return {"status": "SPY history unavailable"}
        c = spy["close"].astype(float)
        r20 = float(c.iloc[-1] / c.iloc[-21] - 1)
        rv = float(np.log(c).diff().tail(20).std() * np.sqrt(252))
        return {"spy_last_close": round(float(c.iloc[-1]), 2), "spy_1d_pct": round(float(c.iloc[-1] / c.iloc[-2] - 1) * 100, 2),
                "spy_20d_pct": round(r20 * 100, 2), "spy_vol_20d_pct": round(rv * 100, 1), "regime": regimes.label(r20, rv),
                "not_covered": "central-bank decisions, economic data releases and bond yields are not in the configured data"}

    def _sec(self, sym: str, inst, now: datetime, daily) -> Dict[str, Any]:
        sec = getattr(self.md, "sec", None)
        if sec is None or not sec.configured or inst.instrument_type not in ("stock", "adr"):
            return {"status": "not available (SEC index is for US company filers; contact address must be configured)"}
        f = sec.filings([sym], now - timedelta(days=430), now, 20.0)
        if f.prov.status == SourceStatus.UNAVAILABLE:
            return {"status": "SEC index unavailable: " + (f.prov.detail or "")}
        if sym in f.prov.extra.get("not_sec_filers", []):
            return {"status": "not an SEC filer under this ticker (foreign issuers often file elsewhere)"}
        return dg.sec(f.data, sym, now.astimezone(ET).date(), daily)

    def _options(self, sym, inst, now, daily, earn_next, emove, row) -> Dict[str, Any]:
        if not inst.optionable:
            return {"status": "no listed options for this instrument"}
        ch = self.md.option_chain(sym, now)
        if ch.prov.status != SourceStatus.OK or ch.data.empty:
            return {"status": "no option quotes: " + (ch.prov.detail or ch.prov.status.value)}
        spot = None
        hv = None
        if daily is not None and len(daily):
            spot = float(daily["close"].iloc[-1])
            hv = round(float(np.log(daily["close"].astype(float)).diff().tail(20).std() * np.sqrt(252) * 100), 1)
        md_spot = (row or {}).get("premarket_last") or spot
        hist = pd.read_sql_query("SELECT * FROM option_surface_daily WHERE ticker=? AND slot='entry' ORDER BY session_date",
                                 self.db.conn, params=[sym])
        out = dg.options(ch.data, md_spot, now.astimezone(ET).date(), hv, hist, self.cfg.ondemand.iv_history_min_sessions, earn_next, emove)
        out["scenarios"] = self._scenarios(ch.data, md_spot, row, now)
        out["premium_probabilities"] = dg.option_base_rates(self.db)
        out["premium_probability_note"] = ("Not estimated for this stock: no validated model of option returns exists yet. Shown instead: "
                                           "how often the reference calls and puts of past Top 50 sessions gained after costs.")
        return out

    def _scenarios(self, chain, spot, row, now) -> Dict[str, Any]:
        """Bullish and bearish contracts judged separately with the report's own contract rules, using the model's
        probabilities. A bullish forecast does not make a call worthwhile by itself, nor a bearish one a put."""
        from .options import build_candidates, choose, iv_check
        if not row or spot is None:
            return {"status": "needs a model forecast"}
        sess = session(date.fromisoformat(row["_session"]))
        probs = {"up": row["prob_up"], "down": row["prob_down"], "range": row["prob_range"]}
        out = {}
        for side in ("CALL", "PUT"):
            try:
                cands = build_candidates(chain, side, float(spot), probs, row["_move_mag"], sess, now, self.cfg.options)
                ch = choose(cands, iv_check(chain, float(spot), row["_move_mag"], sess, self.cfg.options), self.cfg.options)
                c = ch.get("candidate") or {}
                out[side.lower()] = {"decision": ch.get("decision"), "reason": ch.get("reason"), "structure": c.get("structure"),
                                     "expected_pnl_usd": c.get("expected_pnl"), "max_loss_usd": c.get("max_loss"),
                                     "entry_debit": c.get("entry_debit"), "legs": c.get("legs")}
            except Exception as e:
                out[side.lower()] = {"decision": "n/a", "reason": f"{type(e).__name__}: {e}"}
        out["note"] = "Expected profit uses the model's probabilities and the report's pricing assumptions; it is an estimate, not an observed result."
        return out

    # -------------------------------------------------------------- the model
    def _pool_for(self, d: date) -> Optional[Dict[str, Any]]:
        from .panel import build_panel
        pool = load_pool(self.cfg, d)
        if pool is None:
            pr = build_panel(self.md, self.fx, [d], self.cfg, pool_only=True)
            if pr.panel.empty:
                return None
            save_pool(self.cfg, d, pr.panel)
            pool = load_pool(self.cfg, d)
        return pool

    def _model(self, inst, sym: str, plan: Dict[str, Any], now: datetime, horizon: str) -> Dict[str, Any]:
        from .model import decide, expected_move
        from .panel import build_panel, screen_and_rank
        from .pipeline import model_data_end
        from . import strategies as strat_mod
        if inst.proxy_symbol:
            return {"status": INSUFFICIENT, "why": f"The model is not validated on index proxies such as {sym}."}
        if inst.instrument_type != "stock":
            return {"status": INSUFFICIENT, "why": f"The model was trained on US common stocks only; this is {'an ' if inst.instrument_type[0] in 'aeiou' else 'a '}{inst.instrument_type.upper() if len(inst.instrument_type) <= 3 else inst.instrument_type}."}
        if plan["mode"] == "unavailable":
            avail = datetime.fromisoformat(plan["available_from"]).astimezone(ET)
            return {"status": "not yet available",
                    "why": f"The model forecasts a session from premarket data. The next valid snapshot is for {plan['session_date']}, "
                           f"from {avail:%I:%M %p} ET. Add the stock to the watchlist to have it researched automatically then."}
        d = date.fromisoformat(plan["session_date"])
        cutoff = datetime.fromisoformat(plan["cutoff"])
        model = self.p.store.champion_for(d)
        if model is None:
            return {"status": INSUFFICIENT, "why": "no validated model is registered"}
        pool = self._pool_for(d)
        pr = build_panel(self.md, self.fx, [d], self.cfg, only_symbols=[sym],
                         cutoff_at=cutoff if plan["mode"] == "early" else None)
        warnings = list(pr.warnings)
        if pr.panel.empty or sym not in set(pr.panel["symbol"]):
            return {"status": INSUFFICIENT, "why": "no features could be built: " + "; ".join(warnings[:3])}
        ranked = screen_and_rank(pr.panel, self.md, self.cfg)
        top = ranked[ranked["symbol"] == sym].reset_index(drop=True)
        pinfo = ((pool or {}).get("names") or {}).get(sym)
        reason = str(top.at[0, "ineligible_reason"] or "")
        if reason:
            return {"status": INSUFFICIENT, "why": f"Outside what the model can judge: {reason}.", "warnings": warnings}
        top["vol_score"] = pinfo["vol_score"] if pinfo else np.nan
        top["vol_rank"] = pinfo["vol_rank"] if pinfo and pinfo.get("vol_rank") is not None else np.nan
        in_pool = pinfo is not None and not pinfo.get("ineligible")
        p = model.predict_proba(top)
        direction = decide(p, model.min_prob, model.min_margin)
        expl = model.explain(top)
        em = expected_move(model, p, top["rv20"].to_numpy())
        macro = [f"{e['event']} {e['time_et']} ET" for _, e in pr.macro.iterrows() if e["date"] == d] if len(pr.macro) else []
        ctx = {"names": list(strat_mod.build(self.cfg.strategies).keys()), "macro_today": macro,
               "news_status": pr.news_status.get(d, SourceStatus.UNAVAILABLE), "fx_ok": pr.fx_status.get(d) == SourceStatus.OK,
               "news_by_key": pr.news_by_key, "sess": session(d), "now": now, "cutoff": cutoff, "d": d}
        row = self.p._row(top.iloc[0], 0, p, direction, expl, em, model, ctx)
        if not in_pool:
            note = ("outside the model's training population: on this session it is not among the "
                    f"{self.cfg.universe.candidate_pool} most volatile eligible stocks the model learned from"
                    if pool is not None else "training-population membership could not be checked")
            row["major_risks"].append(note)
            if row["signal"] in ("CALL", "PUT"):
                row["signal"] = "NO TRADE"
                row["reason"] += "; vetoed: " + note
            if row["data_quality"] == "ok":
                row["data_quality"] = "degraded"
        row["_session"] = str(d)
        # other horizons and challengers on the same inputs
        from . import horizons as hz
        from .sources import sources_for
        hz_rows = hz.forecast(self.p.horizons.all_latest(d), top, [row]) if (horizon == "all" and self.cfg.research.horizons_enabled) else []
        shadow, contrib = [], {"champion": model.source_contributions(top, sources_for(model.features))}
        for ch in self.p.store.challengers_for(d) if self.cfg.research.challengers_enabled else []:
            if ch.version == model.version:
                continue
            pc = ch.predict_proba(top)
            ds = decide(pc, ch.min_prob, ch.min_margin)
            cls = str(ds[0])
            if cls != "NO TRADE" and (row["data_quality"] == "bad" or row.get("options_liquidity") == "insufficient" or not in_pool):
                cls = "NO TRADE"
            shadow.append({"version": ch.version, "rows": [{"ticker": sym, "classification": cls, "direction_signal": str(ds[0]),
                           "p_up": round(float(pc[0, 0]), 4), "p_down": round(float(pc[0, 1]), 4), "p_range": round(float(pc[0, 2]), 4),
                           "expected_move_pct": round(float(expected_move(ch, pc, top["rv20"].to_numpy())[0]) * 100, 3)}]})
            contrib[ch.version] = ch.source_contributions(top, sources_for(ch.features))
        study = self._latest("horizon_study")
        skill = {}
        for r in (study or {}).get("rows", []):
            skill.setdefault(r["horizon"], set()).add(r["verdict"])
        horizons = [{"horizon": h["horizon"], "title": hz.TITLES.get(h["horizon"], h["horizon"]), **{k: h["rows"][0][k] for k in
                     ("classification", "p_up", "p_down", "p_range", "expected_move_pct")},
                     "matures_at": hz.matures_at(h["horizon"], d, 0).isoformat(),
                     "validation": ", ".join(sorted(skill.get(h["horizon"], {"not measured yet"}))),
                     "note": "recorded and scored, never issued as CALL or PUT"} for h in hz_rows]
        s = session(d)
        out = {"status": "ok", "model_version": model.version, "model_kind": model.kind, "validated_through": str(model_data_end(model)),
               "session_date": str(d), "data_cutoff": cutoff.isoformat(), "snapshot": plan["mode"],
               "generated_at": utcnow().isoformat(), "horizon": "session_open_to_close", "horizon_start": s.open_utc.isoformat(),
               "expires_at": s.close_utc.isoformat(), "thresholds": {"min_prob": model.min_prob, "min_margin": model.min_margin},
               "in_training_population": in_pool, "pool_source": (pool or {}).get("source"),
               "volatility_rank": pinfo.get("vol_rank") if pinfo else None, "in_top50": bool(pinfo and pinfo.get("in_top")),
               "row": row, "other_horizons": horizons, "not_trained": list(NOT_TRAINED.values()), "warnings": warnings,
               "challengers": [{"version": x["version"], **{k: x["rows"][0][k] for k in ("classification", "p_up", "p_down", "p_range")}} for x in shadow],
               "contributions": contrib["champion"][0] if contrib["champion"] else {},
               "contributions_note": "How much each input group pushed P(up) minus P(down) in this forecast (the model's own attribution)."}
        if plan["mode"] == "early":
            out["snapshot_note"] = (f"Early snapshot: {plan['minutes_before_scheduled_cutoff']} minutes before the scheduled 8:25 a.m. ET cutoff the "
                                    "model was trained on, so premarket volume and price are less complete than usual.")
        if plan["after_open"]:
            out["snapshot_note"] = ("The session has already opened. This is the forecast from the 8:25 a.m. ET data snapshot, "
                                    "reconstructed now; it is shown for reference and is not used for learning.")
        cols = sorted(set(model.features) | {"rv20"} | {f for c in self.p.store.challengers_for(d) for f in c.features})
        out["_journal"] = {"frame": top, "cols": cols, "contrib": contrib, "shadow": shadow, "horizons": hz_rows,
                           "regime": __import__("ior.regimes", fromlist=["label"]).label(
                               *(float(top.iloc[0][c]) if c in top and pd.notna(top.iloc[0][c]) else None for c in ("mkt_ret20", "mkt_rv20")))}
        out["_detail"] = f"{row['signal']} (P up {row['prob_up']:.2f}, down {row['prob_down']:.2f}, flat {row['prob_range']:.2f})"
        return out

    # -------------------------------------------------------------- forex
    def _forex(self, body, inst, now, prog, rid) -> Dict[str, Any]:
        def fetch():
            f = self.fx.fx_bars([inst.symbol], now - timedelta(days=self.cfg.ondemand.fx_history_days), now)
            if f.prov.status == SourceStatus.UNAVAILABLE or f.data.empty:
                raise RuntimeError(f.prov.detail or "no forex data")
            h = f.data.sort_values("ts")
            idx = pd.to_datetime(h["ts"], utc=True).dt.tz_convert(ET)
            s = h.set_index(idx)
            dly = s.resample("D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
            dly = dly.reset_index().rename(columns={"ts": "date"})
            dly["date"] = dly[dly.columns[0]].dt.date
            dly["volume"] = np.nan
            last = h.iloc[-1]
            return {"last_price": round(float(last["close"]), 5), "last_price_time": pd.Timestamp(last["ts"]).isoformat(),
                    "source": "twelvedata hourly bars", "_daily": dly, "_hourly": h,
                    "change_24h_pct": round(float(last["close"] / h[pd.to_datetime(h["ts"], utc=True) <= pd.Timestamp(last["ts"]) - pd.Timedelta(hours=24)]["close"].iloc[-1] - 1) * 100, 3)
                    if len(h) > 30 else None}
        mkt = self._step(rid, prog, 1, fetch)
        dly, hourly = mkt.pop("_daily", None), mkt.pop("_hourly", None)
        body["sections"]["market_data"] = mkt
        body["sections"]["price_history"] = self._step(rid, prog, 2, self._history, dly) if dly is not None else {"status": "no data"}
        intr = hourly.rename(columns={}) if hourly is not None else None
        body["sections"]["technical"] = self._step(rid, prog, 3, dg.technical, dly, intr) if dly is not None and len(dly) >= 30 else {"status": "not enough history"}
        body["chart"] = dg.chart_series(dly) if dly is not None and len(dly) else None
        for i in (4, 5, 6, 7, 8, 9, 10):
            self._progress(rid, prog, i, "skipped", "not covered for currencies")
        body["sections"]["news"] = {"status": "currency news is not covered by the configured news feed"}
        body["missing"] += ["central-bank policy, rates, inflation, jobs and GDP data, bond yields and an economic calendar "
                            "are not in the configured data", "no options data for currencies"]
        body["model"] = {"status": INSUFFICIENT, "why": "No forecasting model has been trained or validated for currencies; the "
                                                        "stock model is not applied to them."}
        body["final"] = {"classification": INSUFFICIENT, "why": body["model"]["why"]}
        self._compose(body)
        self._progress(rid, prog, 11, "done")
        self._progress(rid, prog, 12, "skipped", "no forecast to record")
        body["journal"] = {"status": "nothing recorded: no model forecast was made"}
        return body

    # -------------------------------------------------------------- evidence, reliability, summary
    def _evidence(self, body: Dict[str, Any]) -> Dict[str, Any]:
        m = body.get("model") or {}
        row = m.get("row")
        bull, bear, conflicts = [], [], []
        if row:
            up = row["direction_signal"] != "PUT"
            sup, opp = row["model_drivers"]["supporting"], row["model_drivers"]["opposing"]
            (bull if up else bear).extend(f"model input: {x}" for x in sup)
            (bear if up else bull).extend(f"model input: {x}" for x in opp)
        tech = body["sections"].get("technical") or {}
        for k, x in (tech.get("timeframes") or {}).items():
            if x.get("trend") == "up":
                bull.append(f"context: {k} trend up")
            elif x.get("trend") == "down":
                bear.append(f"context: {k} trend down")
        news = body["sections"].get("news") or {}
        w = (news.get("windows") or {}).get("24 hours") or {}
        if w.get("positive"):
            bull.append(f"context: {w['positive']} headline(s) with positive wording in 24 hours")
        if w.get("negative"):
            bear.append(f"context: {w['negative']} headline(s) with negative wording in 24 hours")
        if news.get("conflicting"):
            conflicts.append("recent headlines point both ways")
        if tech.get("timeframe_agreement", "").startswith("timeframes disagree"):
            conflicts.append(tech["timeframe_agreement"])
        if row and row["direction_signal"] in ("CALL", "PUT"):
            ctx_dir = "up" if row["direction_signal"] == "CALL" else "down"
            daily_t = ((tech.get("timeframes") or {}).get("daily") or {}).get("trend")
            if daily_t in ("up", "down") and daily_t != ctx_dir:
                conflicts.append(f"the model leans {ctx_dir} against a daily trend that is {daily_t}")
        return {"bullish": bull, "bearish": bear, "conflicts": conflicts,
                "note": "Items marked 'model input' were used by the model. Items marked 'context' were not; they describe the stock."}

    def _reliability(self, sym: str, row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not row:
            return {"status": "no model forecast"}
        out = dg.reliability(self.db, row["prob_up"], row["prob_down"], sym)
        m = self.p.store.champion_for(date.fromisoformat(row["_session"]))
        if m is not None:
            try:
                cands = json.loads(m.metrics.get("candidates") or "{}")
                out["validation_at_training"] = cands
            except Exception:
                pass
        return out

    def _compose(self, body: Dict[str, Any]) -> None:
        inst = body["instrument"]
        m = body.get("model") or {}
        row = m.get("row")
        name = f"{inst['name']} ({inst['symbol']})"
        lines = []
        if row:
            cls = row["signal"]
            body["final"] = {"classification": cls, "direction_signal": row["direction_signal"],
                             "prob_up": row["prob_up"], "prob_down": row["prob_down"], "prob_range": row["prob_range"],
                             "expected_move_pct": row["expected_move_pct"], "data_quality": row["data_quality"],
                             "session_date": m["session_date"], "expires_at": m["expires_at"]}
            th = m["thresholds"]
            lines.append(f"{name}: {cls} for the {m['session_date']} session (open to close).")
            lines.append(f"The model gives {row['prob_up']:.0%} for a meaningful rise, {row['prob_down']:.0%} for a meaningful fall and "
                         f"{row['prob_range']:.0%} for little change (these three add up to 100%).")
            if row["direction_signal"] == "NO TRADE":
                pu, pdn = row["prob_up"], row["prob_down"]
                hi = max(pu, pdn)
                lines.append(f"A CALL or PUT needs one side at {th['min_prob']:.0%} or more and at least {th['min_margin']:.0%} ahead of the other; "
                             f"the stronger side is at {hi:.0%} with a lead of {abs(pu - pdn):.0%}.")
            if row["model_drivers"]["supporting"]:
                lines.append("Inputs that pushed it this way: " + ", ".join(row["model_drivers"]["supporting"]) + ".")
            if row["model_drivers"]["opposing"]:
                lines.append("Inputs that pushed against: " + ", ".join(row["model_drivers"]["opposing"]) + ".")
            if cls != row["direction_signal"]:
                lines.append("The direction signal was overruled: " + row["reason"].split("vetoed: ")[-1] + ".")
            if m.get("snapshot_note"):
                lines.append(m["snapshot_note"])
        else:
            body.setdefault("final", {"classification": INSUFFICIENT if m.get("status") != "not yet available" else "NOT YET AVAILABLE",
                                      "why": m.get("why", "")})
            lines.append(f"{name}: {body['final']['classification']}. {m.get('why', '')}")
        opt = body["sections"].get("options") or {}
        if opt.get("implied_move_pct") is not None:
            lines.append(f"Options are pricing a move of about ±{opt['implied_move_pct']:.1f}% to the nearest expiration.")
        sec = body["sections"].get("filings") or {}
        if sec.get("next_earnings_estimate"):
            lines.append(f"Next earnings estimated around {sec['next_earnings_estimate']} ({sec['next_earnings_note']}).")
        rel = body["sections"].get("reliability") or {}
        if rel.get("call_put_signals"):
            lines.append(f"Track record so far: {rel['call_put_signals']} CALL/PUT signals scored, right {rel['call_put_hit_pct']}% of the time "
                         f"({rel.get('status')}).")
        body["summary"] = " ".join(lines)
        body["catalysts"] = ([f"earnings (estimate): {sec['next_earnings_estimate']}"] if sec.get("next_earnings_estimate") else []) + \
            (row["news"]["scheduled_events"] if row else [])
        inv = []
        if row and row["direction_signal"] in ("CALL", "PUT"):
            inv.append("News or a large premarket move after the data cutoff (" + m["data_cutoff"] + ") is not in the forecast.")
            tech = (body["sections"].get("technical") or {}).get("indicators") or {}
            lv = tech.get("support" if row["direction_signal"] == "CALL" else "resistance") or []
            if lv:
                inv.append(f"A move through {'support' if row['direction_signal'] == 'CALL' else 'resistance'} near {lv[0]} would go against it.")
            inv.append("The forecast is judged on the close; a move that reverses before the close counts against it.")
        body["invalidation"] = inv
        body["missing"] = sorted(set(body.get("missing", []) + [
            "analyst ratings, price targets and estimates", "institutional ownership", "social media sentiment",
            "news about competitors, suppliers and customers", "financial statement figures"]))

    # -------------------------------------------------------------- journal
    def _record(self, body: Dict[str, Any], req: Dict[str, Any], now: datetime) -> Dict[str, Any]:
        from . import journal
        m = body["model"]
        j = m["_journal"]
        row = dict(m["row"])
        cut = datetime.fromisoformat(m["data_cutoff"])
        rep = {"report_id": f"{m['session_date']}-manual-{cut.astimezone(UTC):%H%M%S}", "session_date": m["session_date"],
               "kind": "manual", "data_cutoff": m["data_cutoff"], "model_version": m["model_version"], "rows": [row]}
        pid = journal.prediction_id(rep["report_id"], row["ticker"], "manual", m["model_version"])
        existed = self.db.conn.execute("SELECT 1 FROM prediction_journal WHERE prediction_id=?", (pid,)).fetchone() is not None
        n = journal.record(self.db, rep, j["frame"], j["cols"], j["contrib"], j["shadow"], self.cfg.research.horizon,
                           {"market_regime": j["regime"], "min_prob": m["thresholds"]["min_prob"], "min_margin": m["thresholds"]["min_margin"],
                            "origin": req["origin"], "research_id": body["research_id"]},
                           j["horizons"], main_role="manual")
        if existed:
            elig, why = 0, "same data snapshot and model as an earlier request; no new observation"
        elif body["timing"]["after_open"]:
            elig, why = 0, "requested after the forecast period began"
        elif self.db.conn.execute("SELECT 1 FROM manual_predictions mp JOIN prediction_journal j ON j.prediction_id=mp.prediction_id "
                                  "WHERE j.session_date=? AND j.ticker=? AND mp.learning_eligible=1", (m["session_date"], row["ticker"])).fetchone():
            elig, why = 0, "repeat observation of the same stock and session"
        else:
            elig, why = 1, "first pre-open request for this stock and session"
        self.db.conn.execute("INSERT OR IGNORE INTO manual_predictions VALUES (?,?,?,?,?,?,?,?)",
                             (pid, body["research_id"], req["request_id"], req["origin"], req["instrument_id"], req["requested_at"], elig, why))
        return {"status": "recorded" if not existed else "already recorded", "prediction_id": pid, "rows_written": n,
                "learning_eligible": bool(elig), "eligibility_reason": why,
                "evaluated_after": m["expires_at"]}


# ------------------------------------------------------------------ learning statistics
def manual_population(db: Database) -> pd.DataFrame:
    """Matured or pending manual predictions that count for learning: first pre-open request per stock and session,
    not already in that session's Top 50."""
    from .outcomes import joined
    df = joined(db, "manual", kind="manual")
    if df.empty:
        return df
    meta = pd.read_sql_query("SELECT * FROM manual_predictions", db.conn)
    df = df.merge(meta[["prediction_id", "origin", "learning_eligible", "eligibility_reason", "instrument_id"]], on="prediction_id", how="left")
    top = pd.read_sql_query("SELECT DISTINCT session_date, ticker FROM prediction_journal WHERE kind='premarket' AND role='champion'", db.conn)
    top["in_top50"] = True
    df = df.merge(top, on=["session_date", "ticker"], how="left")
    df["in_top50"] = df["in_top50"].eq(True)
    return df


def learning_summary(db: Database) -> Dict[str, Any]:
    reqs = pd.read_sql_query("SELECT * FROM research_requests", db.conn)
    reps = pd.read_sql_query("SELECT research_id, instrument_id, symbol, classification, created_at FROM research_reports", db.conn)
    df = manual_population(db)
    out: Dict[str, Any] = {"searches": int(len(reqs)), "unique_instruments": int(reqs["instrument_id"].nunique()) if len(reqs) else 0,
                           "reports": int(len(reps)), "failed": int((reqs["status"] == "failed").sum()) if len(reqs) else 0,
                           "predictions": int(len(df))}
    if df.empty:
        out["status"] = "no manual predictions yet"
        return out
    use = df[(df["learning_eligible"] == 1) & ~df["in_top50"]]
    mat = use[use["outcome_status"] == "matured"]
    out.update({"learning_observations": int(len(use)), "awaiting_evaluation": int(use["outcome_status"].isna().sum()),
                "evaluated": int(len(mat)), "missing_outcomes": int((use["outcome_status"] == "missing").sum()),
                "excluded": df[(df["learning_eligible"] != 1) | df["in_top50"]].assign(
                    why=lambda x: np.where(x["in_top50"], "already in the Top 50 population", x["eligibility_reason"]))["why"].value_counts().to_dict()})
    sig = mat[mat["classification"].isin(["CALL", "PUT"])]
    out["directional"] = {"n": int(len(sig)), "right": int(sig["direction_hit"].sum()) if len(sig) else 0}
    nt = mat[mat["classification"] == "NO TRADE"]
    out["no_trade"] = {"n": int(len(nt)), "quiet_sessions": int((nt["label"] == "RANGE").sum()) if len(nt) else 0}
    if len(mat):
        P = mat[["p_up", "p_down", "p_range"]].to_numpy(dtype=float)
        y = mat["label"].map({"UP": 0, "DOWN": 1, "RANGE": 2}).to_numpy()
        out["log_loss"] = round(float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean()), 4)
        out["uniform_log_loss"] = round(float(np.log(3)), 4)
        conf = pd.cut(mat[["p_up", "p_down"]].max(axis=1), [0, 0.4, 0.5, 0.6, 1.0], labels=["under 40%", "40-50%", "50-60%", "60%+"])
        out["by_confidence"] = {str(k): {"n": int(len(g)), "happened_pct": round(float(((g["p_up"] >= g["p_down"]) & (g["label"] == "UP") |
                                (g["p_down"] > g["p_up"]) & (g["label"] == "DOWN")).mean() * 100), 1)}
                                for k, g in mat.groupby(conf, observed=True)}
    return out
