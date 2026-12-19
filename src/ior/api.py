"""FastAPI viewer. Read-only except two research endpoints (queue a research request, change the watchlist). There
is no trading or order endpoint, and the research endpoints only write to this server's own database.

The two POST routes require the header X-IOR-Request: 1, which a browser only sends from this site's own pages (any
other site would need a CORS preflight, which this app never grants), so another web page cannot trigger research."""
from __future__ import annotations

import json
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from .config import Settings, load_settings
from .db import Database
from .report import sort_rows, to_csv, to_html

SORTS = ("volatility", "confidence", "setup_quality")
POST_ROUTES = {"/api/research", "/api/watchlist"}     # the only non-GET routes; both only queue or note research


def create_app(cfg: Optional[Settings] = None, db: Optional[Database] = None) -> FastAPI:
    cfg = cfg or load_settings()
    db = db or Database(cfg.db_path)
    app = FastAPI(title="Intraday options research (read-only)", version="0.1.0",
                  description="Research reports only. This service cannot submit, modify or cancel orders.")

    def _get(session_date: Optional[str], kind: str):
        r = db.published_report(session_date, kind)
        if r is None:
            raise HTTPException(404, f"no published {kind} report" + (f" for {session_date}" if session_date else ""))
        return r

    def _filter(r, sort: str, signal: Optional[str], index: Optional[str], large_cap: Optional[bool]):
        rows = r["rows"]
        if signal:
            rows = [x for x in rows if x["signal"] == signal.upper().replace("_", " ")]
        if index:
            rows = [x for x in rows if index.upper() in x.get("index_tags", [])]
        if large_cap is not None:
            rows = [x for x in rows if bool(x.get("large_cap")) == large_cap]
        return {**r, "rows": sort_rows(rows, sort)}

    @app.get("/health")
    def health():
        pubs = db.list_publications(1)
        return {"ok": True, "research_only": True, "latest_publication": pubs[0] if pubs else None}

    @app.get("/reports")
    def reports(limit: int = 30):
        return db.list_publications(limit)

    @app.get("/reports/latest")
    def latest(kind: str = "premarket", sort: str = Query("volatility", enum=list(SORTS)), signal: Optional[str] = None,
               index: Optional[str] = None, large_cap: Optional[bool] = None):
        return _filter(_get(None, kind), sort, signal, index, large_cap)

    @app.get("/reports/{session_date}")
    def by_date(session_date: str, kind: str = "premarket", sort: str = Query("volatility", enum=list(SORTS)),
                signal: Optional[str] = None, index: Optional[str] = None, large_cap: Optional[bool] = None):
        return _filter(_get(session_date, kind), sort, signal, index, large_cap)

    @app.get("/reports/{session_date}/export.csv", response_class=PlainTextResponse)
    def export_csv(session_date: str, kind: str = "premarket", sort: str = "volatility"):
        r = _get(session_date, kind)
        return PlainTextResponse(to_csv({**r, "rows": sort_rows(r["rows"], sort)}), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="{session_date}-{kind}.csv"'})

    @app.get("/reports/{session_date}/export.json")
    def export_json(session_date: str, kind: str = "premarket"):
        return JSONResponse(_get(session_date, kind), headers={"Content-Disposition": f'attachment; filename="{session_date}-{kind}.json"'})

    @app.get("/lab", response_class=HTMLResponse)
    def lab_page():
        from .lab import page
        return HTMLResponse(page(db))

    @app.get("/lab/overview")
    def lab_overview():
        from .lab import overview
        return overview(db)

    @app.get("/lab/metrics")
    def lab_metrics(role: str = "champion"):
        from .metrics import summarize
        from .outcomes import joined
        df = joined(db, role)
        return {h: summarize(g) for h, g in df.groupby("horizon")} if len(df) else {}

    @app.get("/lab/sources")
    def lab_sources(limit: int = 5):
        from .attribution import latest_runs, prospective
        return {"backtest": latest_runs(db, "backtest_ablation", limit), "prospective": prospective(db, "champion")}

    @app.get("/lab/journal")
    def lab_journal(session_date: Optional[str] = None, role: Optional[str] = None, limit: int = 500):
        from .outcomes import joined
        df = joined(db, role)
        if session_date:
            df = df[df["session_date"] == session_date]
        df = df.drop(columns=["features"]).tail(limit)
        return JSONResponse(content=json.loads(df.to_json(orient="records")))

    @app.get("/lab/options")
    def lab_options():
        from .option_history import summary
        return summary(db)

    @app.get("/lab/horizons")
    def lab_horizons():
        from .attribution import latest_runs
        return {"horizons": latest_runs(db, "horizon_study", 1), "candidates": latest_runs(db, "admission", 1)}

    @app.get("/lab/audit")
    def lab_audit():
        from .audit import audit
        return audit(db)

    @app.get("/lab/models")
    def lab_models():
        return [dict(r) for r in db.conn.execute("SELECT * FROM model_events ORDER BY id")]

    # ------------------------------------------------------------ on-demand research
    from . import instruments as ins_mod
    from . import ondemand, research_views as rv

    def _guard(x_ior_request: Optional[str]) -> None:
        if x_ior_request != "1":
            raise HTTPException(403, "missing X-IOR-Request header")

    @app.get("/api/instruments")
    def api_instruments(q: str = "", limit: int = 10):
        return ins_mod.search(db, q, min(max(limit, 1), 25))

    @app.post("/api/research")
    async def api_research(request: Request, x_ior_request: Optional[str] = Header(None)):
        _guard(x_ior_request)
        js = await request.json()
        try:
            return ondemand.submit(db, cfg, str(js.get("instrument_id", "")), "manual_search",
                                   str(js.get("horizon") or "all"), bool(js.get("refresh")))
        except ondemand.RateLimited as e:
            raise HTTPException(429, str(e))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except (ValueError, PermissionError) as e:
            raise HTTPException(400, str(e))

    @app.get("/api/research/requests/{request_id}")
    def api_request(request_id: str):
        r = ondemand.status(db, request_id)
        if r is None:
            raise HTTPException(404, "unknown request")
        return r

    @app.get("/api/research/reports/{research_id}")
    def api_report(research_id: str):
        r = ondemand.report(db, research_id)
        if r is None:
            raise HTTPException(404, "unknown report")
        return JSONResponse(r, headers={"Content-Disposition": f'attachment; filename="{research_id}.json"'})

    @app.get("/api/research/history")
    def api_history(instrument_id: Optional[str] = None, limit: int = 200):
        return ondemand.history(db, instrument_id, limit)

    @app.get("/api/research/learning")
    def api_learning():
        return ondemand.learning_summary(db)

    @app.post("/api/watchlist")
    async def api_watchlist(request: Request, x_ior_request: Optional[str] = Header(None)):
        _guard(x_ior_request)
        js = await request.json()
        iid = str(js.get("instrument_id", ""))
        if ins_mod.get(db, iid) is None:
            raise HTTPException(404, "unknown instrument")
        ondemand.set_watch(db, iid, bool(js.get("on", True)))
        return {"watchlist": ondemand.watchlist(db)}

    @app.get("/research", response_class=HTMLResponse)
    def research_page():
        return HTMLResponse(rv.search_page(db))

    @app.get("/research/i/{instrument_id:path}", response_class=HTMLResponse)
    def research_instrument(instrument_id: str):
        return HTMLResponse(rv.instrument_page(db, instrument_id, cfg))

    @app.get("/research/r/{research_id}", response_class=HTMLResponse)
    def research_report(research_id: str):
        return HTMLResponse(rv.report_page(db, research_id))

    @app.get("/research/r/{research_id}/download", response_class=HTMLResponse)
    def research_download(research_id: str):
        return HTMLResponse(rv.report_page(db, research_id), headers={"Content-Disposition": f'attachment; filename="{research_id}.html"'})

    @app.get("/research/history", response_class=HTMLResponse)
    def research_history(ticker: Optional[str] = None, classification: Optional[str] = None):
        return HTMLResponse(rv.history_page(db, ticker, classification))

    @app.get("/research/compare", response_class=HTMLResponse)
    def research_compare(ids: str = ""):
        return HTMLResponse(rv.compare_page(db, [x for x in ids.split(",") if x]))

    @app.get("/", response_class=HTMLResponse)
    def watchlist(session_date: Optional[str] = None, kind: str = "premarket", sort: str = "volatility"):
        r = db.published_report(session_date, kind)
        if r is None:
            return HTMLResponse("<p>No published report yet.</p>", status_code=404)
        return HTMLResponse(to_html(r, sort if sort in SORTS else "volatility"))

    return app


app = None


def get_app() -> FastAPI:  # uvicorn factory: `uvicorn ior.api:get_app --factory`
    return create_app()
