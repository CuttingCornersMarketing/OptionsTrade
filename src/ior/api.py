"""Read-only FastAPI service. Only GET routes exist; there is no trading or order endpoint."""
from __future__ import annotations

import json
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from .config import Settings, load_settings
from .db import Database
from .report import sort_rows, to_csv, to_html

SORTS = ("volatility", "confidence", "setup_quality")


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
