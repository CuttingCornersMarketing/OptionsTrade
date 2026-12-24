"""Report assembly and exports (JSON, CSV, HTML)."""
from __future__ import annotations

import csv
import html
import io
import json
from datetime import datetime, timedelta
from typing import Any, Dict, List

from .calendar import CT, ET, UTC

FEATURE_LABELS = {
    "gap_pct": "premarket gap", "gap_z": "gap vs. normal volatility", "gap_x_gapbeta": "gap x this name's gap-follow-through history",
    "gap_beta_est": "gap follow-through history", "ret_1d": "prior-day return", "ret_5d": "5-day return",
    "ret_20d": "20-day return", "rv20": "realized volatility", "atr14_pct": "ATR %", "dist_hi20": "distance from 20d high",
    "dist_lo20": "distance from 20d low", "vol_ratio": "prior-day volume ratio", "pm_vol_ratio": "premarket volume",
    "earn_today": "earnings before the open", "earn_prev_amc": "earnings after prior close", "mkt_gap": "market (SPY) premarket gap",
    "mkt_ret5": "market 5-day return", "fx_usd_on": "overnight USD move", "fx_x_beta": "USD move x this name's FX sensitivity",
    "fx_eurusd_on": "EUR/USD overnight", "fx_usdjpy_on": "USD/JPY overnight", "news_score": "news direction score",
    "news_abs": "news intensity", "news_count": "news count", "sig_ict": "ICT sweep/MSS", "str_ict": "ICT strength",
    "sig_fvg": "fair value gap", "sig_ifvg": "inverse FVG", "sig_ema_stack": "EMA stack alignment",
    "cross_ema_stack": "EMA cross", "sig_tema": "TEMA", "sig_fractals": "fractal breakout",
}

CSV_FIELDS = [
    "vol_rank", "ticker", "company", "exchange", "index_tags", "large_cap", "signal", "direction_signal",
    "prob_up", "prob_down", "prob_range", "directional_confidence", "expected_move_pct", "vol_score", "rv20",
    "atr14_pct", "premarket_gap_pct", "strategy_signals", "independent_evidence", "news_status", "news_links",
    "options_decision", "options_structure", "options_legs", "premium_type", "entry_debit", "max_loss", "pnl_adverse", "pnl_modest",
    "pnl_favorable", "setup_quality", "iv_ratio", "iv_regime", "iv_tiebreak", "or_event", "or_note", "quote_status", "data_quality", "major_risks", "reason",
]


def flatten_row(r: Dict[str, Any]) -> Dict[str, Any]:
    opt = r.get("options") or {}
    cand = opt.get("candidate") or {}
    sc = cand.get("scenarios") or {}
    return {
        "vol_rank": r["vol_rank"], "ticker": r["ticker"], "company": r["company"], "exchange": r.get("exchange", ""),
        "index_tags": "|".join(r.get("index_tags", [])), "large_cap": r.get("large_cap"),
        "signal": r["signal"], "direction_signal": r["direction_signal"],
        "prob_up": r["prob_up"], "prob_down": r["prob_down"], "prob_range": r["prob_range"],
        "directional_confidence": r["directional_confidence"], "expected_move_pct": r["expected_move_pct"],
        "vol_score": r["vol_score"], "rv20": r["rv20"], "atr14_pct": r["atr14_pct"], "premarket_gap_pct": r["premarket_gap_pct"],
        "strategy_signals": "; ".join(f"{s['name']}:{s['signal']:+d}" for s in r.get("strategy_signals", []) if s["signal"]),
        "independent_evidence": r.get("independent_evidence"),
        "news_status": (r.get("news") or {}).get("status"),
        "news_links": " ".join(n["url"] for n in ((r.get("news") or {}).get("supporting", []) + (r.get("news") or {}).get("contradicting", []))),
        "options_decision": opt.get("decision"), "options_structure": cand.get("structure"),
        "options_legs": " / ".join(f"{'+' if l['side'] > 0 else '-'}{l['contract']}" for l in cand.get("legs", [])),
        "premium_type": cand.get("premium_type"),
        "entry_debit": cand.get("entry_debit"), "max_loss": cand.get("max_loss"),
        "pnl_adverse": sc.get("adverse"), "pnl_modest": sc.get("modest"), "pnl_favorable": sc.get("favorable"),
        "setup_quality": r.get("setup_quality"),
        "iv_ratio": (opt.get("iv_check") or {}).get("ratio"), "iv_regime": (opt.get("iv_check") or {}).get("regime"),
        "iv_tiebreak": opt.get("iv_tiebreak"),
        "or_event": (r.get("opening_range") or {}).get("event") or (r.get("opening_range") or {}).get("status"),
        "or_note": (r.get("opening_range") or {}).get("note"), "quote_status": r.get("quote_status"), "data_quality": r.get("data_quality"),
        "major_risks": "; ".join(r.get("major_risks", [])), "reason": r["reason"],
    }


def to_csv(report: Dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    w.writeheader()
    for r in report["rows"]:
        w.writerow(flatten_row(r))
    return buf.getvalue()


def to_json(report: Dict[str, Any]) -> str:
    return json.dumps(report, indent=2, default=str)


def sort_rows(rows: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    if key == "confidence":
        return sorted(rows, key=lambda r: -(r.get("directional_confidence") or 0))
    if key == "setup_quality":
        return sorted(rows, key=lambda r: -(r.get("setup_quality") if r.get("setup_quality") is not None else -1e9))
    return sorted(rows, key=lambda r: r["vol_rank"])


def times_block(published_at: datetime) -> Dict[str, str]:
    return {
        "published_et": published_at.astimezone(ET).strftime("%Y-%m-%d %I:%M %p ET"),
        "published_ct": published_at.astimezone(CT).strftime("%Y-%m-%d %I:%M %p CT"),
    }


LATE_AFTER = timedelta(minutes=1)


def publication_times(report: Dict[str, Any], at: datetime) -> Dict[str, Any]:
    """What a report says about its own publication, from the moment it was really published. A report is built before
    it is published, so the times it was built with are only an estimate: a slow build or a sleeping computer delays it."""
    late = at - datetime.fromisoformat(report["scheduled_publish_at"]) if report.get("scheduled_publish_at") else timedelta(0)
    is_late = report["kind"] == "premarket" and late >= LATE_AFTER
    return {"published_at": at.astimezone(UTC).isoformat(), **times_block(at), "late_publication": is_late,
            "minutes_late": int(late.total_seconds() // 60) if is_late else 0}


def late_text(report: Dict[str, Any]) -> str:
    """'' when on time."""
    if not report.get("late_publication"):
        return ""
    n = report.get("minutes_late")
    if not n:
        return "LATE: published after the scheduled time"
    gap = f"{n} minute{'s' if n != 1 else ''}" if n < 120 else f"{n / 60:.1f} hours"
    due = datetime.fromisoformat(report["scheduled_publish_at"])
    return (f"LATE: published {gap} after the scheduled {due.astimezone(ET).strftime('%I:%M %p ET').lstrip('0')} / "
            f"{due.astimezone(CT).strftime('%I:%M %p CT').lstrip('0')}")


def _premium_text(cand: Dict[str, Any]) -> str:
    if not cand:
        return ""
    d = cand["entry_debit"]
    prem = f"credit ${-d:.2f}" if cand.get("premium_type") == "credit" else f"debit ${d:.2f}"
    return f"<br>{prem}, max loss ${cand['max_loss']:.0f}"


def _iv_text(opt: Dict[str, Any]) -> str:
    c = opt.get("iv_check")
    if not c:
        return ""
    return f"<br>IV {c['regime']}: implied {c['implied_move_pct']:.2f}% vs expected {c['expected_move_pct']:.2f}% (x{c['ratio']:.2f})"


def _search_box() -> str:
    """The research search bar (suggestions as you type; choosing one opens that instrument's research page)."""
    from .research_views import search_box
    return search_box()


def to_html(report: Dict[str, Any], sort: str = "volatility") -> str:
    h = report["headline"]
    esc = html.escape
    color = {"CALL": "#0a7d32", "PUT": "#b3261e", "NO TRADE": "#666"}
    rows_html = []
    for r in sort_rows(report["rows"], sort):
        opt = r.get("options") or {}
        cand = opt.get("candidate") or {}
        news = r.get("news") or {}
        links = "".join(f'<li><a href="{esc(n["url"])}">{esc(n["headline"])}</a> ({esc(n["source"])})</li>'
                        for n in news.get("supporting", [])[:2] + news.get("contradicting", [])[:2])
        strat = ", ".join(f"{s['name']} {'▲' if s['signal'] > 0 else '▼'}" for s in r.get("strategy_signals", []) if s["signal"])
        rows_html.append(
            f"<tr><td>{r['vol_rank']}</td><td><b>{esc(r['ticker'])}</b><br><small>{esc(r['company'])}</small></td>"
            f"<td>{esc(' '.join(r.get('index_tags', [])))}{' LC' if r.get('large_cap') else ''}</td>"
            f"<td style='color:{color.get(r['signal'], '#000')};font-weight:600'>{r['signal']}"
            f"{'' if r['signal'] == r['direction_signal'] else '<br><small>dir: ' + r['direction_signal'] + '</small>'}</td>"
            f"<td>{r['prob_up']:.2f} / {r['prob_down']:.2f} / {r['prob_range']:.2f}</td>"
            f"<td>{r['expected_move_pct']:+.2f}%</td><td>{r['premarket_gap_pct']:+.2f}%</td>"
            f"<td>{esc(strat) or '—'}</td><td>{esc(news.get('status', ''))}<ul>{links}</ul></td>"
            f"<td>{esc(str(opt.get('decision', '—')))} {esc(str(cand.get('structure', '')))}<br><small>"
            f"{esc(' / '.join(l['contract'] for l in cand.get('legs', [])))}"
            f"{_premium_text(cand)}{_iv_text(opt)}{'<br>OR: ' + esc(r['opening_range']['note']) if r.get('opening_range') else ''}</small></td>"
            f"<td>{esc(str(r.get('quote_status')))}</td><td>{esc('; '.join(r.get('major_risks', [])))}</td>"
            f"<td>{esc(r['reason'])}</td></tr>"
        )
    warn = "".join(f"<li>{esc(w)}</li>" for w in report.get("warnings", []))
    status_banner = (
        "<div style='background:#b3261e;color:#fff;padding:10px;font-weight:700'>INCOMPLETE REPORT — critical data "
        "unavailable. Do not treat as a full forecast.</div>" if report["status"] != "complete" else ""
    )
    if late_text(report):
        status_banner += f"<div style='background:#ffe8a3;color:#4a3500;padding:10px;font-weight:600'>{esc(late_text(report))}</div>"
    fx = ", ".join(f"{k} {v:+.2f}%" for k, v in (h.get("forex") or {}).items() if v is not None)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{esc(report['title'])}</title>
<style>body{{font:13px system-ui,sans-serif;margin:16px}}table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #ddd;padding:4px;vertical-align:top;text-align:left}}th{{background:#f4f4f4;position:sticky;top:0}}
ul{{margin:0;padding-left:14px}}
input[type=search]{{font-size:16px;padding:9px 12px;width:100%;box-sizing:border-box;border:1px solid #ccc;border-radius:10px}}
#sugg{{position:absolute;z-index:5;background:#fff;max-width:720px;width:100%;box-shadow:0 4px 14px rgba(0,0,0,.15);border-radius:8px}}
#sugg div{{padding:8px 10px;border-bottom:1px solid #eee;cursor:pointer}}#sugg div:hover{{background:#f2f2f2}}</style></head><body>{status_banner}
<h2>{esc(report['title'])}</h2>
<div style="max-width:720px;margin:6px 0 10px">{_search_box()}</div>
<p><a href="/lab">AI Research Lab: journal, outcomes, which sources help, models</a> · <a href="/research/history">Search history &amp; AI learning</a></p>
<p><b>Session</b> {report['session_date']} · <b>Published</b> {esc(report['published_et'])} / {esc(report['published_ct'])} ·
<b>Data cutoff</b> {esc(report['data_cutoff_et'])}{' (premarket prices through ' + esc(report['premarket_prices_through_et']) + ')' if report.get('premarket_prices_through_et') else ''} · <b>Model</b> {esc(report['model_version'])} · <b>Kind</b> {report['kind']}</p>
<p><b>{h['counts']['CALL']} CALL · {h['counts']['PUT']} PUT · {h['counts']['NO TRADE']} NO TRADE</b> ·
Market: {esc(h.get('market_summary', ''))} · FX overnight: {esc(fx)}</p>
<p><small>Research only. This system cannot place, modify or cancel orders. Volatility rank and directional confidence are separate fields.</small></p>
{'<ul>' + warn + '</ul>' if warn else ''}
<p>Sort: <a href="?sort=volatility">volatility</a> · <a href="?sort=confidence">confidence</a> · <a href="?sort=setup_quality">setup quality</a></p>
<table><tr><th>Vol rank</th><th>Ticker</th><th>Index</th><th>Signal</th><th>P(up/down/range)</th><th>Exp. move</th>
<th>Gap</th><th>Strategies</th><th>News</th><th>Options</th><th>Quotes</th><th>Risks</th><th>Reason</th></tr>
{''.join(rows_html)}</table></body></html>"""
