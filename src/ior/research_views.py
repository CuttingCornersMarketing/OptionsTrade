"""HTML pages for on-demand research: search, instrument page with live progress, report, history and learning.

Server-rendered with a few lines of inline JavaScript (suggestions, the run button and progress polling); there is no
front-end build step. Every outside string (headlines, names) is escaped, and links point only at the URLs the data
sources supplied.
"""
from __future__ import annotations

import html
import json
from typing import Any, Dict, List, Optional

from . import instruments as ins
from . import ondemand
from .db import Database

E = html.escape


def T(iso: Optional[str]) -> str:
    """An ISO timestamp as Eastern and Central time."""
    from datetime import datetime
    from .calendar import fmt_et_ct
    try:
        return fmt_et_ct(datetime.fromisoformat(str(iso)))
    except (TypeError, ValueError):
        return str(iso or "")
CSS = ("body{font:14px/1.45 -apple-system,system-ui,sans-serif;margin:24px auto;max-width:1150px;padding:0 16px;color:#1d1d1f}"
       "h1{margin-bottom:4px}h2{margin-top:30px;border-bottom:1px solid #ddd;padding-bottom:4px}"
       "table{border-collapse:collapse;width:100%;margin:8px 0;font-size:13px}th,td{border-bottom:1px solid #eee;padding:5px 8px;text-align:left;vertical-align:top}"
       "th{background:#f6f6f7}.muted{color:#6e6e73}.warn{background:#fff4e5;padding:8px;border-radius:6px}"
       ".cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;margin:14px 0}"
       ".card{background:#f6f6f7;border-radius:10px;padding:12px}.card .n{font-size:22px;font-weight:600}"
       "input[type=search]{font-size:17px;padding:10px 12px;width:100%;box-sizing:border-box;border:1px solid #ccc;border-radius:10px}"
       "#sugg div{padding:8px 10px;border-bottom:1px solid #eee;cursor:pointer}#sugg div:hover{background:#f2f2f2}"
       "button{font-size:15px;padding:8px 14px;border-radius:8px;border:1px solid #888;background:#fff;cursor:pointer;margin:2px}"
       "button.primary{background:#1d1d1f;color:#fff;border-color:#1d1d1f}details{margin:8px 0}summary{cursor:pointer;font-weight:600;font-size:16px;padding:6px 0}"
       ".CALL{color:#0a7d32}.PUT{color:#b3261e}.big{font-size:26px;font-weight:700}code{background:#f2f2f2;padding:1px 4px;border-radius:4px}"
       "@media (prefers-color-scheme: dark){body{background:#111;color:#eee}a{color:#6cb4ff}th,.card{background:#1d1d1f}td,th{border-color:#333}"
       "button{background:#222;color:#eee}button.primary{background:#eee;color:#111;border-color:#eee}.warn{background:#3a2a10}#sugg div:hover{background:#222}input[type=search]{background:#1d1d1f;color:#eee}code{background:#222}}")
NAV = ("<p class='muted'>Research only: this system cannot place, change or cancel orders. "
       "<a href='/'>Top 50 report</a> · <a href='/research'>Search</a> · <a href='/research/history'>Search history &amp; AI learning</a> · "
       "<a href='/lab'>Research lab</a></p>")

SEARCH_JS = """
<script>
const box=document.getElementById('q'),out=document.getElementById('sugg');let t;
box.addEventListener('input',()=>{clearTimeout(t);t=setTimeout(async()=>{const q=box.value.trim();if(!q){out.innerHTML='';return}
const r=await fetch('/api/instruments?q='+encodeURIComponent(q));const js=await r.json();out.innerHTML='';
for(const x of js){const d=document.createElement('div');
d.textContent=x.symbol+' \\u2014 '+x.name+' \\u00b7 '+x.instrument_type.toUpperCase()+' \\u00b7 '+x.exchange+' \\u00b7 '+x.currency+
(x.country?' \\u00b7 '+x.country:'')+' \\u00b7 '+x.market_status+(x.supported==='unsupported'?' \\u00b7 not covered':'')+(x.match.startsWith('former')?' \\u00b7 '+x.match:'');
d.onclick=()=>location.href='/research/i/'+encodeURIComponent(x.instrument_id);out.appendChild(d)}
if(!js.length)out.innerHTML='<div class=muted>No match</div>'},180)});
</script>"""


def _page(title: str, body: str) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{E(title)}</title><style>{CSS}</style></head><body>{NAV}{body}</body></html>")


def search_box(value: str = "") -> str:
    return (f"<input id='q' type='search' autocomplete='off' value='{E(value)}' "
            f"placeholder='Search any stock, company, ETF, index or currency pair...'><div id='sugg'></div>{SEARCH_JS}")


def search_page(db: Database) -> str:
    recent = ondemand.history(db, limit=15)
    rows = "".join(f"<tr><td><a href='/research/r/{E(r['research_id'])}'>{E(r['symbol'])}</a></td><td>{E(r['classification'] or '')}</td>"
                   f"<td>{E(T(r['created_at']))}</td></tr>" for r in recent)
    wl = ondemand.watchlist(db)
    cov = ("<h2>Coverage</h2><ul><li><b>Model forecast</b> (CALL / PUT / NO TRADE): US common stocks with listed options.</li>"
           "<li><b>Research without a forecast</b>: US ETFs and ADRs, index ETFs (S&amp;P 500, Dow, Nasdaq-100, Russell 2000), "
           "and currency pairs (prices and technicals only).</li>"
           "<li><b>Not covered</b>: London Stock Exchange listings and FTSE indices, index levels themselves, analyst ratings, "
           "fundamentals and social sentiment. These are shown as not covered rather than guessed.</li></ul>")
    return _page("Research search", "<h1>On-demand research</h1>" + search_box() + cov +
                 ("<h2>Watchlist</h2><p>" + ", ".join(f"<a href='/research/i/{E(w)}'>{E(w)}</a>" for w in wl) +
                  "</p><p class='muted'>Researched automatically each morning from the same 8:25 a.m. ET data as the Top 50.</p>" if wl else "") +
                 ("<h2>Recent research</h2><table><tr><th>Ticker</th><th>Result</th><th>When</th></tr>" + rows + "</table>" if rows else ""))


RUN_JS = """
<script>
const IID=%s;let poll;
async function run(refresh){const h=document.getElementById('hz').value;
const r=await fetch('/api/research',{method:'POST',headers:{'Content-Type':'application/json','X-IOR-Request':'1'},
body:JSON.stringify({instrument_id:IID,horizon:h,refresh:refresh})});const js=await r.json();
if(!r.ok){document.getElementById('prog').textContent=js.detail||'Request refused';return}
if(js.cached&&js.research_id){document.getElementById('prog').innerHTML='Recent result (cached, no new forecast): <a href="/research/r/'+js.research_id+'">open report</a>';return}
watch(js.request_id)}
async function watch(id){clearInterval(poll);poll=setInterval(async()=>{const r=await fetch('/api/research/requests/'+id);const js=await r.json();
const done=js.progress.filter(x=>x.status==='done'||x.status==='skipped'||x.status==='failed').length;
let h='<p><b>'+js.status.toUpperCase()+'</b> \\u00b7 '+done+' of '+js.progress.length+' steps</p><ol>';
for(const x of js.progress){h+='<li>'+x.stage+' \\u2014 '+x.status+(x.detail?' <span class=muted>('+x.detail.replace(/</g,'&lt;')+')</span>':'')+'</li>'}
document.getElementById('prog').innerHTML=h+'</ol>'+(js.status==='queued'?'<p class=muted>Waiting for the research worker (runs between scheduled jobs).</p>':'');
if(js.status==='done'){clearInterval(poll);location.href='/research/r/'+js.research_id}
if(js.status==='failed'){clearInterval(poll);document.getElementById('prog').innerHTML+='<p class=warn>'+(js.error||'failed')+'</p>'}},2000)}
async function watchlist(on){await fetch('/api/watchlist',{method:'POST',headers:{'Content-Type':'application/json','X-IOR-Request':'1'},
body:JSON.stringify({instrument_id:IID,on:on})});location.reload()}
%s
</script>"""


def instrument_page(db: Database, iid: str, cfg) -> str:
    it = ins.get(db, iid)
    if it is None:
        return _page("Not found", "<h1>Unknown instrument</h1>" + search_box())
    hist = ondemand.history(db, iid, 30)
    running = db.conn.execute("SELECT request_id FROM research_requests WHERE instrument_id=? AND status IN ('queued','running') "
                              "ORDER BY requested_at DESC LIMIT 1", (iid,)).fetchone()
    plan = ondemand.snapshot_plan(__import__("ior.provenance", fromlist=["utcnow"]).utcnow(), cfg)
    on_wl = iid in ondemand.watchlist(db)
    head = (f"<h1>{E(it.symbol)} <span class='muted' style='font-weight:400'>{E(it.name)}</span></h1>"
            f"<p>{E(it.instrument_type.upper())} · {E(it.exchange)} · {E(it.currency)}{' · ' + E(it.country) if it.country else ''} · "
            f"{E(ins.market_status(it.instrument_type, it.exchange))} · id <code>{E(it.instrument_id)}</code></p>")
    if it.coverage_note:
        head += f"<p class='warn'>{E(it.coverage_note)}</p>"
    if it.supported == "unsupported":
        return _page(it.symbol, head + search_box())
    timing = {"scheduled": f"A forecast now uses the 8:25 a.m. ET data for the {plan['session_date']} session"
                           + (" (the session has opened, so it is for reference only and not used for learning)." if plan["after_open"] else "."),
              "early": f"A forecast now is an early snapshot for the {plan['session_date']} session.",
              "unavailable": f"The next model forecast can be made for the {plan['session_date']} session from "
                             f"{T(plan.get('available_from'))}; research now gives everything except the forecast."}[plan["mode"]]
    btns = ("<p><select id='hz'><option value='all'>All timeframes</option><option value='session_open_to_close'>Session open to close</option></select> "
            "<button class='primary' onclick='run(false)'>RUN FULL AI RESEARCH</button><button onclick='run(true)'>Refresh research</button> "
            + (f"<button onclick='watchlist(false)'>Remove from watchlist</button>" if on_wl else "<button onclick='watchlist(true)'>Add to watchlist</button>")
            + f" <a href='/research/compare?ids={E(iid)}'>Compare</a></p><p class='muted'>{E(timing)}</p><div id='prog'></div>")
    prev = "".join(f"<tr><td><a href='/research/r/{E(r['research_id'])}'>{E(T(r['created_at']))}</a></td>"
                   f"<td>{E(r['classification'] or '')}</td><td>{E(r['session_date'] or '')}</td><td>{E(r['model_version'] or '')}</td></tr>" for r in hist)
    js = RUN_JS % (json.dumps(iid), f"watch({json.dumps(running[0])});" if running else "")
    return _page(it.symbol, head + btns + ("<h2>Previous research</h2><table><tr><th>When</th><th>Result</th><th>Session</th><th>Model</th></tr>"
                                         + prev + "</table>" if prev else "") + js)


def _kv(d: Dict[str, Any], skip=()) -> str:
    rows = []
    for k, v in d.items():
        if k in skip or k.startswith("_") or v is None or v == [] or v == {}:
            continue
        if isinstance(v, dict):
            v = ", ".join(f"{a}: {b}" for a, b in v.items() if not isinstance(b, (dict, list)))
        elif isinstance(v, list):
            v = ", ".join(str(x) for x in v if not isinstance(x, (dict, list)))
        rows.append(f"<tr><th>{E(k.replace('_', ' '))}</th><td>{E(str(v))}</td></tr>")
    return "<table>" + "".join(rows) + "</table>"


def _table(rows: List[Dict[str, Any]], cols: List[str]) -> str:
    if not rows:
        return "<p class='muted'>none</p>"
    return ("<table><tr>" + "".join(f"<th>{E(c.replace('_', ' '))}</th>" for c in cols) + "</tr>" +
            "".join("<tr>" + "".join(f"<td>{E(str(r.get(c, '')) if r.get(c) is not None else '')}</td>" for c in cols) + "</tr>" for r in rows) + "</table>")


def chart_svg(ch: Optional[Dict[str, Any]], w: int = 900, h: int = 220) -> str:
    if not ch or not ch.get("close"):
        return ""
    vals = [v for k in ("close", "sma20", "sma50") for v in ch[k] if v is not None]
    lo, hi = min(vals), max(vals)
    n = len(ch["close"])
    def path(k):
        pts = [(i * w / max(n - 1, 1), h - (v - lo) / (hi - lo or 1) * (h - 20) - 10) for i, v in enumerate(ch[k]) if v is not None]
        return " ".join(("M" if j == 0 else "L") + f"{x:.1f},{y:.1f}" for j, (x, y) in enumerate(pts))
    return (f"<svg viewBox='0 0 {w} {h}' style='width:100%;max-width:{w}px' role='img' aria-label='Daily closes with 20- and 50-day averages'>"
            f"<path d='{path('close')}' fill='none' stroke='#1d6fd6' stroke-width='1.6'/>"
            f"<path d='{path('sma20')}' fill='none' stroke='#e8912d' stroke-width='1'/>"
            f"<path d='{path('sma50')}' fill='none' stroke='#8a8a8e' stroke-width='1' stroke-dasharray='4 3'/>"
            f"<text x='4' y='12' font-size='11' fill='#888'>{hi:.2f}</text><text x='4' y='{h - 2}' font-size='11' fill='#888'>{lo:.2f}</text></svg>"
            f"<p class='muted'>{E(ch['dates'][0])} to {E(ch['dates'][-1])}: close (blue), 20-day average (orange), 50-day average (grey dashed)</p>")


def report_page(db: Database, rid: str) -> str:
    b = ondemand.report(db, rid)
    if b is None:
        return _page("Not found", "<h1>Report not found</h1>")
    it, fin, m, s = b["instrument"], b.get("final") or {}, b.get("model") or {}, b.get("sections") or {}
    md = s.get("market_data") or {}
    cls = fin.get("classification", "")
    probs = (f"<p>P(up) <b>{fin['prob_up']:.0%}</b> · P(down) <b>{fin['prob_down']:.0%}</b> · P(little change) <b>{fin['prob_range']:.0%}</b> · "
             f"expected move {fin['expected_move_pct']:+.2f}% · data quality {E(fin['data_quality'])}</p>") if "prob_up" in fin else ""
    head = (f"<h1>{E(it['symbol'])} <span class='muted' style='font-weight:400'>{E(it['name'])}</span></h1>"
            f"<p>{E(it['instrument_type'].upper())} · {E(it['exchange'])} · {E(it['currency'])} · {E(b.get('market_status', ''))}"
            + (f" · last {md['last_price']} ({md.get('change_pct', 0):+.2f}%) at {E(T(md.get('last_price_time')) if 'T' in str(md.get('last_price_time')) else str(md.get('last_price_time')))}" if md.get("last_price") else "") + "</p>"
            f"<p class='big {E(cls)}'>{E(cls)}</p>{probs}"
            f"<p class='muted'>Generated {E(T(b['generated_at']))} · research id {E(rid)} · origin {E(b['origin'])}"
            + (f" · model {E(m.get('model_version', ''))} · data cutoff {E(T(m.get('data_cutoff')))} · "
               f"horizon {E(m.get('horizon', ''))} for {E(m.get('session_date', ''))}, expires {E(T(m.get('expires_at')))}" if m.get("model_version") else "")
            + f"</p><p><a href='/research/i/{E(it['instrument_id'])}'>Run again / refresh</a> · <a href='/api/research/reports/{E(rid)}'>Download JSON</a> · "
            f"<a href='/research/r/{E(rid)}/download'>Download HTML</a></p>")
    sec = []
    def box(title, inner, open_=False):
        sec.append(f"<details{' open' if open_ else ''}><summary>{E(title)}</summary>{inner}</details>")
    box("1. AI executive summary", f"<p>{E(b.get('summary', ''))}</p>" + chart_svg(b.get("chart")), True)
    if m.get("row"):
        r = m["row"]
        ctab = "".join(f"<tr><td>{E(k)}</td><td>{v:+.4f}</td></tr>" for k, v in sorted((m.get("contributions") or {}).items(), key=lambda x: -abs(x[1])))
        box("2. Prediction and probability",
            f"<p>{E(r['reason'])}</p><p class='muted'>Probabilities are calibrated on validation days (temperature scaling) and the "
            f"three outcomes are mutually exclusive: UP or DOWN means a move of at least the label threshold with closes on one side of "
            f"VWAP; anything else is little change.</p>"
            f"<p>Thresholds: P ≥ {m['thresholds']['min_prob']:.0%} and a lead of {m['thresholds']['min_margin']:.0%}. "
            f"In training population: {'yes' if m['in_training_population'] else 'no'} · Volatility rank today: {m.get('volatility_rank') or 'not ranked'}"
            f" · In today's Top 50: {'yes' if m.get('in_top50') else 'no'}</p>"
            + (f"<p class='warn'>{E(m['snapshot_note'])}</p>" if m.get("snapshot_note") else "")
            + "<h4>Model attribution by input group</h4><table>" + ctab + "</table><p class='muted'>" + E(m.get("contributions_note", "")) + "</p>"
            + "<h4>All timeframes</h4>" + _table(m.get("other_horizons") or [], ["title", "classification", "p_up", "p_down", "p_range", "expected_move_pct", "validation", "note"])
            + "".join(f"<p class='muted'>{E(x)}</p>" for x in m.get("not_trained", []))
            + "<h4>Challenger models (shadow, not published)</h4>" + _table(m.get("challengers") or [], ["version", "classification", "p_up", "p_down", "p_range"]), True)
    else:
        box("2. Prediction and probability", f"<p>{E(m.get('why') or fin.get('why') or '')}</p>", True)
    t = s.get("technical") or {}
    tf = [{"timeframe": k, **v} for k, v in (t.get("timeframes") or {}).items()]
    box("3. Technical analysis", f"<p>{E(t.get('timeframe_agreement', t.get('status', '')))}</p>" + _table(tf, ["timeframe", "trend", "close_vs_ema20_pct", "rsi14", "bars"])
        + "<ul>" + "".join(f"<li>{E(x)}</li>" for x in t.get("structure", [])) + "</ul>" + _kv(t.get("indicators") or {})
        + (_kv(t.get("relative_strength") or {}) if t.get("relative_strength") else "")
        + "<h4>Admission test results for indicator groups</h4>" + _kv(t.get("admission_verdicts") or {}) + f"<p class='muted'>{E(t.get('note', ''))}</p>")
    o = s.get("options") or {}
    sc = o.get("scenarios") or {}
    box("4. Options intelligence", (_kv(o, skip=("at_the_money", "term_structure", "scenarios", "volume_above_open_interest", "expirations", "premium_probabilities", "notes"))
        + "<h4>At the money, nearest expiration</h4>" + _table([{"side": k, **v} for k, v in (o.get("at_the_money") or {}).items()],
                                                                ["side", "contract", "dte", "strike", "bid", "ask", "spread_pct", "iv_pct", "delta", "gamma", "theta", "vega", "open_interest", "volume", "breakeven_move_pct", "theta_share_of_premium_pct"])
        + "<h4>Term structure</h4>" + _table(o.get("term_structure") or [], ["expiration", "dte", "atm_iv_pct"])
        + "<h4>Bullish and bearish contracts, judged separately</h4>" + _table([{"side": k, **v} for k, v in sc.items() if isinstance(v, dict)],
                                                                             ["side", "decision", "structure", "expected_pnl_usd", "max_loss_usd", "reason"])
        + f"<p class='muted'>{E(sc.get('note', '') if isinstance(sc, dict) else '')}</p>"
        + "<h4>Chance of a positive premium return</h4>" + _kv({k: v for k, v in (o.get("premium_probabilities") or {}).items()}) + f"<p class='muted'>{E(o.get('premium_probability_note', ''))}</p>"
        + "<h4>Volume above open interest</h4>" + _table(o.get("volume_above_open_interest") or [], ["contract", "volume", "open_interest"])
        + "".join(f"<p class='muted'>{E(x)}</p>" for x in o.get("notes", []))) if o.get("status") == "ok" else f"<p>{E(o.get('status', 'not available'))}</p>")
    n = s.get("news") or {}
    items = "".join(f"<tr><td>{E(x['published_at'][:16].replace('T', ' '))}</td><td><a href='{E(x['url'])}' rel='noopener noreferrer'>{E(x['headline'])}</a>"
                    f"<br><small class='muted'>{E(x['source'])} · {E(x['kind'])} · {E(x['timing'])}"
                    + (f" · also about {E(', '.join(x['other_symbols']))}" if x["other_symbols"] else "") + f"</small></td><td>{E(x['tone'])}</td></tr>"
                    for x in n.get("items", [])[:25])
    box("5. Current news", (_table([{"window": k, **v} for k, v in (n.get("windows") or {}).items()], ["window", "items", "positive", "negative"])
                            + ("<p class='warn'>Recent headlines point both ways.</p>" if n.get("conflicting") else "")
                            + "<table><tr><th>Published (UTC)</th><th>Headline</th><th>Tone</th></tr>" + items + "</table>"
                            + f"<p class='muted'>{E(n.get('method', ''))}</p>") if n.get("items") is not None else f"<p>{E(n.get('status', ''))}</p>")
    box("6. Global market impact", _kv(s.get("market") or {}))
    f = s.get("filings") or {}
    box("7. Fundamentals and filings", (_kv(f, skip=("recent",)) + _table(f.get("recent") or [], ["accepted_at", "form", "what", "items"])
                                        + (f"<p><a href='{E(f['edgar_link'])}' rel='noopener noreferrer'>All filings on EDGAR</a></p>" if f.get("edgar_link") else "")
                                        + "<p class='muted'>Financial statement figures are not loaded.</p>"))
    box("8. Historical patterns", _kv(s.get("price_history") or {}))
    ev = s.get("evidence") or {}
    box("9. Bullish evidence", "<ul>" + "".join(f"<li>{E(x)}</li>" for x in ev.get("bullish", [])) + "</ul>")
    box("10. Bearish evidence", "<ul>" + "".join(f"<li>{E(x)}</li>" for x in ev.get("bearish", [])) + "</ul>"
        + ("<p><b>Conflicts:</b> " + E("; ".join(ev.get("conflicts", []))) + "</p>" if ev.get("conflicts") else "") + f"<p class='muted'>{E(ev.get('note', ''))}</p>")
    box("11. Upcoming catalysts", "<ul>" + "".join(f"<li>{E(x)}</li>" for x in b.get("catalysts", [])) + "</ul>")
    box("12. What would invalidate the prediction", "<ul>" + "".join(f"<li>{E(x)}</li>" for x in b.get("invalidation", [])) + "</ul>")
    rel = s.get("reliability") or {}
    box("13. Historical prediction accuracy", _kv(rel, skip=("validation_at_training",)))
    box("14. Data sources and what is missing", "<ul>" + "".join(f"<li>{E(x)}</li>" for x in b.get("missing", [])) + "</ul>"
        + _kv({"daily bars": md.get("daily_feed"), "news": (n or {}).get("source"), "options feed": o.get("feed"), "price note": md.get("price_note")}))
    j = b.get("journal") or {}
    box("15. Recorded for evaluation", _kv(j))
    return _page(f"{it['symbol']} research", head + "".join(sec))


def history_page(db: Database, ticker: Optional[str] = None, classification: Optional[str] = None) -> str:
    from .outcomes import joined
    ls = ondemand.learning_summary(db)
    cards = [("Research searches", ls.get("searches", 0)), ("Unique instruments", ls.get("unique_instruments", 0)),
             ("Reports", ls.get("reports", 0)), ("Model forecasts", ls.get("predictions", 0)),
             ("Counted for learning", ls.get("learning_observations", 0)), ("Awaiting evaluation", ls.get("awaiting_evaluation", 0)),
             ("Evaluated", ls.get("evaluated", 0))]
    df = ondemand.manual_population(db)
    rows = []
    if len(df):
        if ticker:
            df = df[df["ticker"] == ticker.upper()]
        if classification:
            df = df[df["classification"] == classification.upper()]
        for _, r in df.sort_values("session_date", ascending=False).head(300).iterrows():
            rows.append({"session": r["session_date"], "ticker": r["ticker"], "forecast": r["classification"],
                         "p_up/down/flat": f"{r['p_up']:.2f} / {r['p_down']:.2f} / {r['p_range']:.2f}",
                         "outcome": r["label"] if isinstance(r["label"], str) else (r["outcome_status"] if isinstance(r["outcome_status"], str) else "pending"),
                         "open_to_close_pct": round(r["oc_ret"] * 100, 2) if r["oc_ret"] == r["oc_ret"] and r["oc_ret"] is not None else "",
                         "counted": "yes" if r["learning_eligible"] == 1 and not r["in_top50"] else "no",
                         "why_not": "in Top 50" if r["in_top50"] else ("" if r["learning_eligible"] == 1 else r["eligibility_reason"]),
                         "origin": r["origin"]})
    learned = []
    if ls.get("evaluated", 0) < 30:
        learned.append(f"Nothing learned yet: {ls.get('evaluated', 0)} manual forecasts have been evaluated. Rates and comparisons are shown "
                       "once at least 30 have matured, and manual results can only affect a model change after "
                       "100 (ondemand.min_manual_for_promotion).")
    else:
        d = ls.get("directional", {})
        learned.append(f"Log loss on manual forecasts {ls.get('log_loss')} against {ls.get('uniform_log_loss')} for guessing evenly "
                       f"(lower is better). CALL/PUT right {d.get('right', 0)} of {d.get('n', 0)}.")
    filt = ("<form><input name='ticker' placeholder='ticker' value='" + E(ticker or "") + "'> <select name='classification'><option value=''>any</option>"
            + "".join(f"<option{' selected' if (classification or '').upper() == c else ''}>{c}</option>" for c in ("CALL", "PUT", "NO TRADE"))
            + "</select> <button>Filter</button></form>")
    body = ("<h1>Search history &amp; AI learning</h1>"
            "<div class='cards'>" + "".join(f"<div class='card'><div class='n'>{v:,}</div><div>{E(k)}</div></div>" for k, v in cards) + "</div>"
            "<h2>What the system has learned from searches</h2>" + "".join(f"<p>{E(x)}</p>" for x in learned)
            + ("<h2>By confidence</h2>" + _table([{"confidence": k, **v} for k, v in (ls.get("by_confidence") or {}).items()], ["confidence", "n", "happened_pct"]) if ls.get("by_confidence") else "")
            + "<h2>Excluded from learning</h2>" + _kv(ls.get("excluded") or {})
            + "<p class='muted'>Manual searches are a separate population from the Top 50: they are never mixed into Top 50 results, each "
              "stock counts once per session (the first request before the open), and how often a stock is searched is never used as evidence.</p>"
            + "<h2>Forecasts and outcomes</h2>" + filt
            + _table(rows, ["session", "ticker", "forecast", "p_up/down/flat", "outcome", "open_to_close_pct", "counted", "why_not", "origin"]))
    return _page("Search history & AI learning", body)


def compare_page(db: Database, ids: List[str]) -> str:
    rows = []
    for iid in ids[:6]:
        h = ondemand.history(db, iid, 1)
        b = ondemand.report(db, h[0]["research_id"]) if h else None
        fin = (b or {}).get("final") or {}
        t = ((b or {}).get("sections") or {}).get("technical") or {}
        rows.append({"instrument": iid, "result": fin.get("classification", "no research yet"), "p_up": fin.get("prob_up"), "p_down": fin.get("prob_down"),
                     "p_flat": fin.get("prob_range"), "expected_move_pct": fin.get("expected_move_pct"),
                     "timeframes": t.get("timeframe_agreement"), "researched": (b or {}).get("generated_at", "")[:16]})
    return _page("Compare", "<h1>Compare</h1><p class='muted'>Latest stored research for each instrument. Add more with "
                 "<code>?ids=US:NASDAQ:AAPL,US:NASDAQ:MSFT</code>.</p>" + search_box()
                 + _table(rows, ["instrument", "result", "p_up", "p_down", "p_flat", "expected_move_pct", "timeframes", "researched"]))
