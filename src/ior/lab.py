"""AI Research Lab: read-only page and JSON for the journal, outcomes, source contributions and models.

Everything shown is read from the database; nothing here can change configuration, models or data. All text that
came from outside (tickers, headlines, reasons) is HTML-escaped.
"""
from __future__ import annotations

import html
import json
from typing import Any, Dict, List, Optional

import pandas as pd

from .attribution import latest_runs, prospective
from .audit import audit
from .db import Database
from .horizons import TITLES
from .metrics import compare_roles, summarize
from .option_history import iv_rank
from .option_history import summary as opt_summary
from .outcomes import joined
from .sources import label as source_label

E = html.escape


def overview(db: Database) -> Dict[str, Any]:
    c = db.conn
    one = lambda q, *a: c.execute(q, a).fetchone()[0]
    ev = [dict(r) for r in c.execute("SELECT * FROM model_events ORDER BY id")]
    champ = next((e for e in reversed(ev) if e["event"] in ("promoted", "rolled_back", "baseline_champion")), None)
    decided = {e["version"] for e in ev if e["event"] in ("promoted", "rejected", "rolled_back", "baseline_champion")}
    chall = [e for e in ev if e["event"] == "registered_challenger" and e["version"] not in decided]
    last_cycle = c.execute("SELECT session_date, status, finished_at, checkpoint FROM jobs WHERE job_name='retrain' "
                           "ORDER BY started_at DESC LIMIT 1").fetchone()
    last_pub = c.execute("SELECT * FROM publications ORDER BY published_at DESC LIMIT 1").fetchone()
    prov = c.execute("SELECT source, dataset, status, MAX(received_at) AS at FROM provenance_log "
                     "WHERE session_date=(SELECT MAX(session_date) FROM provenance_log) GROUP BY source, dataset").fetchall()
    return {
        "predictions_journaled": one("SELECT COUNT(*) FROM prediction_journal WHERE role='champion'"),
        "shadow_predictions": one("SELECT COUNT(*) FROM prediction_journal WHERE role='challenger'"),
        "sessions_journaled": one("SELECT COUNT(DISTINCT session_date) FROM prediction_journal"),
        "outcomes_matured": one("SELECT COUNT(DISTINCT prediction_id) FROM prediction_outcomes WHERE status='matured'"),
        "outcomes_missing": one("SELECT COUNT(DISTINCT prediction_id) FROM prediction_outcomes WHERE status='missing'"),
        "candidates_recorded": one("SELECT COUNT(*) FROM candidate_funnel WHERE ticker != '_UNIVERSE_'"),
        "attribution_runs": one("SELECT COUNT(*) FROM source_attribution_runs"),
        "champion": champ["version"] if champ else None,
        "challengers": [e["version"] for e in chall],
        "last_research_cycle": dict(last_cycle) if last_cycle else None,
        "last_publication": dict(last_pub) if last_pub else None,
        "data_sources": [dict(r) for r in prov],
    }


def _table(rows: List[Dict[str, Any]], cols: List[str], heads: Optional[List[str]] = None) -> str:
    if not rows:
        return "<p class='muted'>Nothing recorded yet.</p>"
    h = "".join(f"<th>{E(x)}</th>" for x in (heads or cols))
    body = "".join("<tr>" + "".join(f"<td>{E('' if r.get(c) is None else str(r.get(c)))}</td>" for c in cols) + "</tr>"
                   for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>"


def _pct(x) -> str:
    return "–" if x is None else f"{x * 100:.1f}%"


def _rate(r: Optional[Dict[str, Any]]) -> str:
    if not r or not r.get("n"):
        return "– (n=0)"
    lo, hi = r["ci95"]
    return f"{_pct(r['rate'])} (n={r['n']}, 95% CI {_pct(lo)}–{_pct(hi)})"


def _bar(v: float, scale: float) -> str:
    w = min(100, abs(v) / scale * 100) if scale > 0 else 0
    color = "#2f7d4a" if v > 0 else "#b3412e"
    side = "left:50%" if v > 0 else f"right:50%"
    return (f"<div class='bar'><div class='zero'></div><div style='position:absolute;{side};width:{w / 2:.1f}%;"
            f"height:100%;background:{color}'></div></div>")


def sources_section(db: Database) -> str:
    runs = latest_runs(db, "backtest_ablation", 5)
    out = ["<h2 id='sources'>Which research sources help</h2>",
           "<p class='muted'>Leave-one-source-out on purged walk-forward folds: <b>gain</b> is how much worse the "
           "out-of-sample log loss gets when the source is removed (positive = the source helps). Intervals come "
           "from a block bootstrap over trading days; p-values are Holm-corrected across sources. "
           "Influence is how much weight the evidence supports (0 to 1). It does not change the published model: the "
           "weekly retrain trains a challenger that uses these weights, and it must pass the promotion rules first. "
           "<b>Not measurable</b> means too few days in the saved history have real data for this source.</p>"]
    if not runs:
        out.append("<p class='muted'>No attribution run yet. It runs with the weekly retrain (Saturday), "
                   "or on demand with <code>ior source-attribution</code>.</p>")
    else:
        r = runs[0]["results"]
        if r.get("synthetic"):
            out.append("<p class='warn'>Latest run used synthetic fixture data: it tests the software only and is not evidence about markets.</p>")
        out.append(f"<p>Run {E(runs[0]['run_id'])} on {E(str(r['data_window']))}: {r['n_rows']:,} rows, {r['n_days']} days, "
                   f"model {E(r['model_kind'])}, full-model test log loss {r['full_model_test_logloss']:.4f} "
                   f"(always forecasting the usual mix of outcomes: {r.get('usual_mix_logloss') or float('nan'):.4f}; "
                   f"equal three-way guess: {r['uniform_logloss']:.4f}).</p>")
        items = sorted(r["sources"].items(), key=lambda kv: -kv[1]["mean_logloss_gain"])
        scale = max([abs(v["mean_logloss_gain"]) for _, v in items] + [1e-9])
        rows = "".join(
            f"<tr><td>{E(v['label'])}</td><td class='v-{E(v['verdict'])}'>{E(v['verdict'].replace('_', ' '))}</td>"
            f"<td>{_bar(v['mean_logloss_gain'], scale)}</td><td>{v['mean_logloss_gain']:+.5f}</td>"
            f"<td>[{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]</td><td>{v['p_helps_holm']:.3f}</td>"
            f"<td>{v['folds_positive']}/{v['folds']}</td><td>{v['influence']:.2f}</td><td>{v.get('days_with_data', '–')}</td></tr>" for _, v in items)
        out.append("<table><thead><tr><th>Source</th><th>Verdict</th><th></th><th>Gain</th><th>95% CI</th>"
                   f"<th>p (helps, Holm)</th><th>Folds +</th><th>Influence</th><th>Days with data</th></tr></thead><tbody>{rows}</tbody></table>")
        if len(runs) > 1:
            hist = []
            for run in runs:
                rr = run["results"]
                hist.append({"run": run["run_id"], "window": " to ".join(rr["data_window"]),
                             "helps": ", ".join(rr["summary"]["helps"]) or "none",
                             "hurts": ", ".join(rr["summary"]["hurts"]) or "none"})
            out.append("<h3>History</h3>" + _table(hist, ["run", "window", "helps", "hurts"]))
    pro = prospective(db, "champion")
    out.append("<h3>Forward check on published predictions</h3>")
    if not pro["sources"]:
        out.append(f"<p class='muted'>{E(pro.get('note', 'no data'))}. Each journaled prediction stores how much every "
                   "source pushed it toward up or down; once outcomes mature, those pushes are scored here.</p>")
    else:
        rows = [{"source": v["label"], "status": v["status"].replace("_", " "), "predictions": v["n"], "days": v["days"],
                 "mean score": f"{v['mean_score']:+.5f}", "95% CI": f"[{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]",
                 "agreement": _pct(v["direction_agreement_when_pushing"])} for v in pro["sources"].values()]
        out.append(_table(rows, list(rows[0].keys())))
    return "".join(out)


def metrics_section(db: Database) -> str:
    df = joined(db, "champion")
    out = ["<h2 id='performance'>Forward performance (published model)</h2>"]
    if df.empty:
        return "".join(out) + "<p class='muted'>No journaled predictions yet. The journal starts with the next published report.</p>"
    for h, g in df.groupby("horizon"):
        m = summarize(g)
        o = m["outcomes"]
        out.append(f"<h3>Horizon: {E(h)}</h3><p>{m['n_predictions']} predictions over {m['sessions']} sessions: "
                   f"{o['matured']} evaluated, {o['missing']} missing data, {o['pending']} pending.</p>")
        if "probability" in m:
            p = m["probability"]
            b = p["vs_uniform_daily_bootstrap"]
            out.append("<ul>"
                       f"<li>CALL precision: {_rate(m['call_precision'])}</li>"
                       f"<li>PUT precision: {_rate(m['put_precision'])}</li>"
                       f"<li>Wrong-way rate on signals: {_rate(m['wrong_way_rate'])}</li>"
                       f"<li>Coverage (signals / names): {_rate(m['coverage'])}</li>"
                       f"<li>NO TRADE on range days: {_rate(m['no_trade']['abstained_on_range'])} vs base range rate "
                       f"{_rate(m['no_trade']['base_range_rate'])}; missed moves {m['no_trade']['missed_moves']}</li>"
                       f"<li>Log loss {p['log_loss']:.4f} vs uniform {p['baseline_uniform_log_loss']:.4f} and climatology "
                       f"{p['baseline_climatology_log_loss']:.4f}; daily difference vs uniform {b['mean']:+.4f} "
                       f"(95% CI {b['lo']:+.4f} to {b['hi']:+.4f}, {b['n']} days)</li>"
                       f"<li>Brier {p['brier']:.4f}; calibration error {p['ece']:.3f}</li>"
                       f"<li>Options outcomes: {E(json.dumps(m['options_outcomes']))}</li></ul>")
            out.append("<h4>Confusion (classification × what happened)</h4>" + _table(
                [{"classification": k, **v} for k, v in m["confusion"].items()], ["classification", "UP", "DOWN", "RANGE"]))
            out.append("<h4>Ranking quality</h4>" + _table(
                [{"top": r["top"], "names": r["n"], "labelled move rate": _rate(r["labelled_move_rate"]),
                  "mean |move|": f"{r['mean_abs_move_pct']:.2f}%" if r["mean_abs_move_pct"] is not None else "–",
                  "directional accuracy": _rate(r["directional_accuracy"])} for r in m["ranking"]],
                ["top", "names", "labelled move rate", "mean |move|", "directional accuracy"]))
            if m.get("likely_causes"):
                out.append("<h4>Most common error tags</h4>" + _table(
                    [{"tag": k.replace("_", " "), "count": v} for k, v in m["likely_causes"].items()], ["tag", "count"]))
    return "".join(out)


def candidates_section(db: Database) -> str:
    out = ["<h2 id='indicators'>Candidate indicators</h2>",
           "<p class='muted'>New technical indicators are tested before any model may use them: each group is added to the current "
           "inputs, and <b>gain</b> is how much out-of-sample log loss improves. Groups that pass get a challenger of their own, "
           "and one more challenger uses every group with enough history at once. Challengers run unpublished and must beat the "
           "published model before replacing it.</p>"]
    runs = latest_runs(db, "admission", 1)
    if not runs:
        return "".join(out) + "<p class='muted'>Not tested yet. The test runs with the weekly retrain.</p>"
    r = runs[0]["results"]
    items = sorted(r["sources"].values(), key=lambda v: -v["gain"])
    scale = max([abs(v["gain"]) for v in items] + [1e-9])
    body = "".join(f"<tr><td>{E(v['label'])}</td><td class='v-{E(v['verdict'])}'>{E(v['verdict'].replace('_', ' '))}</td><td>{_bar(v['gain'], scale)}</td>"
                   f"<td>{v['gain']:+.5f}</td><td>[{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]</td><td>{v['p_holm']:.3f}</td>"
                   f"<td>{v['folds_positive']}/{v['folds']}</td></tr>" for v in items)
    out.append(f"<p>{E(' to '.join(r['data_window']))}, {E(r['model_kind'])} model. Passed: {E(', '.join(r['admitted']) or 'none')}.</p>"
               "<table><thead><tr><th>Group</th><th>Verdict</th><th></th><th>Gain</th><th>95% CI</th><th>p (helps, Holm)</th><th>Folds +</th></tr></thead>"
               f"<tbody>{body}</tbody></table>")
    return "".join(out)


def implied_section(db: Database) -> str:
    from . import implied_test
    from .config import ResearchConfig
    r = implied_test.run(db, ResearchConfig())
    out = ["<h2 id='implied'>Move size: model against option prices</h2>",
           "<p class='muted'>Option prices already contain the market's estimate of how much a stock will move. The horizon models "
           "can predict move size, but that only matters if they do it better than option prices. For each matured Top 50 forecast "
           "with collected option data, both give a chance of a big move; lower Brier score is better, and AUC (0.5 = no ranking "
           "ability) ignores calibration. Option prices for past dates cannot be downloaded, so this grows one session at a time.</p>",
           f"<p><b>{E(implied_test.plain(r))}</b></p>"]
    rows = [{"horizon": x["title"], "verdict": x["verdict"], "forecasts": x["with_option_data"], "sessions": x["sessions"],
             "big-move rate": x.get("big_move_rate"), "Brier model": x.get("brier_model"), "Brier options": x.get("brier_options"),
             "AUC model": x.get("auc_model"), "AUC options": x.get("auc_options")} for x in r["rows"]]
    out.append(_table(rows, list(rows[0].keys())))
    out.append("<p class='muted'>" + E(r["rule"]) + " " + " ".join(E(c) for c in r["caveats"]) + "</p>")
    return "".join(out)


def market_section(db: Database) -> str:
    from . import market_test
    r = market_test.latest(db)
    out = ["<h2 id='market'>Market direction on strong days</h2>",
           "<p class='muted'>Can the whole market's direction (SPY, open to close) be called before the open, only on the days the model "
           "feels strongest about? Tested on years it had not trained on, with rules fixed in advance. It does not feed the report.</p>"]
    if r is None:
        return "".join(out) + "<p class='muted'>Not run yet: <code>ior study market</code>.</p>"
    pct = lambda v: "" if v is None else f"{v:.1%}"
    out.append(f"<p><b>{E(market_test.plain(r))}</b> Scored {E(' to '.join(r['scored']))}.</p>")
    out.append(_table([{"rule": k, "result": "pass" if v else "fail"} for k, v in r["checks"].items()], ["rule", "result"]))
    rows = [{"model": k, "strong days": x["strong_days"], "right": pct(x.get("hit")),
             "95% interval": " to ".join(pct(v) for v in x.get("hit_ci95", [])), "called up": pct(x.get("up_calls")),
             "avg move %": x.get("avg_move_pct")} for k, x in {"the test (both models averaged)": r["primary"], **r["context"]}.items()]
    out.append(_table(rows, list(rows[0])))
    out.append("<p class='muted'>Only the first row decides. The others were looked at too, and with several looks one can seem good by luck. "
               f"Sessions from {E(r['holdout_from'])} are locked and are scored only if every rule passes.</p>")
    return "".join(out)


def feed_section(db: Database) -> str:
    from . import feed_test
    r = feed_test.latest(db)
    out = ["<h2 id='feed'>Full-market price feed vs IEX</h2>",
           "<p class='muted'>The same model recipe trained on prices from every exchange (15 minutes delayed, free) and on the single "
           "exchange used before, scored on the same stocks and days, with rules fixed in advance.</p>"]
    if r is None:
        return "".join(out) + "<p class='muted'>Not run yet.</p>"
    head, lines = feed_test.plain(r)
    names = {"old": "old: IEX", "new": "new: full market", "carry": "old model reading the new feed"}
    out.append(f"<p><b>{E(head)}</b> Scored {E(' to '.join(r['window']))}, {r['rows']:,} stock-days.</p>")
    out.append("<ul>" + "".join(f"<li>{E(x)}</li>" for x in lines) + "</ul>")
    rows = [{"model": names[a], "log loss": f"{x['log_loss']:.4f}", "calibration error": f"{x['ece']:.3f}",
             "direction right, strongest 10%": f"{x['strong']['hit_rate']:.1%}",
             "95% interval": f"{x['strong']['lo']:.1%} to {x['strong']['hi']:.1%}", "calls": f"{x['strong']['calls_share']:.0%}"}
            for a, x in r["arms"].items()]
    return "".join(out) + _table(rows, list(rows[0]))


def horizons_section(db: Database) -> str:
    out = ["<h2 id='horizons'>Forecast horizons</h2>",
           "<p class='muted'>Is any horizon more predictable than another? Each has its own model and is compared with always forecasting "
           "that horizon's usual mix of outcomes. Skill above zero is better. <b>Direction</b> skill counts only telling up from down; "
           "'move size only' means the model can tell which stocks will move but not which way. These forecasts are recorded and scored, but not "
           "published as CALL or PUT.</p>"]
    runs = latest_runs(db, "horizon_study", 1)
    if runs:
        r = runs[0]["results"]
        out.append("<h3>Backtest, days the models never trained on</h3>" + _table(
            [{"horizon": x["title"], "inputs": x["inputs"], "model": x["model"], "test days": x["test_days"], "skill": f"{x['skill']:+.5f}",
              "95% CI": f"[{x['ci95'][0]:+.5f}, {x['ci95'][1]:+.5f}]", "direction": f"{x['direction_skill']:+.5f}",
              "direction 95% CI": f"[{x['direction_ci95'][0]:+.5f}, {x['direction_ci95'][1]:+.5f}]",
              "p (direction, Holm)": f"{x['direction_p_holm']:.3f}", "verdict": x["verdict"]}
             for x in r["rows"]], ["horizon", "inputs", "model", "test days", "skill", "95% CI", "direction", "direction 95% CI",
                           "p (direction, Holm)", "verdict"]))
    else:
        out.append("<p class='muted'>Not measured yet. It runs with the weekly retrain.</p>")
    df = joined(db, "horizon")
    if len(df):
        rows = []
        for h, g in df.groupby("horizon"):
            m = summarize(g)
            p = m.get("probability", {})
            rows.append({"horizon": TITLES.get(h, h), "recorded": m["n_predictions"], "scored": m["outcomes"]["matured"],
                         "waiting": m["outcomes"]["pending"], "days scored": m.get("n_matured_sessions", 0),
                         "log loss": f"{p['log_loss']:.4f}" if p else "\u2013", "equal guess": f"{p['baseline_uniform_log_loss']:.4f}" if p else "\u2013"})
        out.append("<h3>Recorded forecasts</h3>" + _table(rows, list(rows[0].keys())))
    return "".join(out)


def _regime_rows(d: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"regime": k, "days": v["days"], "skill": f"{v['skill']:+.4f}", "95% CI": f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]",
             "reading": v["status"]} for k, v in sorted(d.items(), key=lambda kv: -kv[1]["days"])]


def regime_section(db: Database) -> str:
    out = ["<h2 id='regimes'>Market regimes</h2>",
           "<p class='muted'>When does the model add anything? Days are labelled from SPY's 20-day return and volatility, known "
           "before the open, with fixed thresholds. Skill is how much lower log loss is than the baseline; above zero is better. "
           "The backtest baseline always forecasts the usual mix of up, down and range days. Published predictions are still "
           "compared with an equal three-way guess, which is easier to beat.</p>"]
    runs = [r for r in latest_runs(db, "backtest_ablation", 5) if r["results"].get("by_regime")]
    if runs:
        r = runs[0]["results"]
        out.append(f"<h3>Backtest, days the model never trained on ({E(r['model_kind'])} model)</h3>")
        out.append(_table(_regime_rows(r["by_regime"]), ["regime", "days", "skill", "95% CI", "reading"]))
    df = joined(db, "champion")
    for h, g in df.groupby("horizon") if len(df) else []:
        br = summarize(g).get("by_regime")
        if br:
            out.append("<h3>Published predictions</h3>" + _table(_regime_rows(br), ["regime", "days", "skill", "95% CI", "reading"]))
    return "".join(out) if len(out) > 2 else "".join(out) + "<p class='muted'>No results yet.</p>"


def options_section(db: Database, min_days: int = 60) -> str:
    s = opt_summary(db)
    out = ["<h2 id='options'>Options: collected quotes and reference contracts</h2>",
           "<p class='muted'>Two readings a day, after the open and before the close. A fixed rule picks one call and one put at two "
           "delta levels for every published name; they are scored as bought at the ask and sold at the bid, after commissions. "
           "These are hypothetical. The free feed is <b>indicative</b>: delayed, and not the official best bid and ask.</p>",
           f"<p>{s['days_collected']} day(s) collected, {s['evaluated']} contracts scored, {s['missing']} could not be scored.</p>"]
    if s["groups"]:
        out.append(_table([{"contract": g["contract"], "names": g["set"], "scored": g["n"], "days": g["days"], "mean return": f"{g['mean']:+.1f}%",
                            "median": f"{g['median']:+.1f}%", "gained": f"{g['won']:.0%}",
                            "95% CI (by day)": f"[{g['ci95'][0]:+.1f}%, {g['ci95'][1]:+.1f}%]" if g["days"] >= 10 else "too few days"}
                           for g in s["groups"]], ["contract", "names", "scored", "days", "mean return", "median", "gained", "95% CI (by day)"]))
    if s["missing_reasons"]:
        out.append(_table([{"reason": k, "contracts": v} for k, v in s["missing_reasons"].items()], ["reason", "contracts"], ["Why not scored", "Contracts"]))
    last = db.conn.execute("SELECT session_date, slot FROM option_surface_daily ORDER BY session_date DESC, captured_at DESC LIMIT 1").fetchone()
    if last:
        rows = []
        for r in db.conn.execute("SELECT * FROM option_surface_daily WHERE session_date=? AND slot=? ORDER BY iv30 DESC", tuple(last)):
            k = iv_rank(db, r["ticker"], r["session_date"], min_days)
            f = lambda v, p=1, m=100: "\u2013" if v is None else f"{v * m:.{p}f}"
            rows.append({"ticker": r["ticker"], "IV 30d %": f(r["iv30"]), "IV nearest %": f(r["atm_iv"]), "put skew pts": f(r["skew_25d"]),
                         "implied move %": f(r["implied_move_pct"], 1, 1), "put/call volume": f(r["put_call_volume"], 2, 1),
                         "put/call OI": f(r["put_call_oi"], 2, 1),
                         "IV rank": f"{k['rank']:.0f}" if k["rank"] is not None else f"{k['days']}/{k['needed']} days"})
        out.append(f"<h3>Latest reading ({E(last['session_date'])}, {E(last['slot'])})</h3>" + _table(rows, list(rows[0].keys())))
        out.append("<p class='muted'>Heavy call or put volume is not a direction signal on its own: hedges and spreads look the same.</p>")
    return "".join(out)


def audit_section(db: Database) -> str:
    f = audit(db)
    out = ("<h2 id='audit'>Prediction auditor</h2><p class='muted'>Recurring problems in scored predictions, sorted into data, "
           "model and plain uncertainty. It proposes experiments and never changes the model itself. A single wrong forecast is not "
           "counted as a mistake.</p>")
    return out + (_table(f, list(f[0].keys())) if f else "<p class='muted'>No scored predictions yet.</p>")


def models_section(db: Database) -> str:
    ev = [dict(r) for r in db.conn.execute("SELECT created_at, version, event, effective_from, detail FROM model_events ORDER BY id DESC LIMIT 40")]
    rows = []
    for e in ev:
        d = json.loads(e["detail"] or "{}")
        why = d.get("reason") or d.get("note") or ", ".join(f"{k}={v}" for k, v in (d.get("rules") or {}).items()) or \
            (f"sources: {d.get('sources')}" + (f", dropped {', '.join(d.get('dropped', []))}" if d.get("dropped") else "")
             + (f", added {', '.join(source_label(s) for s in d['added'])}" if d.get("added") else ""))
        if d.get("weights"):
            why += " (" + ", ".join(f"{source_label(s)} {w:.2f}" for s, w in sorted(d["weights"].items(), key=lambda kv: -kv[1])) + ")"
        rows.append({"when": e["created_at"][:16], "event": e["event"].replace("_", " "), "model": e["version"],
                     "from session": e["effective_from"] or "–", "detail": why})
    out = ["<h2 id='models'>Champion and challengers</h2>",
           "<p class='muted'>A retrain never replaces the published model directly. New models run in shadow for a week, "
           "then must beat the champion on locked holdout sessions (and not do worse in shadow) under rules set in "
           "advance. Every decision is kept.</p>", _table(rows, ["when", "event", "model", "from session", "detail"])]
    jd = joined(db)
    champs = jd[jd["role"] == "champion"]["model_version"].unique()
    shadows = jd[jd["role"] == "challenger"]["model_version"].unique()
    comp = []
    for ch in shadows:
        for c in champs:
            r = compare_roles(jd, c, ch)
            if r["n"]:
                b = r["diff_daily"]
                comp.append({"challenger": ch, "champion": c, "names": r["n"], "sessions": r["sessions"],
                             "log loss champion": f"{r['logloss_champion']:.4f}", "log loss challenger": f"{r['logloss_challenger']:.4f}",
                             "difference (95% CI)": f"{b['mean']:+.4f} ({b['lo']:+.4f} to {b['hi']:+.4f})"})
    out.append("<h3>Shadow comparisons on identical names</h3>" + _table(comp, list(comp[0].keys()) if comp else []))
    return "".join(out)


def history_section(db: Database, limit: int = 150) -> str:
    df = joined(db, "champion")
    out = ["<h2 id='history'>Prediction history</h2>"]
    if df.empty:
        return "".join(out) + "<p class='muted'>Nothing journaled yet.</p>"
    df = df.sort_values(["session_date", "vol_rank"], ascending=[False, True]).head(limit)
    rows = [{"session": r.session_date, "rank": r.vol_rank, "ticker": r.ticker, "call": r.classification,
             "P up/down/range": f"{r.p_up:.2f}/{r.p_down:.2f}/{r.p_range:.2f}", "data": r.data_quality,
             "outcome": r.label if r.outcome_status == "matured" else (r.outcome_status or "pending"),
             "open→close": f"{r.oc_ret * 100:+.2f}%" if pd.notna(r.oc_ret) else "–",
             "hit": {1: "yes", 0: "no"}.get(r.direction_hit if pd.notna(r.direction_hit) else None, "–"),
             "tags": ", ".join(json.loads(r.likely_causes)) if isinstance(r.likely_causes, str) else ""}
            for r in df.itertuples()]
    out.append(_table(rows, list(rows[0].keys())))
    miss = joined(db, "champion")
    miss = miss[(miss["classification"] == "NO TRADE") & miss["label"].isin(["UP", "DOWN"])]
    out.append("<h2 id='missed'>Missed opportunities</h2><p class='muted'>NO TRADE names that made a labelled move. "
               "Some are correct abstentions (the move was not predictable from the inputs); recurring patterns here "
               "are hypotheses for the research lab, not proof of a fixable mistake.</p>")
    out.append(_table([{"session": r.session_date, "ticker": r.ticker, "model said": r.direction_signal,
                        "P up/down": f"{r.p_up:.2f}/{r.p_down:.2f}", "moved": r.label,
                        "open→close": f"{r.oc_ret * 100:+.2f}%"} for r in miss.sort_values("session_date", ascending=False).head(50).itertuples()],
                      ["session", "ticker", "model said", "P up/down", "moved", "open→close"]))
    return "".join(out)


def funnel_section(db: Database) -> str:
    rid = db.conn.execute("SELECT report_id FROM candidate_funnel ORDER BY id DESC LIMIT 1").fetchone()
    out = ["<h2 id='funnel'>Candidate funnel (latest report)</h2>"]
    if not rid:
        return "".join(out) + "<p class='muted'>Recorded from the next published report.</p>"
    rows = db.conn.execute("SELECT stage, passed, reason, COUNT(*) AS n FROM candidate_funnel WHERE report_id=? AND ticker!='_UNIVERSE_' "
                           "GROUP BY stage, passed, reason ORDER BY stage DESC, n DESC", (rid[0],)).fetchall()
    uni = db.conn.execute("SELECT reason FROM candidate_funnel WHERE report_id=? AND ticker='_UNIVERSE_'", (rid[0],)).fetchone()
    if uni:
        out.append(f"<p>Universe: {E(uni[0])}</p>")
    out.append(_table([{"stage reached": r["stage"], "result": "published" if r["passed"] else "stopped", "reason": r["reason"],
                        "names": r["n"]} for r in rows], ["stage reached", "result", "reason", "names"]))
    return "".join(out)


def health_section(db: Database) -> str:
    ov = overview(db)
    rows = [{"source": d["source"], "dataset": d["dataset"], "status": d["status"], "received": (d["at"] or "")[:19]}
            for d in ov["data_sources"]]
    return "<h2 id='health'>Research data health (latest session)</h2>" + _table(rows, ["source", "dataset", "status", "received"])


NOT_BUILT = [
    "Live market intelligence and breaking-news monitoring during market hours",
    "Global news NLP, company relationship graph and event studies",
    "Options flow, and option results for past dates (both need paid data; collection of new quotes has started)",
    "Financial statements, analyst estimates, short interest and macro releases",
    "Strategy lab with automated hyperparameter search",
]


def page(db: Database) -> str:
    ov = overview(db)
    cards = [("Predictions journaled", ov["predictions_journaled"]), ("Shadow predictions", ov["shadow_predictions"]),
             ("Outcomes evaluated", ov["outcomes_matured"]), ("Outcomes missing data", ov["outcomes_missing"]),
             ("Candidates recorded", ov["candidates_recorded"]), ("Attribution runs", ov["attribution_runs"])]
    lc = ov["last_research_cycle"]
    nav = " · ".join(f"<a href='#{a}'>{t}</a>" for a, t in [("sources", "Sources"), ("indicators", "Indicators"), ("horizons", "Horizons"), ("implied", "Move vs options"), ("market", "Market direction"), ("feed", "Price feed"), ("performance", "Performance"),
                     ("regimes", "Regimes"), ("options", "Options"), ("audit", "Auditor"),
                     ("models", "Models"), ("history", "History"), ("missed", "Missed"), ("funnel", "Funnel"), ("health", "Data health")])
    body = (
        "<h1>AI Research Lab</h1><p class='muted'>Research only: this platform never places orders. "
        f"<a href='/'>Today's report</a> · {nav}</p>"
        "<div class='cards'>" + "".join(f"<div class='card'><div class='n'>{v:,}</div><div>{E(k)}</div></div>" for k, v in cards) + "</div>"
        f"<p>Champion: <b>{E(ov['champion'] or 'none registered yet (legacy model in use)')}</b>. "
        f"Challengers in shadow: {E(', '.join(ov['challengers']) or 'none')}. "
        f"Last research cycle: {E(str(lc['session_date']) + ' ' + lc['status'] if lc else 'never')}.</p>"
        + sources_section(db) + candidates_section(db) + horizons_section(db) + implied_section(db) + market_section(db) + feed_section(db) + metrics_section(db) + regime_section(db) + options_section(db) + audit_section(db) + models_section(db) + history_section(db)
        + funnel_section(db) + health_section(db)
        + "<h2>Not built yet</h2><ul>" + "".join(f"<li>{E(x)}</li>" for x in NOT_BUILT) + "</ul>"
        "<p class='muted'>See docs/UPGRADE_PLAN.md for the plan and what each needs.</p>"
    )
    css = ("body{font:14px/1.45 -apple-system,system-ui,sans-serif;margin:24px auto;max-width:1150px;padding:0 16px;color:#1d1d1f}"
           "h1{margin-bottom:4px}h2{margin-top:36px;border-bottom:1px solid #ddd;padding-bottom:4px}"
           "table{border-collapse:collapse;width:100%;margin:8px 0;font-size:13px}th,td{border-bottom:1px solid #eee;padding:5px 8px;text-align:left;vertical-align:top}"
           "th{background:#f6f6f7}.muted{color:#6e6e73}.warn{background:#fff4e5;padding:8px;border-radius:6px}"
           ".cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;margin:14px 0}"
           ".card{background:#f6f6f7;border-radius:10px;padding:12px}.card .n{font-size:22px;font-weight:600}"
           ".bar{position:relative;width:180px;height:12px;background:#f2f2f2}.zero{position:absolute;left:50%;top:0;bottom:0;width:1px;background:#999}"
           ".v-helps{color:#2f7d4a;font-weight:600}.v-hurts{color:#b3412e;font-weight:600}.v-no_evidence{color:#6e6e73}"
           "code{background:#f2f2f2;padding:1px 4px;border-radius:4px}"
           "@media (prefers-color-scheme: dark){body{background:#111;color:#eee}th,.card{background:#1d1d1f}td,th{border-color:#333}.bar{background:#222}code{background:#222}}")
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>AI Research Lab</title><style>{css}</style></head><body>{body}</body></html>")
