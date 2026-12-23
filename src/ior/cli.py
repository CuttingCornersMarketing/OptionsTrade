"""Command line entry point: `ior <command>`."""
from __future__ import annotations

import argparse

import pandas as pd
import json
import logging
import os
import sys
from datetime import date, datetime
from pathlib import Path

from .calendar import CT, ET, UTC, fmt_et_ct, next_session_after
from .config import load_settings
from .db import Database
from .provenance import utcnow
from .safety import SECRET_ENV_NAMES, install_log_redaction


def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def _dt(s: str | None) -> datetime | None:
    if not s:
        return None
    d = datetime.fromisoformat(s)
    return d if d.tzinfo else d.replace(tzinfo=ET)


STUDY_SYMBOLS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AMD", "AVGO", "NFLX", "JPM",
                 "XOM", "UNH", "COST", "BA", "MU", "COIN", "PLTR", "SMCI", "CRM", "ORCL", "INTC", "UBER"]


def _opening_range_study(cfg, args) -> int:
    import pandas as pd
    from datetime import timedelta
    from .calendar import session, trading_days
    from .data import make_sources
    from .opening_range import render_markdown, study, summarize
    md, _ = make_sources(cfg)
    syms = args.symbols.split(",") if args.symbols else STUDY_SYMBOLS
    sess = [session(d) for d in trading_days(date.fromisoformat(args.start), date.fromisoformat(args.end))]
    cache: dict = {}
    live = hasattr(md, "intraday_bars_range")

    def get_bars(symbols, s):
        if not live:
            return md.intraday_bars(symbols, s.day, s.open_utc, s.close_utc).data
        key = (s.day.year, s.day.month)
        if key not in cache:
            cache.clear()
            month = [x for x in sess if (x.day.year, x.day.month) == key]
            print(f"fetching 5-min bars {key[0]}-{key[1]:02d} ({len(symbols)} symbols)", flush=True)
            b = md.intraday_bars_range(symbols, month[0].open_utc - timedelta(minutes=5), month[-1].close_utc)
            b["day"] = b["ts"].dt.tz_convert(ET).dt.date
            cache[key] = {d: g.drop(columns="day") for d, g in b.groupby("day")}
        return cache[key].get(s.day, pd.DataFrame())

    tr = study(get_bars, syms, sess, cfg.opening_range, cfg.options.exit_minutes_before_close)
    summ = summarize(tr)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr.to_csv(out / "readings.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
    feed = getattr(md, "stock_feed", None)
    caveats = [f"Data mode: {cfg.data_mode}" + (f", stock feed: {feed}" if feed else "") + ". 5-minute bars stamped at bar end.",
               "Direction on the underlying only: no option prices. Stops/targets checked on 5-minute bars: if one bar "
               "touches both, the stop is assumed first; a gap through the stop fills at the bar's open.",
               f"Cost: {cfg.opening_range.cost_bps} bps round trip on the underlying.",
               "breakout_close and fade_break are mirror images on the same entries (one's gain is the other's loss before costs).",
               "Fixed symbol list chosen today: survivorship and selection bias are possible."]
    if cfg.data_mode == "fixtures":
        caveats.insert(0, "SYNTHETIC fixture data: checks the mechanics only, says nothing about real markets.")
    (out / "summary.md").write_text(render_markdown(summ, f"Opening-range study {args.start} to {args.end}", caveats))
    print((out / "summary.md").read_text())
    return 0


def _research_cmd(cfg, args) -> int:
    import json as _json
    from .data import make_sources
    from .pipeline import Pipeline, attribution_kind, load_cached_dataset, load_or_build_training_data, research_asof
    db = Database(cfg.db_path)
    if args.cmd == "research-metrics":
        from .metrics import summarize
        from .outcomes import joined
        df = joined(db, args.role)
        if df.empty:
            print("no journaled predictions yet")
            return 0
        for h, g in df.groupby("horizon"):
            print(_json.dumps(summarize(g), indent=1, default=str))
        return 0
    md, fx = make_sources(cfg)
    pipe = Pipeline(cfg, db, md, fx)
    if args.cmd == "evaluate-outcomes":
        print(pipe.evaluate_outcomes())
        return 0
    if args.cmd == "study" and args.what == "market":
        from . import market_test
        from .calendar import prev_trading_day
        from .data.alpaca import AlpacaData
        if cfg.data_mode != "live":
            print("this test needs live data mode (consolidated history from Alpaca)")
            return 1
        r = market_test.run(db, market_test.load(AlpacaData(stock_feed="sip"), cfg, prev_trading_day(utcnow().date())))
        print(market_test.plain(r))
        for k, v in r["checks"].items():
            print(f"  {'pass' if v else 'FAIL'}  {k}")
        return 0
    if args.cmd == "study" and args.what == "feed":
        from . import feed_test
        if not (args.old and args.new):
            print("usage: ior study feed --old <saved history> --new <saved history>")
            return 1
        old, new = load_cached_dataset(cfg, args.old), load_cached_dataset(cfg, args.new)
        if old is None or new is None:
            print("saved history not found")
            return 1
        champ = pipe.store.champion_for(research_asof(utcnow()))
        r = feed_test.compare(old, new, champ.features, champ.kind, cfg.research, cfg.backtest.embargo_sessions)
        r["run_id"] = feed_test.store(db, r, new)
        head, lines = feed_test.plain(r)
        print("\n".join([head] + ["  " + x for x in lines]))
        return 0
    if args.cmd == "study" and args.what == "implied":
        from . import implied_test
        r = implied_test.run(db, cfg.research, store=True)
        print(implied_test.plain(r))
        for x in r["rows"]:
            print(_json.dumps(x, default=str))
        return 0
    if args.cmd == "study":
        from . import attribution, horizons
        from . import strategies as strat_mod
        from .features import all_feature_columns
        from .technical import CANDIDATES, candidate_columns
        blob = load_cached_dataset(cfg)
        if blob is None:
            print("no saved history yet; run: ior source-attribution --dataset build")
            return 1
        data, syn = blob["data"], bool(blob.get("synthetic"))
        data = data[~data["date"].isin(set(pd.to_datetime(blob["windows"].get("holdout", [])).date))]
        feats = all_feature_columns(list(strat_mod.build(cfg.strategies).keys()))
        champ = pipe.store.champion_for(research_asof(utcnow()))
        feats += [f for f in (champ.features if champ else []) if f not in feats]
        if args.what in ("indicators", "all"):
            r = attribution.run_admission(data, feats, CANDIDATES, cfg.research, cfg.backtest.embargo_sessions,
                                          attribution_kind(cfg, champ), db, syn)
            for x in sorted(r["sources"].values(), key=lambda v: -v["gain"]):
                print(f"{x['label']:48s} {x['verdict']:14s} {x['gain']:+.5f} [{x['ci95'][0]:+.5f}, {x['ci95'][1]:+.5f}] "
                      f"p={x['p_holm']:.3f} folds {x['folds_positive']}/{x['folds']}")
        if args.what in ("horizons", "all"):
            data = horizons.with_daily_returns(md, data)
            sets = {"current inputs": feats, "with new indicators": feats + [c for c in candidate_columns() if c in data and c not in feats]}
            r = horizons.study(data, sets, cfg.research, ["logistic", "tree"], cfg.backtest.embargo_sessions, db, syn)
            for x in r["rows"]:
                print(f"{x['title']:30s} {x['inputs']:20s} {x['model']:9s} {x['skill']:+.5f} [{x['ci95'][0]:+.5f}, {x['ci95'][1]:+.5f}] "
                      f"p={x['p_holm']:.3f} | direction {x['direction_skill']:+.5f} [{x['direction_ci95'][0]:+.5f}, {x['direction_ci95'][1]:+.5f}] "
                      f"p={x['direction_p_holm']:.3f} | {x['verdict']}  mix {x['mix']}")
        return 0
    if args.cmd == "models":
        if args.action == "rollback":
            from datetime import date as _d, timedelta as _td
            nxt = _d.today() + _td(days=1)
            prev = pipe.store.rollback(nxt, args.reason)
            print(f"rolled back to {prev}" if prev else "no previous champion to roll back to")
            return 0
        for e in pipe.store.events():
            print(f"{e['created_at'][:19]}  {e['event']:22s} {e['version']:36s} from {e['effective_from'] or '-'}")
        return 0
    from . import attribution
    from . import strategies as strat_mod
    from .features import all_feature_columns
    if args.prospective:
        print(_json.dumps(attribution.prospective(db, "champion", store=True), indent=1, default=str))
        return 0
    if args.dataset == "build":
        data, win, info = load_or_build_training_data(md, fx, cfg, research_asof(utcnow()))
        print("training history:", _json.dumps(info))
        blob = {"data": data, "windows": {k: [str(x) for x in v] for k, v in win.items()},
                "synthetic": cfg.data_mode == "fixtures"}
    else:
        blob = load_cached_dataset(cfg, None if args.dataset == "latest" else args.dataset)
    if blob is None:
        print("no cached dataset yet; it is saved by the weekly retrain, or run with --dataset build "
              "(the first download of ~3.5 years of bars takes about 2 hours on the free feed)")
        return 1
    data = blob["data"]
    ho = set(pd.to_datetime(blob["windows"].get("holdout", [])).date)
    pre = data[~data["date"].isin(ho)]
    feats = all_feature_columns(list(strat_mod.build(cfg.strategies).keys()))
    res = attribution.run_ablation(pre, feats, cfg.research, cfg.backtest.embargo_sessions,
                                   args.model or attribution_kind(cfg, pipe.store.champion_for(research_asof(utcnow()))), db=db,
                                   synthetic=bool(blob.get("synthetic")))
    if res.get("synthetic"):
        print("NOTE: synthetic fixture data -- this tests the software, it is not evidence about markets")
    print(f"window {res['data_window']}  rows {res['n_rows']}  days {res['n_days']}  model {res['model_kind']}"
          + (f"  (reused run {res['reused_run']})" if res.get("reused_run") else ""))
    print(f"{'source':32s} {'verdict':12s} {'gain':>9s} {'95% CI':>22s} {'p(holm)':>8s} {'folds+':>7s} {'influence':>9s} {'days':>5s}")
    for s, r in sorted(res["sources"].items(), key=lambda kv: -kv[1]["mean_logloss_gain"]):
        print(f"{r['label']:32s} {r['verdict']:12s} {r['mean_logloss_gain']:+9.5f} "
              f"[{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}] {r['p_helps_holm']:8.3f} {r['folds_positive']:>3d}/{r['folds']:<3d} {r['influence']:9.2f} {r.get('days_with_data', 0):5d}")
    return 0


def main(argv=None) -> int:
    _load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    install_log_redaction(SECRET_ENV_NAMES)
    ap = argparse.ArgumentParser(prog="ior", description="Overnight intraday options research (research only; no trading)")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("migrate")
    sub.add_parser("notify-test", help="re-send the latest published premarket report through the notify channel")
    sub.add_parser("evaluate-outcomes", help="score matured journal predictions against what happened")
    rm = sub.add_parser("research-metrics", help="forward performance from the journal (one horizon, with sample sizes)")
    rm.add_argument("--role", default="champion")
    sa = sub.add_parser("source-attribution", help="measure which research sources improve out-of-sample forecasts")
    sa.add_argument("--dataset", default="latest", help="cached dataset path, 'latest', or 'build' to download one")
    sa.add_argument("--model", default=None, help="logistic | tree (default: same type as the published model)")
    sa.add_argument("--prospective", action="store_true", help="forward check on journaled predictions instead")
    st_ = sub.add_parser("study", help="test candidate indicators and forecast horizons on the saved history")
    st_.add_argument("what", nargs="?", choices=["indicators", "horizons", "implied", "market", "feed", "all"], default="all")
    st_.add_argument("--old", help="study feed: saved history built on the old feed")
    st_.add_argument("--new", help="study feed: saved history built on the new feed")
    md_ = sub.add_parser("models", help="champion/challenger registry")
    md_.add_argument("action", choices=["list", "rollback"])
    md_.add_argument("--reason", default="manual rollback")
    sp = sub.add_parser("plan", help="show the job schedule for the next session")
    sp.add_argument("--now")
    for name in ("train", "premarket", "post-open"):
        p = sub.add_parser(name)
        p.add_argument("--session-date")
        p.add_argument("--now", help="ISO time (ET if no offset); defaults to the real clock")
    d = sub.add_parser("demo", help="offline end-to-end demo on synthetic fixtures")
    d.add_argument("--session-date", default=None)
    d.add_argument("--out", default="./sample")
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--db", default=None, help="SQLite database to read reports from (default: IOR_DB_PATH)")
    sub.add_parser("scheduler", help="run the overnight scheduler loop")
    b = sub.add_parser("backtest")
    b.add_argument("--start")
    b.add_argument("--end")
    b.add_argument("--warmup-start")
    b.add_argument("--out", default="./var/backtest")
    b.add_argument("--no-ablations", action="store_true")
    b.add_argument("--quotes", choices=["source", "imported"], default="source",
                   help="option quotes for P&L: the data source's own historical quotes, or the imported quote table")
    cs = sub.add_parser("compare-structures", help="re-run options sim from a prediction log for each structure set")
    cs.add_argument("predictions")
    cs.add_argument("--out", default="./var/structures")
    cs.add_argument("--quotes", choices=["source", "imported"], default="source")
    ors = sub.add_parser("opening-range-study", help="breakout vs fade of the opening range on intraday bars (direction only)")
    ors.add_argument("--start", required=True)
    ors.add_argument("--end", required=True)
    ors.add_argument("--symbols", default=None, help="comma list; default: SPY,QQQ + a fixed liquid large-cap list")
    ors.add_argument("--out", default="./var/opening_range_study")
    im = sub.add_parser("import-option-quotes")
    im.add_argument("path")
    im.add_argument("--source", required=True)
    args = ap.parse_args(argv)

    cfg = load_settings(args.config)
    if args.cmd == "migrate":
        db = Database(cfg.db_path)
        print("migrations applied; tables ready at", cfg.db_path)
        return 0
    if args.cmd in ("evaluate-outcomes", "research-metrics", "source-attribution", "models", "study"):
        return _research_cmd(cfg, args)
    if args.cmd == "notify-test":
        from .notify import notify
        rep = Database(cfg.db_path).published_report(None, "premarket")
        if rep is None:
            print("no published premarket report yet")
            return 1
        rep = {**rep, "_test": True}
        print(f"sending the {rep['session_date']} premarket report via channel '{cfg.notify_channel}'")
        notify(cfg, rep)
        return 0
    if args.cmd == "plan":
        from .scheduler import plan
        now = _dt(args.now) or datetime.now(tz=UTC)
        for j in plan(now, cfg):
            print(f"{j.name:20s} session {j.session_date}  {fmt_et_ct(j.at)}")
        return 0
    if args.cmd == "import-option-quotes":
        from .data.imported_quotes import import_file
        n = import_file(Database(cfg.db_path), args.path, args.source)
        print(f"imported {n} quotes")
        return 0
    if args.cmd == "serve":
        import uvicorn
        from .api import create_app
        if args.db:
            cfg.db_path = args.db
        uvicorn.run(create_app(cfg), host=args.host, port=args.port)
        return 0

    from .data import make_sources
    from .pipeline import Pipeline, train_model

    if args.cmd == "demo":
        cfg.data_mode = "fixtures"
        return _demo(cfg, args)
    md, fx = make_sources(cfg)
    db = Database(cfg.db_path)
    pipe = Pipeline(cfg, db, md, fx)
    if args.cmd == "scheduler":
        from .scheduler import Runner
        Runner(pipe, cfg, clock=lambda: datetime.now(tz=UTC)).forever()
        return 0
    if args.cmd == "opening-range-study":
        return _opening_range_study(cfg, args)
    if args.cmd == "compare-structures":
        from .backtest.engine import compare_structures
        q = md
        if args.quotes == "imported":
            from .data.imported_quotes import ImportedQuotes
            q = ImportedQuotes(db)
        compare_structures(args.predictions, q, cfg, args.out)
        print((Path(args.out) / "structures.md").read_text())
        return 0
    if args.cmd == "backtest":
        from .backtest.engine import run
        for k in ("start", "end", "warmup_start"):
            if getattr(args, k):
                setattr(cfg.backtest, k, getattr(args, k))
        quotes = None
        if args.quotes == "imported":
            from .data.imported_quotes import ImportedQuotes
            quotes = ImportedQuotes(db)
        elif cfg.data_mode == "live":
            print("note: Alpaca serves no historical option bid/ask; options P&L needs --quotes imported", file=sys.stderr)
        s = run(md, fx, cfg, args.out, quotes=quotes, ablations=not args.no_ablations)
        print((Path(args.out) / "summary.md").read_text())
        return 0
    now = _dt(args.now) or datetime.now(tz=UTC)
    sd = date.fromisoformat(args.session_date) if args.session_date else next_session_after(now).day
    if args.cmd == "train":
        m = train_model(md, fx, cfg, sd, pipe.store)
        print(m.version, json.dumps({k: v for k, v in m.metrics.items() if k != "candidates"}, default=str))
    elif args.cmd == "premarket":
        r = pipe.premarket(sd, now)
        print(f"published {r['report_id']} status={r['status']} -> {cfg.report_dir}/{sd}/")
    elif args.cmd == "post-open":
        r = pipe.post_open(sd, now)
        print(f"published {r['report_id']} -> {cfg.report_dir}/{sd}/")
    return 0


def _demo(cfg, args) -> int:
    """Offline demo: fixtures, temporary DB, premarket at 08:26 ET, post-open at 09:50 ET, sample files."""
    from datetime import timedelta

    from .calendar import session
    from .data import make_sources
    from .pipeline import Pipeline
    from .report import to_csv, to_html, to_json
    from .safety import AUDIT_LOG

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg.db_path = str(out / "demo.sqlite3")
    cfg.report_dir = str(out / "reports")
    if Path(cfg.db_path).exists():
        Path(cfg.db_path).unlink()
    md, fx = make_sources(cfg)
    db = Database(cfg.db_path)
    pipe = Pipeline(cfg, db, md, fx, model_dir=str(out / "models"))
    sd = date.fromisoformat(args.session_date) if args.session_date else next_session_after(datetime.now(tz=UTC)).day
    s = session(sd)
    pre_now = s.publish_time(60) - timedelta(minutes=4)
    print(f"Session {sd}: open {fmt_et_ct(s.open_et)}; publishing at {fmt_et_ct(s.publish_time(60))}")
    rep = pipe.premarket(sd, pre_now)
    post = pipe.post_open(sd, s.open_utc + timedelta(minutes=20))
    (out / "sample_report_premarket.json").write_text(to_json(rep))
    (out / "sample_report_premarket.csv").write_text(to_csv(rep))
    (out / "sample_report_premarket.html").write_text(to_html(rep))
    (out / "sample_report_post_open.csv").write_text(to_csv(post))
    print(f"premarket: {rep['status']}, {len(rep['rows'])} rows, {rep['headline']['counts']}")
    print(f"post-open: {post['headline']['counts']}")
    print(f"HTTP requests made: {len(AUDIT_LOG)} (fixtures make none); trading capability: none")
    print(f"files in {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
