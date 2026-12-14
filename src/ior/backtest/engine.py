"""Walk-forward backtest.

Two separate evaluations:
  1. Stock direction: every session in [start, end]; the top-N report is rebuilt point-in-time each day.
  2. Options P&L: only sessions/contracts with usable timestamped bid/ask quotes. Contracts are selected
     with quotes available at the simulated entry; fills are conservative (buy ask + slippage, sell
     bid - slippage) plus commissions; exit before the close. No theoretical premiums are substituted.

Folds: train (<= train_sessions) -> embargo -> validation (validation_sessions) -> embargo -> test
(test_sessions), then advance by test_sessions. Labels are same-day open->close, so with an embargo
of >= 1 session there is no label overlap between sets.
"""
from __future__ import annotations

import json
import logging
import math
import time as _time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .. import strategies as strat_mod
from ..calendar import UTC, session, trading_days
from ..config import Settings
from ..features import FEATURE_GROUPS, STRATEGY_FEATURES, all_feature_columns
from ..labels import CLASSES, DOWN, RANGE, UP
from ..model import brier, decide, directional_hit, encode, fit, log_loss, train_select, calibrate, tune_thresholds
from ..options import apply_iv_tiebreak, build_candidates, iv_check
from ..panel import build_panel, screen_and_rank
from ..pipeline import attach_labels
from ..provenance import SourceStatus

log = logging.getLogger(__name__)

KEEP_COLS = [
    "symbol", "date", "cutoff", "name", "exchange", "index_tags", "large_cap", "vol_rank", "vol_score", "in_top",
    "ineligible_reason", "options_liquidity", "bars_current", "premarket_ok", "news_available", "pm_last", "close",
    "mkt_ret20", "mkt_rv20", "oc_ret", "label", "px_entry", "px_exit", "sess_open", "_ts_fx",
]


# ------------------------------------------------------------------------------------------ data
def build_dataset(md, fx, cfg: Settings, days: List[date], chunk_sessions: int = 252,
                  progress: Callable[[str], None] = print) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Point-in-time panel + eligibility + labels for all days, built in chunks to bound memory."""
    strat_names = list(strat_mod.build(cfg.strategies).keys())
    feats = all_feature_columns(strat_names)
    parts, gaps = [], {"news_unavailable_days": [], "fx_unavailable_days": [], "warnings": []}
    for i in range(0, len(days), chunk_sessions):
        chunk = days[i:i + chunk_sessions]
        t = _time.time()
        pr = build_panel(md, fx, chunk, cfg)
        if pr.panel.empty:
            gaps["warnings"].append(f"{chunk[0]}..{chunk[-1]}: panel empty ({'; '.join(pr.warnings)})")
            continue
        ranked = screen_and_rank(pr.panel, md, cfg)
        ranked = ranked[ranked["ineligible_reason"] == ""]
        ranked = attach_labels(md, ranked, cfg)
        cols = [c for c in KEEP_COLS + feats if c in ranked.columns]
        parts.append(ranked[cols].copy())
        gaps["news_unavailable_days"] += [str(d) for d, s in pr.news_status.items() if s != SourceStatus.OK]
        gaps["fx_unavailable_days"] += [str(d) for d, s in pr.fx_status.items() if s != SourceStatus.OK]
        progress(f"  dataset {chunk[0]}..{chunk[-1]}: {len(ranked)} eligible rows ({_time.time() - t:.0f}s)")
    data = pd.concat(parts, ignore_index=True)
    data = data.dropna(subset=["label"]).reset_index(drop=True)
    # Market regime from past-only SPY features (trend x volatility vs. trailing median)
    reg = data.groupby("date")[["mkt_ret20", "mkt_rv20"]].first().sort_index()
    med = reg["mkt_rv20"].rolling(252, min_periods=60).median().shift(1)
    reg["regime"] = np.where(reg["mkt_ret20"] >= 0, "up-trend", "down-trend") + "/" + \
        np.where(reg["mkt_rv20"] > med, "high-vol", "low-vol")
    data = data.merge(reg[["regime"]], left_on="date", right_index=True, how="left")
    return data, gaps


# ------------------------------------------------------------------------------------------ folds
@dataclass
class Fold:
    k: int
    train: List[date]
    val: List[date]
    test: List[date]


def make_folds(sessions: List[date], start: date, end: date, cfg: Settings, min_train: int = 252) -> List[Fold]:
    b = cfg.backtest
    folds, k = [], 0
    idx0 = next(i for i, d in enumerate(sessions) if d >= start)
    t = idx0
    while t < len(sessions) and sessions[t] <= end:
        test = [d for d in sessions[t:t + b.test_sessions] if d <= end]
        v_end = t - b.embargo_sessions
        v_start = max(0, v_end - b.validation_sessions)
        tr_end = v_start - b.embargo_sessions
        tr_start = max(0, tr_end - b.train_sessions)
        if tr_end - tr_start < min_train:
            raise ValueError(f"not enough warm-up history before {sessions[t]} for the first training window")
        folds.append(Fold(k, sessions[tr_start:tr_end], sessions[v_start:v_end], test))
        k += 1
        t += b.test_sessions
    return folds


# ------------------------------------------------------------------------------------------ metrics
def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> List[Dict[str, float]]:
    out = []
    for ci, c in enumerate(CLASSES):
        edges = np.linspace(0, 1, bins + 1)
        b = np.clip(np.digitize(p[:, ci], edges) - 1, 0, bins - 1)
        for j in range(bins):
            m = b == j
            if m.sum() >= 20:
                out.append({"class": c, "bin": f"{edges[j]:.1f}-{edges[j + 1]:.1f}", "n": int(m.sum()),
                            "mean_pred": float(p[m, ci].mean()), "observed": float((y[m] == ci).mean())})
    return out


def direction_metrics(df: pd.DataFrame, prob_cols=("p_up", "p_down", "p_range"), sig_col: str = "signal") -> Dict[str, float]:
    y = encode(df["label"])
    sig = df[sig_col].to_numpy()
    lab = df["label"].to_numpy()
    s = sig != "NO TRADE"
    out = {"symbol_days": int(len(df)), "sessions": int(df["date"].nunique()), "signals": int(s.sum()),
           "signal_coverage_symbol_days": float(s.mean()) if len(df) else 0.0,
           "signal_coverage_days": float(df.assign(_s=s).groupby("date")["_s"].any().mean()) if len(df) else 0.0}
    if s.any():
        hit = directional_hit(sig, lab)[s]
        wrong = np.where(sig == "CALL", lab == DOWN, np.where(sig == "PUT", lab == UP, False))[s]
        out.update({"directional_accuracy": float(hit.mean()), "wrong_way_rate": float(wrong.mean()),
                    "calls": int((sig == "CALL").sum()), "puts": int((sig == "PUT").sum())})
    if all(c in df for c in prob_cols) and df[list(prob_cols)].notna().all().all():
        p = df[list(prob_cols)].to_numpy()
        out.update({"log_loss": log_loss(p, y), "brier": brier(p, y), "three_class_accuracy": float((p.argmax(1) == y).mean())})
    return out


def heuristic_signals(df: pd.DataFrame, kind: str) -> np.ndarray:
    if kind == "gap_follow":
        z = df["gap_z"].fillna(0).to_numpy()
        return np.where(z > 1, "CALL", np.where(z < -1, "PUT", "NO TRADE"))
    if kind == "gap_fade":
        z = df["gap_z"].fillna(0).to_numpy()
        return np.where(z > 1, "PUT", np.where(z < -1, "CALL", "NO TRADE"))
    if kind == "momentum_1d":
        r = (df["ret_1d"] / (df["rv20"] / np.sqrt(252))).fillna(0).to_numpy()
        return np.where(r > 1, "CALL", np.where(r < -1, "PUT", "NO TRADE"))
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------ options simulation
def simulate_options(preds: pd.DataFrame, quotes, cfg: Settings, progress=print) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """preds: test rows with final signal. quotes: object with option_chain(underlying, ts) returning quotes
    stamped with their own quote_ts (fixtures or ImportedQuotes)."""
    o, b = cfg.options, cfg.backtest
    trades, skipped, equity = [], [], []
    cap = b.capital
    covered_sessions = set()
    sig = preds[preds["signal"].isin(["CALL", "PUT"])].sort_values(["date", "vol_rank"])
    for d, g in sig.groupby("date"):
        s = session(d)
        entry_ts = s.open_utc + timedelta(minutes=o.entry_minutes_after_open)
        exit_ts = s.close_utc - timedelta(minutes=o.exit_minutes_before_close)
        cands = []
        for _, r in g.iterrows():
            ch = quotes.option_chain(r["symbol"], entry_ts)
            if ch.prov.status != SourceStatus.OK or ch.data.empty:
                skipped.append({"date": d, "symbol": r["symbol"], "signal": r["signal"], "reason": f"no entry quotes ({ch.prov.detail or ch.prov.status.value})"})
                continue
            covered_sessions.add(d)
            age = (entry_ts - pd.to_datetime(ch.data["quote_ts"], utc=True).max().to_pydatetime()).total_seconds()
            if age > b.max_quote_age_seconds:
                skipped.append({"date": d, "symbol": r["symbol"], "signal": r["signal"], "reason": f"stale entry quotes ({age:.0f}s)"})
                continue
            spot = float(r["px_entry"]) if pd.notna(r.get("px_entry")) else None
            if spot is None:
                # underlying price at entry from the chain's put-call parity is not attempted; require a bar
                skipped.append({"date": d, "symbol": r["symbol"], "signal": r["signal"], "reason": "no underlying price at entry"})
                continue
            move_mag = float(r["rv20"] / np.sqrt(252) * 0.75)
            cs = build_candidates(ch.data, r["signal"], spot, {"up": r["p_up"], "down": r["p_down"], "range": r["p_range"]},
                                  move_mag, s, entry_ts, o)
            ivc = iv_check(ch.data, spot, move_mag, s, o)
            ok, tb = apply_iv_tiebreak([c for c in cs if not c.issues and c.actionable], ivc, o)
            if not cs:
                skipped.append({"date": d, "symbol": r["symbol"], "signal": r["signal"], "reason": "no contracts in DTE band"})
                continue
            if not ok:
                skipped.append({"date": d, "symbol": r["symbol"], "signal": r["signal"], "reason": "too wide / illiquid / not fresh: " + "; ".join(cs[0].issues)})
                continue
            best = ok[0]
            if best.expected_pnl <= 0:
                skipped.append({"date": d, "symbol": r["symbol"], "signal": r["signal"], "reason": f"negative after-cost estimate ({best.structure})"})
                continue
            cands.append((best.quality, r, best, ivc, tb))
        cands.sort(key=lambda x: -x[0])
        day_pnl = 0.0
        for n, (q, r, c, ivc, tb) in enumerate(cands):
            if n >= b.max_positions:
                skipped.append({"date": d, "symbol": r["symbol"], "signal": r["signal"], "reason": "max simultaneous positions reached"})
                continue
            base_cap = cap if b.compound else b.capital
            qty = int(math.floor(base_cap * b.risk_per_trade_pct / c.max_loss))
            leg_vol = min(l.volume for l in c.legs)
            qty = min(qty, b.max_contracts_per_trade, int(leg_vol * b.max_volume_fraction))
            if qty < 1:
                skipped.append({"date": d, "symbol": r["symbol"], "signal": r["signal"], "reason": "risk budget or volume cap below one contract"})
                continue
            ex = quotes.option_chain(r["symbol"], exit_ts)
            exq = ex.data.set_index("contract") if ex.prov.status == SourceStatus.OK and len(ex.data) else pd.DataFrame()
            proceeds, note = 0.0, ""
            for lg in c.legs:
                if lg.contract in exq.index:
                    qq = exq.loc[lg.contract]
                    if lg.side > 0:
                        proceeds += max(0.0, float(qq["bid"]) - o.slippage_per_contract)
                    else:
                        proceeds -= float(qq["ask"]) + o.slippage_per_contract
                else:
                    note = "exit quote missing: long legs valued at 0, short legs at entry ask x2 (conservative)"
                    proceeds += 0.0 if lg.side > 0 else -2 * lg.ask
            fees = o.commission_per_contract * len(c.legs) * 2 * qty
            pnl = (proceeds - c.entry_debit) * 100 * qty - fees   # entry_debit < 0 for credit spreads
            pnl = max(pnl, -c.max_loss * qty)                     # a vertical cannot lose more than its defined max loss
            day_pnl += pnl
            stock_ret = float(r["px_exit"] / r["px_entry"] - 1) if pd.notna(r.get("px_exit")) else np.nan
            trades.append({
                "date": d, "symbol": r["symbol"], "signal": r["signal"], "label": r["label"], "structure": c.structure, "premium_type": c.premium_type,
                "legs": " / ".join(f"{'+' if l.side > 0 else '-'}{l.contract}" for l in c.legs), "qty": qty,
                "entry_ts": entry_ts.isoformat(), "exit_ts": exit_ts.isoformat(), "entry_debit": c.entry_debit,
                "exit_value": round(proceeds, 4), "fees": round(fees, 2), "max_loss": round(c.max_loss * qty, 2),
                "pnl": round(pnl, 2), "stock_ret_entry_to_exit": stock_ret, "direction_correct": bool(
                    (r["signal"] == "CALL" and r["label"] == UP) or (r["signal"] == "PUT" and r["label"] == DOWN)),
                "note": note, "iv_ratio": ivc["ratio"] if ivc else None, "iv_regime": ivc["regime"] if ivc else None,
                "iv_tiebreak": bool(tb),
            })
        cap += day_pnl
        equity.append({"date": d, "equity": cap, "day_pnl": day_pnl, "positions": min(len(cands), b.max_positions)})
    tr, sk, eq = pd.DataFrame(trades), pd.DataFrame(skipped), pd.DataFrame(equity)
    return tr, sk, eq, {"covered_sessions": sorted(covered_sessions)}


def options_metrics(tr: pd.DataFrame, eq: pd.DataFrame, capital: float) -> Dict[str, float]:
    if tr.empty:
        return {"trades": 0}
    curve = eq["equity"].to_numpy()
    peak = np.maximum.accumulate(np.concatenate([[capital], curve]))
    dd = (np.concatenate([[capital], curve]) - peak) / peak
    return {"trades": int(len(tr)), "net_pnl": float(tr["pnl"].sum()), "expectancy_per_trade": float(tr["pnl"].mean()),
            "win_rate": float((tr["pnl"] > 0).mean()), "max_drawdown_pct": float(dd.min() * 100),
            "final_equity": float(curve[-1]) if len(curve) else capital,
            "direction_correct_but_option_lost": int(((tr["direction_correct"]) & (tr["pnl"] <= 0)).sum()),
            "fees_paid": float(tr["fees"].sum())}


# ------------------------------------------------------------------------------------------ main loop
def run(md, fx, cfg: Settings, out_dir: str, quotes=None, ablations: bool = True, ablation_model: str = "logistic",
        progress: Callable[[str], None] = print) -> Dict[str, object]:
    t0 = _time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    b = cfg.backtest
    start, end = date.fromisoformat(b.start), date.fromisoformat(b.end)
    warm = date.fromisoformat(b.warmup_start)
    sessions = trading_days(warm, end)
    progress(f"Building point-in-time dataset {warm}..{end} ({len(sessions)} sessions)")
    data, gaps = build_dataset(md, fx, cfg, sessions, progress=progress)
    sessions = sorted(data["date"].unique())
    folds = make_folds(sessions, start, end, cfg)
    progress(f"{len(folds)} walk-forward folds; first test {folds[0].test[0]}, last {folds[-1].test[-1]}")
    strat_names = list(strat_mod.build(cfg.strategies).keys())
    full_feats = all_feature_columns(strat_names)
    variants: Dict[str, List[str]] = {"full": full_feats}
    if ablations:
        base = all_feature_columns([], ["price"])
        variants["price_only"] = base
        variants["full_minus_news"] = [f for f in full_feats if f not in FEATURE_GROUPS["news"]]
        variants["full_minus_fx"] = [f for f in full_feats if f not in FEATURE_GROUPS["fx"]]
        variants["price_plus_news"] = base + FEATURE_GROUPS["news"]
        variants["price_plus_fx"] = base + FEATURE_GROUPS["fx"]
        variants["price_plus_all_strategies"] = base + sum((STRATEGY_FEATURES[s] for s in strat_names), [])
        for s in strat_names:
            variants[f"full_minus_{s}"] = [f for f in full_feats if f not in STRATEGY_FEATURES[s]]
            variants[f"price_plus_{s}"] = base + STRATEGY_FEATURES[s]

    preds, abl_rows, fold_log = [], [], []
    for f in folds:
        tr = data[data["date"].isin(f.train)]
        va = data[data["date"].isin(f.val)]
        te = data[data["date"].isin(f.test) & data["in_top"]].copy()
        if te.empty:
            continue
        m, rep = train_select(tr, va, full_feats, cfg.signals, cfg.model_kind)
        p = m.predict_proba(te)
        te["p_up"], te["p_down"], te["p_range"] = p[:, 0], p[:, 1], p[:, 2]
        te["direction_signal"] = decide(p, m.min_prob, m.min_margin)
        bad = ~(te["bars_current"].astype(bool) & te["premarket_ok"].astype(bool))
        te["signal"] = np.where(bad, "NO TRADE", te["direction_signal"])
        te["data_quality"] = np.where(bad, "bad", np.where(~te["news_available"].astype(bool) | te["_ts_fx"].isna(), "degraded", "ok"))
        te["fold"], te["model_kind"], te["model_version"] = f.k, m.kind, m.version
        te["min_prob"], te["min_margin"] = m.min_prob, m.min_margin
        # the simple baseline model on the same rows, for comparison
        if "logistic" in rep and m.kind != "logistic":
            lm, _ = train_select(tr, va, full_feats, cfg.signals, "logistic")
        else:
            lm = m
        pl = lm.predict_proba(te)
        te["baseline_logistic_signal"] = np.where(bad, "NO TRADE", decide(pl, lm.min_prob, lm.min_margin))
        te[["bl_p_up", "bl_p_down", "bl_p_range"]] = pl
        prior = tr["label"].value_counts(normalize=True).reindex(CLASSES).fillna(0).to_numpy()
        te[["prior_p_up", "prior_p_down", "prior_p_range"]] = np.tile(prior, (len(te), 1))
        for h in ("gap_follow", "gap_fade", "momentum_1d"):
            te[f"heur_{h}"] = heuristic_signals(te, h)
        preds.append(te)
        fold_log.append({"fold": f.k, "train": [str(f.train[0]), str(f.train[-1])], "val": [str(f.val[0]), str(f.val[-1])],
                         "test": [str(f.test[0]), str(f.test[-1])], "chosen": m.kind, "min_prob": m.min_prob,
                         "min_margin": m.min_margin, "candidates": rep})
        if ablations:
            for name, feats in variants.items():
                am = tune_thresholds(calibrate(fit(ablation_model, tr, feats), va), va, cfg.signals.threshold_grid,
                                     cfg.signals.margin_grid, cfg.signals.min_validation_coverage)
                ap = am.predict_proba(te)
                asig = np.where(bad, "NO TRADE", decide(ap, am.min_prob, am.min_margin))
                abl_rows.append(pd.DataFrame({"variant": name, "date": te["date"].to_numpy(), "label": te["label"].to_numpy(),
                                              "signal": asig, "p_up": ap[:, 0], "p_down": ap[:, 1], "p_range": ap[:, 2]}))
        progress(f"  fold {f.k}: test {f.test[0]}..{f.test[-1]} model={m.kind} thr={m.min_prob}/{m.min_margin} "
                 f"signals={int((te['signal'] != 'NO TRADE').sum())}/{len(te)}")
    P = pd.concat(preds, ignore_index=True)
    P = P[(P["date"] >= start) & (P["date"] <= end)]

    # ---------------- direction results
    P["year"] = P["date"].map(lambda d: d.year)
    summary: Dict[str, object] = {"synthetic_data": md.name == "fixtures", "period": [str(start), str(end)],
                                  "runtime_seconds": None}
    summary["direction"] = {
        "coverage": {"first_session": str(P["date"].min()), "last_session": str(P["date"].max()),
                     "testable_sessions": int(P["date"].nunique()), "symbol_days": int(len(P))},
        "aggregate": direction_metrics(P),
        "by_year": {str(y): direction_metrics(g) for y, g in P.groupby("year")},
        "by_regime": {str(k): direction_metrics(g) for k, g in P.groupby("regime")},
        "calibration": calibration_table(P[["p_up", "p_down", "p_range"]].to_numpy(), encode(P["label"])),
        "baselines": {
            "chosen_model": direction_metrics(P),
            "simple_baseline_logistic": direction_metrics(P.rename(columns={"p_up": "_a", "p_down": "_b", "p_range": "_c",
                                                                            "bl_p_up": "p_up", "bl_p_down": "p_down", "bl_p_range": "p_range"}),
                                                          sig_col="baseline_logistic_signal"),
            "class_prior_no_signal": direction_metrics(P.drop(columns=["p_up", "p_down", "p_range"]).rename(
                columns={"prior_p_up": "p_up", "prior_p_down": "p_down", "prior_p_range": "p_range"}).assign(signal="NO TRADE")),
            **{h: direction_metrics(P.drop(columns=["p_up", "p_down", "p_range"]), sig_col=f"heur_{h}") for h in ("gap_follow", "gap_fade", "momentum_1d")},
        },
        "label_base_rates": P["label"].value_counts(normalize=True).to_dict(),
    }
    if abl_rows:
        A = pd.concat(abl_rows, ignore_index=True)
        A = A[(A["date"] >= start) & (A["date"] <= end)]
        summary["ablations"] = {v: direction_metrics(g) for v, g in A.groupby("variant")}
        summary["ablations_model"] = ablation_model
    summary["data_gaps"] = {"news_unavailable_sessions": sorted(set(gaps["news_unavailable_days"])),
                            "fx_unavailable_sessions": sorted(set(gaps["fx_unavailable_days"])),
                            "warnings": gaps["warnings"],
                            "policy": "gaps are flagged (data_quality='degraded') and imputed neutrally; never filled with later data"}
    summary["folds"] = fold_log

    # ---------------- options results
    q = quotes or md
    if q is not None and hasattr(q, "option_chain"):
        progress("Simulating options trades on sessions with usable historical quotes...")
        tr, sk, eq, cov = simulate_options(P, q, cfg, progress)
        cs = cov["covered_sessions"]
        summary["options"] = {
            "quote_source": getattr(q, "name", "unknown"),
            "coverage": {"first_session": str(cs[0]) if cs else None, "last_session": str(cs[-1]) if cs else None,
                         "testable_sessions": len(cs),
                         "note": "only sessions where timestamped bid/ask quotes existed at entry are testable"},
            "aggregate": options_metrics(tr, eq, cfg.backtest.capital),
            "by_year": {str(y): options_metrics(g, eq[eq["date"].map(lambda d: d.year) == y], cfg.backtest.capital)
                        for y, g in tr.groupby(tr["date"].map(lambda d: d.year))} if len(tr) else {},
            "by_structure": {k: options_metrics(g, eq, cfg.backtest.capital) | {"max_drawdown_pct": None}
                             for k, g in tr.groupby("structure")} if len(tr) else {},
            "skipped_reasons": sk["reason"].str.split(":").str[0].str.split("(").str[0].str.strip().value_counts().to_dict() if len(sk) else {},
            "fill_model": "buy at ask + slippage, sell at bid - slippage, commissions per contract per side",
            "portfolio": {"capital": b.capital, "risk_per_trade_pct": b.risk_per_trade_pct, "max_positions": b.max_positions,
                          "compound": b.compound, "max_contracts_per_trade": b.max_contracts_per_trade,
                          "max_volume_fraction": b.max_volume_fraction},
        }
        tr.to_csv(out / "trade_ledger.csv", index=False)
        sk.to_csv(out / "skipped_trades.csv", index=False)
        eq.to_csv(out / "equity_curve.csv", index=False)
    log_cols = ["date", "symbol", "name", "vol_rank", "index_tags", "large_cap", "p_up", "p_down", "p_range", "direction_signal",
                "signal", "label", "oc_ret", "rv20", "px_entry", "px_exit", "data_quality", "regime", "fold", "model_kind", "model_version", "min_prob", "min_margin"]
    P[log_cols].to_csv(out / "prediction_log.csv", index=False)
    summary["runtime_seconds"] = round(_time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "summary.md").write_text(render_markdown(summary))
    return summary


def _fmt(v, pct=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v * 100:.1f}%" if pct else (f"{v:,.2f}" if isinstance(v, float) else str(v))


def render_markdown(s: Dict) -> str:
    L = []
    if s.get("synthetic_data"):
        L.append("> **SYNTHETIC DATA.** These results come from the fixture generator and only demonstrate that the "
                 "backtest machinery works. They say nothing about real markets.\n")
    d = s["direction"]
    L.append(f"# Walk-forward backtest {s['period'][0]} → {s['period'][1]}\n")
    c = d["coverage"]
    L.append(f"## Stock-direction evaluation\nCoverage: {c['first_session']} → {c['last_session']}, "
             f"**{c['testable_sessions']} sessions**, {c['symbol_days']:,} symbol-days (top-N each day).\n")
    L.append("| Year | Sessions | Signals | Coverage (symbol-days) | Days with ≥1 signal | Directional accuracy | Wrong-way | Log loss | Brier |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for y, m in list(d["by_year"].items()) + [("**All**", d["aggregate"])]:
        L.append(f"| {y} | {m['sessions']} | {m['signals']} | {_fmt(m['signal_coverage_symbol_days'], True)} | "
                 f"{_fmt(m['signal_coverage_days'], True)} | {_fmt(m.get('directional_accuracy'), True)} | "
                 f"{_fmt(m.get('wrong_way_rate'), True)} | {_fmt(m.get('log_loss'))} | {_fmt(m.get('brier'))} |")
    L.append(f"\nLabel base rates: " + ", ".join(f"{k} {v * 100:.1f}%" for k, v in d["label_base_rates"].items()))
    L.append("\n### Baselines (same rows)\n| Model | Signals | Directional accuracy | Wrong-way | Log loss |\n|---|---|---|---|---|")
    for k, m in d["baselines"].items():
        L.append(f"| {k} | {m['signals']} | {_fmt(m.get('directional_accuracy'), True)} | {_fmt(m.get('wrong_way_rate'), True)} | {_fmt(m.get('log_loss'))} |")
    L.append("\n### By market regime\n| Regime | Sessions | Signals | Directional accuracy |\n|---|---|---|---|")
    for k, m in d["by_regime"].items():
        L.append(f"| {k} | {m['sessions']} | {m['signals']} | {_fmt(m.get('directional_accuracy'), True)} |")
    L.append("\n### Calibration (predicted vs observed frequency)\n| Class | Bin | n | Mean predicted | Observed |\n|---|---|---|---|---|")
    for r in d["calibration"]:
        L.append(f"| {r['class']} | {r['bin']} | {r['n']} | {r['mean_pred']:.3f} | {r['observed']:.3f} |")
    if "ablations" in s:
        L.append(f"\n## What improved results (ablations, {s['ablations_model']} model refit per fold)\n"
                 "| Variant | Signals | Directional accuracy | Wrong-way | Log loss |\n|---|---|---|---|---|")
        for k, m in sorted(s["ablations"].items(), key=lambda kv: kv[1].get("log_loss", 9)):
            L.append(f"| {k} | {m['signals']} | {_fmt(m.get('directional_accuracy'), True)} | {_fmt(m.get('wrong_way_rate'), True)} | {_fmt(m.get('log_loss'))} |")
    if "options" in s:
        o = s["options"]
        cv = o["coverage"]
        L.append(f"\n## Options evaluation (separate from direction)\nQuote source: `{o['quote_source']}`. Coverage: "
                 f"{cv['first_session']} → {cv['last_session']}, **{cv['testable_sessions']} testable sessions**. {cv['note']}.\n"
                 f"Fills: {o['fill_model']}.\n")
        a = o["aggregate"]
        L.append("| Year | Trades | Net P&L | Expectancy/trade | Win rate | Max drawdown |\n|---|---|---|---|---|---|")
        for y, m in list(o["by_year"].items()) + [("**All**", a)]:
            if m.get("trades"):
                L.append(f"| {y} | {m['trades']} | ${m['net_pnl']:,.0f} | ${m['expectancy_per_trade']:,.2f} | "
                         f"{_fmt(m['win_rate'], True)} | {m['max_drawdown_pct']:.1f}% |")
        if a.get("trades"):
            L.append(f"\nTrades where the stock direction was right but the option lost money: {a['direction_correct_but_option_lost']}.")
        if o.get("by_structure"):
            L.append("\n| Structure | Trades | Net P&L | Expectancy/trade | Win rate |\n|---|---|---|---|---|")
            for k, m in o["by_structure"].items():
                L.append(f"| {k} | {m['trades']} | ${m['net_pnl']:,.0f} | ${m['expectancy_per_trade']:,.2f} | {_fmt(m['win_rate'], True)} |")
        L.append("\nSkipped-trade reasons: " + ", ".join(f"{k} ({v})" for k, v in o["skipped_reasons"].items()))
    g = s["data_gaps"]
    L.append(f"\n## Data gaps\nNews unavailable on {len(g['news_unavailable_sessions'])} session(s); FX unavailable on "
             f"{len(g['fx_unavailable_sessions'])} session(s). Policy: {g['policy']}.")
    L.append(f"\nFiles: prediction_log.csv, trade_ledger.csv, skipped_trades.csv, equity_curve.csv, summary.json. Runtime {s['runtime_seconds']}s.")
    return "\n".join(L) + "\n"


DEBIT = ["long_call", "long_put", "call_debit_spread", "put_debit_spread"]
STRUCTURE_VARIANTS = {
    "debit_only": DEBIT,                                                     # live default
    "all_structures": None,                                                  # debit + both credit spreads compete
    "debit_plus_bear_call": DEBIT + ["bear_call_credit_spread"],
    "debit_plus_bull_put": DEBIT + ["bull_put_credit_spread"],
    "credit_spreads_only": ["bear_call_credit_spread", "bull_put_credit_spread"],
}


def compare_structures(pred_csv: str, quotes, cfg: Settings, out_dir: str, progress=print) -> Dict[str, object]:
    """Re-run ONLY the options simulation from a saved prediction log (frozen forecasts), once per structure
    set, so structures can be compared on identical signals. Needs columns: date, symbol, vol_rank, signal,
    label, p_up, p_down, p_range, rv20, px_entry, px_exit."""
    import copy
    P = pd.read_csv(pred_csv, parse_dates=["date"])
    P["date"] = P["date"].dt.date
    need = {"date", "symbol", "vol_rank", "signal", "label", "p_up", "p_down", "p_range", "rv20", "px_entry", "px_exit"}
    missing = need - set(P.columns)
    if missing:
        raise ValueError(f"prediction log lacks columns {sorted(missing)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res: Dict[str, object] = {"source": pred_csv, "quote_source": getattr(quotes, "name", "unknown"), "variants": {}}
    for name, allowed in STRUCTURE_VARIANTS.items():
        c = copy.deepcopy(cfg)
        c.options.allowed_structures = allowed
        c.options.bear_call_spread_enabled = allowed is None or "bear_call_credit_spread" in allowed
        c.options.bull_put_spread_enabled = allowed is None or "bull_put_credit_spread" in allowed
        progress(f"  options variant {name}...")
        tr, sk, eq, cov = simulate_options(P, quotes, c, progress)
        m = options_metrics(tr, eq, c.backtest.capital)
        m["by_structure"] = {k: options_metrics(g, eq, c.backtest.capital) | {"max_drawdown_pct": None} for k, g in tr.groupby("structure")} if len(tr) else {}
        m["put_signal_trades"] = int((tr["signal"] == "PUT").sum()) if len(tr) else 0
        m["put_signal_net_pnl"] = float(tr.loc[tr["signal"] == "PUT", "pnl"].sum()) if len(tr) else 0.0
        m["call_signal_trades"] = int((tr["signal"] == "CALL").sum()) if len(tr) else 0
        m["call_signal_net_pnl"] = float(tr.loc[tr["signal"] == "CALL", "pnl"].sum()) if len(tr) else 0.0
        m["testable_sessions"] = len(cov["covered_sessions"])
        res["variants"][name] = m
        tr.to_csv(out / f"trade_ledger_{name}.csv", index=False)
        sk.to_csv(out / f"skipped_trades_{name}.csv", index=False)
    L = [f"# Options structure comparison (same frozen forecasts)\nSource: `{pred_csv}` · quotes: `{res['quote_source']}`\n",
         "| Variant | Trades | Net P&L | Expectancy/trade | Win rate | Max drawdown | PUT-signal trades | PUT-signal P&L | CALL-signal trades | CALL-signal P&L |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, m in res["variants"].items():
        if m.get("trades"):
            L.append(f"| {k} | {m['trades']} | ${m['net_pnl']:,.0f} | ${m['expectancy_per_trade']:,.2f} | {_fmt(m['win_rate'], True)} | "
                     f"{m['max_drawdown_pct']:.1f}% | {m['put_signal_trades']} | ${m['put_signal_net_pnl']:,.0f} | "
                     f"{m['call_signal_trades']} | ${m['call_signal_net_pnl']:,.0f} |")
    L.append("\n| Variant | Structure | Trades | Net P&L | Expectancy/trade | Win rate |\n|---|---|---|---|---|---|")
    for k, m in res["variants"].items():
        for st, x in m.get("by_structure", {}).items():
            L.append(f"| {k} | {st} | {x['trades']} | ${x['net_pnl']:,.0f} | ${x['expectancy_per_trade']:,.2f} | {_fmt(x['win_rate'], True)} |")
    (out / "structures.md").write_text("\n".join(L) + "\n")
    (out / "structures.json").write_text(json.dumps(res, indent=2, default=str))
    return res
