"""Match a directional forecast to an options structure (long call/put vs. debit vertical).

The directional forecast and the contract decision are separate checks: a CALL forecast can still end
in NO TRADE when no structure has adequate liquidity or a positive after-cost estimate.
Scenario P&L uses Black-Scholes repricing at the planned exit time with IV shocks: it is an ESTIMATE
for ranking structures, never a substitute for historical quotes in backtests.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .calendar import ET, UTC, Session
from .config import OptionsConfig
from .pricing import MINUTES_PER_YEAR, bs_price
from .provenance import ACTIONABLE_QUOTE_STATUSES, QuoteStatus, classify_option_quote


@dataclass
class Leg:
    contract: str
    right: str
    strike: float
    expiration: str
    side: int          # +1 long, -1 short
    bid: float
    ask: float
    iv: float
    delta: Optional[float]
    volume: int
    open_interest: int
    quote_ts: Optional[str]
    feed: str
    quote_status: str


@dataclass
class Candidate:
    structure: str
    legs: List[Leg]
    entry_debit: float          # per share, conservative (buy at ask + slippage, sell at bid - slippage)
    fees: float                 # round-trip commissions, $
    max_loss: float             # $ per 1 structure: debit * 100 + fees
    scenarios: Dict[str, float]  # same-day $ P&L at planned exit
    expected_pnl: float
    quality: float              # expected_pnl / max_loss
    breakeven_at_expiration: float
    actionable: bool
    issues: List[str] = field(default_factory=list)
    premium_type: str = "debit"   # debit: pay to open (entry_debit > 0); credit: collect to open (entry_debit < 0)
    width: Optional[float] = None  # strike width for verticals

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["scenario_note"] = "same-day estimate at planned exit, BS repricing with IV shock; not a quote"
        d["breakeven_note"] = "at expiration (separate from the same-day estimate)"
        d["net_credit"] = round(-self.entry_debit, 4) if self.premium_type == "credit" else None
        return d


def _dte(exp, d: date) -> int:
    e = exp if isinstance(exp, date) else pd.Timestamp(exp).date()
    return (e - d).days


def filter_chain(chain: pd.DataFrame, sess: Session, cfg: OptionsConfig) -> pd.DataFrame:
    if chain.empty:
        return chain
    c = chain.copy()
    c["dte"] = c["expiration"].map(lambda e: _dte(e, sess.day))
    c = c[(c["dte"] >= cfg.min_dte) & (c["dte"] <= cfg.max_dte)]
    mid = (c["bid"] + c["ask"]) / 2
    c["mid"] = mid
    c["spread_pct"] = (c["ask"] - c["bid"]) / mid.replace(0, np.nan)
    return c


def _liquid(row, cfg: OptionsConfig) -> List[str]:
    issues = []
    if not row["bid"] > 0:
        issues.append("zero bid")
    if not (row["spread_pct"] <= cfg.max_spread_pct):
        issues.append(f"spread {row['spread_pct']:.0%} > {cfg.max_spread_pct:.0%}")
    if row["volume"] < cfg.min_volume:
        issues.append(f"volume {int(row['volume'])} < {cfg.min_volume}")
    if row["open_interest"] < cfg.min_open_interest:
        issues.append(f"OI {int(row['open_interest'])} < {cfg.min_open_interest}")
    return issues


def _pick(c: pd.DataFrame, right: str, target: float, exclude_strike: Optional[float] = None, otm_of: Optional[float] = None):
    x = c[c["right"] == right]
    if exclude_strike is not None:
        x = x[x["strike"] != exclude_strike]
    if otm_of is not None:
        x = x[x["strike"] > otm_of] if right == "C" else x[x["strike"] < otm_of]
    if x.empty or x["delta"].isna().all():
        return None
    return x.iloc[(x["delta"].abs() - target).abs().argsort().iloc[0]]


def _leg(row, side: int, status: QuoteStatus) -> Leg:
    return Leg(row["contract"], row["right"], float(row["strike"]), str(row["expiration"]), side, float(row["bid"]),
               float(row["ask"]), float(row["iv"]), None if pd.isna(row["delta"]) else float(row["delta"]),
               int(row["volume"]), int(row["open_interest"]),
               pd.Timestamp(row["quote_ts"]).isoformat() if pd.notna(row["quote_ts"]) else None, str(row["feed"]), status.value)


def _exit_value(legs: List[Leg], spot_exit: float, t_exit: datetime, iv_shock: float, cfg: OptionsConfig) -> float:
    """Conservative exit proceeds per share: long legs sold at model mid - half spread - slippage, short legs
    bought back at mid + half spread + slippage. Spread width carried over from the entry quote (in % of mid)."""
    v = 0.0
    for lg in legs:
        exp_close = datetime.combine(pd.Timestamp(lg.expiration).date(), time(16), ET).astimezone(UTC)
        T = max((exp_close - t_exit).total_seconds() / 60.0, 1.0) / MINUTES_PER_YEAR
        mid = float(bs_price(spot_exit, lg.strike, T, max(0.05, lg.iv + iv_shock), lg.right))
        e_mid = (lg.bid + lg.ask) / 2
        half = (lg.ask - lg.bid) / 2 / e_mid * mid if e_mid > 0 else 0.0
        if lg.side > 0:
            v += max(0.0, mid - half - cfg.slippage_per_contract)
        else:
            v -= mid + half + cfg.slippage_per_contract
    return v


def build_candidates(chain: pd.DataFrame, direction: str, spot: float, probs: Dict[str, float], move_mag: float,
                     sess: Session, now: datetime, cfg: OptionsConfig) -> List[Candidate]:
    """direction: 'CALL' or 'PUT'. move_mag: typical |open->close| return for this name (fraction)."""
    c = filter_chain(chain, sess, cfg)
    if c.empty:
        return []
    right = "C" if direction == "CALL" else "P"
    sgn = 1 if direction == "CALL" else -1
    nearest = c["dte"].min()
    c = c[c["dte"] == nearest]
    longrow = _pick(c, right, cfg.long_delta_target)
    if longrow is None:
        return []
    shortrow = _pick(c, right, cfg.short_delta_target, exclude_strike=longrow["strike"], otm_of=longrow["strike"])
    t_exit = sess.close_utc - timedelta(minutes=cfg.exit_minutes_before_close)
    t_entry = max(now, sess.open_utc + timedelta(minutes=cfg.entry_minutes_after_open))

    def status(row) -> QuoteStatus:
        qts = pd.Timestamp(row["quote_ts"]).to_pydatetime() if pd.notna(row["quote_ts"]) else None
        return classify_option_quote(qts, str(row["feed"]), now, sess.open_utc, cfg.max_quote_age_seconds)

    structs = [("long_call" if right == "C" else "long_put", [(longrow, +1)])]
    if shortrow is not None:
        structs.append(("call_debit_spread" if right == "C" else "put_debit_spread", [(longrow, +1), (shortrow, -1)]))
    if (direction == "PUT" and cfg.bear_call_spread_enabled) or (direction == "CALL" and cfg.bull_put_spread_enabled):
        # Credit verticals, defined risk; naked short options are never built.
        #   PUT forecast  -> bear call: SELL an OTM call above spot, BUY a further-OTM call.
        #   CALL forecast -> bull put:  SELL an OTM put below spot,  BUY a further-OTM put.
        # Both also earn in the flat scenario (stock stays on the right side of the short strike).
        cr = "C" if direction == "PUT" else "P"
        otm = c[c["strike"] > spot] if cr == "C" else c[c["strike"] < spot]
        cshort = _pick(otm, cr, cfg.credit_short_delta)
        if cshort is not None:
            clong = _pick(c, cr, cfg.credit_long_delta, exclude_strike=cshort["strike"], otm_of=cshort["strike"])
            if clong is not None:
                structs.append(("bear_call_credit_spread" if cr == "C" else "bull_put_credit_spread", [(cshort, -1), (clong, +1)]))
    if cfg.allowed_structures is not None:
        structs = [x for x in structs if x[0] in cfg.allowed_structures]
    out: List[Candidate] = []
    pf = probs["up"] if sgn > 0 else probs["down"]
    pa = probs["down"] if sgn > 0 else probs["up"]
    pr = probs["range"]
    for name, rows in structs:
        legs = [_leg(r, s, status(r)) for r, s in rows]
        issues = sorted({i for r, _ in rows for i in _liquid(r, cfg)})
        # signed net premium per share: > 0 debit paid, < 0 credit received (conservative fills both ways)
        net = sum((lg.ask + cfg.slippage_per_contract) if lg.side > 0 else -(lg.bid - cfg.slippage_per_contract) for lg in legs)
        n_legs = len(legs)
        fees = cfg.commission_per_contract * n_legs * 2
        credit = name.endswith("credit_spread")
        width = abs(legs[0].strike - legs[1].strike) if n_legs == 2 else None
        if credit:
            if net >= 0 or width is None or -net >= width:
                continue                      # no real credit after costs, or no risk to take (bad quotes)
            max_loss = (width + net) * 100 + fees          # width - credit
            short = next(lg for lg in legs if lg.side < 0)
            # bear call: short strike + credit; bull put: short strike - credit   (net = -credit)
            be = short.strike - net if short.right == "C" else short.strike + net
        else:
            if net <= 0:
                continue
            max_loss = net * 100 + fees
            be = legs[0].strike + sgn * net   # long strike +/- debit (single leg and debit vertical alike)
        sc = {}
        for lbl, mv, shock in (("adverse", -1.0, cfg.iv_shock_points["adverse"]), ("flat", 0.0, cfg.iv_shock_points["modest"]),
                               ("modest", 0.5, cfg.iv_shock_points["modest"]), ("favorable", 1.5, cfg.iv_shock_points["favorable"])):
            s_exit = spot * (1 + sgn * mv * move_mag)
            pnl = (_exit_value(legs, s_exit, t_exit, shock, cfg) - net) * 100 - fees
            sc[lbl] = round(max(pnl, -max_loss), 2)          # a vertical can never lose more than its max loss
        exp_pnl = pf * (sc["modest"] + sc["favorable"]) / 2 + pr * sc["flat"] + pa * sc["adverse"]
        actionable = all(QuoteStatus(lg.quote_status) in ACTIONABLE_QUOTE_STATUSES for lg in legs) and not issues
        out.append(Candidate(name, legs, round(net, 4), round(fees, 2), round(max_loss, 2), sc, round(exp_pnl, 2),
                             round(exp_pnl / max_loss, 4), round(be, 2), actionable, issues,
                             premium_type="credit" if credit else "debit", width=width))
    return sorted(out, key=lambda x: -x.quality)


LONG_SINGLE = ("long_call", "long_put")
DEBIT_VERTICAL = ("call_debit_spread", "put_debit_spread")
SESSIONS_PER_YEAR = 252
ABS_MOVE_FACTOR = 0.75   # same scaling the pipeline uses for the stock's typical |open->close| move


def iv_check(chain: pd.DataFrame, spot: float, move_mag: float, sess: Session, cfg: OptionsConfig) -> Optional[Dict[str, object]]:
    """Compare the move the options price in with the move the stock usually makes.

    ATM IV = mean IV of the call and put closest to spot in the nearest expiration inside the DTE band.
    implied move = ATM IV / sqrt(252) * 0.75 (one-session typical |move|, same scaling as move_mag).
    ratio = implied / expected. The nearest expiration is >= 1 day out, so its IV also prices overnight
    gaps and events (e.g. earnings) that a same-day hold does not face: a high ratio around events is expected.
    Returns None when IV or the expected move is unavailable."""
    c = filter_chain(chain, sess, cfg)
    if c.empty or "iv" not in c or not move_mag or move_mag <= 0 or not spot:
        return None
    c = c[(c["dte"] == c["dte"].min()) & (c["iv"] > 0)]
    ivs = []
    for right in ("C", "P"):
        x = c[c["right"] == right]
        if len(x):
            ivs.append(float(x.iloc[(x["strike"] - spot).abs().argsort().iloc[0]]["iv"]))
    if not ivs:
        return None
    atm_iv = float(np.mean(ivs))
    implied = atm_iv / np.sqrt(SESSIONS_PER_YEAR) * ABS_MOVE_FACTOR
    ratio = implied / move_mag
    regime = "rich" if ratio >= cfg.iv_rich_ratio else "cheap" if ratio <= cfg.iv_cheap_ratio else "fair"
    note = {"rich": "options price in more movement than the stock usually makes: debit vertical preferred on a near tie",
            "cheap": "options price in less movement than the stock usually makes: long option preferred on a near tie",
            "fair": "options priced near the stock's usual movement: no preference"}[regime]
    return {"atm_iv": round(atm_iv, 4), "implied_move_pct": round(implied * 100, 3), "expected_move_pct": round(move_mag * 100, 3),
            "ratio": round(ratio, 3), "regime": regime, "note": note}


def apply_iv_tiebreak(cands: List[Candidate], check: Optional[Dict[str, object]], cfg: OptionsConfig):
    """Reorder an already-ranked candidate list using the IV check. Only switches between a long option and
    the debit vertical, and only when the preferred one has a positive estimate and quality within the band.
    Returns (candidates, note); note is None when nothing changed."""
    if not cfg.iv_tiebreak_enabled or not check or check["regime"] == "fair" or not cands:
        return cands, None
    ok = [c for c in cands if not c.issues and c.expected_pnl > 0]
    if not ok:
        return cands, None
    best = ok[0]
    prefer, other = (DEBIT_VERTICAL, LONG_SINGLE) if check["regime"] == "rich" else (LONG_SINGLE, DEBIT_VERTICAL)
    if best.structure not in other:
        return cands, None
    alt = next((c for c in ok if c.structure in prefer), None)
    if alt is None or alt.quality < best.quality - cfg.iv_tiebreak_band * abs(best.quality):
        return cands, None
    out = [alt] + [c for c in cands if c is not alt]
    return out, (f"IV {check['regime']} (implied/expected move {check['ratio']:.2f}): chose {alt.structure} "
                 f"over {best.structure} (quality {alt.quality:.3f} vs {best.quality:.3f})")


def choose(cands: List[Candidate], check: Optional[Dict[str, object]] = None, cfg: Optional[OptionsConfig] = None) -> Dict[str, object]:
    """Return the best structure, or a NO TRADE contract decision with the reason.
    With an IV check and config, applies the implied-vs-expected-move tie-breaker and reports it."""
    res = _choose(*((apply_iv_tiebreak(cands, check, cfg)) if cfg is not None else (cands, None)))
    res["iv_check"] = check
    return res


def _choose(cands: List[Candidate], tiebreak: Optional[str]) -> Dict[str, object]:
    if not cands:
        return {"decision": "NO TRADE", "reason": "no eligible contracts in the expiration band", "candidate": None, "alternatives": []}
    liquid = [c for c in cands if not c.issues]
    if not liquid:
        return {"decision": "NO TRADE", "reason": "no structure with adequate liquidity: " + "; ".join(cands[0].issues),
                "candidate": None, "alternatives": [c.to_dict() for c in cands]}
    best = liquid[0]
    if best.expected_pnl <= 0:
        return {"decision": "NO TRADE", "reason": f"best after-cost estimate is negative ({best.structure}: ${best.expected_pnl:.0f})",
                "candidate": None, "alternatives": [c.to_dict() for c in cands]}
    return {"decision": "TRADE" if best.actionable else "PROVISIONAL",
            "reason": "fresh quotes, liquidity and after-cost estimate pass" if best.actionable else
                      "reference quotes are not fresh/real-time; verify after the open before acting",
            "candidate": best.to_dict(), "alternatives": [c.to_dict() for c in cands if c is not best],
            "iv_tiebreak": tiebreak}


SELECTION_CRITERIA = (
    "Nearest expiration within the configured DTE band (0DTE excluded by default); long leg |delta| closest to "
    "the long target, short leg (debit spread) |delta| closest to the short target and further OTM; when switched "
    "on (each off by default), also a bear call spread on PUT forecasts / bull put spread on CALL "
    "forecasts (sell the OTM option nearest the credit short-delta target, buy the further-OTM option nearest "
    "the credit long-delta target; defined risk = width - credit + fees); each leg "
    "must meet max bid/ask spread %, min volume and min open interest; rank by probability-weighted same-day "
    "P&L after spread, slippage and commissions divided by max loss; require fresh real-time quotes to be "
    "actionable. Implied-vs-expected move check: ATM IV of the chosen expiration as a one-session move vs the "
    "stock's expected move; when options look rich the debit vertical is preferred, when cheap the long option, "
    "only if its quality is within the configured band of the best."
)
