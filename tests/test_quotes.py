from datetime import date, datetime, timedelta, timezone

from ior.calendar import session
from ior.config import OptionsConfig
from ior.options import build_candidates, choose
from ior.provenance import QuoteStatus, classify_option_quote

D = date(2024, 5, 14)
S = session(D)


def test_quote_classification():
    now = S.open_utc + timedelta(minutes=20)
    assert classify_option_quote(None, "opra", now, S.open_utc, 120) == QuoteStatus.MISSING
    assert classify_option_quote(now - timedelta(seconds=30), "opra", now, S.open_utc, 120) == QuoteStatus.CURRENT
    assert classify_option_quote(now - timedelta(seconds=30), "indicative", now, S.open_utc, 120) == QuoteStatus.INDICATIVE
    assert classify_option_quote(now - timedelta(minutes=10), "opra", now, S.open_utc, 120) == QuoteStatus.STALE
    pre = S.open_utc - timedelta(hours=1)
    prev_close = S.open_utc - timedelta(hours=17, minutes=30)
    assert classify_option_quote(prev_close, "opra", pre, S.open_utc, 120) == QuoteStatus.PREVIOUS_SESSION
    assert classify_option_quote(prev_close, "opra", now, S.open_utc, 120) == QuoteStatus.STALE


def _liquid_symbol(world):
    return next(s.symbol for s in world.specs if s.asset_type == "common" and s.optionable and s.spread_pct < 0.06 and s.oi_base > 3000
                and len(world.frames[s.symbol][world.frames[s.symbol]["date"] == D]))


def test_premarket_candidates_are_provisional_and_post_open_actionable(world):
    sym = _liquid_symbol(world)
    cfg = OptionsConfig(max_spread_pct=0.2, min_volume=0, min_open_interest=0)
    probs = {"up": 0.6, "down": 0.15, "range": 0.25}
    pre = S.open_utc - timedelta(minutes=65)
    ch = world.option_chain(sym, pre)
    assert ch.data["quote_ts"].max() < S.open_utc          # previous session's quotes
    spot = float(world.frames[sym].query("date == @D")["open"].iloc[0])
    c_pre = build_candidates(ch.data, "CALL", spot, probs, 0.02, S, pre, cfg)
    assert c_pre and all(not c.actionable for c in c_pre)
    assert all(l.quote_status == "previous_session" for c in c_pre for l in c.legs)
    post = S.open_utc + timedelta(minutes=20)
    ch2 = world.option_chain(sym, post)
    c_post = build_candidates(ch2.data, "CALL", spot, probs, 0.02, S, post, cfg)
    assert any(c.actionable for c in c_post)
    for c in c_post:
        assert c.max_loss > c.entry_debit * 100           # fees included
        assert set(c.scenarios) >= {"adverse", "modest", "favorable"}
        assert c.legs[0].strike > 0 and all(l.expiration >= str(D + timedelta(days=1)) for l in c.legs)   # no 0DTE


def test_no_trade_when_illiquid(world):
    sym = _liquid_symbol(world)
    cfg = OptionsConfig(max_spread_pct=0.0001)
    now = S.open_utc + timedelta(minutes=20)
    ch = world.option_chain(sym, now)
    dec = choose(build_candidates(ch.data, "PUT", 100.0, {"up": .1, "down": .7, "range": .2}, 0.02, S, now, cfg))
    assert dec["decision"] == "NO TRADE" and "liquidity" in dec["reason"]
