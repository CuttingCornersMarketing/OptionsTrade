"""Credit spreads (bear call / bull put): construction, defined risk, conservative fills, scenario signs, default off."""
from datetime import date, datetime, timedelta

import pandas as pd

from ior.calendar import session
from ior.config import OptionsConfig
from ior.options import build_candidates

D = date(2024, 5, 14)
S = session(D)
NOW = S.open_utc + timedelta(minutes=20)
EXP = date(2024, 5, 17)


def chain(spot=100.0):
    rows = []
    # synthetic but internally consistent call/put quotes with deltas falling as strikes rise
    # call deltas; put delta = call delta - 1 (so puts 96 / 92 sit near -0.30 / -0.15)
    for k, cd in [(90, .90), (92, .85), (94, .79), (96, .70), (98, .61), (100, .52), (102, .40), (104, .30),
                  (106, .21), (108, .15), (110, .10)]:
        mid_c = max(0.05, (spot - k) + 1.6 if k < spot else 1.6 * (0.6 ** ((k - spot) / 2)))
        rows.append([f"XYZ240517C{k * 1000:08d}", "XYZ", EXP, float(k), "C", round(mid_c - 0.03, 2), round(mid_c + 0.03, 2), 10, 10,
                     500, 2000, 0.45, cd, None, None, None, NOW - timedelta(seconds=10), "opra"])
        mid_p = max(0.05, (k - spot) + 1.6 if k > spot else 1.6 * (0.6 ** ((spot - k) / 2)))
        rows.append([f"XYZ240517P{k * 1000:08d}", "XYZ", EXP, float(k), "P", round(mid_p - 0.03, 2), round(mid_p + 0.03, 2), 10, 10,
                     500, 2000, 0.45, cd - 1, None, None, None, NOW - timedelta(seconds=10), "opra"])
    return pd.DataFrame(rows, columns=["contract", "underlying", "expiration", "strike", "right", "bid", "ask", "bid_size",
                                       "ask_size", "volume", "open_interest", "iv", "delta", "gamma", "theta", "vega", "quote_ts", "feed"])


PROBS = {"up": 0.15, "down": 0.55, "range": 0.30}
UP_PROBS = {"up": 0.55, "down": 0.15, "range": 0.30}


def ON():
    return OptionsConfig(bear_call_spread_enabled=True, bull_put_spread_enabled=True)


def _credit(cands):
    return next(c for c in cands if c.structure == "bear_call_credit_spread")


def _names(direction, cfg, probs=PROBS):
    return {c.structure for c in build_candidates(chain(), direction, 100.0, probs, 0.02, S, NOW, cfg)}


def test_credit_spreads_off_by_default():
    for d in ("PUT", "CALL"):
        assert not {n for n in _names(d, OptionsConfig()) if n.endswith("credit_spread")}


def test_each_credit_spread_matches_its_forecast():
    put_side, call_side = _names("PUT", ON()), _names("CALL", ON(), UP_PROBS)
    assert "bear_call_credit_spread" in put_side and "bull_put_credit_spread" not in put_side
    assert "bull_put_credit_spread" in call_side and "bear_call_credit_spread" not in call_side


def test_legs_strikes_and_defined_risk():
    cfg = ON()
    c = _credit(build_candidates(chain(), "PUT", 100.0, PROBS, 0.02, S, NOW, cfg))
    short = next(l for l in c.legs if l.side < 0)
    long = next(l for l in c.legs if l.side > 0)
    assert short.right == long.right == "C"
    assert short.strike == 104 and long.strike == 108          # 0.30 and 0.15 delta calls, both above spot
    credit = (short.bid - cfg.slippage_per_contract) - (long.ask + cfg.slippage_per_contract)   # sell at bid, buy at ask
    assert c.premium_type == "credit" and abs(c.entry_debit + credit) < 1e-9 and credit > 0
    fees = cfg.commission_per_contract * 2 * 2
    assert abs(c.max_loss - ((4 - credit) * 100 + fees)) < 0.01
    assert abs(c.breakeven_at_expiration - (104 + credit)) < 0.01
    assert c.width == 4
    assert c.to_dict()["net_credit"] == round(credit, 4)


def test_scenarios_bounded_and_signed():
    c = _credit(build_candidates(chain(), "PUT", 100.0, PROBS, 0.05, S, NOW, ON()))
    sc = c.scenarios
    assert all(v >= -c.max_loss - 1e-9 for v in sc.values())     # never beyond defined risk
    assert sc["favorable"] >= sc["flat"] >= sc["adverse"]         # stock down/flat helps, stock up hurts
    assert sc["adverse"] < 0


def test_no_credit_spread_when_costs_eat_the_credit():
    ch = chain()
    ch.loc[ch["right"] == "C", "bid"] = (ch.loc[ch["right"] == "C", "bid"] - 1.5).clip(lower=0.01)   # absurdly wide
    cands = build_candidates(ch, "PUT", 100.0, PROBS, 0.02, S, NOW, ON())
    assert "bear_call_credit_spread" not in {c.structure for c in cands}


def test_allowed_structures_filter():
    cfg = OptionsConfig(bear_call_spread_enabled=True, allowed_structures=["bear_call_credit_spread"])
    cands = build_candidates(chain(), "PUT", 100.0, PROBS, 0.02, S, NOW, cfg)
    assert [c.structure for c in cands] == ["bear_call_credit_spread"]


def test_bull_put_legs_and_defined_risk():
    cfg = ON()
    c = next(x for x in build_candidates(chain(), "CALL", 100.0, UP_PROBS, 0.02, S, NOW, cfg) if x.structure == "bull_put_credit_spread")
    short = next(l for l in c.legs if l.side < 0)
    long = next(l for l in c.legs if l.side > 0)
    assert short.right == long.right == "P"
    assert short.strike < 100 and long.strike < short.strike       # both below spot, bought put further out
    assert (short.strike, long.strike) == (96, 92)                 # ~0.30 and ~0.15 |delta| puts
    credit = (short.bid - cfg.slippage_per_contract) - (long.ask + cfg.slippage_per_contract)
    assert credit > 0 and c.premium_type == "credit" and abs(c.entry_debit + credit) < 1e-9
    width = short.strike - long.strike
    assert abs(c.max_loss - ((width - credit) * 100 + cfg.commission_per_contract * 4)) < 0.01
    assert abs(c.breakeven_at_expiration - (short.strike - credit)) < 0.01
    sc = c.scenarios
    assert sc["favorable"] >= sc["flat"] >= sc["adverse"] and sc["adverse"] < 0   # stock up/flat helps, down hurts
    assert all(v >= -c.max_loss - 1e-9 for v in sc.values())


def test_switches_are_independent():
    bear_only = OptionsConfig(bear_call_spread_enabled=True)
    bull_only = OptionsConfig(bull_put_spread_enabled=True)
    assert "bear_call_credit_spread" in _names("PUT", bear_only)
    assert "bull_put_credit_spread" not in _names("CALL", bear_only, UP_PROBS)
    assert "bull_put_credit_spread" in _names("CALL", bull_only, UP_PROBS)
    assert "bear_call_credit_spread" not in _names("PUT", bull_only)
