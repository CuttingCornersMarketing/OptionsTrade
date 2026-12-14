"""Implied vs expected move check and the long-option / debit-vertical tie-breaker."""
import numpy as np

from ior.config import OptionsConfig
from ior.options import Candidate, apply_iv_tiebreak, choose, iv_check

from test_credit_spread import NOW, S, chain

IMPLIED = 0.45 / np.sqrt(252) * 0.75     # the test chain prices every option at 45% IV


def test_iv_check_regimes():
    cfg = OptionsConfig()
    rich = iv_check(chain(), 100.0, 0.01, S, cfg)
    fair = iv_check(chain(), 100.0, IMPLIED, S, cfg)
    cheap = iv_check(chain(), 100.0, 0.04, S, cfg)
    assert rich["regime"] == "rich" and abs(rich["ratio"] - IMPLIED / 0.01) < 1e-3
    assert fair["regime"] == "fair" and abs(fair["ratio"] - 1.0) < 1e-3
    assert cheap["regime"] == "cheap"
    assert abs(rich["atm_iv"] - 0.45) < 1e-9 and abs(rich["implied_move_pct"] - IMPLIED * 100) < 1e-2


def test_iv_check_unavailable():
    cfg = OptionsConfig()
    c = chain()
    c["iv"] = 0.0
    assert iv_check(c, 100.0, 0.02, S, cfg) is None
    assert iv_check(chain(), 100.0, 0.0, S, cfg) is None


def _cand(name, quality, issues=None, pnl=10.0):
    return Candidate(name, [], 1.0, 1.3, 100.0, {}, pnl, quality, 0.0, False, issues or [])


def _reg(regime):
    return {"regime": regime, "ratio": {"rich": 1.6, "cheap": 0.6, "fair": 1.0}[regime]}


def test_rich_prefers_debit_vertical_on_near_tie():
    cfg = OptionsConfig()
    cands = [_cand("long_put", 0.20), _cand("put_debit_spread", 0.16)]
    out, note = apply_iv_tiebreak(cands, _reg("rich"), cfg)
    assert out[0].structure == "put_debit_spread" and "rich" in note


def test_cheap_prefers_long_option_on_near_tie():
    cands = [_cand("call_debit_spread", 0.20), _cand("long_call", 0.17)]
    out, note = apply_iv_tiebreak(cands, _reg("cheap"), OptionsConfig())
    assert out[0].structure == "long_call" and note


def test_no_switch_outside_band_fair_illiquid_or_disabled():
    cands = [_cand("long_put", 0.20), _cand("put_debit_spread", 0.10)]          # 0.10 < 0.20 - 0.25*0.20
    assert apply_iv_tiebreak(cands, _reg("rich"), OptionsConfig())[1] is None
    near = [_cand("long_put", 0.20), _cand("put_debit_spread", 0.19)]
    assert apply_iv_tiebreak(near, _reg("fair"), OptionsConfig())[1] is None
    assert apply_iv_tiebreak(near, _reg("rich"), OptionsConfig(iv_tiebreak_enabled=False))[1] is None
    bad = [_cand("long_put", 0.20), _cand("put_debit_spread", 0.19, issues=["zero bid"])]
    assert apply_iv_tiebreak(bad, _reg("rich"), OptionsConfig())[1] is None
    neg = [_cand("long_put", 0.20), _cand("put_debit_spread", 0.19, pnl=-1.0)]
    assert apply_iv_tiebreak(neg, _reg("rich"), OptionsConfig())[1] is None


def test_credit_spreads_never_switched():
    cands = [_cand("bear_call_credit_spread", 0.20), _cand("long_put", 0.19)]
    assert apply_iv_tiebreak(cands, _reg("cheap"), OptionsConfig())[1] is None


def test_choose_reports_iv_check():
    cfg = OptionsConfig()
    from ior.options import build_candidates
    cands = build_candidates(chain(), "PUT", 100.0, {"up": .15, "down": .55, "range": .30}, 0.01, S, NOW, cfg)
    res = choose(cands, iv_check(chain(), 100.0, 0.01, S, cfg), cfg)
    assert res["iv_check"]["regime"] == "rich" and "iv_tiebreak" in res
    assert choose(cands)["iv_check"] is None          # old call form still works
