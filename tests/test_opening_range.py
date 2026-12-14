"""Opening-range check: events, FVG confirmation, no look-ahead, judge/veto, study returns."""
from datetime import date, timedelta

import pandas as pd

from ior.calendar import session
from ior.config import OpeningRangeConfig
from ior.opening_range import analyze, judge, simulate_exit, study, summarize

S = session(date(2024, 5, 14))


def bars(ohlc):
    """ohlc: list of (open, high, low, close) for consecutive 5-min bars from the open (ts = bar end)."""
    return pd.DataFrame([{"symbol": "XYZ", "ts": pd.Timestamp(S.open_utc + timedelta(minutes=5 * (i + 1))),
                          "open": o, "high": h, "low": l, "close": c, "volume": 1000}
                         for i, (o, h, l, c) in enumerate(ohlc)])


RANGE = [(100, 101, 99, 100.5), (100.5, 101, 99.5, 100.2)]            # 9:35, 9:40 -> OR 99-101
BREAK_UP_FVG = RANGE + [(100.2, 101.6, 100.1, 101.5),                  # 9:45 closes above 101 (break)
                        (101.5, 102.4, 100.9, 102.3),                  # 9:50 low dips back to 100.9: no gap vs 9:40
                        (102.3, 103.0, 101.8, 102.9)]                  # 9:55 low 101.8 > 9:45 high 101.6 -> bullish FVG
SWEEP_HIGH = RANGE + [(100.2, 101.4, 100.0, 100.6), (100.6, 100.8, 99.6, 99.8)]
END = S.close_utc


def test_break_with_fvg():
    r = analyze(bars(BREAK_UP_FVG), S, OpeningRangeConfig(), END)
    assert (r["or_high"], r["or_low"]) == (101, 99) and r["event"] == "break_up"
    rd = r["readings"]
    assert rd["breakout_close"]["direction"] == 1 and rd["fade_break"]["direction"] == -1
    assert rd["breakout_fvg"]["entry_px"] == 102.9 and "sweep_reversal" not in rd


def test_sweep_reverses():
    r = analyze(bars(SWEEP_HIGH), S, OpeningRangeConfig(), END)
    assert r["event"] == "sweep_high" and r["readings"] == {"sweep_reversal": {"direction": -1, "entry_ts": r["event_ts"], "entry_px": 100.6, "stop": 101.4}}


def test_no_lookahead_and_forming():
    cfg = OpeningRangeConfig()
    assert analyze(bars(BREAK_UP_FVG), S, cfg, S.open_utc + timedelta(minutes=7))["status"] == "forming"
    at_950 = analyze(bars(BREAK_UP_FVG), S, cfg, S.open_utc + timedelta(minutes=20))   # FVG's third bar ends 9:55
    assert at_950["event"] == "break_up" and "breakout_fvg" not in at_950["readings"] and at_950.get("fvg_note")
    inside = analyze(bars(RANGE + [(100, 100.8, 99.4, 100.1)]), S, cfg, END)
    assert inside["status"] == "inside" and inside["readings"] == {}


def test_latest_entry_cutoff():
    late = RANGE + [(100, 100.8, 99.4, 100.1)] * 20 + [(100.1, 101.8, 100, 101.7)]   # break at 11:25
    assert analyze(bars(late), S, OpeningRangeConfig(), END)["status"] == "inside"


def test_judge_report_only_vs_veto():
    r = analyze(bars(BREAK_UP_FVG), S, OpeningRangeConfig(), END)
    j = judge("PUT", r, OpeningRangeConfig())
    assert j["agreement"]["breakout_fvg"] == "conflicts" and j["agreement"]["fade_break"] == "agrees" and not j["veto"]
    assert judge("PUT", r, OpeningRangeConfig(mode="breakout_fvg", veto_on_conflict=True))["veto"]
    assert not judge("PUT", r, OpeningRangeConfig(mode="fade_break", veto_on_conflict=True))["veto"]
    assert not judge("CALL", r, OpeningRangeConfig(mode="breakout_fvg", veto_on_conflict=True))["veto"]


def test_stops_are_beyond_the_setup_bar():
    rd = analyze(bars(BREAK_UP_FVG), S, OpeningRangeConfig(), END)["readings"]
    assert rd["breakout_close"]["stop"] == 100.1       # break bar low (long)
    assert rd["fade_break"]["stop"] == 101.6           # break bar high (short)
    assert rd["breakout_fvg"]["stop"] == 100.1         # FVG first candle (the break bar) low
    sw = analyze(bars(SWEEP_HIGH), S, OpeningRangeConfig(), END)["readings"]["sweep_reversal"]
    assert sw["stop"] == 101.4                          # swept high


def _b(rows):
    return bars(rows)


def test_simulate_exit_stop_target_time_and_gaps():
    t_exit = S.close_utc - timedelta(minutes=15)
    e_ts = S.open_utc + timedelta(minutes=5)
    up = _b([(100, 100, 100, 100), (100, 101, 99.8, 100.9), (100.9, 102.2, 100.8, 102.1)])
    assert simulate_exit(up, e_ts, 100.0, 1, 99.0, 102.0, t_exit) == {"exit_px": 102.0, "exit_reason": "target", "exit_ts": up["ts"].iloc[2]}
    both = _b([(100, 100, 100, 100), (100, 102.5, 98.5, 101)])            # touches stop and target: stop first
    assert simulate_exit(both, e_ts, 100.0, 1, 99.0, 102.0, t_exit)["exit_reason"] == "stop"
    gap = _b([(100, 100, 100, 100), (97.0, 97.5, 96.5, 97.2)])            # gaps through the stop: fills at the open
    assert simulate_exit(gap, e_ts, 100.0, 1, 99.0, 102.0, t_exit)["exit_px"] == 97.0
    short = _b([(100, 100, 100, 100), (100, 100.4, 99.6, 99.9)])
    x = simulate_exit(short, e_ts, 100.0, -1, 101.0, 98.0, t_exit)
    assert x["exit_reason"] == "time" and x["exit_px"] == 99.9


def test_study_returns_costs_and_exits():
    path = BREAK_UP_FVG + [(102.9, 103.2, 102.5, 103.0)] * 70        # flat at 103 into the 3:45 exit
    cfg = OpeningRangeConfig(cost_bps=2.0)
    tr = study(lambda syms, s: bars(path), ["XYZ"], [S], cfg)
    hold = tr[tr["exit"] == "hold"].set_index("rule")["net_bps"]
    assert abs(hold["breakout_close"] - ((103 / 101.5 - 1) * 1e4 - 2)) < 1e-6
    assert abs(hold["fade_break"] - (-(103 / 101.5 - 1) * 1e4 - 2)) < 1e-6
    r2 = tr[(tr["exit"] == "stop_2r") & (tr["rule"] == "breakout_close")].iloc[0]
    assert abs(r2["target"] - (101.5 + 2 * (101.5 - 100.1))) < 1e-9          # 104.3, never reached (high 103.2)
    assert r2["exit_reason"] == "time" and r2["exit_px"] == 103.0 and abs(r2["r_multiple"] - 1.5 / 1.4) < 1e-9
    assert "stop_level" not in set(tr["exit"])          # single session: no previous-day level to target
    s = summarize(tr)
    assert s["rules"]["breakout_fvg|hold"]["n"] == 1 and "by 9:50" in s["rules"]["breakout_close|hold"]["by_entry_time"]


def test_stop_level_uses_previous_session():
    from ior.calendar import next_trading_day
    s2 = session(next_trading_day(S.day))
    def mk(sess, rows):
        return pd.DataFrame([{"symbol": "XYZ", "ts": pd.Timestamp(sess.open_utc + timedelta(minutes=5 * (i + 1))),
                              "open": o, "high": h, "low": l, "close": c, "volume": 1} for i, (o, h, l, c) in enumerate(rows)])
    day1 = mk(S, [(100, 104, 99, 100)] + [(100, 100.5, 99.5, 100)] * 76)          # previous-session high 104
    day2 = mk(s2, BREAK_UP_FVG + [(102.9, 104.2, 102.5, 104.0)] + [(104, 104.1, 103.9, 104)] * 60)
    tr = study(lambda syms, s: day1 if s.day == S.day else day2, ["XYZ"], [S, s2], OpeningRangeConfig())
    lv = tr[(tr["exit"] == "stop_level") & (tr["rule"] == "breakout_close")].iloc[0]
    assert lv["target"] == 104 and lv["exit_reason"] == "target" and lv["exit_px"] == 104
