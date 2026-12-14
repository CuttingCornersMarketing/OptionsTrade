from datetime import date, datetime

from ior.calendar import CT, ET, early_closes, holidays, is_trading_day, next_session_after, next_trading_day, session
from ior.config import load_settings
from ior.scheduler import plan


def test_2025_holidays():
    h = holidays(2025)
    for d in [date(2025, 1, 1), date(2025, 1, 9), date(2025, 1, 20), date(2025, 2, 17), date(2025, 4, 18),
              date(2025, 5, 26), date(2025, 6, 19), date(2025, 7, 4), date(2025, 9, 1), date(2025, 11, 27), date(2025, 12, 25)]:
        assert d in h, d
    assert len(h) == 11


def test_observed_rules():
    assert date(2021, 12, 31) not in holidays(2021)      # Jan 1 2022 is a Saturday: no Friday closure
    assert is_trading_day(date(2021, 12, 31))
    assert date(2021, 7, 5) in holidays(2021)            # Jul 4 Sunday -> Monday
    assert date(2026, 7, 3) in holidays(2026)            # Jul 4 Saturday -> Friday
    assert date(2027, 6, 18) in holidays(2027)           # Juneteenth Saturday -> Friday
    assert date(2021, 6, 18) not in holidays(2021)       # Juneteenth not an NYSE holiday before 2022


def test_early_closes():
    assert early_closes(2025) == {date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24)}
    assert date(2020, 7, 2) not in early_closes(2020)    # Jul 3 2020 was the observed holiday
    s = session(date(2025, 11, 28))
    assert s.early_close and s.close_et.hour == 13 and s.minutes == 210


def test_publish_time_is_830_et_730_ct_across_dst():
    for d in (date(2025, 3, 7), date(2025, 3, 10), date(2025, 10, 31), date(2025, 11, 3), date(2025, 7, 14)):
        p = session(d).publish_time(60)
        assert (p.astimezone(ET).hour, p.astimezone(ET).minute) == (8, 30)
        assert (p.astimezone(CT).hour, p.astimezone(CT).minute) == (7, 30)
    assert session(date(2025, 3, 7)).open_utc.hour == 14    # EST
    assert session(date(2025, 3, 10)).open_utc.hour == 13   # EDT


def test_next_session_skips_weekend_and_holiday():
    assert next_session_after(datetime(2025, 4, 17, 18, 0, tzinfo=ET)).day == date(2025, 4, 21)  # Good Friday
    assert next_trading_day(date(2025, 12, 31)) == date(2026, 1, 2)
    assert next_session_after(datetime(2025, 4, 21, 8, 0, tzinfo=ET)).day == date(2025, 4, 21)


def test_schedule_plan_weekend():
    jobs = plan(datetime(2025, 12, 6, 12, 0, tzinfo=ET), load_settings())   # Saturday
    pub = [j for j in jobs if j.name == "publish_premarket"][0]
    assert pub.session_date == date(2025, 12, 8)
    assert pub.at.astimezone(ET).strftime("%H:%M") == "08:30"
    assert jobs[0].name == "post_close_ingest" and jobs[0].at.astimezone(ET).date() == date(2025, 12, 5)
    assert sum(j.name == "refresh" for j in jobs) > 10          # keeps refreshing through the weekend
