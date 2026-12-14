"""U.S. equity (NYSE/Nasdaq) regular-session calendar in America/New_York.

Rules-based holidays and early closes (1:00 p.m. ET), plus one-off closures. DST is handled by
zoneinfo: every session time is built as a local ET wall-clock time and converted to UTC.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from typing import List, Optional
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
CT = ZoneInfo("America/Chicago")
UTC = ZoneInfo("UTC")

REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)

SPECIAL_CLOSURES = {
    date(2001, 9, 11), date(2001, 9, 12), date(2001, 9, 13), date(2001, 9, 14),
    date(2004, 6, 11),   # Reagan
    date(2007, 1, 2),    # Ford
    date(2012, 10, 29), date(2012, 10, 30),  # Hurricane Sandy
    date(2018, 12, 5),   # G.H.W. Bush
    date(2025, 1, 9),    # Carter
}


def _easter(year: int) -> date:
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    d = date(year + (month == 12), (month % 12) + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: date) -> Optional[date]:
    if d.weekday() == 5:   # Saturday -> Friday (except New Year's, handled by caller)
        return d - timedelta(days=1)
    if d.weekday() == 6:   # Sunday -> Monday
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=None)
def holidays(year: int) -> frozenset:
    h = set()
    ny = date(year, 1, 1)
    if ny.weekday() == 6:
        h.add(date(year, 1, 2))
    elif ny.weekday() != 5:  # NYSE does not close the prior Friday when Jan 1 is a Saturday
        h.add(ny)
    if year >= 1998:
        h.add(_nth_weekday(year, 1, 0, 3))      # MLK Day
    h.add(_nth_weekday(year, 2, 0, 3))          # Presidents' Day
    h.add(_easter(year) - timedelta(days=2))    # Good Friday
    h.add(_last_weekday(year, 5, 0))            # Memorial Day
    if year >= 2022:
        h.add(_observed(date(year, 6, 19)))     # Juneteenth
    h.add(_observed(date(year, 7, 4)))          # Independence Day
    h.add(_nth_weekday(year, 9, 0, 1))          # Labor Day
    h.add(_nth_weekday(year, 11, 3, 4))         # Thanksgiving
    h.add(_observed(date(year, 12, 25)))        # Christmas
    h |= {d for d in SPECIAL_CLOSURES if d.year == year}
    return frozenset(h)


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in holidays(d.year)


@lru_cache(maxsize=None)
def early_closes(year: int) -> frozenset:
    e = set()
    jul3 = date(year, 7, 3)
    if jul3.weekday() <= 3 and is_trading_day(jul3):   # Jul 3 Mon-Thu -> Jul 4 is a weekday holiday
        e.add(jul3)
    thanksgiving = _nth_weekday(year, 11, 3, 4)
    e.add(thanksgiving + timedelta(days=1))
    xmas_eve = date(year, 12, 24)
    if is_trading_day(xmas_eve):
        e.add(xmas_eve)
    return frozenset(d for d in e if is_trading_day(d))


@dataclass(frozen=True)
class Session:
    day: date
    open_et: datetime
    close_et: datetime

    @property
    def open_utc(self) -> datetime:
        return self.open_et.astimezone(UTC)

    @property
    def close_utc(self) -> datetime:
        return self.close_et.astimezone(UTC)

    @property
    def early_close(self) -> bool:
        return self.close_et.time() != REGULAR_CLOSE

    def publish_time(self, minutes_before_open: int = 60) -> datetime:
        return self.open_et - timedelta(minutes=minutes_before_open)

    @property
    def minutes(self) -> int:
        return int((self.close_et - self.open_et).total_seconds() // 60)


def session(d: date) -> Session:
    if not is_trading_day(d):
        raise ValueError(f"{d} is not a trading day")
    close = EARLY_CLOSE if d in early_closes(d.year) else REGULAR_CLOSE
    return Session(d, datetime.combine(d, REGULAR_OPEN, ET), datetime.combine(d, close, ET))


def next_trading_day(d: date, include: bool = False) -> date:
    cur = d if include else d + timedelta(days=1)
    while not is_trading_day(cur):
        cur += timedelta(days=1)
    return cur


def prev_trading_day(d: date, include: bool = False) -> date:
    cur = d if include else d - timedelta(days=1)
    while not is_trading_day(cur):
        cur -= timedelta(days=1)
    return cur


def trading_days(start: date, end: date) -> List[date]:
    out, cur = [], start
    while cur <= end:
        if is_trading_day(cur):
            out.append(cur)
        cur += timedelta(days=1)
    return out


def next_session_after(now: datetime) -> Session:
    """The next regular session whose publication time has not yet passed... or, more precisely,
    the next session whose *open* is after `now` (the session we are preparing for)."""
    now_et = now.astimezone(ET)
    d = now_et.date()
    if is_trading_day(d) and session(d).open_et > now_et:
        return session(d)
    return session(next_trading_day(d))


def fmt_et_ct(ts: datetime) -> str:
    e = ts.astimezone(ET)
    c = ts.astimezone(CT)
    return f"{e:%Y-%m-%d %I:%M %p} ET / {c:%I:%M %p} CT"
