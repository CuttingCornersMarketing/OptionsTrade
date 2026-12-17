"""SEC filing index: caching, time limits, and inputs that never look past the cutoff."""
from datetime import date, datetime, timedelta

import httpx
import numpy as np
import pandas as pd
import pytest

from ior.calendar import ET, UTC
from ior.data.edgar import EdgarFilings
from ior.filings import FILING_FEATURES, estimate_accuracy, expected_next, filing_features, filing_notes
from ior.provenance import SourceStatus
from ior.safety import SECRET_ENV_NAMES

NOW = datetime(2026, 12, 16, 13, 30, tzinfo=UTC)


class Sec:
    """A tiny stand-in for the SEC: company 1 has an older index page, company 2 does not."""

    def __init__(self):
        self.calls, self.down, self.agents = [], set(), set()
        self.recent = {1: [("a3", "8-K", "2.02,9.01", "2026-10-29T20:30:00.000Z"), ("a2", "4", "", "2026-06-01T20:00:00.000Z")],
                       2: [("b1", "8-K", "5.02", "2026-12-16T11:00:00.000Z"), ("b0", "SC 13G", "", "2026-01-01T11:00:00.000Z")]}
        self.older = [("a1", "8-K", "2.02", "2025-10-30T20:30:00.000Z")]

    @staticmethod
    def block(rows):
        return {"accessionNumber": [r[0] for r in rows], "form": [r[1] for r in rows], "items": [r[2] for r in rows],
                "acceptanceDateTime": [r[3] for r in rows]}

    def __call__(self, req):
        path = req.url.path
        self.calls.append(path)
        self.agents.add(req.headers["user-agent"])
        assert "contact" not in str(req.url)
        if path.endswith("company_tickers.json"):
            return httpx.Response(200, json={"0": {"cik_str": 1, "ticker": "AAA", "title": "A"}, "1": {"cik_str": 2, "ticker": "BRK-B", "title": "B"}})
        if path.endswith("-001.json"):
            return httpx.Response(200, json=self.block(self.older))
        cik = int(path.split("CIK")[1][:10])
        if cik in self.down:
            return httpx.Response(404)
        files = [{"name": "CIK0000000001-submissions-001.json", "filingTo": "2026-05-30"}] if cik == 1 else []
        return httpx.Response(200, json={"filings": {"recent": self.block(self.recent[cik]), "files": files}})


@pytest.fixture()
def sec(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "research-client contact@example.com")
    srv = Sec()
    ed = EdgarFilings(str(tmp_path / "sec.sqlite3"), transport=httpx.MockTransport(srv), sleep=lambda s: None, clock=lambda: NOW)
    return srv, ed


def test_index_is_paged_cached_and_identifies_itself(sec):
    srv, ed = sec
    upto = NOW - timedelta(minutes=5)
    f = ed.filings(["AAA", "BRK.B", "ZZZ"], NOW - timedelta(days=500), upto)
    assert f.prov.status == SourceStatus.OK and f.prov.extra["not_sec_filers"] == ["ZZZ"]
    assert set(f.data["accession"]) == {"a1", "a2", "a3", "b1"}            # older page read; unneeded form types dropped
    assert srv.agents == {"research-client contact@example.com"} and "SEC_USER_AGENT" in SECRET_ENV_NAMES
    n = len(srv.calls)
    assert len(ed.filings(["AAA", "BRK.B"], NOW - timedelta(days=400), upto).data) == 3 and len(srv.calls) == n   # served from the cache
    srv.recent[1].insert(0, ("a4", "8-K", "8.01", "2026-12-16T14:00:00.000Z"))
    ed.clock = lambda: NOW + timedelta(hours=1)
    g = ed.filings(["AAA"], NOW - timedelta(days=500), NOW + timedelta(hours=1))
    assert "a4" in set(g.data["accession"]) and len(srv.calls) == n + 1    # only the newest page is read again


def test_failures_and_time_limit_are_reported_not_hidden(sec):
    srv, ed = sec
    srv.down = {1}
    f = ed.filings(["AAA", "BRK.B"], NOW - timedelta(days=100), NOW)
    assert f.prov.status == SourceStatus.PARTIAL and f.prov.extra["missing"] == ["AAA"]
    late = ed.filings(["AAA", "BRK.B"], NOW - timedelta(days=100), NOW + timedelta(days=1), budget_seconds=-1)
    assert late.prov.status == SourceStatus.UNAVAILABLE and late.prov.extra["missing"] == ["AAA", "BRK.B"] and late.data.empty


def test_off_without_a_contact_address(tmp_path, monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    f = EdgarFilings(str(tmp_path / "x.sqlite3")).filings(["AAA"], NOW - timedelta(days=5), NOW)
    assert f.prov.status == SourceStatus.UNAVAILABLE and f.data.empty


def _filings(rows):
    df = pd.DataFrame(rows, columns=["symbol", "form", "items", "accepted_at"]).assign(accession=range(len(rows)))
    df["accepted_at"] = pd.to_datetime(df["accepted_at"]).dt.tz_localize(ET).dt.tz_convert("UTC")
    return df


def _keys(symbol, d, prev):
    return pd.DataFrame([{"symbol": symbol, "date": d, "prev_session": prev,
                          "cutoff": datetime(d.year, d.month, d.day, 8, 25, tzinfo=ET).astimezone(UTC)}])


def test_inputs_use_only_what_was_public_at_the_cutoff():
    k = _keys("AAA", date(2026, 10, 30), date(2026, 10, 29))
    old = ("AAA", "8-K", "2.02", "2026-07-30 16:30")
    get = lambda rows, known={"AAA"}: filing_features(_filings(rows), k, known).iloc[0]
    assert get([old, ("AAA", "8-K", "2.02", "2026-10-29 16:30")])["earn_released_on"] == 1       # after the prior close
    assert get([old, ("AAA", "8-K", "2.02", "2026-10-29 15:30")])["earn_released_on"] == 0       # during the prior session
    late = get([old, ("AAA", "8-K", "2.02", "2026-10-30 08:24"), ("AAA", "424B5", "", "2026-10-30 09:00")])
    assert late["earn_released_on"] == 0 and late["earn_days_since"] == 92 and late["sec_offering_10d"] == 0   # not public yet
    assert late["_ts_sec"] <= k["cutoff"].iloc[0]
    assert get([old], known=set())[FILING_FEATURES].isna().all()                                 # not refreshed: blank, not zero
    foreign = get([("AAA", "20-F", "", "2026-03-01 08:00")])
    assert np.isnan(foreign["earn_released_on"]) and np.isnan(foreign["earn_days_next"]) and foreign["sec_8k_on"] == 0


def test_next_release_is_estimated_from_last_year_only():
    rel = [date(2025, 10, 30), date(2026, 1, 29), date(2026, 4, 30), date(2026, 7, 30)]
    assert expected_next(rel, date(2026, 10, 1)) == date(2026, 10, 29)
    assert expected_next(rel[-1:], date(2026, 10, 1)) is None               # no year of history, no guess
    assert expected_next(rel, date(2027, 6, 1)) is None                     # stopped reporting
    f = _filings([("AAA", "8-K", "2.02", f"{d} 16:30") for d in rel + [date(2026, 10, 30)]])
    df, s = estimate_accuracy(f)
    assert s["estimated"] == 1 and df["error_days"].iloc[-1] == 1           # each estimate uses earlier releases only
    note = filing_notes({"earn_released_on": 0, "earn_days_next": 2, "earn_days_since": 90, "sec_8k_on": 0, "sec_offering_10d": 0}, date(2026, 10, 27))
    assert len(note) == 1 and "Oct 29" in note[0] and "estimate" in note[0]
    assert filing_notes({c: np.nan for c in FILING_FEATURES}, date(2026, 10, 27)) == []


def test_tree_measurements_average_over_seeds(monkeypatch):
    from ior import attribution

    te = pd.DataFrame({"label": ["UP", "DOWN"], "date": [1, 2]})
    seeds = []

    class M:
        def __init__(self, seed):
            self.p = [0.2, 0.8][seed % 2]

        def predict_proba(self, x):
            return np.array([[self.p, 1 - self.p, 0.0]] * len(x))

    monkeypatch.setattr(attribution, "_fit_calibrated", lambda kind, tr, f, e, seed: seeds.append(seed) or M(seed))
    r = attribution.mean_daily_loss("tree", te, te, [], 1, 0, 4)
    assert seeds == [0, 1, 2, 3] and r[1] == pytest.approx(r[2]) == pytest.approx(-(np.log(0.2) + np.log(0.8)) / 2)
    attribution.mean_daily_loss("logistic", te, te, [], 1, 0, 4)
    assert len(seeds) == 5                                                  # logistic has no luck to average out
