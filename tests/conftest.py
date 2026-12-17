import warnings
from datetime import date

import pytest

from ior.config import load_settings
from ior.data.fixtures import SyntheticWorld

warnings.filterwarnings("ignore")

SMALL = dict(seed=3, n_symbols=60, start=date(2023, 1, 3), end=date(2024, 6, 28), options_from=date(2023, 6, 1))


@pytest.fixture(scope="session")
def world():
    return SyntheticWorld(**SMALL, outage_days={"news": {date(2024, 6, 12)}, "fx": {date(2024, 6, 13)}})


@pytest.fixture()
def cfg(tmp_path):
    return load_settings(overrides={
        "db_path": str(tmp_path / "t.sqlite3"), "report_dir": str(tmp_path / "reports"), "notify_channel": "none",
        "universe": {"top_n": 20, "min_avg_dollar_volume": 5_000_000.0},
        "backtest": {"train_sessions": 120, "validation_sessions": 40, "test_sessions": 20},
        "signals": {"min_validation_coverage": 0.01},
        "research": {"prior_session_bars": False, "horizon_study_enabled": False, "attribution_repeats": 1},
    })
