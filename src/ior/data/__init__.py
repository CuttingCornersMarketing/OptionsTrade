"""Data-source factory."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

from ..config import Settings


def make_sources(cfg: Settings) -> Tuple[object, object]:
    if cfg.data_mode == "fixtures":
        from .fixtures import get_world

        w = get_world()
        return w, w
    if cfg.data_mode == "live":
        from .alpaca import AlpacaData
        from .edgar import EdgarFilings
        from .forex import TwelveDataFx

        md = AlpacaData(os.environ.get("ALPACA_STOCK_FEED", "iex"), os.environ.get("ALPACA_OPTIONS_FEED", "indicative"))
        md.sec = EdgarFilings(str(Path(cfg.db_path).parent / "sec_filings.sqlite3"))
        return md, TwelveDataFx()
    raise ValueError(f"unknown data_mode {cfg.data_mode!r}")
