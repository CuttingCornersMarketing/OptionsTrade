"""'Overflow' / order flow -- PROVISIONAL, DISABLED.

The intended rules have not been confirmed, and real order flow needs trade-level (time & sales with
aggressor side) or depth-of-book data. This module never infers order flow from OHLC bars: calling it
without a trades/depth frame raises StrategyUnavailable, and it stays disabled in config by default.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from .base import Strategy, StrategyDoc, StrategyUnavailable


class OrderFlow(Strategy):
    name = "order_flow"
    doc = StrategyDoc(
        name="Order flow (provisional name 'Overflow')",
        formula="TBD -- awaiting confirmed rules (e.g. cumulative delta, absorption, imbalance stacks).",
        timeframe="TBD; requires tick-level trades with aggressor flags or L2 depth.",
        trigger="TBD",
        invalidation="TBD",
        knowable="TBD -- would be the timestamp of the last trade/depth update used.",
    )

    def __init__(self, enabled: bool = False, **params):
        super().__init__(enabled, **params)

    def run(self, bars: pd.DataFrame, trades: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if not self.enabled:
            raise StrategyUnavailable("order_flow is disabled until its rules and data source are confirmed")
        if trades is None or not {"price", "size", "side", "ts"}.issubset(trades.columns):
            raise StrategyUnavailable("order_flow requires trade-level data with aggressor side; OHLC is not accepted")
        raise StrategyUnavailable("order_flow rules are not defined yet")
