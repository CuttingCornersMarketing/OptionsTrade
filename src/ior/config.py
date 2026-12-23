"""Configuration: defaults in code, overridden by a JSON file, secrets from the environment only."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class UniverseConfig:
    min_history_sessions: int = 60
    min_price: float = 5.0
    min_avg_dollar_volume: float = 20_000_000.0
    # The same floor when volume comes from every exchange instead of one (feeds sip and delayed_sip). Set so that about
    # as many names are eligible as with $20M of IEX volume (311 vs 327 a day over the year to 2026-12-21).
    min_avg_dollar_volume_full_market: float = 400_000_000.0
    min_option_open_interest: int = 1_000          # summed over near-the-money contracts
    max_option_spread_pct: float = 0.15            # median near-the-money spread / mid
    top_n: int = 50
    candidate_pool: int = 150   # per session: top names by volatility score that get premarket/news/options fetches
    # Volatility score = weighted average of cross-sectional percentiles of these components.
    score_components: Dict[str, float] = field(
        default_factory=lambda: {"rv20": 0.5, "atr14_pct": 0.5}
    )
    large_cap_min_market_cap: float = 10_000_000_000.0


@dataclass
class LabelConfig:
    bar_minutes: int = 5
    min_abs_return: float = 0.006          # open-to-close
    min_vwap_side_fraction: float = 0.65   # fraction of completed 5m closes on the predicted side of VWAP


@dataclass
class SignalConfig:
    # Defaults; the validated values from walk-forward tuning are stored with each model version.
    min_prob: float = 0.45
    min_margin: float = 0.10
    threshold_grid: List[float] = field(default_factory=lambda: [0.40, 0.45, 0.50, 0.55, 0.60])
    margin_grid: List[float] = field(default_factory=lambda: [0.05, 0.10, 0.15, 0.20])
    min_validation_coverage: float = 0.03   # tuned threshold must signal on >= 3% of symbol-days


@dataclass
class StrategyToggle:
    enabled: bool = True
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategiesConfig:
    ict: StrategyToggle = field(default_factory=lambda: StrategyToggle(True, {"lookback": 10, "displacement_atr": 1.2}))
    order_flow: StrategyToggle = field(default_factory=lambda: StrategyToggle(False, {}))
    fvg: StrategyToggle = field(default_factory=lambda: StrategyToggle(True, {"max_age": 20}))
    ifvg: StrategyToggle = field(default_factory=lambda: StrategyToggle(True, {"max_age": 20}))
    ema_stack: StrategyToggle = field(default_factory=lambda: StrategyToggle(True, {"fast": 8, "medium": 21, "slow": 55}))
    tema: StrategyToggle = field(default_factory=lambda: StrategyToggle(True, {"period": 20}))
    fractals: StrategyToggle = field(default_factory=lambda: StrategyToggle(True, {}))
    timeframe: str = "1D"   # strategies run on completed daily bars (knowable before the premarket cutoff)


@dataclass
class OptionsConfig:
    min_dte: int = 1                 # 0DTE excluded by default
    max_dte: int = 14
    long_delta_target: float = 0.50
    short_delta_target: float = 0.25
    # Credit spreads, each with its own switch. OFF by default in live reports until a backtest on real
    # historical option quotes supports them; compare-structures always tests them.
    bear_call_spread_enabled: bool = False   # sell OTM call + buy further-OTM call, offered on PUT forecasts
    bull_put_spread_enabled: bool = False    # sell OTM put + buy further-OTM put, offered on CALL forecasts
    credit_short_delta: float = 0.30      # |delta| of the option sold
    credit_long_delta: float = 0.15       # |delta| of the further-OTM option bought (caps the loss)
    allowed_structures: Optional[List[str]] = None   # None = all; e.g. ["bear_call_credit_spread"] for a comparison run
    # Implied vs expected move check (tie-breaker between long option and debit vertical). The at-the-money
    # IV of the chosen expiration is turned into a typical one-session move and compared with the stock's own
    # expected move. Rich (ratio >= iv_rich_ratio): prefer the debit vertical; cheap (<= iv_cheap_ratio):
    # prefer the long option; only when the preferred structure's quality is within iv_tiebreak_band of the best.
    iv_tiebreak_enabled: bool = True
    iv_rich_ratio: float = 1.25
    iv_cheap_ratio: float = 0.80
    iv_tiebreak_band: float = 0.25       # relative: preferred quality >= best quality - band * |best quality|
    max_spread_pct: float = 0.10
    min_volume: int = 50
    min_open_interest: int = 250
    max_quote_age_seconds: int = 120     # "fresh" for an actionable candidate
    commission_per_contract: float = 0.65
    slippage_per_contract: float = 0.01  # $ per share, applied against us on each leg
    entry_minutes_after_open: int = 15
    exit_minutes_before_close: int = 15
    iv_shock_points: Dict[str, float] = field(
        default_factory=lambda: {"adverse": -0.03, "modest": -0.01, "favorable": 0.0}
    )


@dataclass
class OptionHistoryConfig:
    """Live collection of option quotes and the fixed rule for the reference contracts that are scored."""
    enabled: bool = True
    entry_window_minutes: int = 30          # entry reading: from options.entry_minutes_after_open, for this long
    target_dte: int = 7
    min_dte: int = 1
    max_dte: int = 14
    delta_groups: List[float] = field(default_factory=lambda: [0.50, 0.30])
    max_delta_gap: float = 0.12
    max_spread_pct: float = 0.25
    iv_rank_min_days: int = 60


@dataclass
class OpeningRangeConfig:
    """Opening-range (first N minutes) check used in the post-open update. Report-only by default: it shows
    what each rule reads but changes no signal until `mode` names a rule and `veto_on_conflict` is true,
    which should only happen after `ior opening-range-study` on real bars supports that rule."""
    enabled: bool = True
    minutes: int = 10                     # opening range = 9:30 to 9:40 ET
    mode: str = "report_only"             # report_only | breakout_fvg | breakout_close | fade_break | sweep_reversal
    veto_on_conflict: bool = False        # with a rule mode: forecast opposite to the rule's direction -> NO TRADE
    fvg_window_bars: int = 3              # bullish/bearish FVG must complete within this many bars after the break
    latest_entry_minutes_after_open: int = 90   # readings after 11:00 ET are ignored
    cost_bps: float = 2.0                 # study only: round-trip cost charged on the underlying return


@dataclass
class ScheduleConfig:
    timezone: str = "America/New_York"
    display_timezone_2: str = "America/Chicago"
    publish_minutes_before_open: int = 60
    post_close_delay_minutes: int = 30
    refresh_interval_minutes: int = 120
    post_open_update: bool = True
    post_open_update_minutes_after_open: int = 20
    premarket_freshness_minutes: int = 30
    # Weekly retrain while the market is closed. Due on/after retrain_weekday (5 = Saturday) at retrain_hour_et
    # through the weekend, unless a model already validated through the last session exists. A failed retrain
    # keeps the previous model; reports warn when the model in use is older than stale_model_warn_days.
    retrain_enabled: bool = True
    retrain_weekday: int = 5
    retrain_hour_et: int = 9
    retrain_min_hours_before_cutoff: int = 8   # never start a retrain that could still run at the next build
    stale_model_warn_days: int = 14


@dataclass
class BacktestConfig:
    start: str = "2016-01-01"
    end: str = "2025-12-31"
    warmup_start: str = "2013-01-01"
    train_sessions: int = 756       # ~3 years
    validation_sessions: int = 126  # ~6 months
    test_sessions: int = 63         # ~3 months
    embargo_sessions: int = 1
    capital: float = 100_000.0
    risk_per_trade_pct: float = 0.01
    max_positions: int = 5
    max_quote_age_seconds: int = 300
    compound: bool = False                 # size from starting capital (True: from current equity)
    max_contracts_per_trade: int = 20
    max_volume_fraction: float = 0.05      # never trade more than 5% of a leg's reported volume


@dataclass
class ResearchConfig:
    """Journal, outcome evaluation, source attribution and champion/challenger rules. The promotion rules are
    declared here, before any challenger is evaluated, and every decision records the values it used."""
    journal_enabled: bool = True
    horizon: str = "session_open_to_close"     # the label horizon the current model predicts
    evaluate_outcomes: bool = True
    outcome_delay_minutes_after_close: int = 45
    # Locked holdout: the last N sessions of each training window are never used to fit, calibrate or tune.
    holdout_sessions: int = 20
    # Source attribution (leave-one-source-out on purged walk-forward folds)
    attribution_enabled: bool = True
    attribution_model: str = "champion"        # champion (same type as the published model) | logistic | tree
    attribution_folds: int = 5
    attribution_min_train_sessions: int = 252
    attribution_bootstrap: int = 2000
    attribution_block_days: int = 5
    attribution_alpha: float = 0.05
    attribution_repeats: int = 5               # trainings averaged per tree measurement, so seed luck cannot decide a verdict
    prune_no_evidence: bool = False            # pruned challenger drops only sources that hurt, unless True
    weighted_challenger: bool = True           # also train a challenger that applies the influence weights
    weighted_members: int = 10                 # ensemble size; weights are applied in steps of 1/members
    weighted_floor: float = 0.1                # weakest weight for a source that has not been shown to hurt
    # Training history reuse: the weekly retrain downloads only new sessions, after checking that rebuilt sessions
    # still match the saved ones. Any mismatch, settings change or old file means a full rebuild.
    reuse_dataset: bool = True
    dataset_full_refresh_days: int = 28
    dataset_overlap_sessions: int = 3
    # Candidate indicators (technical.py) are measured each week and enter a challenger only if they help.
    prior_session_bars: bool = True            # also read the previous session's 5-minute bars for the ranked names
    admission_enabled: bool = True
    combined_challenger: bool = True           # also shadow one model that gets every measurable candidate at once
    sec_budget_seconds: float = 40.0           # longest the live report waits for SEC filings
    # Other forecast horizons: recorded and scored, never published as CALL or PUT.
    horizons_enabled: bool = True
    horizon_study_enabled: bool = True
    implied_test_min_sessions: int = 20        # move-size forecast vs option prices: no verdict before this many sessions
    implied_test_min_rows: int = 300           # ... and this many matured 5-session forecasts with option data
    # Champion / challenger promotion
    challengers_enabled: bool = True
    require_shadow_sessions: int = 3           # matured shadow predictions (sessions) before a challenger can win
    min_holdout_days: int = 15
    min_holdout_rows: int = 1000
    promotion_margin: float = 0.0              # challenger must beat the champion's holdout log loss with CI < -margin
    noninferiority_margin: float = 0.002       # stale champion: promote if challenger is not worse by more than this
    max_champion_age_days: int = 28
    max_ece_increase: float = 0.02             # calibration must not get worse by more than this
    min_coverage_ratio: float = 0.5            # a challenger may not win by signalling far less often
    shadow_max_logloss_increase: float = 0.01  # challenger's prospective shadow log loss vs champion's, same names
    auto_rollback: bool = True
    rollback_min_sessions: int = 10
    rollback_margin: float = 0.02              # roll back if prospective log loss exceeds uniform ln(3) by this


@dataclass
class OnDemandConfig:
    """Manual research requests (ondemand.py). All providers in use are free; the limits protect their quotas."""
    enabled: bool = True
    max_requests_per_hour: int = 30            # new diagnostics (cached answers do not count)
    max_requests_per_day: int = 150
    cache_minutes: int = 30                    # a repeat search within this time returns the stored report
    early_snapshot_minutes: int = 60           # earliest model run before the scheduled data cutoff
    quiet_minutes_before_cutoff: int = 15      # no research jobs start this close to the premarket build
    news_lookback_days: int = 90
    intraday_lookback_days: int = 10           # 5-minute bars used for the multi-timeframe view
    fx_history_days: int = 120
    iv_history_min_sessions: int = 20          # IV rank/percentile need this many collected sessions
    min_manual_for_promotion: int = 100        # matured manual predictions before they can block a promotion
    manual_max_logloss_increase: float = 0.02
    monthly_budget_usd: float = 0.0            # no paid source is used; anything that would cost money stays off


@dataclass
class Settings:
    data_mode: str = "fixtures"
    db_path: str = "./var/ior.sqlite3"
    report_dir: str = "./var/reports"
    model_kind: str = "auto"   # auto | logistic | tree
    fx_pairs: List[str] = field(default_factory=lambda: ["EUR/USD", "USD/JPY", "GBP/USD", "USD/CAD"])
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    signals: SignalConfig = field(default_factory=SignalConfig)
    strategies: StrategiesConfig = field(default_factory=StrategiesConfig)
    options: OptionsConfig = field(default_factory=OptionsConfig)
    option_history: OptionHistoryConfig = field(default_factory=OptionHistoryConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    opening_range: OpeningRangeConfig = field(default_factory=OpeningRangeConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    ondemand: OnDemandConfig = field(default_factory=OnDemandConfig)
    notify_channel: str = "stdout"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge(obj: Any, overrides: Dict[str, Any]) -> Any:
    for f in fields(obj):
        if f.name not in overrides:
            continue
        cur = getattr(obj, f.name)
        val = overrides[f.name]
        if is_dataclass(cur) and isinstance(val, dict):
            _merge(cur, val)
        else:
            setattr(obj, f.name, val)
    return obj


def load_settings(config_file: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Settings:
    s = Settings()
    path = config_file or os.environ.get("IOR_CONFIG_FILE")
    if path and Path(path).exists():
        _merge(s, json.loads(Path(path).read_text()))
    env_map = {
        "IOR_DATA_MODE": "data_mode",
        "IOR_DB_PATH": "db_path",
        "IOR_REPORT_DIR": "report_dir",
        "IOR_NOTIFY_CHANNEL": "notify_channel",
    }
    for env, attr in env_map.items():
        if os.environ.get(env):
            setattr(s, attr, os.environ[env])
    if s.data_mode == "live" and os.environ.get("ALPACA_STOCK_FEED", "").strip().lower() in ("sip", "delayed_sip"):
        s.universe.min_avg_dollar_volume = s.universe.min_avg_dollar_volume_full_market
    if overrides:
        _merge(s, overrides)
    return s


class Secret(str):
    """A string that never prints its value (repr/str/format are masked)."""

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return "Secret(****)"

    def __str__(self) -> str:
        return "****"

    def __format__(self, spec: str) -> str:
        return "****"

    def reveal(self) -> str:
        return str.__str__(self)


def secret(name: str) -> Optional[Secret]:
    v = os.environ.get(name)
    return Secret(v) if v else None
