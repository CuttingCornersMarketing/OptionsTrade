> **SYNTHETIC DATA.** These results come from the fixture generator and only demonstrate that the backtest machinery works. They say nothing about real markets.

# Walk-forward backtest 2016-01-01 → 2025-12-31

## Stock-direction evaluation
Coverage: 2016-01-04 → 2025-12-31, **2514 sessions**, 125,700 symbol-days (top-N each day).

| Year | Sessions | Signals | Coverage (symbol-days) | Days with ≥1 signal | Directional accuracy | Wrong-way | Log loss | Brier |
|---|---|---|---|---|---|---|---|---|
| 2016 | 252 | 1682 | 13.3% | 87.7% | 61.8% | 10.3% | 1.04 | 0.63 |
| 2017 | 251 | 1097 | 8.7% | 61.0% | 64.2% | 10.9% | 1.05 | 0.64 |
| 2018 | 251 | 2273 | 18.1% | 94.0% | 66.2% | 9.4% | 1.02 | 0.61 |
| 2019 | 252 | 2296 | 18.2% | 94.4% | 67.8% | 8.6% | 1.01 | 0.61 |
| 2020 | 253 | 2688 | 21.2% | 97.6% | 67.4% | 9.7% | 1.01 | 0.61 |
| 2021 | 252 | 2272 | 18.0% | 97.6% | 66.5% | 9.2% | 1.02 | 0.62 |
| 2022 | 251 | 1312 | 10.5% | 86.9% | 68.9% | 8.5% | 1.03 | 0.62 |
| 2023 | 250 | 1977 | 15.8% | 92.0% | 67.5% | 9.3% | 1.02 | 0.61 |
| 2024 | 252 | 1343 | 10.7% | 87.7% | 66.3% | 10.3% | 1.04 | 0.63 |
| 2025 | 250 | 1105 | 8.8% | 80.4% | 69.6% | 9.6% | 1.03 | 0.62 |
| **All** | 2514 | 18045 | 14.4% | 87.9% | 66.6% | 9.5% | 1.03 | 0.62 |

Label base rates: DOWN 34.7%, RANGE 33.0%, UP 32.3%

### Baselines (same rows)
| Model | Signals | Directional accuracy | Wrong-way | Log loss |
|---|---|---|---|---|
| chosen_model | 18045 | 66.6% | 9.5% | 1.03 |
| simple_baseline_logistic | 19478 | 65.8% | 9.9% | 1.03 |
| class_prior_no_signal | 0 | — | — | 1.10 |
| gap_follow | 3262 | 30.2% | 42.2% | — |
| gap_fade | 3262 | 42.2% | 30.2% | — |
| momentum_1d | 42660 | 36.5% | 30.8% | — |

### By market regime
| Regime | Sessions | Signals | Directional accuracy |
|---|---|---|---|
| down-trend/high-vol | 683 | 5387 | 67.0% |
| down-trend/low-vol | 725 | 5167 | 67.5% |
| up-trend/high-vol | 523 | 3912 | 64.8% |
| up-trend/low-vol | 583 | 3579 | 66.9% |

### Calibration (predicted vs observed frequency)
| Class | Bin | n | Mean predicted | Observed |
|---|---|---|---|---|
| UP | 0.0-0.1 | 7737 | 0.065 | 0.083 |
| UP | 0.1-0.2 | 22727 | 0.155 | 0.174 |
| UP | 0.2-0.3 | 31056 | 0.251 | 0.256 |
| UP | 0.3-0.4 | 27436 | 0.348 | 0.345 |
| UP | 0.4-0.5 | 18612 | 0.446 | 0.435 |
| UP | 0.5-0.6 | 10276 | 0.545 | 0.522 |
| UP | 0.6-0.7 | 4828 | 0.644 | 0.611 |
| UP | 0.7-0.8 | 2146 | 0.742 | 0.702 |
| UP | 0.8-0.9 | 789 | 0.839 | 0.805 |
| UP | 0.9-1.0 | 93 | 0.925 | 0.892 |
| DOWN | 0.0-0.1 | 6014 | 0.065 | 0.094 |
| DOWN | 0.1-0.2 | 18438 | 0.156 | 0.178 |
| DOWN | 0.2-0.3 | 28499 | 0.252 | 0.256 |
| DOWN | 0.3-0.4 | 28353 | 0.349 | 0.342 |
| DOWN | 0.4-0.5 | 21337 | 0.446 | 0.434 |
| DOWN | 0.5-0.6 | 12870 | 0.544 | 0.521 |
| DOWN | 0.6-0.7 | 6296 | 0.643 | 0.618 |
| DOWN | 0.7-0.8 | 2855 | 0.741 | 0.730 |
| DOWN | 0.8-0.9 | 920 | 0.838 | 0.837 |
| DOWN | 0.9-1.0 | 118 | 0.927 | 0.915 |
| RANGE | 0.0-0.1 | 396 | 0.076 | 0.088 |
| RANGE | 0.1-0.2 | 3804 | 0.164 | 0.177 |
| RANGE | 0.2-0.3 | 22455 | 0.265 | 0.277 |
| RANGE | 0.3-0.4 | 97312 | 0.347 | 0.348 |
| RANGE | 0.4-0.5 | 1733 | 0.412 | 0.374 |

## What improved results (ablations, logistic model refit per fold)
| Variant | Signals | Directional accuracy | Wrong-way | Log loss |
|---|---|---|---|---|
| full_minus_ifvg | 19480 | 65.8% | 9.9% | 1.03 |
| full_minus_fvg | 19492 | 65.8% | 9.9% | 1.03 |
| full | 19478 | 65.8% | 9.9% | 1.03 |
| full_minus_tema | 19574 | 65.7% | 10.0% | 1.03 |
| full_minus_ict | 19519 | 65.7% | 9.9% | 1.03 |
| full_minus_ema_stack | 19568 | 65.6% | 10.0% | 1.03 |
| full_minus_fractals | 19501 | 65.7% | 10.0% | 1.03 |
| full_minus_news | 18831 | 65.5% | 10.1% | 1.03 |
| price_plus_fx | 19009 | 65.4% | 10.2% | 1.03 |
| full_minus_fx | 9215 | 62.1% | 12.3% | 1.06 |
| price_plus_news | 9900 | 61.5% | 12.7% | 1.06 |
| price_plus_all_strategies | 9670 | 60.9% | 13.0% | 1.06 |
| price_plus_fractals | 9792 | 60.6% | 13.1% | 1.06 |
| price_plus_ict | 9741 | 60.7% | 12.9% | 1.06 |
| price_plus_ema_stack | 9684 | 60.8% | 12.9% | 1.06 |
| price_plus_tema | 9528 | 61.1% | 12.9% | 1.06 |
| price_plus_fvg | 9820 | 60.4% | 13.1% | 1.06 |
| price_plus_ifvg | 9744 | 60.5% | 13.0% | 1.06 |
| price_only | 9660 | 60.7% | 12.9% | 1.06 |

## Options evaluation (separate from direction)
Quote source: `fixtures`. Coverage: 2020-01-02 → 2025-12-31, **1358 testable sessions**. only sessions where timestamped bid/ask quotes existed at entry are testable.
Fills: buy at ask + slippage, sell at bid - slippage, commissions per contract per side.

| Year | Trades | Net P&L | Expectancy/trade | Win rate | Max drawdown |
|---|---|---|---|---|---|
| 2020 | 612 | $586,482 | $958.30 | 77.8% | -0.9% |
| 2021 | 608 | $564,477 | $928.42 | 76.2% | -0.2% |
| 2022 | 345 | $284,517 | $824.69 | 75.1% | -0.1% |
| 2023 | 570 | $745,330 | $1,307.60 | 80.0% | -0.1% |
| 2024 | 417 | $448,151 | $1,074.70 | 74.1% | -0.2% |
| 2025 | 314 | $342,730 | $1,091.50 | 78.0% | -0.0% |
| **All** | 2866 | $2,971,688 | $1,036.88 | 77.0% | -0.9% |

Trades where the stock direction was right but the option lost money: 34.

Skipped-trade reasons: no entry quotes (7574), too wide / illiquid / not fresh (6159), max simultaneous positions reached (1098), risk budget or volume cap below one contract (324), negative after-cost estimate (24)

## Data gaps
News unavailable on 37 session(s); FX unavailable on 24 session(s). Policy: gaps are flagged (data_quality='degraded') and imputed neutrally; never filled with later data.

Files: prediction_log.csv, trade_ledger.csv, skipped_trades.csv, equity_curve.csv, summary.json. Runtime 20697.2s.
