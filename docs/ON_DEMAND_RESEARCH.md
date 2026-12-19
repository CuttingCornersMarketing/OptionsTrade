# On-demand research

Search for an instrument, run the published model on it, read an explained report, and let the outcome be scored
automatically. This document covers the design review requested before implementation (spec phase 17), then what was
built, the settings and the limits. Research only: nothing here can place, change or cancel an order.

## 1. Existing architecture (reviewed 2026-12-18)

* **Data adapters** (`ior/data`): Alpaca (US stock/ETF listings, daily and 5-minute bars, premarket, news, option
  chains with greeks, contract reference), Twelve Data (hourly forex), SEC EDGAR filing index. Every HTTP call goes
  through `safety.ReadOnlyHttp` (GET only to data hosts; trading paths refused).
* **Features** (`panel.build_panel`): point-in-time panel for one or more sessions. Inputs are per stock, plus market
  context from SPY and overnight forex. Nothing in the model inputs depends on other stocks' values, so one stock can
  be scored with the SPY/forex context alone and gets the same input values as in the full build. The volatility rank,
  which decides who is in the Top 50 and in the model's training population (the 150 most volatile eligible stocks
  each day), needs the whole universe.
* **Model** (`model.py`, `pipeline.ModelStore`): calibrated 3-class model (UP / DOWN / RANGE) with temperature
  scaling, probability and margin thresholds tuned on validation days, champion/challenger registry, rollback.
* **Report** (`pipeline.build_report`): ranks, predicts, applies data-quality and options vetoes, picks a reference
  contract, explains drivers, summarizes news, SEC notes.
* **Journal and outcomes** (`journal.py`, `outcomes.py`, `option_history.py`, `horizons.py`, `audit.py`): append-only
  predictions with inputs, scored after the close; reference option contracts priced from quotes collected in the
  session; error tags and recurring-problem audit.
* **Self-improvement** (`attribution.py`, `promotion.py`, weekly `retrain`): source ablation, candidate admission,
  challengers in shadow, holdout and shadow promotion rules.
* **Viewer** (`api.py`, `report.py`, `lab.py`): server-rendered HTML (no JavaScript build step) on port 8001.
* **Scheduler** (`scheduler.py`): one process, one job at a time.

## 2. Reused, not rebuilt

| Need | Reused component |
|---|---|
| Features for the searched stock | `build_panel`, restricted to the stock plus SPY/QQQ context |
| Prediction, thresholds, vetoes, contract choice, explanations | the report's row builder (`Pipeline._row`), shared by both paths |
| Other horizons | the 7 horizon models (`horizons.forecast`) |
| Challenger comparison | the same shadow forecasts, journaled for manual predictions too |
| Outcomes | `outcomes.evaluate`, `option_history.collect/evaluate`, `horizons.evaluate`, extended to manual predictions |
| News | Alpaca news, `news.dedupe/score_items` |
| SEC | `filing_notes` and the EDGAR index cache |

## 3. Missing data and what it would take

| Coverage asked for | Status with current subscriptions |
|---|---|
| US stocks, ETFs, ADRs on NASDAQ, NYSE, NYSE American, NYSE Arca, Cboe BZX | Covered by Alpaca (IEX feed for bars) |
| US options chains, greeks, IV | Covered (Alpaca indicative feed, delayed) |
| Index levels (S&P 500, Dow, Nasdaq-100, Russell 2000, VIX) | Not covered: searchable, shown with the ETF that tracks them |
| London Stock Exchange, FTSE 100/250, UK ETFs | Not covered by any configured provider; recognized and reported as unsupported |
| Forex pairs | Covered for price history (Twelve Data free plan, 8 requests a minute). No validated forecasting model |
| Analyst ratings, price targets, estimates, institutional ownership, social sentiment, economic calendar, central-bank data | Not covered |
| Options open-interest history, IV rank | Built up from the quotes this server collects (needs about 20 sessions per stock) |

## 4. API requirements and 5. operating costs

No new API, key or subscription. All calls use the existing free Alpaca, Twelve Data and SEC access. Monthly cost
is $0. Limits are set in `ondemand` settings (requests per hour and per day) to protect the free quotas.

## 6. Database (migration 0005)

* `instruments`: searchable catalog with stable ids (`US:<exchange>:<symbol>`, `FX:EURUSD`, `IDX:SPX`, `UK:LSE:<symbol>`).
* `research_requests`: queue with status and progress per stage (mutable).
* `research_reports`: finished reports (append-only).
* `manual_predictions`: links journal predictions to a request, origin and whether they count for learning (append-only).
* `watchlist`: instruments researched automatically each morning.

Manual predictions go into the existing `prediction_journal` with `kind='manual'`, so every Top 50 query (which
filters `kind='premarket'`) is unchanged.

## 7. Frontend

`/research` (search with suggestions), `/research/i/<id>` (instrument page, run button, live progress, report),
`/research/history` (search history and learning), `/research/compare`. Server-rendered like the rest of the viewer.

## 8. Backend

`instruments.py` (catalog, aliases, fuzzy search, market status), `ondemand.py` (queue, deduplication, diagnostic,
journal), `diagnostics.py` (technical, options, news and SEC sections), scheduler tick for the queue and the watchlist,
outcome evaluation extended to manual predictions, a promotion rule that also checks manual predictions.

## What was built (2026-12-18)

**Search.** `/research` and the search box on the Top 50 page. Matches ticker, company or fund name (partial or
misspelled), index name, currency pair (`EURUSD`, `eur/usd`), share-class spellings (`BRK-B`, `BRK/B`), and former tickers
(`QQQQ`→QQQ, `FB`→META, `ANTM`→ELV, `FISV`→FI, `SQ`→XYZ, `TOT`→TTE, `RDS.A/B`→SHEL; the list is in `instruments.ALIASES`).
Each result shows name, ticker, type, exchange, currency, country and market status. London listings (`VOD.L`, `LON:VOD`)
are recognized and marked not covered. The catalog (about 13,000 US listings plus indices and pairs) refreshes daily.

**Diagnostic.** "RUN FULL AI RESEARCH" queues a request; the scheduler runs it between scheduled jobs (never in the
15 minutes before the premarket build) and the page shows each of the 13 stages as it completes. Sections: summary
with price chart, prediction and probabilities, all timeframes, challenger forecasts, technicals on 5-minute to
monthly bars with timeframe agreement, options (term structure, skew, at-the-money greeks, breakevens, theta,
implied versus model move, IV rank once 20 sessions are collected, IV-crush warning near estimated earnings, calls and
puts judged separately), news by window (1 hour to 90 days) with links, tone and whether it came before or after the
last close, SEC filings with estimated next earnings and past earnings-day moves, market context, bullish and bearish
evidence (model inputs and context marked separately), catalysts, what would invalidate it, track record, data sources
and what is missing. Downloadable as JSON or HTML.

**Same model, same answer.** The forecast row is built by `Pipeline._row`, the same code as the Top 50, on features
from `build_panel` restricted to the stock plus SPY/QQQ. Checked on live data for three of the 2026-12-18 Top 50
names: probabilities, signal and model version identical to the published report.

**Timing.** At or after the scheduled 8:25 a.m. ET cutoff the model uses exactly that snapshot. Up to 60 minutes
earlier it uses an early snapshot (flagged). Earlier than that, the report contains everything except the forecast
and says when it becomes available; watchlist names are researched automatically right after the morning report.

**What gets a forecast.** US common stocks with listed options that pass the same checks as the Top 50 (price,
liquidity, history, options liquidity). A stock outside the 150 most volatile names the model learned from that day
gets its probabilities shown but any CALL or PUT is overruled to NO TRADE. ETFs, ADRs, indices and currencies get
INSUFFICIENT VALIDATED DATA for the forecast and the rest of the research.

**Learning.** Forecasts go into `prediction_journal` with `kind='manual'` (challenger and horizon forecasts too) and
`manual_predictions` records origin and whether the forecast counts. Counted: the first request before the open per
stock and session, not already in that day's Top 50. Not counted: repeats, cached answers, requests after the open.
Outcomes are scored automatically after the close (same label rule; reference calls and puts priced from collected
quotes for counted names). `/research/history` shows the results. In the weekly promotion, matured manual forecasts
(100 or more) can block a challenger that is clearly worse on them; they can never cause a promotion. They are not added
as training rows: they are few, chosen by a person, and overlap the Top 50 population.

## Settings (`ondemand` in the config file)

| Setting | Default | Meaning |
|---|---|---|
| enabled | true | switch the feature off entirely |
| max_requests_per_hour / max_requests_per_day | 30 / 150 | new diagnostics allowed; cached answers do not count |
| cache_minutes | 30 | a repeat search inside this time returns the stored report |
| early_snapshot_minutes | 60 | how long before the 8:25 cutoff a forecast may be made |
| quiet_minutes_before_cutoff | 15 | no research starts this close to the premarket build |
| news_lookback_days | 90 | news window |
| intraday_lookback_days | 10 | 5-minute bars for the multi-timeframe view |
| fx_history_days | 120 | currency history |
| iv_history_min_sessions | 20 | sessions of collected quotes before IV rank is shown |
| min_manual_for_promotion / manual_max_logloss_increase | 100 / 0.02 | when manual results can block a promotion |
| monthly_budget_usd | 0 | no paid source is used |

Forex downloads are shared between research requests (`ondemand.CachedFx`), so research does not use up the Twelve
Data allowance the morning report needs.

## Not built, or needs more data

* London Stock Exchange, FTSE indices, index levels, 1-minute bars: no configured source.
* Analyst ratings and targets, estimates, institutional ownership, social sentiment, competitor and supplier news,
  economic calendar, central-bank and bond data, financial statement figures: no configured source.
* Probability of a positive call or put return for a given stock: no validated model yet; the report shows the base
  rate of the reference contracts instead (INSUFFICIENT VALIDATED DATA until 30 are evaluated).
* Forecasts for currencies, ETFs, indices and international stocks: would each need their own trained and validated model.
* Next 30 calendar days horizon: not trained.
* A language-model summary: not added (would need an API key and paid usage); the summary is written from the model's
  own numbers.
* SHAP values: the report uses the model's existing per-group attribution (change in P(up) − P(down) per input group).

## Move size against option prices (2026-12-19)

`implied_test.py` asks whether the horizon models' move-size forecasts beat what option prices already expect. For each
matured Top 50 horizon forecast with option data collected that session, the model's chance of a big move
(P(up) + P(down)) is compared with the chance implied by 30-day IV under a normal distribution, using the same
threshold the horizon labels use (0.4 × 20-day volatility, scaled to the horizon). The verdict, fixed in advance, is on
the 5-session horizon: daily Brier score difference, block bootstrap over days, 95% interval above zero (model better)
or below (options better). Log loss and AUC are reported too. No verdict before 20 sessions and 300 matured forecasts
(`research.implied_test_min_sessions`, `implied_test_min_rows`). Option prices for past dates cannot be downloaded, so the
test uses only quotes this server collects (since 2026-12-16); the IV snapshot is taken 15 minutes after the open, which
slightly favours the options. Runs with the weekly retrain, `ior study implied`, and the Lab ("Move vs options").
