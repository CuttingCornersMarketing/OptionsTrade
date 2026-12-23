# Research platform upgrade: assessment and plan

Research only. The platform never places, routes, modifies or cancels orders, and never needs trading permissions.
Every phase below keeps that guarantee (`src/ior/safety.py`; tests assert that no non-GET request is ever made,
except a POST to the notification server you configure).

## 1. Existing architecture (December 2026)

| Layer | What exists | Where |
|---|---|---|
| Data | Alpaca (assets, daily and 5-minute bars, option snapshots, Benzinga news), Twelve Data FX, CSV option-quote import, synthetic fixtures for tests. Provenance (source, feed, as-of, received-at, status) on every fetch | `data/`, `provenance.py` |
| Safety | GET-only HTTP client, blocked trading hosts and paths, audit log, secret redaction | `safety.py` |
| Universe | ~13,000 listed → ~6,100 optionable common → eligibility checks (price, dollar volume, bars current, premarket activity) → candidate pool of 150 → options liquidity check → top N by volatility score | `panel.py` |
| Features | Point-in-time panel with leakage assertion: momentum, volatility, gap/premarket, volume, earnings calendar, market context, FX, news, 6 strategy modules (ICT, FVG, IFVG, EMA stack, TEMA, fractals) | `features.py`, `strategies/` |
| Label | Same session, open → close, with VWAP-persistence rule: UP / DOWN / RANGE | `labels.py` |
| Model | Logistic baseline vs gradient-boosted trees, temperature calibration, thresholds tuned on a later validation window, tree kept only if it beats the baseline | `model.py` |
| Decision | CALL / PUT / NO TRADE from calibrated probabilities, then data-quality and liquidity vetoes | `pipeline.py` |
| Options | Contract matching (no 0DTE by default), debit spreads, optional credit spreads, IV vs expected-move check, fresh-quote requirement | `options.py` |
| Schedule | NYSE calendar, restartable idempotent jobs, duplicate-proof publication, weekly retrain, launchd auto-start | `scheduler.py`, `calendar.py` |
| Output | JSON / CSV / HTML report, read-only FastAPI viewer, ntfy push | `report.py`, `api.py`, `notify.py` |
| Backtest | Walk-forward on fixtures, structure comparison, opening-range study on real IEX bars | `backtest/`, `opening_range.py` |

## 2. Current model weaknesses (measured, not assumed)

* **Weak signal.** The 12 Dec model's validation log loss is 1.081 vs 1.099 for a uniform guess: barely better than
  chance. It is right 48% of the time when it signals, but it signals on only ~7.5% of name-days; the logistic baseline
  produced no signals at all. Most reports are all NO TRADE, which is the honest outcome at this level of evidence.
* **No forward record.** Predictions were logged (`prediction_log`) but never scored against what happened. There was
  no way to know live accuracy, calibration or whether any input helps.
* **No source accountability.** Every feature group enters the model with no test of whether it adds out-of-sample
  value. FX and strategy signals show up as top "drivers" in many reports with no evidence they help.
* **Newest model always wins.** The weekly retrain replaced the model automatically with no comparison against the
  current one.
* **Thin premarket data.** The free IEX feed leaves many names with no premarket prints, so only 18 to 27 names pass
  eligibility instead of 50. The free full-market feed fills most of the gap but did not forecast better (see "Full-market
  price feed vs IEX").
* **Options outcomes not measurable.** Free Alpaca data has no historical bid/ask quotes, so hypothetical long-option
  returns (entry at ask, exit at bid) cannot be scored yet.

## 3. Missing capabilities versus the requested 22 phases

Built in this round (see status table): permanent journal (12), outcome evaluation (13, underlying only), source
contribution measurement (your priority; parts of 2, 15, 16, 17), purged chronological validation with locked holdout
(17, part), champion/challenger with predeclared promotion rules and rollback (18), metrics with baselines and
intervals (19, part), candidate funnel record (1, part), outcome-evaluation and attribution jobs (20, part), Research
Lab page (21, part).

Not built yet, mostly because they need data this deployment does not have:

* Options flow, unusual activity, OI change history, IV rank/percentile history, historical bid/ask (5, 13 options
  side): need OPRA quotes (Alpaca Algo Trader Plus or a vendor such as Polygon/ThetaData).
* Short interest, institutional ownership, analyst revisions, transcripts, point-in-time fundamentals (6): need a
  fundamentals vendor.
* Social and search trend data (1, 3): need an authorised API.
* Global news NLP, knowledge graph, event studies on 5-minute to 5-day windows (3, 4): partly possible on Alpaca news
  plus SEC EDGAR (free); a company-relationship graph needs a licensed dataset.
* Multi-horizon models (9), regime engine (7), ensemble of component models (8), strategy lab with Optuna (15),
  feature drift monitoring (16): can be built on current data; next rounds.

## 4. Architecture of what was added

```
premarket report ──► journal.record()  ──► prediction_journal (append-only, SQLite triggers block UPDATE/DELETE)
                       │                    candidate_funnel   (every candidate, every stage, pass/reject + reason)
                       └ challenger shadow predictions (role=challenger, never published)
after the close ──► outcomes.evaluate() ──► prediction_outcomes (append-only; re-evaluation = new revision)
                                              missing data recorded as status=missing, never dropped
weekly retrain ──► labeled dataset cached (var/datasets) ──► attribution.run()
                       │   purged walk-forward folds, leave-one-source-out refits,
                       │   day-level block bootstrap, Holm correction ──► source_attribution_runs
                       └ challenger model (all sources) + pruned challenger (sources that showed no benefit removed)
                         ──► promotion.decide(): predeclared rules on a locked holdout ──► model_events
prospective check ─► per-prediction source contributions in the journal, scored against matured outcomes
viewer ──► /lab  Research Lab: journal, outcomes, metrics vs baselines, source contributions, models, data health
```

### Measured skill (2026-12-16 backtest, 630 out-of-sample days)

The tree model's log loss was 1.0685. Always forecasting the usual mix of up, down and range days scored 1.0668, and an
equal three-way guess 1.0986. The difference from the usual mix is -0.0017 (95% CI -0.0080 to +0.0045): **no measurable
skill**. Earlier comparisons used only the equal guess, which is too easy to beat because range days are common. No market
regime with enough days showed clear skill either.

### How the platform decides which sources deserve influence

1. **Sources, not single indicators.** Features are grouped into research sources (momentum, volatility, gap and
   premarket, volume, earnings calendar, market context, forex, news, and each strategy module). Correlated indicators
   are judged together, so a source can't look useful just by duplicating another.
2. **Out-of-sample only.** Purged walk-forward folds: train on earlier sessions, leave an embargo gap, test on later
   sessions. Preprocessing, medians and calibration are fitted inside each training fold.
3. **Leave-one-source-out.** For each fold the model is refitted without one source; the change in test log loss
   (a proper scoring rule, so a model can't win by abstaining) is that source's contribution.
4. **Uncertainty.** Contributions are averaged per test day and resampled with a moving-block bootstrap over days,
   giving a confidence interval. Holm's correction controls false discoveries across sources.
5. **Verdict and influence.** `helps` (interval above zero after correction), `hurts` (interval below zero),
   `no evidence`, or `not measurable` when a source has real data on fewer than
   252 days (a data gap, not a finding; Alpaca's free news, for example, starts on 2026-04-29).
   The influence weight shrinks toward zero as evidence weakens. Sources are measured on the same model type as the
   published model (`attribution_model="champion"`).
   Influence never edits the published model. It is applied by training challengers: one without the sources that hurt,
   a source-weighted ensemble in which a source with weight 0.3 is an input to 30% of the members, one with the candidate
   groups that passed alone, and one with every measurable candidate group. Each must pass
   the promotion rules, with wider confidence intervals when several challengers are compared at once.
6. **Prospective check.** Each journaled prediction stores how much each source pushed it toward up or down. As
   outcomes mature, the platform measures whether each source's pushes were right, on predictions made before the
   outcome was known. Backtest evidence and forward evidence are reported separately.
7. **Training history.** The weekly retrain reuses the saved labelled sessions and downloads only new ones. It rebuilds
   the last 3 saved sessions and compares them first; a mismatch, a change to settings, feature code or CSV inputs, or a
   last full download over 28 days old triggers a full rebuild. Sessions that have not closed are never labelled.
8. **History.** Every run is stored with its data window and configuration hash, so trends in a source's value are
   visible and identical experiments on identical data are not repeated.

## 5. Required APIs and subscriptions

| Capability | Provider | Status | Approx. cost |
|---|---|---|---|
| Stocks, bars, news, option snapshots (indicative) | Alpaca free | in use | $0 |
| FX | Twelve Data free | in use | $0 |
| SEC filings, earnings release times | SEC EDGAR | in use; contact address in `.env` (`SEC_USER_AGENT`) | $0 |
| Full-market SIP stock data, OPRA option quotes | Alpaca Algo Trader Plus | not purchased | ~$99/mo |
| Historical option quotes/trades, flow | Polygon Options or ThetaData | not purchased | ~$30–200/mo |
| Fundamentals, estimates, short interest | e.g. Financial Modeling Prep, Polygon | not purchased | ~$20–100/mo |
| LLM extraction for news (optional) | Claude API | not configured | usage-based; budget cap required |

Nothing is purchased or activated without your explicit approval.

## 6. Operating cost now

$0 per month for data. Electricity for an always-on Mac. Weekly retrain plus attribution: ~2 hours of GET requests
within free rate limits, a few minutes of CPU.

## 7. Implementation order

1. Journal, funnel record, outcome evaluation, metrics (done).
2. Source contribution measurement, purged validation, champion/challenger (done).
3. Research Lab page (done, first version).
4. Multi-horizon forecasts, candidate indicators and regime labels (done). SEC filings and earnings timing (done). Next: news event typing; feature drift monitoring; strategy lab with Optuna.
5. After a data subscription is approved: options outcome scoring with real bid/ask, IV rank, flow features.

## Measured results (2026-12-16)

Walk-forward tests on about 111,400 rows from 883 sessions (2023-05-11 to 2026-11-17; the locked holdout is excluded).
Tree-model figures for sources and candidates average five trainings. Gains are reductions in log loss.
Reproduce with `ior source-attribution` and `ior study all`.

* **Existing sources:** none passes the test for helping or hurting. Forex is closest (+0.0035, interval -0.0015 to +0.0083).
* **New inputs, group by group:** none of the 10 groups passes (8 indicator groups, earnings timing, SEC filings).
* **All new inputs together:** a small gain (+0.0021, interval +0.0009 to +0.0032, corrected p 0.011, positive in all 5 folds).
  The published horizon scores slightly below the usual mix without them, so this only brings it to about level. The question
  was also asked several times that day, which makes the p-value optimistic. The
  owner chose to let the combined set compete anyway: from 2026-12-19 the weekly retrain also registers one challenger with
  every measurable group (`combined_challenger`). It faces the same shadow, holdout and promotion rules as the others.
* **Horizons:** none shows skill at predicting direction. The tree model predicts move *size* better than the usual mix at
  15, 30 and 60 minutes and 5 sessions in every run; other horizons pass in some runs only. These are single trainings.
* **Earnings:** open-to-close moves were about 2.25 times as large, relative to recent volatility, right after a release
  (1,604 cases). Estimated next dates were exact in 46% of 7,198 past cases, within 3 days in 66% and within a week in 88%.

**Why five trainings.** The tree model stops training based on a random tenth of its rows. With one training per
measurement, "all new inputs together" was reported as helping, not helping, then helping again on the same day, and one
seed in five would have admitted a group the others rejected. An earlier version of this note blamed the first flip on a missing
EUR/USD history. That gap was real and is fixed, but training luck is the better explanation.

## Market direction on strong days (2026-12-21)

`ior study market` (`market_test.py`; rules committed in 06379ae before the first run). SPY open to close, 41 inputs known
by 8:00 a.m. ET, consolidated (SIP) history from 2016, which the free Alpaca plan serves once 15 minutes old. Walk-forward
forecasts for 1,545 sessions (2019-10-23 to 2025-12-17).

* **Verdict: fails.** Right on 54.7% of 201 strong days (interval 48.3% to 61.7%); always calling up is right on 54.9% of all
  days. 99.5% of the strong calls were "up", so the model mostly repeated the market's own drift.
* **Not evidence, but a lead:** the logistic model alone was right on 62.0% of 187 strong days (54.6% to 70.6%). It is one of six
  versions looked at, was not the declared test, and its interval still includes the 54.9% base rate.
* Sessions from 2025-12-18 on stay locked. Do not open them for the logistic model: a year holds about 35 strong days, too few
  to settle it, and it would use up the only untouched sample.
* The stock model's 61% on its most confident 2% (tree, all inputs) was a market effect too: 91% calls on 90 days, 52% per day on
  average, 0.02% better than the average stock.

## Full-market price feed vs IEX (2026-12-22)

`ior study feed` (`feed_test.py`; rules committed in 471749a before the first run). The same model recipe trained on the
free, 15-minute-delayed consolidated feed (`delayed_sip`) and on IEX, scored on the same 73,178 stock-days, 630 sessions,
2024-05-16 to 2026-11-19. The locked holdout stayed closed.

* **Verdict: do not switch.** Two of three rules failed. The server stays on IEX.

| | IEX (in use) | Full market | IEX model reading the full market |
|---|---|---|---|
| Rows with a premarket price | 4.4% | 85.8% (rule: at least 90%) | |
| Log loss | 1.0786 | 1.0798 | 1.0809 |
| Difference from IEX, 95% interval | | +0.0011 (-0.0042 to +0.0065; rule: below +0.0020) | +0.0023 (+0.0009 to +0.0038) |
| Calibration error | 0.008 | 0.019 (passes) | 0.006 |
| Direction right, strongest 10% | 54.2% (48.1% to 59.7%) | 54.0% (47.4% to 60.4%) | 53.3% (46.8% to 58.4%) |
| Always the commoner direction on those picks | 57.9% | 56.6% | 58.1% |

* The interval includes zero, so this does not show the full market is worse. It shows no gain, and cannot rule out a loss
  larger than the margin.
* Nearly twenty times more premarket prices did not improve the forecasts. Missing premarket data was not what held the model back.
* Changing the feed without retraining is reliably worse.
* The missing 14% is a property of the data, not a failed download. Of 60 missing rows checked against raw trades, 58 had
  only trades under 100 shares, which price bars leave out; one had no trades. It is mostly high-priced names, and older years
  (about 77% present in 2023, 96% in the second half of 2026).
* Reading those small trades directly would be a new data definition and needs its own rebuild and its own rules. The rules
  above were not changed after the result.

## Status by phase

| Phase | Status |
|---|---|
| 1 Discovery funnel | Existing 4-stage funnel; every candidate's stage and reason now recorded. Social, options-volume and short-interest screens need data |
| 2 Multi-timeframe TA | **Built and tested:** 33 more inputs in 8 groups (daily, weekly/monthly, previous session's 5- and 30-minute bars, strength vs SPY). Computed and recorded daily, but none passed the admission test, so no model uses them. Retested weekly |
| 3 News intelligence | Existing Alpaca news with dedupe and point-in-time handling. NLP/graph: not built |
| 4 Event studies | Not built |
| 5 Options intelligence | Contract matching and IV check, plus **twice-daily quote collection**: IV, skew, term structure, put/call ratios, implied move. IV rank appears after 60 collected days. Options flow needs paid data |
| 6 Fundamentals/macro | **Started:** earnings release times, estimated next dates, 8-Ks, offerings and insider filings from the SEC index. Shown as report notes; no model uses them. Financial statements, estimates and macro data: not built |
| 7 Regimes | **First version:** fixed-threshold SPY trend and volatility labels on every prediction, with skill per regime. Regime-specific models: not built |
| 8 Ensemble | Existing baseline-vs-tree selection. Component ensemble: not built |
| 9 Horizons | **Built:** 15, 30 and 60 minutes, next close, and 3, 5 and 10 sessions, each with its own model, journal rows and scoring. Research only, never published as CALL/PUT |
| 10 Decision engine | Existing, plus explicit horizon |
| 11 Ranking | Existing |
| 12 Journal | **Built** |
| 13 Outcomes | **Built.** Underlying, plus hypothetical reference calls and puts (ask in, bid out, after commissions) from collected indicative quotes. Past dates need paid data |
| 14 Mistake detection | **First version:** auditor separates data problems, model weakness and uncertainty, states the evidence and proposes experiments. It never edits code or models |
| 15 Strategy lab | Partial: source ablation with experiment history |
| 16 Continuous learning | Partial: weekly retrain with incremental data; source-weighted and pruned challengers. Feature drift monitoring: not built |
| 17 Validation | **Built:** chronological splits, embargo, locked holdout, block bootstrap, Holm correction |
| 18 Champion/challenger | **Built** with predeclared rules, shadow predictions and rollback |
| 19 Metrics | **Built (first version)**, with baselines, missing-outcome accounting and intervals |
| 20 Scheduler | Outcome evaluation daily after the close; attribution and promotion weekly |
| 21 Dashboard | **Research Lab page (first version)** |
| 22 Reliability | Existing; journal immutability added |
