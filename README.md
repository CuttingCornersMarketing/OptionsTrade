# Overnight intraday options research server

Researches U.S. stocks and forex overnight, ranks the most volatile eligible optionable stocks, and publishes a
**CALL / PUT / NO TRADE** watchlist 60 minutes before the regular open (normally **8:30 a.m. ET / 7:30 a.m. CT**).
Every row explains its signal. You review the report and enter any trades yourself.

**Research only.** There is no order submission, modification, cancellation or execution code. The only HTTP client
(`src/ior/safety.py`) issues GET requests to market-data hosts; it refuses broker hosts, any `orders`, `positions`
or `account` path, and every non-GET request except a POST to the notification webhook or ntfy server you configure. Tests enforce
this (`tests/test_jobs_outages_safety.py`).

## Quick start (offline, no API keys)

```bash
cd ~/intraday-options-research
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/ior demo --out ./sample          # ~3 min: trains a model, writes the premarket + post-open reports
.venv/bin/python -m pytest -q              # 44 tests, ~2 min
IOR_DB_PATH=./sample/demo.sqlite3 .venv/bin/ior serve   # http://127.0.0.1:8000
```

The demo uses a **synthetic** market (`src/ior/data/fixtures.py`): made-up tickers, prices, news and option
quotes. It exercises every data contract (timestamps, feeds, outages, delistings, syndicated news, article
updates, partial option-quote coverage). Results on it mean nothing about real markets.

Sample output: [`sample/sample_report_premarket.csv`](sample/sample_report_premarket.csv) (50 rows),
`.json` and `.html`, plus `sample_report_post_open.csv`.

## Live setup

1. `cp .env.example .env` and fill in Alpaca **market-data** keys and a Twelve Data key. Secrets are read from
   the environment only, are never written to reports, and are redacted from logs.
2. Optional CSVs in `data/` (earnings, macro calendar, index membership, fundamentals) — see `data/README.md`.
3. `IOR_DATA_MODE=live .venv/bin/ior migrate`
4. `IOR_DATA_MODE=live .venv/bin/ior plan` shows tonight's jobs in ET and CT.
5. Run the scheduler and API as two long-lived processes (launchd/systemd/supervisor):
   `IOR_DATA_MODE=live .venv/bin/ior scheduler` and `.venv/bin/ior serve --host 0.0.0.0`.

Feeds: `ALPACA_STOCK_FEED=sip` and `ALPACA_OPTIONS_FEED=opra` need a paid Alpaca plan. With the free `iex` /
`indicative` feeds, quotes are labelled `indicative` and are never treated as actionable. `delayed_sip` reads prices from
every exchange on the free plan, at least 16 minutes late (premarket prices stop 20 minutes before the data cutoff). It was
tested against `iex` on 2026-12-22 and did not pass, so `iex` stays in use: see `docs/UPGRADE_PLAN.md`. Never change the
feed without retraining; the old model reading the new feed was measurably worse.

## Commands

| Command | What it does |
|---|---|
| `ior plan` | job schedule for the next session |
| `ior train --session-date D` | train + validate a model on data strictly before `D` |
| `ior premarket --session-date D [--now ISO]` | build and publish the premarket report (once per session) |
| `ior post-open --session-date D` | re-check option liquidity/pricing with fresh quotes; forecast stays frozen |
| `ior scheduler` | overnight loop: ingest → refresh (also through weekends) → publish at open − 60 min → post-open |
| `ior serve` | read-only FastAPI: `/`, `/reports/latest`, `/reports/{date}`, `/reports/{date}/export.csv|json`, `/health` |
| `ior backtest --start --end --out [--quotes imported] [--no-ablations]` | walk-forward backtest |
| `ior import-option-quotes FILE --source NAME` | load a provider's historical option quotes for contract-level backtests |

API filters: `?sort=volatility|confidence|setup_quality`, `&signal=CALL`, `&index=SP500`, `&large_cap=true`.

## How it works

**Calendar** (`calendar.py`): NYSE holidays, 1 p.m. early closes, one-off closures, all in `America/New_York`;
publication = scheduled open − 60 min, so DST and early-close days are handled. Data cutoff = publication − 5 min.

**Universe** (`panel.py: screen_and_rank`): identical rules for every company — common stock, listed options, ≥60
sessions of history, price ≥ $5, 20-day average dollar volume ≥ $20M, current bars, near-the-money option OI and
spread limits. Nasdaq and S&P 500 names are flagged (`index_tags`, `large_cap`), not treated differently.
Volatility score = weighted mean of cross-sectional percentiles of 20-session realized vol and 14-session ATR %
(configurable in `config/default.json`). Premarket gap is shown separately.

**Target** (`labels.py`): UP if open→close ≥ +0.6% **and** ≥ 65% of completed 5-minute closes are above session
VWAP; DOWN mirrored; else RANGE. The gap is excluded (reference is the open), so a gap up that sells off can be DOWN.
Labels use same-day bars and are used only for training/evaluation.

**Features** (`features.py`, `panel.py`): every row records the timestamp of each input family and
`assert_no_leakage` rejects anything after the cutoff. Daily bars < D, premarket bars ending ≤ 08:25, FX bars ≤
cutoff, news *received* ≤ cutoff (later article edits ignored; snapshots stored), scheduled calendars.

**Model** (`model.py`): multinomial logistic baseline and gradient-boosted trees, temperature-calibrated on a later
validation window; the tree is kept only if it beats the baseline's validation log loss. CALL when
P(up) ≥ threshold and P(up) − P(down) ≥ margin (both tuned on validation, stored with the model version); PUT
mirrored; NO TRADE for weak/conflicting signals, stale data or insufficient liquidity. Supporting/opposing drivers
come from a model-agnostic attribution. Volatility rank and directional confidence are separate fields.

**Strategies** (`strategies/`): each module documents formula, timeframe, trigger, invalidation and earliest
knowable time (also embedded in each report under `strategy_docs`): ICT sweep → displacement → MSS, FVG
(formation/retest/fill/invalidation), inverse FVG, EMA stack (alignment + crossings), TEMA, Williams fractals
(usable only after two more bars close). **Order flow ("Overflow") is disabled** and refuses OHLC input until its
rules and trade/depth data are confirmed. Signals reacting to the same price move are grouped into overlap
clusters, and the report shows `independent_evidence`, so confluence is not double-counted.

**News** (`news.py`): dedupes syndicated copies (keeps the original source and link, lists copies), scores recency,
relevance, novelty and direction, and splits stories into supporting/contradicting/scheduled. "no material news
found" and "news feed unavailable" are different statuses.

**Options** (`options.py`): for a CALL/PUT, evaluates the long option and the debit vertical in the configured DTE
band (0DTE excluded), with spread/volume/OI filters, conservative fills (ask + slippage in, bid − slippage out),
commissions, max loss, and same-day P&L under adverse/flat/modest/favorable moves with IV shocks (Black-Scholes
**estimates**, labelled as such; expiration break-even shown separately). At 8:30 quotes are previous-session
references, so a passing structure is `PROVISIONAL`; only fresh real-time quotes make it actionable (post-open report).
Optional credit spreads (bear call on PUT forecasts, bull put on CALL forecasts; sell the ~0.30-delta OTM
option, buy the ~0.15-delta option further out; max loss = width − credit + fees) are **off by default**,
each with its own switch in `config/default.json`: `options.bear_call_spread_enabled` and
`options.bull_put_spread_enabled`. Turn them on only after `ior compare-structures` on real imported quotes
shows they add value after costs; that command always tests them against the debit-only default on the same
frozen forecasts.
**Opening-range check (post-open update)** (`opening_range.*`, `src/ior/opening_range.py`): the post-open
report also marks the 9:30-9:40 ET high/low and reads the first 5-minute bar that trades outside it: a close
beyond = break, a wick beyond that closes back inside = sweep. Four competing rules read that event:
`breakout_fvg` (break, then a same-direction fair value gap within 3 bars), `breakout_close`, `fade_break`
(against the break) and `sweep_reversal` (against the swept side). Only bars closed by the report time are used.
Default `mode: "report_only"`: each row shows which rules agree or conflict with the frozen forecast and no
signal changes. Set `mode` to one rule and `veto_on_conflict: true` to turn a conflict into NO TRADE, only after
`ior opening-range-study --start ... --end ...` on real bars shows that rule works after costs (direction on
the underlying; by rule, exit, entry time and year; outputs in `var/opening_range_study/`). Each rule is
tested with three exits: `hold` (to 3:45), `stop_2r` (stop beyond the setup bar: the break/sweep bar, or the
FVG's first candle; target = 2x risk) and `stop_level` (same stop, target = previous session's high/low).
Stops and targets are checked on 5-minute bars; a bar touching both counts as a stop, a gap through the stop
fills at the open, and anything still open is closed at 3:45. The
default post-open time (9:50) sees only two bars after the range; the study's entry-time table shows whether a
later update would be worth more.

**Implied vs expected move check** (`options.iv_tiebreak_enabled`, on by default): the at-the-money IV of the
chosen expiration is converted to a typical one-session move (IV / √252 × 0.75) and divided by the stock's
expected move (same scaling of 20-day realized vol). Ratio ≥ `iv_rich_ratio` (1.25) = options look rich → the
debit vertical is preferred over the long option; ≤ `iv_cheap_ratio` (0.80) = cheap → the long option is
preferred. It only switches when the preferred structure is liquid, has a positive estimate and its quality is
within `iv_tiebreak_band` (25%) of the best; it never chooses or rejects credit spreads. The ratio, regime and any
switch appear in the report reason, the `iv_ratio` / `iv_regime` / `iv_tiebreak` CSV columns and the backtest
ledger. The nearest expiration is ≥ 1 day out, so its IV also prices overnight gaps and events (earnings): a high
ratio before an event is expected, not an edge. The direction and contract checks are separate: `direction_signal` can be PUT while `signal` is NO TRADE because no
structure passed.

**Auto-start (macOS launchd)**: `~/Library/LaunchAgents/com.ior.scheduler.plist` runs
`caffeinate -i -s .venv/bin/ior scheduler` (keeps the Mac awake while it runs) and `com.ior.viewer.plist` runs
`ior serve --port 8001`. Both start at login and restart within a minute if they exit. Logs: `var/scheduler.log`,
`var/viewer.log`. Status: `launchctl print gui/$(id -u)/com.ior.scheduler`. Stop until next login:
`launchctl bootout gui/$(id -u)/com.ior.scheduler` (same for `com.ior.viewer`). Start again:
`launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.ior.scheduler.plist`. Remove for good: boot out,
then delete the plist. After changing code or `config/default.json`, restart the scheduler with
`launchctl kickstart -k gui/$(id -u)/com.ior.scheduler`. The lid must stay open (a MacBook sleeps on lid close).

**Weekly retrain**: the scheduler retrains the model while the market is closed (`schedule.retrain_*`;
default Saturday 9:00 ET onward, through Sunday) when no model is validated through the last completed
session. It never starts within 8 hours of the next 8:25 cutoff, retries at most 3 times an hour apart, and
on failure keeps the previous model. Each report records `model_validated_through` and warns when the model
is more than 14 days old (`schedule.stale_model_warn_days`). Run one by hand with `ior train`.

**Reliability**: jobs are idempotent and resumable (`jobs` table with checkpoints); publication is unique per
(session, kind); a late start publishes immediately with the real time and `late_publication: true`; if critical
data is missing the report is marked **INCOMPLETE** with no rows — yesterday's picks are never carried forward.
Provider calls are rate-limited with retry/backoff and `Retry-After`; failures become `unavailable` statuses.

## On-demand research

Search any US stock, ETF, index or currency pair at `/research` and run the same model that makes the Top 50 on it.
Forecasts are journaled separately (`kind='manual'`), scored automatically and shown at `/research/history`. Details,
settings and limits: [docs/ON_DEMAND_RESEARCH.md](docs/ON_DEMAND_RESEARCH.md).

## Phone notifications (ntfy)

Each published report can be pushed to your phone with [ntfy](https://ntfy.sh):

1. Install the ntfy app (iOS or Android) and subscribe to a long, random topic name. Anyone who knows the
   topic can read its messages, so treat the name like a password.
2. In `.env` set `IOR_NOTIFY_CHANNEL=ntfy` and `IOR_NTFY_TOPIC_URL=https://ntfy.sh/<your-topic>`.
   Optionally set `IOR_NTFY_CLICK_URL` to a viewer URL you can reach from your phone.
3. Send a test with `ior notify-test`, then restart the scheduler so it picks up the new `.env`.

The push lists each CALL/PUT with its option candidate, or the names closest to a signal when there are none,
plus warnings. Only the report summary is sent (no keys or account data); the topic URL is redacted from logs.
A failed push is logged and never blocks publication.

## Backtest

`ior backtest` replays every session: rebuilds the universe point-in-time, ranks the top 50, and forecasts with only
information available by 08:25 ET. Walk-forward folds: train (3y) → 1-session embargo → validation (6m, threshold
tuning + calibration) → embargo → test (3m), advancing by the test length. Earlier data is used only for warm-up and
excluded from results.

Outputs (`--out`): `summary.md`, `summary.json`, `prediction_log.csv` (daily, every top-50 row), `trade_ledger.csv`,
`skipped_trades.csv` (reason per skipped trade), `equity_curve.csv`. The summary reports, by year and in aggregate:
signal coverage, directional accuracy, wrong-way rate, log loss, Brier score, calibration tables, results by market
regime, baselines (logistic, class prior, gap-follow, gap-fade, 1-day momentum), and ablations (with/without news,
FX, and each strategy, and each added alone).

Stock-direction and options results are **separate**. Options P&L uses only sessions with timestamped bid/ask quotes
at the simulated entry (open + 15 min) and exit (close − 15 min); trades are skipped when quotes are missing, stale
or too wide; capital, risk per trade (sized from starting capital unless `compound` is set), max contracts per
trade, a cap of 5% of each leg's reported volume, and max simultaneous positions apply. Theoretical premiums are never
substituted for missing quotes. Coverage dates and the number of testable sessions are reported for each evaluation.

### What real data can support

* **Equity bars**: Alpaca historical bars go back to 2016, split/dividend-adjusted (`adjustment=all`).
* **Option quotes**: Alpaca historical options data starts in 2024 and has no historical bid/ask quotes, so
  contract-level backtests need an imported quote history (e.g. a vendor's timestamped NBBO export) via
  `ior import-option-quotes`, then `ior backtest --quotes imported`.
* **Point-in-time index membership and delisted names**: supply `data/index_membership.csv`; Alpaca's inactive asset
  list includes some delisted symbols but not delisting dates.
* **News**: Alpaca's historical news carries publish times only; `received_at` is estimated (publish + 1 min) and
  flagged. Live runs record the true first-received time.
* Gaps in news, FX or strategy inputs are flagged per session and imputed neutrally, never filled with later data.

## Layout

```
src/ior/
  calendar.py config.py provenance.py safety.py db.py        core
  data/ fixtures.py alpaca.py forex.py imported_quotes.py      data adapters
  strategies/ ict fvg(+ifvg) ema(+tema) fractals order_flow    strategy modules
  features.py panel.py labels.py model.py news.py options.py   research logic
  pipeline.py scheduler.py report.py notify.py api.py cli.py   service
  backtest/engine.py                                           walk-forward + options simulation
migrations/   SQL migrations (applied automatically)
tests/        calendar, timing leakage, quote freshness, duplicate jobs, outages, research-only guarantees
```
