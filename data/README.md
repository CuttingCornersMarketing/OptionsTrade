# Optional CSV inputs for live mode

Alpaca does not provide these. Drop files here and the Alpaca adapter picks them up. Without them, the
corresponding source is reported as `unavailable` (never silently empty).

| File | Columns | Used for |
|---|---|---|
| `earnings.csv` | `symbol,date,time` (`time` = `bmo` or `amc`) | earnings flags and risks |
| `macro_events.csv` | `event,date,time_et` | scheduled macro events (CPI, FOMC, payrolls) |
| `index_membership.csv` | `symbol,index_name,start_date,end_date` (blank end = still a member) | point-in-time S&P 500 / Nasdaq-100 tags, survivorship-aware history |
| `fundamentals.csv` | `symbol,shares_out,sector` | market cap (large-cap flag) and sector |

Historical option quotes for contract-level backtests are imported into the database instead:
`ior import-option-quotes quotes.parquet --source <provider>` (see `src/ior/data/imported_quotes.py` for the schema).
