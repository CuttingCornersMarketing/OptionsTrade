# Developer tools

One-off scripts used while building and checking the server. Run them from the
project folder with the venv active, e.g. `python tools/check_connections.py`.

| Script | What it does |
|---|---|
| `check_connections.py` | Confirms the Alpaca and Twelve Data keys in `.env` work (read-only GETs). |
| `live_dry_run.py` | Builds a full premarket report against live data into a separate database and prints request counts (all GET). |
| `scheduler_smoke_test.py` | Runs the scheduler loop against fixture data to check jobs run once and restart cleanly. |
| `profile_panel.py` | Profiles feature-panel building on fixture data. |
| `compare_structures.py` | Backtests long option vs debit vertical vs credit spreads on fixture data. |

None of these place orders; the server has no trading capability.
