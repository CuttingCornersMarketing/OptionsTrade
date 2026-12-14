import sys, warnings; warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
import numpy as np, pandas as pd
from ior.config import load_settings
from ior.data.fixtures import get_world
from ior.backtest.engine import compare_structures
w = get_world()
P = pd.read_csv("var/backtest_fixtures_2016_2025/prediction_log.csv", parse_dates=["date"])
P["date"] = P["date"].dt.date
P = P[P["date"] >= pd.Timestamp("2020-01-01").date()]          # synthetic option quotes start 2020
parts = []
for sym, f in w.frames.items():
    g = f[["date", "close", "px_entry", "px_exit"]].copy()
    g["rv20"] = np.log(g["close"]).diff().rolling(20).std().shift(1) * np.sqrt(252)   # as of prior close
    g["symbol"] = sym
    parts.append(g.drop(columns="close"))
P = P.merge(pd.concat(parts), on=["symbol", "date"], how="left")
P.to_csv("var/prediction_log_2020_2025_with_prices.csv", index=False)
print("rows", len(P), "signals", (P.signal != "NO TRADE").sum())
cfg = load_settings(overrides={"data_mode": "fixtures"})
compare_structures("var/prediction_log_2020_2025_with_prices.csv", w, cfg, "var/structures_fixtures_2020_2025")
print(open("var/structures_fixtures_2020_2025/structures.md").read())
