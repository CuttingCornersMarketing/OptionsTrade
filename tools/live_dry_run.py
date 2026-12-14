import json, logging, sys, time, warnings; warnings.filterwarnings("ignore")
from datetime import date, datetime, timezone
sys.stdout.reconfigure(line_buffering=True)
from ior.cli import _load_dotenv; _load_dotenv(".env")
from ior.config import load_settings
from ior.data import make_sources
from ior.db import Database
from ior.pipeline import Pipeline
from ior.report import to_csv, to_html, to_json
from ior.safety import AUDIT_LOG, SECRET_ENV_NAMES, install_log_redaction
logging.basicConfig(level=logging.WARNING); install_log_redaction(SECRET_ENV_NAMES)
cfg = load_settings("config/default.json")
assert cfg.data_mode == "live", cfg.data_mode
cfg.db_path = "var/dryrun.sqlite3"
md, fx = make_sources(cfg)
p = Pipeline(cfg, Database(cfg.db_path), md, fx, model_dir="var/models")
t = time.time()
d = date(2026, 12, 7)
rep = p.build_report(d, "premarket", datetime.now(timezone.utc))
out = "var/dryrun_2026-12-07"
import os; os.makedirs(out, exist_ok=True)
open(f"{out}/premarket.json", "w").write(to_json(rep)); open(f"{out}/premarket.csv", "w").write(to_csv(rep)); open(f"{out}/premarket.html", "w").write(to_html(rep))
print("minutes:", round((time.time() - t) / 60, 1), "| requests:", len(AUDIT_LOG), "| non-GET:", sum(a.method != "GET" for a in AUDIT_LOG),
      "| refused:", sum(not a.allowed for a in AUDIT_LOG), "| statuses:", sorted({a.status for a in AUDIT_LOG if a.status}))
print("status:", rep["status"], "| rows:", len(rep["rows"]), "| counts:", rep["headline"]["counts"])
print("model:", json.dumps(rep.get("model"))); print("universe:", rep["headline"].get("universe")); print("market:", rep["headline"]["market_summary"]); print("fx:", rep["headline"]["forex"])
print("warnings:", rep["warnings"])
m = p.store.latest_before(date(2026, 12, 8)); print("val metrics:", {k: v for k, v in m.metrics.items() if k != "candidates"}, m.metrics.get("candidates"))
