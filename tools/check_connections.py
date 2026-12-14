import warnings; warnings.filterwarnings("ignore")
from datetime import date, datetime, timedelta, timezone
from ior.cli import _load_dotenv
_load_dotenv(".env")
from ior.data.alpaca import AlpacaData
from ior.data.forex import TwelveDataFx
from ior.safety import AUDIT_LOG
now = datetime.now(timezone.utc)
md = AlpacaData(csv_dir="data")
def show(name, f, n):
    print(f"{name:28s} status={f.prov.status.value:12s} feed={f.prov.feed:22s} rows={n:<7} as_of={f.prov.as_of} {('detail='+f.prov.detail) if f.prov.detail else ''}")
f = md.daily_bars(["SPY", "AAPL", "NVDA"], date(2026, 11, 2), date(2026, 12, 4)); show("daily bars SPY/AAPL/NVDA", f, len(f.data))
if len(f.data): print("   last rows:", f.data.groupby("symbol").tail(1)[["symbol","date","close"]].to_dict("records"))
f = md.intraday_bars(["SPY"], date(2026, 12, 7), datetime(2026,12,7,9,0,tzinfo=timezone.utc), now); show("5m bars SPY today", f, len(f.data))
f = md.option_chain("SPY", now); show("option snapshot SPY", f, len(f.data))
if len(f.data): print("   sample:", f.data.dropna(subset=["bid"]).head(2)[["contract","bid","ask","open_interest","delta","quote_ts"]].to_dict("records"))
f = md.news(["AAPL", "NVDA"], now - timedelta(days=2), now); show("news AAPL/NVDA (2d)", f, len(f.data))
f = md.assets(date.today()); show("asset list (active)", f, len(f.data))
if len(f.data): print("   optionable:", int(f.data["optionable"].sum()))
fx = TwelveDataFx().fx_bars(["EUR/USD", "USD/JPY"], now - timedelta(days=3), now); show("forex EUR/USD, USD/JPY 3d", fx, len(fx.data))
print("requests:", len(AUDIT_LOG), "| non-GET:", sum(a.method != "GET" for a in AUDIT_LOG), "| refused:", sum(not a.allowed for a in AUDIT_LOG))
print("hosts/paths:", sorted({(a.host, a.path.rsplit('/',1)[0] if 'snapshots' in a.path else a.path) for a in AUDIT_LOG}))
print("HTTP statuses:", sorted({a.status for a in AUDIT_LOG if a.status}))
