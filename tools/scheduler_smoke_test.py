import time, logging
from datetime import date, datetime
from ior.calendar import ET
from ior.config import load_settings
from ior.db import Database
from ior.data.fixtures import get_world
from ior.pipeline import Pipeline
t=time.time()
cfg=load_settings(overrides={"db_path":"var/smoke/t.sqlite","report_dir":"var/smoke/rep","notify_channel":"stdout"})
w=get_world(); print("world",time.time()-t)
db=Database(":memory:")
p=Pipeline(cfg,db,w,w,model_dir="var/smoke/models")
d=date(2026,12,7)
rep=p.premarket(d, now=datetime(2026,12,7,8,26,tzinfo=ET))
print("total",time.time()-t, rep["status"], rep["headline"]["counts"], rep["warnings"], rep["model"]); print(p.store.latest_before(d).metrics)
r=[x for x in rep["rows"] if x["direction_signal"]!="NO TRADE"][:2]
import json; print(json.dumps(r,indent=1,default=str)[:4000])
