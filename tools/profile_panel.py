import time, cProfile, pstats
from datetime import date
from ior.config import load_settings
from ior.data.fixtures import get_world
from ior.panel import build_panel, screen_and_rank
from ior.calendar import trading_days
cfg=load_settings()
w=get_world()
days=trading_days(date(2024,1,1),date(2025,6,30))
pr=cProfile.Profile(); pr.enable()
t=time.time(); res=build_panel(w,w,days,cfg); print("panel",time.time()-t, res.panel.shape)
t=time.time(); r=screen_and_rank(res.panel,w,cfg); print("rank",time.time()-t)
pr.disable()
pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
print(r[r.date==days[-1]].ineligible_reason.value_counts())
