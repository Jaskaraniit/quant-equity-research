"""02_build_state.py -- build signals, composites, forward-return arrays; cache. Structural facts only."""
import os, sys, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prereg import load_design
D = load_design()
import numpy as np, pandas as pd
from src import signals as S
t0 = time.time()
st = S.build_state(lag=1)
comps, aux = S.build_composites(st)
os.makedirs("results/cache", exist_ok=True)
pickle.dump(dict(st=st, comps=comps, aux=aux), open("results/cache/state.pkl", "wb"))
sg = st["sigs"]
print("signal dates:", len(sg), sg[0].date(), "->", sg[-1].date(), "| panel end", st["panel"]["ret"].index[-1].date())
print("eligible names at first/last signal date:", int(st["valid"].loc[sg[0]].sum()), int(st["valid"].loc[sg[-1]].sum()))
print("composite availability (first non-NaN signal date):", {k: v.dropna(how='all').index[0].date() for k, v in comps.items()})
print("elapsed %.1fs" % (time.time() - t0))
