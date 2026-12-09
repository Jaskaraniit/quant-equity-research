"""03_run_ml.py <MODEL> [budget_seconds] -- walk-forward ML predictions, cached per calendar-year chunk (resumable)."""
import os, sys, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prereg import load_design
D = load_design()
import numpy as np, pandas as pd
from src import ml
name = sys.argv[1]; budget = float(sys.argv[2]) if len(sys.argv) > 2 else 240
t0 = time.time()
S = pickle.load(open("results/cache/state.pkl", "rb")); st = S["st"]
spec = D["ml"]["models"][name]
os.makedirs("results/cache/ml", exist_ok=True)
sigs = st["sigs"]; M = len(sigs)
m0 = [m for m, t in enumerate(sigs) if t == pd.Timestamp("2011-12-30")][0]
samples = ml.build_samples(st)
chunks = [("2011", m0, m0)]
for y in range(2012, 2019):
    a = ml.first_signal_of_year(sigs, y); b = max(m for m, t in enumerate(sigs) if t.year == y)
    chunks.append((str(y), a, b))
done = 0
for tag, a, b in chunks:
    f = f"results/cache/ml/{name}_{tag}.pkl"
    if os.path.exists(f):
        done += 1; continue
    if time.time() - t0 > budget:
        print("budget reached; rerun to continue"); break
    t1 = time.time()
    preds, coefs, info = ml.run_chunk(name, spec, st, samples, a, b)
    pickle.dump(dict(preds=preds, coefs=coefs, info=info), open(f, "wb"))
    done += 1
    print(f"{name} chunk {tag}: signal idx {a}-{b}, HP={info['hp']}, {time.time()-t1:.0f}s")
print(f"{name}: {done}/{len(chunks)} chunks complete")
