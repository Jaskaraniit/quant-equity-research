import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, pytest
from src import research as R, portfolio as PF
from src.prereg import load_design

@pytest.mark.skipif(not os.path.exists("results/cache/state.pkl"), reason="needs cached dev state")
def test_refactored_optimiser_matches_dev_script_weights():
    D = load_design(); st, comps, aux = R.load_state()
    dates = R.dev_dates(st, 1)
    W = PF.optimiser_weights(st, dates, D["optimisation_family"], strategies=["EW", "MV", "MV_TC", "MS_RAW", "MS_SHRUNK", "RP"])
    for s in ["MS_SHRUNK", "RP", "MV_TC"]:
        ref = pd.read_csv(f"results/dev/weights_{s}.csv", index_col=0, parse_dates=True)
        assert np.abs(W[s].values - ref.values).max() < 1e-6, s
