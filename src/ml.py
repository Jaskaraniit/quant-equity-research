"""
ml.py -- Pre-registered ML experiment (Ridge, Lasso, Random Forest, Gradient Boosting).

Target: cross-sectional percentile rank (centred) of the forward holding-period return.
Training: rolling window of <=36 usable monthly samples (>=18), label-end <= current signal date.
Hyper-parameters: rolling-origin validation inside the window (last 12 usable months as folds, each fold
trained only on samples whose label ends on/before the validation signal date), criterion = mean Spearman IC.
Re-selected at the first OOS signal date and at the first signal date of each calendar year.
"""
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from . import features as F

SEED = 42


def make_model(name, hp):
    if name == "ML1_RIDGE":
        return Ridge(alpha=hp["alpha"])
    if name == "ML2_LASSO":
        return Lasso(alpha=hp["alpha"], max_iter=20000)
    if name == "ML3_RF":
        return RandomForestRegressor(n_estimators=300, max_depth=hp["max_depth"], min_samples_leaf=hp["min_samples_leaf"],
                                     max_features=0.5, random_state=SEED, n_jobs=1)
    if name == "ML4_GBM":
        return HistGradientBoostingRegressor(learning_rate=hp["learning_rate"], max_depth=hp["max_depth"],
                                             max_iter=hp["max_iter"], min_samples_leaf=50, l2_regularization=1.0,
                                             early_stopping=False, random_state=SEED)
    raise ValueError(name)


def grid(name, spec):
    keys = [k for k in spec if isinstance(spec[k], list)]
    fixed = {k: v for k, v in spec.items() if not isinstance(v, list)}
    combos = [dict(zip(keys, vals), **fixed) for vals in itertools.product(*[spec[k] for k in keys])]
    return combos                                            # list order = simpler/more regularised first as written


def build_samples(st):
    """Feature matrices per signal index m: DataFrame (eligible stocks x 15) and centred rank target."""
    sigs, cols = st["sigs"], st["cols"]
    ids = F.SIGNAL_IDS + F.EXTRA_IDS
    out = {}
    for m, t in enumerate(sigs):
        X = pd.DataFrame({k: (st["Z"][k] if k in st["Z"] else st["Zx"][k]).loc[t] for k in ids})
        X["MKT_RET_63"] = st["mret63"].loc[t]
        X["MKT_VOL_63"] = st["mvol63"].loc[t]
        X = X.dropna()
        y = None
        if m < len(st["fwd"]):
            f = st["fwd"].iloc[m].reindex(X.index).dropna()
            r = f.rank()
            y = ((r - 0.5) / len(f) - 0.5)
        out[m] = (X, y)
    return out


def _stack(samples, months):
    Xs, ys = [], []
    for mp in months:
        X, y = samples[mp]
        if y is None:
            continue
        idx = y.index
        Xs.append(X.loc[idx]); ys.append(y)
    if not Xs:
        return None, None
    return pd.concat(Xs), pd.concat(ys)


def _fit_predict(name, hp, Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr.values)
    mdl = make_model(name, hp)
    mdl.fit(sc.transform(Xtr.values), ytr.values)
    return mdl.predict(sc.transform(Xte.values)), mdl


def window_months(st, m, window=36):
    use = list(range(0, m - 1))                               # usable periods (purge rule)
    return use[-window:]


def select_hp(name, spec, st, samples, m, n_folds=12, min_train=6, window=36):
    months = window_months(st, m, window)
    folds = months[-n_folds:]
    combos = grid(name, spec)
    scores = np.full(len(combos), np.nan)
    for ci, hp in enumerate(combos):
        ics = []
        for v in folds:
            train_m = [p for p in months if p <= v - 2]       # label of p ends on/before signal date of v
            if len(train_m) < min_train:
                continue
            Xtr, ytr = _stack(samples, train_m)
            Xv, yv = samples[v]
            pred, _ = _fit_predict(name, hp, Xtr, ytr, Xv.loc[yv.index])
            ic = stats.spearmanr(pred, st["fwd"].iloc[v].reindex(yv.index).values)[0]
            if not np.isnan(ic):
                ics.append(ic)
        scores[ci] = np.mean(ics) if ics else np.nan
    best = int(np.nanargmax(scores))                           # argmax returns first max -> simpler/regularised on ties
    return combos[best], combos, scores


def first_signal_of_year(sigs, y):
    idx = [m for m, t in enumerate(sigs) if t.year == y]
    return idx[0] if idx else None


def run_chunk(name, spec, st, samples, m_start, m_end, min_months=18, window=36):
    """Walk-forward predictions for signal indices m_start..m_end (inclusive), HP chosen at m_start."""
    hp, combos, sc = select_hp(name, spec, st, samples, m_start, window=window)
    preds, coefs = {}, {}
    for m in range(m_start, m_end + 1):
        months = window_months(st, m, window)
        assert len(months) >= min_months
        Xtr, ytr = _stack(samples, months)
        Xte = samples[m][0]
        p, mdl = _fit_predict(name, hp, Xtr, ytr, Xte)
        preds[st["sigs"][m]] = pd.Series(p, index=Xte.index)
        if hasattr(mdl, "coef_"):
            coefs[st["sigs"][m]] = pd.Series(mdl.coef_, index=Xte.columns)
    return preds, coefs, dict(m_start=m_start, hp=hp, grid_scores=list(map(float, sc)), grid=combos)
