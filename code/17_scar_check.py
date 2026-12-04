"""Step 17: how far is the label mechanism from SCAR under label delay?

Among the true mules of the training window, a classifier tries to tell the labelled ones from the still-unlabelled
ones using only the account features (5-fold CV LightGBM). Under SCAR this AUROC is 0.5. We also report the AUROC of
the first-illicit time alone (the variable the delay acts on). Control: c = 10%, no delay (random selection = SCAR).
usage: python 17_scar_check.py   -> results/scar_check.csv
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delays import draw_delay

ROOT = "."
P = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_child_samples=10, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
# MULE_DETERMINISTIC=1: bit-identical re-runs (LightGBM deterministic mode); default off = settings used for the paper
if os.environ.get("MULE_DETERMINISTIC") == "1":
    P.update(deterministic=True, force_col_wise=True)


def load(ds):
    if ds in ("HI-Small", "LI-Small"):
        D = os.environ.get("HI_D", "./data") if ds == "HI-Small" else os.environ.get("LI_D", "./data_li")
        tr = pd.read_parquet(f"{D}/feat_train.parquet", columns=["acct_idx", "y_window", "in_cnt", "out_cnt"])
        acc = pd.read_parquet(f"{D}/accounts.parquet", columns=["first_launder_t"])
        X = np.load(f"{D}/sign_train.npy", mmap_mode="r")
        pos = np.flatnonzero(tr.y_window.values == 1)
        return (np.asarray(X[pos]), acc.first_launder_t.values[tr.acct_idx.values[pos]].astype(float), 1440.0, 5 * 1440.0,
                (tr.in_cnt.values + tr.out_cnt.values)[pos].astype(float))
    tr = pd.read_parquet(f"{ROOT}/data/paysim/feat_train_nobal.parquet")
    F = [c for c in tr.columns if c not in ("acct", "y_window", "first_fraud_t")]
    pos = np.flatnonzero(tr.y_window.values == 1)
    return (tr[F].values[pos].astype(np.float32), tr.first_fraud_t.values[pos].astype(float), 24.0, 248.0,
            (tr.in_cnt.fillna(0).values + tr.out_cnt.fillna(0).values)[pos].astype(float))


def cv_auc(X, s, seed):
    if s.sum() < 10 or (1 - s).sum() < 10:
        return np.nan
    p = np.zeros(len(s))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, s):
        p[b] = lgb.train({**P, "seed": seed}, lgb.Dataset(X[a], s[a]), 200).predict(X[b])
    return roc_auc_score(s, p)


rows = []
for ds in ("HI-Small", "LI-Small", "PaySim"):
    X, first, unit, T, act = load(ds)
    for dist in [x for x in os.environ.get("SCAR_DISTS", "exp,uniform,lognormal,featdep").split(",")]:
        os.environ["MULE_DELAY_DIST"] = dist
        import importlib, delays; importlib.reload(delays)
        for delay, c in ((0, 0.10), (1, 1.0), (2, 1.0)):
            if dist != "exp" and delay == 0:
                continue
            for seed in range(3):
                rng = np.random.default_rng(1000 * seed + int(100 * c) + 7 * delay)
                dl = delays.draw_delay(rng, delay * unit, len(first), activity=act)
                s = ((first + dl <= T) & (rng.random(len(first)) < c)).astype(int)
                rows.append(dict(dataset=ds, dist=dist, delay=delay, c=c, seed=seed, n_mules=len(s), frac_labelled=s.mean(),
                                 auc_features=cv_auc(X, s, seed), auc_first_time=roc_auc_score(s, -first) if 0 < s.sum() < len(s) else np.nan))
                print(rows[-1], flush=True)
OUTF = f"{ROOT}/results/scar_check{os.environ.get('SCAR_OUT', '')}.csv"
pd.DataFrame(rows).to_csv(OUTF, index=False)
print(pd.DataFrame(rows).groupby(["dataset", "dist", "delay", "c"])[["frac_labelled", "auc_features", "auc_first_time"]].mean().round(3))
