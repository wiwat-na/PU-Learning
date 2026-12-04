import os
"""Step 13: sensitivity of inverted FLOPTICS to MinPts and bin_size (label-free 2-D PCA embedding).

For each (bin_size, MinPts): dense-core share, mule rate in core vs noise (train and test window),
and the effect of the alert filter (demote test accounts in dense clusters) on BaggingPU AUPRC for
delay = 1 day, c in {10%, 5%, 1%}, seeds 0-2. BaggingPU scores are computed once per scenario and reused.
usage: python 13_minpts_sensitivity.py [hi|paysim]
"""
import sys, warnings, itertools, json
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import average_precision_score
sys.path.insert(0, "./code")
from floptics import FLOPTICS

DS = sys.argv[1] if len(sys.argv) > 1 else "hi"
R = "./results"
P = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_child_samples=5, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
# MULE_DETERMINISTIC=1: bit-identical re-runs (LightGBM deterministic mode); default off = settings used for the paper
if os.environ.get("MULE_DETERMINISTIC") == "1":
    P.update(deterministic=True, force_col_wise=True)

if DS == "hi":
    D = "./data"
    import scipy.sparse as sps
    tr = pd.read_parquet(f"{D}/feat_train.parquet", columns=["acct_idx", "y_window"])
    te = pd.read_parquet(f"{D}/feat_test.parquet", columns=["acct_idx", "y_window"])
    acc = pd.read_parquet(f"{D}/accounts.parquet")
    Xtr, Xte = np.load(f"{D}/sign_train.npy"), np.load(f"{D}/sign_test.npy")
    cand = np.asarray(sps.load_npz(f"{D}/adj_train.npz").sum(1)).ravel() > 0
    cand_te = np.asarray(sps.load_npz(f"{D}/adj_test.npz").sum(1)).ravel() > 0
    first = acc.first_launder_t.values[tr.acct_idx.values]; T_END, DUNIT = 5 * 1440, 1440
    te_key, tr_key = te.acct_idx.values, tr.acct_idx.values
    Ztr_src, Zte_src = Xtr, Xte
    MPS = [500, 1000, 2000, 5000, 10000, 20000]
else:
    D = "./data/paysim"
    tr = pd.read_parquet(f"{D}/feat_train_nobal.parquet"); te = pd.read_parquet(f"{D}/feat_test_nobal.parquet")
    F = [c for c in tr.columns if c not in ("acct", "y_window", "first_fraud_t")]
    Xtr, Xte = tr[F].values.astype(np.float32), te[F].values.astype(np.float32)
    cand = np.ones(len(tr), bool); cand_te = np.ones(len(te), bool)
    first = tr.first_fraud_t.values; T_END, DUNIT = 248, 24
    te_key, tr_key = te.acct.values, tr.acct.values
    qt = QuantileTransformer(n_quantiles=200, random_state=0).fit(np.nan_to_num(Xtr, nan=-1))
    Ztr_src, Zte_src = qt.transform(np.nan_to_num(Xtr, nan=-1)), qt.transform(np.nan_to_num(Xte, nan=-1))
    MPS = [100, 200, 500, 1000, 2000, 5000]
ytr, yte = tr.y_window.values, te.y_window.values
C = np.flatnonzero(cand)
pca = PCA(2, random_state=0).fit(Ztr_src[C[::max(1, len(C) // 50000)]])
Ztr, Zte = pca.transform(Ztr_src[C]), pca.transform(Zte_src)

# BaggingPU scores per scenario (same protocol as 08/11)
pos0 = C[ytr[C] == 1]
scores = []
for c, seed in itertools.product([0.10, 0.05, 0.01], range(3)):
    rng = np.random.default_rng(1000 * seed + int(100 * c) + 7)
    dl = rng.exponential(DUNIT, len(pos0))
    disc = pos0[first[pos0] + dl <= T_END]
    lab = disc[rng.random(len(disc)) < c]
    if len(lab) < 5:
        lab = rng.choice(disc, 5, replace=False)
    U = np.setdiff1d(C, lab)
    sc = np.zeros(len(Xte))
    for k in range(3):
        nb = rng.choice(U, min(len(U), max(20 * len(lab), 20_000)), replace=False)
        ib = np.concatenate([lab, nb])
        sc += lgb.train({**P, "seed": seed * 10 + k}, lgb.Dataset(Xtr[ib], np.r_[np.ones(len(lab)), np.zeros(len(nb))]), 200).predict(Xte) / 3
    keep = ~np.isin(te_key, tr_key[lab])
    scores.append((c, seed, sc, keep))
    print("scored", c, seed, flush=True)

rows = []
for B, mp in itertools.product([50, 100, 200], MPS):
    f = FLOPTICS(bin_size=B, min_pts=mp, eps=1.0, weighted=True).fit(Ztr)
    core = f.labels_ >= 0
    if core.sum() == 0:
        rows.append(dict(bin_size=B, min_pts=mp, train_core_frac=0.0)); continue
    lt = f.predict(Zte); ct = (lt >= 0) & cand_te
    r = dict(bin_size=B, min_pts=mp, n_clusters=int(f.bin_label_.max() + 1), train_core_frac=core.mean(),
             train_rate_core=ytr[C][core].mean(), train_rate_noise=ytr[C][~core].mean(),
             test_core_frac=ct[cand_te].mean(), test_rate_core=yte[ct].mean() if ct.any() else np.nan,
             test_rate_noise=yte[cand_te & ~ct].mean(), test_mules_in_core=yte[ct].sum() / yte[cand_te].sum())
    r["test_ratio_noise_core"] = r["test_rate_noise"] / max(r["test_rate_core"], 1e-9)
    for c in (0.10, 0.05, 0.01):
        d = []
        for cc, seed, sc, keep in scores:
            if cc != c:
                continue
            base = average_precision_score(yte[keep], sc[keep])
            filt = average_precision_score(yte[keep], np.where(ct, sc - 10, sc)[keep])
            d.append(filt - base)
        r[f"dAUPRC_c{int(c * 100)}"] = float(np.mean(d))
    rows.append(r)
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
pd.DataFrame(rows).to_csv(f"{R}/minpts_sensitivity_{DS}.csv", index=False)
