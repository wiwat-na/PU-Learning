"""Step 14: per-method hyper-parameter selection on the VALIDATION window using only PU labels.

Why PU labels: in deployment only discovered mules are known. Under SCAR, ROC-AUC computed against PU
labels (labelled vs unlabelled) is a monotone (affine) function of the true ROC-AUC (Menon et al., ICML 2015),
so it can rank configurations without true labels. We therefore select by PU-AUROC on the val window.

Train window (HI-Small 1-5 Sep / PaySim steps 1-248) -> score the validation window (HI-Small 3-7 Sep / PaySim
steps 249-496). Validation PU labels: accounts that are positive in the val window, discovered by its end
(first fraud + delay <= T_val_end) and kept with probability c (same per-account delay/keep draws as the
train labels), excluding accounts already labelled in train.
Tuning scenarios: delay 1 day, c in {100%, 10%, 1%}, tuning seeds 100 and 101 (disjoint from test seeds 0-4).
Grid (LightGBM): num_leaves {15, 63, 255} x rounds {100, 300}, learning_rate 0.1, min_child_samples 5.
Methods tuned: Naive, BaggingPU, Spy2step, InvFL-hard (Random-RN and the filter reuse BaggingPU's choice;
c=5% uses the c=10% choice). Output: results/tuned_params_<ds>.json
usage: python 14_tune.py [hi|paysim]
"""
import sys, warnings, itertools, json, time, os
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floptics import FLOPTICS

DS = sys.argv[1] if len(sys.argv) > 1 else "hi"
R = os.environ.get("MULE_R") or "./results" + ("_li" if DS == "li" else "")
TSEEDS = [int(x) for x in os.environ.get("MULE_TSEEDS", "100,101").split(",")]     # tuning seeds (disjoint from test seeds 0-4)
MIN_VAL_POS = 10          # fewer validation PU positives than this -> fall back to the pre-specified default config
DEFAULT = dict(num_leaves=63, rounds=200)
BASE = dict(objective="binary", learning_rate=0.1, min_child_samples=5, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
# MULE_DETERMINISTIC=1: bit-identical re-runs (LightGBM deterministic mode); default off = settings used for the paper
if os.environ.get("MULE_DETERMINISTIC") == "1":
    BASE.update(deterministic=True, force_col_wise=True)
SUF = os.environ.get("MULE_OUT", "")          # output suffix, so re-runs do not overwrite the tuned parameters
GRID = [dict(num_leaves=nl, rounds=r) for nl in (15, 63, 255) for r in (100, 300)]
K, NEG_SUB = 3, 100_000

if DS in ("hi", "li"):
    D = os.environ.get("MULE_D", "./data" + ("_li" if DS == "li" else ""))
    import scipy.sparse as sps
    tr = pd.read_parquet(f"{D}/feat_train.parquet", columns=["acct_idx", "y_window"])
    va = pd.read_parquet(f"{D}/feat_val.parquet", columns=["acct_idx", "y_window"])
    acc = pd.read_parquet(f"{D}/accounts.parquet")
    Xtr, Xva = np.load(f"{D}/sign_train.npy"), np.load(f"{D}/sign_val.npy")
    C = np.flatnonzero(np.asarray(sps.load_npz(f"{D}/adj_train.npz").sum(1)).ravel() > 0)
    Cva = np.flatnonzero(np.asarray(sps.load_npz(f"{D}/adj_val.npz").sum(1)).ravel() > 0)
    key_tr, key_va = tr.acct_idx.values, va.acct_idx.values
    first_all = pd.Series(acc.first_launder_t.values)            # indexed by account key
    T_TR = int(float(os.environ.get("MULE_TEND_DAYS", 5)) * 1440)   # end of train window
    T_VA = int(float(os.environ.get("MULE_TVA_DAYS", 7)) * 1440)    # end of validation window
    DUNIT = 1440
    pca = PCA(2, random_state=0).fit(Xtr[C[::10]])
    for MP in (20000, 10000, 5000, 2000, 1000, 500):              # same label-free rule as the grids
        fl = FLOPTICS(bin_size=100, min_pts=MP, eps=1.0, weighted=True).fit(pca.transform(Xtr[C]))
        if (fl.labels_ >= 0).mean() >= 0.2:
            break
else:
    D = "./data/paysim"
    tr = pd.read_parquet(f"{D}/feat_train_nobal.parquet"); va = pd.read_parquet(f"{D}/feat_val_nobal.parquet")
    F = [c for c in tr.columns if c not in ("acct", "y_window", "first_fraud_t")]
    Xtr, Xva = tr[F].values.astype(np.float32), va[F].values.astype(np.float32)
    C, Cva = np.arange(len(tr)), np.arange(len(va))
    keys = pd.Index(pd.unique(np.concatenate([tr.acct.values, va.acct.values])))
    key_tr, key_va = keys.get_indexer(tr.acct), keys.get_indexer(va.acct)
    ff = pd.concat([tr[["acct", "first_fraud_t"]], va[["acct", "first_fraud_t"]]]).groupby("acct").first_fraud_t.max()
    first_all = pd.Series(ff.reindex(keys).values)
    T_TR, T_VA, DUNIT = 248, 496, 24
    qt = QuantileTransformer(n_quantiles=200, random_state=0).fit(np.nan_to_num(Xtr, nan=-1))
    Z = PCA(2, random_state=0).fit_transform(qt.transform(np.nan_to_num(Xtr, nan=-1)))
    for MP in (20000, 10000, 5000, 2000, 1000, 500, 200, 100, 50):     # same label-free rule as 11
        fl = FLOPTICS(bin_size=100, min_pts=MP, eps=1.0, weighted=True).fit(Z)
        if (fl.labels_ >= 0).mean() >= 0.2:
            break
core = np.zeros(len(tr), bool); core[C] = fl.labels_ >= 0
ytr, yva = tr.y_window.values, va.y_window.values
first = first_all.values
nkey = len(first)


def fit(X, y, Xp, seed, hp, balanced=False):
    hp = dict(hp); rounds = hp.pop("rounds")
    w = np.where(y == 1, (y == 0).sum() / max(1, y.sum()), 1.0) if balanced else None
    return lgb.train({**BASE, **hp, "seed": seed}, lgb.Dataset(X, y, weight=w), rounds).predict(Xp)


def bag(lab, NEG, rng, seed, hp):
    sc = np.zeros(len(Cva))
    for k in range(K):
        nb = rng.choice(NEG, min(len(NEG), max(20 * len(lab), 20_000)), replace=False)
        ib = np.concatenate([lab, nb])
        sc += fit(Xtr[ib], np.r_[np.ones(len(lab)), np.zeros(len(nb))], Xva[Cva], seed * 10 + k, hp) / K
    return sc


rows, DONE = [], set()
OUTCSV = f"{R}/tuning_{DS}{SUF}.csv"
if "resume" in sys.argv and os.path.exists(OUTCSV):     # continue an interrupted tuning run
    rows = pd.read_csv(OUTCSV).to_dict("records")
    DONE = {(r["c"], r["seed"]) for r in rows}
    print("resume:", sorted(DONE), flush=True)
t0 = time.time()
for c, seed in itertools.product([1.0, 0.10, 0.01], TSEEDS):
    if (c, seed) in DONE:
        continue
    rng = np.random.default_rng(seed * 7 + int(100 * c))
    dl = rng.exponential(DUNIT, nkey); u = rng.random(nkey)
    def labelled(keys, ywin, T):
        return (ywin == 1) & (first[keys] >= 0) & (first[keys] + dl[keys] <= T) & ((u[keys] < c) | (c >= 1))
    s = labelled(key_tr, ytr, T_TR).astype(int)
    lab = np.flatnonzero(s == 1)
    lab = lab[np.isin(lab, C)]
    if len(lab) < 5:
        continue
    U = C[s[C] == 0]
    sva = labelled(key_va, yva, T_VA)[Cva]
    keep = ~np.isin(key_va[Cva], key_tr[lab])
    yv = sva[keep].astype(int)
    if yv.sum() == 0:
        print(f"c={c} seed={seed}: no validation PU positives, skipped", flush=True)
        continue
    for hp in GRID:
        rs = np.random.default_rng(seed)
        res = {}
        Us = U if len(U) <= NEG_SUB else rs.choice(U, NEG_SUB, replace=False)
        i = np.concatenate([lab, Us])
        res["Naive"] = fit(Xtr[i], s[i], Xva[Cva], seed, hp, balanced=True)
        res["BaggingPU"] = bag(lab, U, rs, seed, hp)
        spies = rs.choice(lab, max(1, int(0.15 * len(lab))), replace=False); Lr = np.setdiff1d(lab, spies)
        i = np.concatenate([Lr, spies, Us]); yy = np.r_[np.ones(len(Lr)), np.zeros(len(spies) + len(Us))]
        m_sc = fit(Xtr[i], yy, Xtr[np.concatenate([spies, U])], seed, hp, balanced=True)
        thr = np.quantile(m_sc[:len(spies)], 0.05); pu = m_sc[len(spies):]
        RN = U[pu < thr]
        if len(RN) < 1000:
            RN = U[pu < np.quantile(pu, 0.5)]
        res["Spy2step"] = bag(lab, RN, rs, seed, hp)
        res["InvFL-hard"] = bag(lab, U[~core[U]], rs, seed, hp)
        for m, sc in res.items():
            yt = yva[Cva][keep]    # true labels of the validation window (only for checking PU-AUROC, never for selection)
            rows.append(dict(method=m, c=c, seed=seed, **hp, n_val_pos=int(yv.sum()), pu_auroc=roc_auc_score(yv, sc[keep]),
                             true_auroc=roc_auc_score(yt, sc[keep]), true_auprc=average_precision_score(yt, sc[keep])))
        print(f"c={c} seed={seed} {hp} " + " ".join(f"{m}={rows[-4 + j]['pu_auroc']:.4f}" for j, m in enumerate(res)),
              f"t={time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUTCSV, index=False)

df = pd.DataFrame(rows)
best, meta = {}, {}
for m in ("Naive", "BaggingPU", "Spy2step", "InvFL-hard"):
    for c in (1.0, 0.1, 0.01):
        g = df[(df.method == m) & (df.c == c)] if len(df) else df
        if len(g) == 0 or g.n_val_pos.mean() < MIN_VAL_POS:
            best.setdefault(m, {})[str(c)] = dict(DEFAULT)
            meta[f"{m}|{c}"] = "fallback (too few validation PU positives)"
        else:
            a = g.groupby(["num_leaves", "rounds"]).pu_auroc.mean().idxmax()
            best.setdefault(m, {})[str(c)] = dict(num_leaves=int(a[0]), rounds=int(a[1]))
            meta[f"{m}|{c}"] = f"selected, mean val PU positives {g.n_val_pos.mean():.0f}"
for m in list(best):
    best[m]["0.05"] = best[m]["0.1"]
best["Random-RN"] = best["BaggingPU"]
best["_meta"] = meta
if DS in ("hi", "li"):
    assert 0 < T_TR < T_VA, "tuning-train window must end before the validation window"
    best["_windows"] = dict(tune_train_end_days=T_TR / 1440, tune_val_end_days=T_VA / 1440)
json.dump(best, open(f"{R}/tuned_params_{DS}{SUF}.json", "w"), indent=1)
print(json.dumps(best, indent=1))
