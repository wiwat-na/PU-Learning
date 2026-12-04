"""Shared protocol: data loading, label-delay scenarios, LightGBM helper, evaluation.
Identical to 03_baselines.py so numbers are comparable."""
import os
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from delays import draw_delay

D = os.environ.get("MULE_D", "./data")          # MULE_D/MULE_R switch dataset (e.g. LI-Small)
R = os.environ.get("MULE_R", "./results")
TAG = os.environ.get("MULE_TAG", "")                                     # "" = HI-Small, "li" = LI-Small
DAY = 1440
T_TRAIN_END = int(float(os.environ.get("MULE_TEND_DAYS", 5)) * DAY)   # end of the training window
P = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_child_samples=5,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
# MULE_DETERMINISTIC=1: bit-identical re-runs (LightGBM deterministic mode); default off = settings used for the paper
if os.environ.get("MULE_DETERMINISTIC") == "1":
    P.update(deterministic=True, force_col_wise=True)
ROUNDS = 200
U_SUB = 150_000

acc = pd.read_parquet(f"{D}/accounts.parquet")
tr = pd.read_parquet(f"{D}/feat_train.parquet")
te = pd.read_parquet(f"{D}/feat_test.parquet")
FEATS = [c for c in tr.columns if c not in ("acct_idx", "y_window")]
Xtr, Xte = tr[FEATS].values, te[FEATS].values
ytr = tr.y_window.values
flt = acc.first_launder_t.values
ACT = (tr.in_cnt.values + tr.out_cnt.values).astype(float)          # activity, only used by the feature-dependent delay
_f = flt[te.acct_idx.values]                        # first illicit time; -1 = never illicit
FIXED = ~((_f >= 0) & (_f < T_TRAIN_END))          # fixed candidate set: test accounts with no illicit activity before the cut-off
BUDGETS = (0.001, 0.005, 0.01, 0.05)                                  # alert budgets (share of scored accounts)


def scenario(delay, c, seed):
    """Same RNG seeding as 03_baselines.py -> identical labelled sets."""
    rng = np.random.default_rng(1000 * seed + int(100 * c) + 7 * delay)
    pos = np.flatnonzero(ytr == 1)
    dl = draw_delay(rng, delay * DAY, len(pos), activity=ACT[pos])
    disc = pos[flt[tr.acct_idx.values[pos]] + dl <= T_TRAIN_END]
    lab = disc[rng.random(len(disc)) < c] if c < 1 else disc
    if len(lab) < 5:
        lab = rng.choice(disc, 5, replace=False)
    s = np.zeros(len(tr), int)
    s[lab] = 1
    return s, lab, rng, len(disc) / len(pos)


def fit_predict(X, y, Xp, seed, balanced=True, raw=False, hp=None):
    """hp: optional tuned hyper-parameters {"num_leaves", "learning_rate", "rounds", ...} (see 14_tune.py)."""
    w = np.where(y == 1, (y == 0).sum() / max(1, y.sum()), 1.0) if balanced else None
    hp = dict(hp or {})
    rounds = hp.pop("rounds", ROUNDS)
    m = lgb.train({**P, **hp, "seed": seed}, lgb.Dataset(X, y, weight=w), rounds)
    return m.predict(Xp, raw_score=raw)


def sample(idx, rng, k):
    return idx if len(idx) <= k else rng.choice(idx, k, replace=False)


def evaluate(score, exclude_idx):
    keep = ~np.isin(te.acct_idx.values, exclude_idx)
    assert not np.isin(te.acct_idx.values[keep], exclude_idx).any(), "an account labeled in training is scored in the test set"
    y = te.y_window.values[keep]
    s = score[keep]
    new = (flt[te.acct_idx.values[keep]] >= T_TRAIN_END) | (y == 0)
    out = {}
    sets = [("all", y, s), ("new", y[new], s[new]),
            ("fixed", te.y_window.values[FIXED], score[FIXED])]   # same accounts in every scenario
    for name, yy, ss in sets:
        k1 = max(1, int(0.01 * len(yy)))
        kp = int(yy.sum())
        order = np.argsort(-ss)
        out[name] = dict(auprc=average_precision_score(yy, ss), auroc=roc_auc_score(yy, ss),
                         recall_at_1pct=yy[order[:k1]].sum() / kp, prec_at_k=yy[order[:kp]].mean(), n_pos=kp,
                         n_cand=len(yy), prevalence=kp / len(yy), n_excluded=len(te) - len(yy), **budget_metrics(yy, order))
    return out


def budget_metrics(y, order):
    """Precision@K, recall@K and false-negative rate at fixed alert budgets K (share of scored accounts)."""
    out, kp = {}, max(1, int(y.sum()))
    for b in BUDGETS:
        k = max(1, int(round(b * len(y))))
        tp = int(y[order[:k]].sum())
        out[f"p_at_{b * 100:g}pct"] = tp / k
        out[f"r_at_{b * 100:g}pct"] = tp / kp
        out[f"tp_at_{b * 100:g}pct"] = tp
    return out


def oof_pu_score(s, rng, seed, K=3):
    """Out-of-fold naive-PU (labelled vs unlabelled) LightGBM logit for every train account."""
    sc = np.zeros(len(s))
    fold = rng.integers(0, K, len(s))
    for k in range(K):
        trn = np.flatnonzero(fold != k)
        L = trn[s[trn] == 1]
        U = sample(trn[s[trn] == 0], rng, U_SUB)
        i = np.concatenate([L, U])
        tst = np.flatnonzero(fold == k)
        sc[tst] = fit_predict(Xtr[i], s[i], Xtr[tst], seed * 10 + k, raw=True)
    return sc
