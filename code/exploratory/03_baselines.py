"""Step 3: first baselines on account snapshots under simulated label delay + few known positives.

Scenario = (mean label delay in days, known-positive ratio c).
  - delay_i ~ Exponential(mean) per positive account; a positive is "discovered" at train time
    only if first_launder_t + delay_i <= end of train window (as in ICAIF 2025 PU misstatement setup).
  - of the discovered positives, a random fraction c is kept as labelled (10/5/1% + 100%).
Models (LightGBM, min_child_samples=5, class-balanced weights on tabular+1-hop features):
  Oracle   : true window labels, no delay (upper bound)
  Naive    : labelled=1, all unlabelled=0 (what a bank does today)
  BaggingPU: Mordelet & Vert 2014, P vs random U subsets, averaged
  Spy-2step: Liu et al. 2002 spy technique picks reliable negatives, then P vs RN
  IForest  : unsupervised Isolation Forest (no labels)
Also: class-prior estimate pi_hat by Elkan-Noto c_hat on held-out labelled positives.
Evaluation on the TEST snapshot (09-06..09-10), excluding accounts already labelled in train.
  all   : every positive in test window
  new   : positives whose first laundering is after the train window (truly unseen mules)
"""
import sys, json, time, itertools
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.ensemble import IsolationForest

D = "./data"
R = "./results"
DAY = 1440
T_TRAIN_END = 5 * DAY
acc = pd.read_parquet(f"{D}/accounts.parquet")
tr = pd.read_parquet(f"{D}/feat_train.parquet")
te = pd.read_parquet(f"{D}/feat_test.parquet")
FEATS = [c for c in tr.columns if c not in ("acct_idx", "y_window")]
Xtr, Xte = tr[FEATS].values, te[FEATS].values
ytr = tr.y_window.values
flt = acc.first_launder_t.values
P = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_child_samples=5,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
ROUNDS = 200
U_SUB = 150_000


def fit_predict(X, y, Xp, seed, w=None):
    m = lgb.train({**P, "seed": seed}, lgb.Dataset(X, y, weight=w), ROUNDS)
    return m.predict(Xp)


def evaluate(score, exclude_idx):
    keep = ~np.isin(te.acct_idx.values, exclude_idx)
    y = te.y_window.values[keep]
    s = score[keep]
    new = (flt[te.acct_idx.values[keep]] >= T_TRAIN_END) | (y == 0)
    out = {}
    for name, mask in (("all", np.ones_like(y, bool)), ("new", new)):
        yy, ss = y[mask], s[mask]
        k1 = max(1, int(0.01 * len(yy)))
        top = np.argsort(-ss)[:k1]
        kp = int(yy.sum())
        topk = np.argsort(-ss)[:kp]
        out[name] = dict(auprc=average_precision_score(yy, ss), auroc=roc_auc_score(yy, ss),
                         recall_at_1pct=yy[top].sum() / kp, prec_at_k=yy[topk].mean(), n_pos=kp)
    return out


def sample_U(u_idx, rng, k):
    return u_idx if len(u_idx) <= k else rng.choice(u_idx, k, replace=False)


rows = []


def log(model, delay, c, seed, n_lab, res, extra=None):
    for split, r in res.items():
        rows.append(dict(model=model, delay_days=delay, c=c, seed=seed, n_labelled=n_lab, eval=split,
                         **r, **(extra or {})))
    print(f"{model:10s} d={delay} c={c} s={seed} nL={n_lab} AUPRC all={res['all']['auprc']:.4f} "
          f"new={res['new']['auprc']:.4f} R@1%={res['all']['recall_at_1pct']:.3f}", flush=True)


t0 = time.time()
# ---- label-free / label-full references
excl0 = tr.acct_idx.values[ytr == 1]  # same exclusion as PU models at c=1, delay=0
pos0, neg0 = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
for seed in range(3):
    rng = np.random.default_rng(seed)
    log("Oracle", 0, 1.0, seed, len(pos0), evaluate(fit_predict(Xtr, ytr, Xte, seed), excl0))
    sc = np.zeros(len(Xte))
    for k in range(5):
        ib = np.concatenate([pos0, rng.choice(neg0, 20 * len(pos0), replace=False)])
        sc += fit_predict(Xtr[ib], ytr[ib], Xte, seed * 10 + k) / 5
    log("OracleBag", 0, 1.0, seed, len(pos0), evaluate(sc, excl0))
iso = IsolationForest(n_estimators=300, max_samples=4096, random_state=0, n_jobs=4)
iso.fit(np.nan_to_num(Xtr[np.random.default_rng(0).choice(len(Xtr), 200_000, replace=False)]))
log("IForest", 0, 1.0, 0, 0, evaluate(-iso.score_samples(np.nan_to_num(Xte)), excl0))

true_pi = ytr.mean()
for delay, c, seed in itertools.product([0, 1, 2], [1.0, 0.10, 0.05, 0.01], range(3)):
    rng = np.random.default_rng(1000 * seed + int(100 * c) + 7 * delay)
    pos = np.flatnonzero(ytr == 1)
    dl = rng.exponential(delay * DAY, len(pos)) if delay > 0 else np.zeros(len(pos))
    disc = pos[flt[tr.acct_idx.values[pos]] + dl <= T_TRAIN_END]
    lab = disc[rng.random(len(disc)) < c] if c < 1 else disc
    if len(lab) < 5:
        lab = rng.choice(disc, 5, replace=False)
    s_lab = np.zeros(len(tr), int)
    s_lab[lab] = 1
    U = np.flatnonzero(s_lab == 0)
    excl = tr.acct_idx.values[lab]
    extra = dict(discovered_frac=len(disc) / len(pos))

    # Naive (+ Elkan-Noto prior estimate with 20% held-out labelled positives)
    Us = sample_U(U, rng, U_SUB)
    wU = len(U) / len(Us)  # reweight so the subsample stands for all of U
    idx = np.concatenate([lab, Us])
    sc = fit_predict(Xtr[idx], s_lab[idx], Xte, seed, w=np.where(s_lab[idx] == 1, len(Us) / len(lab), 1.0))  # class-balanced
    hold = rng.permutation(lab)[: max(2, len(lab) // 5)]
    fitL = np.setdiff1d(lab, hold)
    idx2 = np.concatenate([fitL, Us])
    m = lgb.train({**P, "seed": seed}, lgb.Dataset(Xtr[idx2], s_lab[idx2], weight=np.where(s_lab[idx2] == 1, 1.0, wU)), ROUNDS)
    c_hat = float(m.predict(Xtr[hold]).mean())
    pi_hat = min(1.0, len(lab) / (c_hat * len(tr))) if c_hat > 0 else np.nan
    log("Naive", delay, c, seed, len(lab), evaluate(sc, excl),
        {**extra, "pi_true": true_pi, "pi_hat_EN": pi_hat})

    # Bagging PU
    K = 5
    sc = np.zeros(len(Xte))
    for k in range(K):
        Ub = rng.choice(U, min(len(U), max(20 * len(lab), 20_000)), replace=False)
        ib = np.concatenate([lab, Ub])
        sc += fit_predict(Xtr[ib], s_lab[ib], Xte, seed * 10 + k) / K
    log("BaggingPU", delay, c, seed, len(lab), evaluate(sc, excl), extra)

    # Spy two-step
    spies = rng.choice(lab, max(1, int(0.15 * len(lab))), replace=False)
    Lr = np.setdiff1d(lab, spies)
    idx = np.concatenate([Lr, spies, Us])
    yy = np.concatenate([np.ones(len(Lr)), np.zeros(len(spies) + len(Us))])
    m = lgb.train({**P, "seed": seed}, lgb.Dataset(Xtr[idx], yy, weight=np.where(yy == 1, (len(yy) - yy.sum()) / max(1, yy.sum()), 1.0)), ROUNDS)
    thr = np.quantile(m.predict(Xtr[spies]), 0.05)
    pu = m.predict(Xtr[U])
    RN = U[pu < thr]
    RNs = sample_U(RN, rng, U_SUB)
    if len(RNs) < 1000:  # spy threshold too strict: fall back to the 50% lowest-scored U
        RN = U[pu < np.quantile(pu, 0.5)]; RNs = sample_U(RN, rng, U_SUB)
    idx = np.concatenate([lab, RNs])
    sc = fit_predict(Xtr[idx], s_lab[idx], Xte, seed, w=np.where(s_lab[idx] == 1, len(RNs) / len(lab), 1.0))
    rn_purity = 1 - ytr[RN].mean() if len(RN) else np.nan
    log("Spy2step", delay, c, seed, len(lab), evaluate(sc, excl),
        {**extra, "n_RN": len(RN), "RN_frac_of_U": len(RN) / len(U), "RN_neg_purity": rn_purity})
    pd.DataFrame(rows).to_csv(f"{R}/baselines_raw.csv", index=False)

df = pd.DataFrame(rows)
df.to_csv(f"{R}/baselines_raw.csv", index=False)
agg = df.groupby(["eval", "model", "delay_days", "c"]).agg(
    n_labelled=("n_labelled", "mean"), auprc=("auprc", "mean"), auprc_sd=("auprc", "std"),
    auroc=("auroc", "mean"), recall_at_1pct=("recall_at_1pct", "mean"), prec_at_k=("prec_at_k", "mean"),
    pi_hat_EN=("pi_hat_EN", "mean"), RN_neg_purity=("RN_neg_purity", "mean"),
    discovered_frac=("discovered_frac", "mean")).round(4)
agg.to_csv(f"{R}/baselines_summary.csv")
print(agg.to_string())
print("true pi(train window) =", true_pi, " elapsed", time.time() - t0)
