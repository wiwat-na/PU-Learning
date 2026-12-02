"""Step 7: adaptive (two-level) FLOPTICS for hidden-positive removal and class-prior estimation.

Changes vs step 4/5, from what we learned:
  * accounts with no counterparties (only self-transfers, 21% of train accounts, 0 mules) are removed
    from the candidate pool for every method; they would otherwise be the "reliable negatives".
  * features = 2-hop directed SIGN aggregation (strongest baseline so far).
  * 2-D embedding = (z1) out-of-fold PU score, (z2) label proximity = personalised PageRank from the
    labelled positives of the OTHER folds (graph homophily axis).
  * Level 1 FLOPTICS on all candidates; Level 2 re-grids only the regions that contain labelled
    positives (zoom), so density structure near the positives is resolved at a finer scale.
Uses of the leaf regions:
  FL-clean : negatives = unlabelled candidates minus regions enriched in labelled positives
             (labelled share >= unlabelled share): removes likely hidden mules from the negatives
  prior    : mixture-proportion estimate pi_U = min_k (NU_k/nU) / (L_k/nL) over leaf regions with enough
             labelled positives; pi = (nL + pi_U * nU) / N
Compared with (same classifier = 5-bag LightGBM on SIGN features, P vs sampled negatives):
  BaggingPU   : negatives sampled from all unlabelled candidates
  Score-clean : remove the same number of unlabelled candidates, chosen by highest OOF score
  PPR-clean   : remove the same number, chosen by highest label proximity
Priors compared: FL-MPE, BBE (on OOF score), Elkan-Noto.
"""
import sys, time, itertools, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "./code")
from common import *
from floptics import FLOPTICS
import scipy.sparse as sps

TAG = sys.argv[1] if len(sys.argv) > 1 else "full"
SCEN = list(itertools.product([0, 1, 2], [1.0, 0.10, 0.05, 0.01], range(3)))
if TAG == "quick":
    SCEN = [(1, 0.10, 0), (0, 0.01, 0), (2, 0.05, 0), (0, 1.0, 0)]

Str = np.load(f"{D}/sign_train.npy", mmap_mode="r")
Ste = np.load(f"{D}/sign_test.npy")
A = sps.load_npz(f"{D}/adj_train.npz")
deg = np.asarray(A.sum(1)).ravel()
Anorm = sps.diags(1 / np.maximum(deg, 1)) @ A          # row-normalised (random walk)
cand = deg > 0                                          # non-trivial accounts
true_pi = ytr.mean()


def ppr(seeds, alpha=0.15, iters=15):
    r = np.zeros(A.shape[0], np.float32)
    if len(seeds) == 0:
        return r
    e = np.zeros_like(r)
    e[seeds] = 1 / len(seeds)
    r = e.copy()
    for _ in range(iters):
        r = alpha * e + (1 - alpha) * (Anorm.T @ r)
    return r


def bbe(kU, kL, nU, nL, delta=0.1):
    keys = np.unique(np.concatenate([kU, kL]))[::-1]
    qU = np.searchsorted(np.sort(-kU), -keys, side="right") / nU
    qL = np.searchsorted(np.sort(-kL), -keys, side="right") / nL
    cU, cL = np.sqrt(np.log(4 / delta) / (2 * nU)), np.sqrt(np.log(4 / delta) / (2 * nL))
    ub = (qU + cU) / np.maximum(qL - cL, 1e-12)
    ub[qL - cL <= 0] = np.inf
    ok = qL > 0
    j = int(np.argmin(ub)) if np.isfinite(ub).any() else int(np.flatnonzero(ok)[np.argmin(qU[ok] / qL[ok])])
    return min(1.0, qU[j] / max(qL[j], 1e-12))


def bag_pu(lab, NEG, rng, seed, K=5):
    sc = np.zeros(len(Ste))
    for k in range(K):
        nb = rng.choice(NEG, min(len(NEG), max(20 * len(lab), 20_000)), replace=False)
        ib = np.concatenate([lab, nb])
        yb = np.r_[np.ones(len(lab)), np.zeros(len(nb))]
        sc += fit_predict(Str[ib], yb, Ste, seed * 10 + k, balanced=False) / K
    return sc


def regions_two_level(Z, s_c, mp1=200, mp2=20):
    """Return leaf-region id per candidate point."""
    f1 = FLOPTICS(bin_size=100, min_pts=mp1, eps=1.0, weighted=True).fit(Z)
    r1 = np.where(f1.labels_ >= 0, f1.labels_, f1.bin_label_.max() + 1 + f1.point_bin_)
    has_lab = np.unique(r1[s_c == 1])
    zoom = np.isin(r1, has_lab)
    leaf = r1.astype(np.int64) * 0 + (r1.astype(np.int64) + 1) * 1_000_000   # level-1 regions keep their id
    if zoom.sum() > 50:
        f2 = FLOPTICS(bin_size=100, min_pts=mp2, eps=1.0, weighted=True).fit(Z[zoom])
        r2 = np.where(f2.labels_ >= 0, f2.labels_, f2.bin_label_.max() + 1 + f2.point_bin_)
        leaf[zoom] = r2                                                          # zoomed leaves
    return leaf, int(f1.bin_label_.max() + 1), float(zoom.mean())


rows = []
t0 = time.time()
for delay, c, seed in SCEN:
    s, lab, rng, disc = scenario(delay, c, seed)
    lab = lab[cand[lab]]                         # (labelled positives always have counterparties)
    C = np.flatnonzero(cand)
    U = C[s[C] == 0]
    nL, nU = len(lab), len(U)
    excl = tr.acct_idx.values[lab]
    info = dict(delay_days=delay, c=c, seed=seed, n_labelled=nL, discovered_frac=disc, pi_true=true_pi)

    # out-of-fold score + label proximity (fold-wise, labelled seeds from other folds only)
    fold = rng.integers(0, 3, len(s))
    z1 = np.zeros(len(s)); z2 = np.zeros(len(s))
    for k in range(3):
        trn = C[fold[C] != k]
        L = trn[s[trn] == 1]
        Uk = sample(trn[s[trn] == 0], rng, U_SUB)
        i = np.concatenate([L, Uk])
        tst = C[fold[C] == k]
        z1[tst] = fit_predict(Str[i], s[i], Str[tst], seed * 10 + k, raw=True)
        z2[tst] = np.log10(ppr(L)[tst] + 1e-9)
    Z = np.c_[z1[C], z2[C]]
    leaf, k1, zoom_frac = regions_two_level(Z, s[C])
    g = pd.DataFrame({"r": leaf, "s": s[C]}).groupby("r").agg(L=("s", "sum"), n=("s", "size"))
    g["NU"] = g.n - g.L
    g["enrich"] = (g.L / nL) / (g.NU / nU).clip(lower=1e-12)
    leaf_full = np.full(len(s), -1, np.int64); leaf_full[C] = leaf
    sus = np.isin(leaf_full[U], g.index[g.enrich >= 1])
    CLEAN = U[~sus]
    nrem = int(sus.sum())
    SCLEAN = U[np.argsort(-z1[U])[nrem:]] if nrem else U
    PCLEAN = U[np.argsort(-z2[U])[nrem:]] if nrem else U
    # priors
    mL = max(3, int(0.05 * nL))
    ok = g.L >= mL
    piU = float(((g.NU / nU) / (g.L / nL))[ok].min()) if ok.any() else np.nan
    N = len(s)
    pi_fl = (nL + piU * nU) / N
    pi_bbe = (nL + bbe(z1[U], z1[lab], nU, nL) * nU) / N
    p = 1 / (1 + np.exp(-z1)); p_un = p / (p + (1 - p) * (min(nU, U_SUB) / nL))
    pi_en = min(1.0, nL / (p_un[lab].mean() * N))
    hid = ytr[U].sum()
    fl = dict(k_level1=k1, zoom_frac=zoom_frac, n_leaves=len(g), removed_frac=nrem / nU,
              removed_hidden_recall=float(ytr[U][sus].sum() / max(1, hid)),
              removed_precision=float(ytr[U][sus].mean()) if nrem else np.nan,
              pi_FLMPE=pi_fl, pi_BBE=pi_bbe, pi_EN=pi_en)
    print("   ", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in fl.items()}, f"pi_true={true_pi:.5f}", flush=True)
    for name, NEG in (("BaggingPU-SIGN", U), ("FL-clean", CLEAN), ("Score-clean", SCLEAN), ("PPR-clean", PCLEAN)):
        res = evaluate(bag_pu(lab, NEG, rng, seed), excl)
        hr = float(ytr[NEG].sum() / max(1, hid))
        for split, r in res.items():
            rows.append(dict(model=name, eval=split, **info, **fl, hidden_kept=hr, **r))
        print(f"{name:15s} d={delay} c={c} s={seed} nL={nL} hiddenKept={hr:.3f} AUPRC={res['all']['auprc']:.4f} "
              f"new={res['new']['auprc']:.4f} R@1%={res['all']['recall_at_1pct']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(f"{R}/adaptive_floptics_raw_{TAG}.csv", index=False)
print("elapsed", time.time() - t0)
