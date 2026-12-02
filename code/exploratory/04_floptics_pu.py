"""Step 4: FLOPTICS-guided PU on HI-Small, same protocol as 03_baselines.py.

Embedding (2-D, per scenario): z1 = out-of-fold naive-PU LightGBM logit, z2 = first principal
component of the quantile-normalised account features (label-free structure axis).
FLOPTICS (weighted extension, bin_size=100) partitions the embedding into dense regions + noise.

Negative-set strategies (final model = class-balanced LightGBM, P vs chosen negatives):
  FL-RN    : reliable negatives = unlabelled accounts in dense FLOPTICS clusters with no labelled positive
  FL-clean : unlabelled minus "suspicious" regions (noise bins + clusters whose labelled share >= unlabelled share)
  Score-clean (control): unlabelled minus the top-q OOF-score accounts, q = fraction FL-clean removed
           -> tells whether the density grid adds anything beyond the score itself
Class-prior estimators (pi of the train window):
  EN       : Elkan-Noto c_hat = mean OOF probability of labelled positives
  BBE      : Garg et al. 2021 top-bin estimator on the OOF score (labelled vs unlabelled CDFs)
  FL-BBE   : same estimator, but over FLOPTICS regions (clusters, each noise bin alone) ordered by mean score
"""
import sys, json, time, itertools, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "./code")
from common import *
from floptics import FLOPTICS
from sklearn.preprocessing import QuantileTransformer
from sklearn.decomposition import PCA

MIN_PTS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
EPS = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
TAG = f"mp{MIN_PTS}_eps{EPS}"
SCEN = list(itertools.product([0, 1, 2], [1.0, 0.10, 0.05, 0.01], range(3)))
if len(sys.argv) > 3 and sys.argv[3] == "quick":
    SCEN = [(1, 0.10, 0), (0, 0.01, 0), (2, 0.05, 0)]
    TAG += "_quick"

Xq = QuantileTransformer(n_quantiles=200, subsample=200_000, random_state=0).fit_transform(np.nan_to_num(Xtr, nan=-1))
pc1 = PCA(1, random_state=0).fit(Xq[::5]).transform(Xq)[:, 0]
true_pi = ytr.mean()


def bbe(order_key_U, order_key_L, nU, nL, delta=0.1):
    """Top-bin estimate of the positive share of U. Regions/points are sorted by key (desc)."""
    keys = np.unique(np.concatenate([order_key_U, order_key_L]))[::-1]
    qU = np.searchsorted(np.sort(-order_key_U), -keys, side="right") / nU
    qL = np.searchsorted(np.sort(-order_key_L), -keys, side="right") / nL
    cU = np.sqrt(np.log(4 / delta) / (2 * nU))
    cL = np.sqrt(np.log(4 / delta) / (2 * nL))
    ok = qL > 0
    j = np.argmin(((qU + cU) / np.maximum(qL, 1e-12) * (1 + 0))[ok] + 0 * cL)
    # BBE: choose cut minimising upper bound, report qU/qL at that cut
    ub = (qU + cU) / np.maximum(qL - cL, 1e-12)
    ub[qL - cL <= 0] = np.inf
    j = int(np.argmin(ub)) if np.isfinite(ub).any() else int(np.flatnonzero(ok)[np.argmin(qU[ok] / qL[ok])])
    return min(1.0, qU[j] / max(qL[j], 1e-12))


def to_pi(piU, nL, nU):
    return (nL + piU * nU) / (nL + nU)


rows = []
t0 = time.time()
for delay, c, seed in SCEN:
    s, lab, rng, disc = scenario(delay, c, seed)
    U = np.flatnonzero(s == 0)
    nL, nU = len(lab), len(U)
    excl = tr.acct_idx.values[lab]
    sc = oof_pu_score(s, rng, seed)
    Z = np.c_[sc, pc1]
    f = FLOPTICS(bin_size=100, min_pts=MIN_PTS, eps=EPS, weighted=True).fit(Z)
    cl = f.labels_
    # regions: clusters, and each noise bin is its own region
    region = np.where(cl >= 0, cl, f.bin_label_.max() + 1 + f.point_bin_)
    g = pd.DataFrame({"r": region, "s": s, "sc": sc}).groupby("r").agg(L=("s", "sum"), n=("s", "size"), msc=("sc", "mean"))
    g["NU"] = g.n - g.L
    enrich = (g.L / nL) / (g.NU / nU).clip(lower=1e-12)
    is_noise_region = g.index > f.bin_label_.max()
    rn_regions = g.index[(~is_noise_region) & (g.L == 0)]
    sus_regions = g.index[is_noise_region | (enrich >= 1)]
    in_rn = np.isin(region, rn_regions)
    in_sus = np.isin(region, sus_regions)
    RN = U[in_rn[U]]
    CLEAN = U[~in_sus[U]]
    q = 1 - len(CLEAN) / nU
    SCLEAN = U[sc[U] < np.quantile(sc[U], 1 - q)] if q > 0 else U

    # priors
    p_oof = 1 / (1 + np.exp(-sc))
    # EN: needs unweighted probabilities; balanced training inflates them -> undo the class weight
    w = (nU if nU < U_SUB else U_SUB) / nL
    p_un = p_oof / (p_oof + (1 - p_oof) * w)
    c_hat = p_un[lab].mean()
    pi_en = min(1.0, nL / (c_hat * len(s)))
    pi_bbe = to_pi(bbe(sc[U], sc[lab], nU, nL), nL, nU)
    rk = g.msc.reindex(region).values
    pi_flbbe = to_pi(bbe(rk[U], rk[lab], nU, nL), nL, nU)

    info = dict(delay_days=delay, c=c, seed=seed, n_labelled=nL, discovered_frac=disc, eps=f.eps_,
                n_clusters=int(f.bin_label_.max() + 1), noise_frac=float((cl < 0).mean()),
                pi_true=true_pi, pi_EN=pi_en, pi_BBE=pi_bbe, pi_FLBBE=pi_flbbe)
    for name, NEG in (("FL-RN", RN), ("FL-clean", CLEAN), ("Score-clean", SCLEAN)):
        NEGs = sample(NEG, rng, U_SUB)
        idx = np.concatenate([lab, NEGs])
        score = fit_predict(Xtr[idx], s[idx], Xte, seed)
        res = evaluate(score, excl)
        hidden = ytr[U].sum()
        neg_info = dict(neg_frac_of_U=len(NEG) / nU, neg_pos_rate=float(ytr[NEG].mean()) if len(NEG) else np.nan,
                        hidden_pos_kept=float(ytr[NEG].sum() / max(1, hidden)))
        for split, r in res.items():
            rows.append(dict(model=name, eval=split, **info, **neg_info, **r))
        print(f"{name:11s} d={delay} c={c} s={seed} nL={nL} k={info['n_clusters']} noise={info['noise_frac']:.3f} "
              f"neg={neg_info['neg_frac_of_U']:.3f} posrate={neg_info['neg_pos_rate']:.5f} keptHidden={neg_info['hidden_pos_kept']:.3f} "
              f"AUPRC={res['all']['auprc']:.4f} R@1%={res['all']['recall_at_1pct']:.3f} | pi EN={pi_en:.4f} BBE={pi_bbe:.4f} FLBBE={pi_flbbe:.4f} true={true_pi:.4f}",
              flush=True)
    pd.DataFrame(rows).to_csv(f"{R}/floptics_raw_{TAG}.csv", index=False)
print("elapsed", time.time() - t0)
