"""Step 5: GNN baselines + FLOPTICS on the GNN's 2-D embedding. Same scenarios/labelled sets as 03/04.

Models (directed GraphGNN, gnn.py, full-batch, 150 epochs):
  GNN-Oracle   : true labels, no delay (reference)
  GNN-Naive    : labelled vs everything else (balanced BCE)
  GNN-nnPU(pi*)  : nnPU with the TRUE prior (oracle prior, not available in practice)
  GNN-nnPU(5pi*) : nnPU with a 5x overestimated prior (what Elkan-Noto gave in step 3)
  GNN-nnPU(FL)   : nnPU with the FLOPTICS-estimated prior
  GNN-FL-RN    : Naive GNN -> 2-D bottleneck embedding of train nodes -> FLOPTICS ->
                  reliable negatives = unlabelled nodes in dense clusters without labelled positives ->
                  retrain GNN with loss on P + RN only
  GNN-Score-RN : control: same number of RN taken as the lowest Naive-GNN scores
Priors: FL-BBE over FLOPTICS regions (clusters, each noise bin alone) ordered by mean naive logit,
        BBE on the naive logit, Elkan-Noto.
NOTE: the naive model's scores on its own training nodes are in-sample (not out-of-fold).
"""
import sys, time, itertools, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "./code")
from common import acc, tr, te, FEATS, ytr, scenario, evaluate, R
from gnn import *
from floptics import FLOPTICS

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
MIN_PTS = 200
SCEN = list(itertools.product([0, 1, 2], [1.0, 0.10, 0.05, 0.01], range(3)))
TAG = f"ep{EPOCHS}"
if len(sys.argv) > 2 and sys.argv[2] == "quick":
    SCEN = [(1, 0.10, 0), (0, 0.01, 0)]
    TAG += "_quick"

tx = pd.read_parquet(f"{D}/tx.parquet", columns=["t_min", "s", "d"])
A_tr = load_graph("train", tr, tx)
A_te = load_graph("test", te, tx)
x_tr, x_te = prep_features(tr, te, FEATS)
x_tr, x_te = sign_features(x_tr, *A_tr), sign_features(x_te, *A_te)  # SIGN: 2-hop directed aggregation
A_tr = A_te = ()
true_pi = ytr.mean()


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


def run(y, seed, loss="bce", pi=None, mask=None):
    m = SIGN(x_tr.shape[1])
    train_sampled(m, x_tr, y, loss=loss, pi=pi, epochs=EPOCHS, seed=seed, mask=mask)
    return m


rows = []


def log(model, info, res, extra=None):
    for split, r in res.items():
        rows.append(dict(model=model, eval=split, **info, **(extra or {}), **r))
    print(f"{model:16s} d={info['delay_days']} c={info['c']} s={info['seed']} nL={info['n_labelled']} "
          f"AUPRC={res['all']['auprc']:.4f} new={res['new']['auprc']:.4f} R@1%={res['all']['recall_at_1pct']:.3f} "
          f"{'' if not extra else {k: round(v, 5) if isinstance(v, float) else v for k, v in extra.items()}}", flush=True)
    pd.DataFrame(rows).to_csv(f"{R}/gnn_raw_{TAG}.csv", index=False)


t0 = time.time()
excl0 = tr.acct_idx.values[ytr == 1]
for seed in range(3 if "quick" not in TAG else 1):
    m = run(ytr, seed)
    log("GNN-Oracle", dict(delay_days=0, c=1.0, seed=seed, n_labelled=int(ytr.sum())),
        evaluate(predict(m, x_te, *A_te)[0], excl0))
print("oracle time", time.time() - t0, flush=True)

for delay, c, seed in SCEN:
    s, lab, rng, disc = scenario(delay, c, seed)
    nL, U = len(lab), np.flatnonzero(s == 0)
    nU = len(U)
    excl = tr.acct_idx.values[lab]
    info = dict(delay_days=delay, c=c, seed=seed, n_labelled=nL, discovered_frac=disc, pi_true=true_pi)

    # naive
    m = run(s, seed)
    log("GNN-Naive", info, evaluate(predict(m, x_te, *A_te)[0], excl))
    lg, z, _ = predict(m, x_tr, *A_tr)

    # FLOPTICS on the 2-D bottleneck
    f = FLOPTICS(bin_size=100, min_pts=MIN_PTS, eps=1.0, weighted=True).fit(z)
    cl = f.labels_
    region = np.where(cl >= 0, cl, f.bin_label_.max() + 1 + f.point_bin_)
    g = pd.DataFrame({"r": region, "s": s, "lg": lg}).groupby("r").agg(L=("s", "sum"), n=("s", "size"), mlg=("lg", "mean"))
    noise_r = g.index > f.bin_label_.max()
    rn_r = g.index[(~noise_r) & (g.L == 0)]
    RN = U[np.isin(region[U], rn_r)]
    rk = g.mlg.reindex(region).values
    piU_fl = bbe(rk[U], rk[lab], nU, nL)
    pi_fl = (nL + piU_fl * nU) / len(s)
    pi_bbe = (nL + bbe(lg[U], lg[lab], nU, nL) * nU) / len(s)
    p = 1 / (1 + np.exp(-lg))
    p_un = p / (p + (1 - p) * (nU / nL))       # undo class weighting
    pi_en = min(1.0, nL / (p_un[lab].mean() * len(s)))
    fl_info = dict(n_clusters=int(f.bin_label_.max() + 1), noise_frac=float((cl < 0).mean()),
                   pi_FLBBE=pi_fl, pi_BBE=pi_bbe, pi_EN=pi_en,
                   RN_frac=len(RN) / nU, RN_pos_rate=float(ytr[RN].mean()) if len(RN) else np.nan)
    print("   ", {k: round(v, 5) if isinstance(v, float) else v for k, v in fl_info.items()}, f"true_pi={true_pi:.5f}", flush=True)

    if len(RN) > 0:
        mask = np.zeros(len(s), bool); mask[lab] = True; mask[RN] = True
        m2 = run(s, seed, mask=mask)
        log("GNN-FL-RN", info, evaluate(predict(m2, x_te, *A_te)[0], excl), fl_info)
        SR = U[np.argsort(lg[U])[:len(RN)]]
        mask = np.zeros(len(s), bool); mask[lab] = True; mask[SR] = True
        m3 = run(s, seed, mask=mask)
        log("GNN-Score-RN", info, evaluate(predict(m3, x_te, *A_te)[0], excl),
            dict(RN_pos_rate=float(ytr[SR].mean())))

    for name, pi in (("GNN-nnPU(pi*)", true_pi), ("GNN-nnPU(5pi*)", 5 * true_pi), ("GNN-nnPU(FL)", pi_fl)):
        m4 = run(s, seed, loss="nnpu", pi=float(min(pi, 0.5)))
        log(name, info, evaluate(predict(m4, x_te, *A_te)[0], excl), dict(pi_used=float(pi)))
print("elapsed", time.time() - t0)
