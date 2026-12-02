"""Step 9: neural graph baselines on HI-Small (same scenarios / labelled sets / evaluation as 08).

Backbone: directed SIGN (Frasca et al. 2020): precomputed [X, A_in X, A_out X, and the four 2-hop
directed combinations] (06a_cache_graph_features.py) -> MLP (2 x 256, BatchNorm, dropout 0.2).
Mini-batch training: 1,000 steps of 2,048 nodes (Adam 1e-3).

  GNN-Supervised : true labels, no delay (reference; stands in for a supervised AML GNN such as Multi-GNN)
  GNN-Naive      : labelled vs unlabelled, balanced BCE
  nnPU-GNN(pi*)  : non-negative PU risk (Kiryo et al. 2017) with the TRUE prior (oracle, not available)
  nnPU-GNN(BBE)  : nnPU with the BBE-estimated prior (practical)
  nnPU-GNN(EN)   : nnPU with the Elkan-Noto prior (practical)
  PU-GNN-style   : nnPU(BBE) + structural regularisation (squared difference of predicted probabilities across
                   sampled train edges). Simplified re-implementation in the spirit of graph PU methods
                   (PU-GNN/GRAB use graph structure in the PU risk); not the authors' code.
  PU-Detector-style : Louvain communities (igraph) on the train graph; reliable positives = unlabelled members
                   of communities with >= 20% labelled members (size >= 3); reliable negatives = unlabelled
                   nodes below the (1 - 5*pi_BBE) quantile of the naive score; BCE on P+RP vs RN.
                   Simplified re-implementation of Wang et al. (TKDD 2024) with an MLP-on-SIGN backbone.
usage: python 09_gnn_baselines.py [comma-separated seeds, e.g. 0 or 0,1,2]
"""
import sys, time, itertools, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "./code")
from common import *
import scipy.sparse as sps, torch, torch.nn as nn, torch.nn.functional as F, igraph as ig

torch.set_num_threads(2)
SEEDS = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, 1, 2]
STEPS, BS = 1000, 2048
Str = torch.from_numpy(np.load(f"{D}/sign_train.npy"))
Ste = torch.from_numpy(np.load(f"{D}/sign_test.npy"))
mu, sd = Str.mean(0), Str.std(0) + 1e-6
Str, Ste = (Str - mu) / sd, (Ste - mu) / sd
A = sps.load_npz(f"{D}/adj_train.npz").tocoo()
C = np.flatnonzero(np.asarray(sps.load_npz(f"{D}/adj_train.npz").sum(1)).ravel() > 0)
E = np.stack([A.row[A.row < A.col], A.col[A.row < A.col]], 1)
t0 = time.time()
g = ig.Graph(n=A.shape[0], edges=E.tolist())
comm = np.array(g.community_multilevel().membership)
print(f"louvain {time.time() - t0:.0f}s, communities={comm.max() + 1}", flush=True)
true_pi = float(ytr[C].mean())


class MLP(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def nnpu(logit_p, logit_u, pi):
    rp = torch.sigmoid(-logit_p).mean()
    rn = torch.sigmoid(logit_u).mean() - pi * torch.sigmoid(logit_p).mean()
    return (pi * rp + rn) if rn >= 0 else -rn


def train(pos, neg, seed, loss="bce", pi=None, reg=0.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = MLP(Str.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
    for step in range(STEPS):
        m.train()
        if loss == "bce":   # balanced mini-batch
            ip = rng.choice(pos, BS // 2); iu = rng.choice(neg, BS // 2)
        else:               # nnPU: positives + uniform unlabelled
            ip = rng.choice(pos, min(BS // 4, len(pos) * 4)); iu = rng.choice(neg, BS)
        idx = torch.from_numpy(np.concatenate([ip, iu]))
        out = m(Str[idx])
        lp, lu = out[:len(ip)], out[len(ip):]
        if loss == "bce":
            l = F.binary_cross_entropy_with_logits(out, torch.cat([torch.ones(len(ip)), torch.zeros(len(iu))]))
        else:
            l = nnpu(lp, lu, pi)
        if reg > 0:
            e = E[rng.integers(0, len(E), 1024)]
            pa = torch.sigmoid(m(Str[torch.from_numpy(e[:, 0])])); pb = torch.sigmoid(m(Str[torch.from_numpy(e[:, 1])]))
            l = l + reg * ((pa - pb) ** 2).mean()
        opt.zero_grad(); l.backward(); opt.step()
    m.eval()
    return m


@torch.no_grad()
def score(m, X):
    return torch.cat([m(X[i:i + 65536]) for i in range(0, len(X), 65536)]).numpy()


def bbe(kU, kL, nU, nL, delta=0.1):
    keys = np.unique(np.concatenate([kU, kL]))[::-1]
    qU = np.searchsorted(np.sort(-kU), -keys, side="right") / nU
    qL = np.searchsorted(np.sort(-kL), -keys, side="right") / nL
    cU, cL = np.sqrt(np.log(4 / delta) / (2 * nU)), np.sqrt(np.log(4 / delta) / (2 * nL))
    ub = (qU + cU) / np.maximum(qL - cL, 1e-12); ub[qL - cL <= 0] = np.inf
    ok = qL > 0
    j = int(np.argmin(ub)) if np.isfinite(ub).any() else int(np.flatnonzero(ok)[np.argmin(qU[ok] / qL[ok])])
    return min(1.0, qU[j] / max(qL[j], 1e-12))


rows, OUT = [], f"{R}/gnn_grid_s{'-'.join(map(str, SEEDS))}.csv"


def log(model, info, res, extra=None):
    for split, r in res.items():
        rows.append(dict(model=model, eval=split, **info, **(extra or {}), **r))
    print(f"{model:18s} d={info['delay_days']} c={info['c']} s={info['seed']} nL={info['n_labelled']} "
          f"AUPRC={res['all']['auprc']:.4f} new={res['new']['auprc']:.4f} R@1%={res['all']['recall_at_1pct']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


pos0, neg0 = C[ytr[C] == 1], C[ytr[C] == 0]
for seed in SEEDS:
    t1 = time.time()
    log("GNN-Supervised", dict(delay_days=0, c=1.0, seed=seed, n_labelled=len(pos0)),
        evaluate(score(train(pos0, neg0, seed), Ste), tr.acct_idx.values[pos0]))
    print(f"   {time.time() - t1:.0f}s", flush=True)

for delay, c, seed in itertools.product([0, 1, 2], [1.0, 0.10, 0.05, 0.01], SEEDS):
    t1 = time.time()
    s, lab, rng, disc = scenario(delay, c, seed)
    U = C[s[C] == 0]; nL, nU = len(lab), len(U)
    excl = tr.acct_idx.values[lab]
    info = dict(delay_days=delay, c=c, seed=seed, n_labelled=nL, discovered_frac=disc, pi_true=true_pi)
    # naive (2-fold OOF for priors + a full model for test)
    fold = rng.integers(0, 2, len(s)); z = np.zeros(len(s))
    for k in range(2):
        L = lab[fold[lab] != k]; Uk = U[fold[U] != k]
        mk = train(L, Uk, seed * 10 + k)
        tst = C[fold[C] == k]; z[tst] = score(mk, Str[tst])
    pi_bbe = (nL + bbe(z[U], z[lab], nU, nL) * nU) / len(C)
    p = 1 / (1 + np.exp(-z)); p_un = p / (p + (1 - p) * (nU / nL))   # balanced batches -> undo
    pi_en = float(min(0.5, nL / (p_un[lab].mean() * len(C))))
    info.update(pi_BBE=pi_bbe, pi_EN=pi_en)
    m = train(lab, U, seed)
    log("GNN-Naive", info, evaluate(score(m, Ste), excl))
    zfull = score(m, Str)
    for name, pi in (("nnPU-GNN(pi*)", true_pi), ("nnPU-GNN(BBE)", pi_bbe), ("nnPU-GNN(EN)", pi_en)):
        pi_u = min(0.5, max(1e-4, (pi * len(C) - nL) / nU))     # prior among the unlabelled
        log(name, info, evaluate(score(train(lab, U, seed, loss="nnpu", pi=pi_u), Ste), excl), dict(pi_used=pi))
    pi_u = min(0.5, max(1e-4, (pi_bbe * len(C) - nL) / nU))
    log("PU-GNN-style", info, evaluate(score(train(lab, U, seed, loss="nnpu", pi=pi_u, reg=1.0), Ste), excl))
    # PU-Detector-style
    cl = pd.DataFrame({"c": comm[C], "s": s[C]}).groupby("c").s.agg(["sum", "size"])
    good = cl.index[(cl["size"] >= 3) & (cl["sum"] / cl["size"] >= 0.2)]
    RP = U[np.isin(comm[U], good)]
    thr = np.quantile(zfull[U], max(0.5, 1 - 5 * pi_bbe))
    RN = U[zfull[U] < thr]
    RN = np.setdiff1d(RN, RP)
    log("PU-Detector-style", info, evaluate(score(train(np.concatenate([lab, RP]), RN, seed), Ste), excl),
        dict(n_RP=len(RP), RP_precision=float(ytr[RP].mean()) if len(RP) else np.nan, RN_posrate=float(ytr[RN].mean())))
    print(f"   scenario {time.time() - t1:.0f}s pi_BBE={pi_bbe:.4f} pi_EN={pi_en:.4f} true={true_pi:.4f}", flush=True)
print("done", time.time() - t0)
