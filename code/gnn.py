"""Directed GraphSAGE (mean aggregation over in- and out-neighbours separately, plus self),
full-batch on CPU with torch sparse ops. Inductive: trained on the train-window graph,
applied to the test-window graph. No PyG needed.

Losses:
  bce   : class-balanced BCE on given 0/1 labels (supervised oracle or naive PU)
  nnpu  : non-negative PU risk (Kiryo et al., NeurIPS 2017) with class prior pi, sigmoid loss
"""
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.preprocessing import QuantileTransformer

D = "./data"
DAY = 1440
WINDOWS = {"train": (0, 5 * DAY), "val": (2 * DAY, 7 * DAY), "test": (5 * DAY, 10 * DAY)}
torch.set_num_threads(4)


def norm_adj(src, dst, n):
    """Row-normalised sparse matrix: (A x)_i = mean over j with edge i<-j of x_j."""
    key = np.unique(np.stack([dst, src], 1), axis=0)  # unique directed pairs, row = receiver
    deg = np.bincount(key[:, 0], minlength=n).astype(np.float32)
    val = 1.0 / deg[key[:, 0]]
    return torch.sparse_coo_tensor(torch.from_numpy(key.T.copy()), torch.from_numpy(val), (n, n)).coalesce().to_sparse_csr()


def load_graph(name, feat_df, tx):
    lo, hi = WINDOWS[name]
    idx = feat_df.acct_idx.values
    pos = np.full(max(idx.max() + 1, tx[["s", "d"]].values.max() + 1), -1, np.int64)
    pos[idx] = np.arange(len(idx))
    w = tx[(tx.t_min >= lo) & (tx.t_min < hi) & (tx.s != tx.d)]
    s, d = pos[w.s.values], pos[w.d.values]
    n = len(idx)
    A_in = norm_adj(s, d, n)    # aggregate senders into receiver
    A_out = norm_adj(d, s, n)   # aggregate receivers into sender
    return A_in, A_out


class SAGE(nn.Module):
    def __init__(self, d_in, d_h=64, layers=2, dropout=0.2, emb_dim=2):
        super().__init__()
        self.lins = nn.ModuleList()
        d = d_in
        for _ in range(layers):
            self.lins.append(nn.Linear(3 * d, d_h))
            d = d_h
        self.bottleneck = nn.Linear(d_h, emb_dim)   # 2-D embedding used by FLOPTICS
        self.out = nn.Linear(d_h + emb_dim, 1)
        self.dropout = dropout

    def forward(self, x, A_in, A_out, return_emb=False):
        h = x
        for lin in self.lins:
            h = torch.cat([h, A_in @ h, A_out @ h], 1)
            h = F.relu(lin(h))
            h = F.dropout(h, self.dropout, self.training)
        z = self.bottleneck(h)
        logit = self.out(torch.cat([h, z], 1)).squeeze(1)
        return (logit, z, h) if return_emb else logit


def nnpu_loss(logit, s, pi, beta=0.0, gamma=1.0):
    """Kiryo et al. 2017, sigmoid loss l(z, y) = sigmoid(-y z)."""
    p, u = s == 1, s == 0
    lp = torch.sigmoid(-logit[p]).mean()          # positives as +1
    lp_neg = torch.sigmoid(logit[p]).mean()       # positives as -1
    lu_neg = torch.sigmoid(logit[u]).mean()       # unlabelled as -1
    neg_risk = lu_neg - pi * lp_neg
    if neg_risk < -beta:
        return -gamma * neg_risk, pi * lp + neg_risk  # gradient ascent step on negative risk
    return pi * lp + neg_risk, None


def train(model, x, A_in, A_out, y, loss="bce", pi=None, epochs=150, lr=0.01, seed=0, mask=None):
    """mask: boolean array, loss only on these nodes (e.g. P + reliable negatives); all nodes still pass messages."""
    torch.manual_seed(seed)
    m = torch.ones(len(y), dtype=torch.bool) if mask is None else torch.from_numpy(mask)
    y = np.where(mask, y, 0) if mask is not None else y
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    yt = torch.from_numpy(y.astype(np.float32))
    if loss == "bce":
        npos = max(1.0, float(y[m.numpy()].sum()))
        pw = torch.tensor((float(m.sum()) - npos) / npos)
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        logit = model(x, A_in, A_out)
        if loss == "bce":
            l = F.binary_cross_entropy_with_logits(logit[m], yt[m], pos_weight=pw)
        else:
            l, _ = nnpu_loss(logit[m], yt[m], pi)
        l.backward()
        opt.step()
    return model


@torch.no_grad()
def predict(model, x, *A):
    model.eval()
    logit, z, h = model(x, *A, return_emb=True)
    return logit.numpy(), z.numpy(), h.numpy()


def prep_features(tr, te, feats):
    qt = QuantileTransformer(n_quantiles=200, subsample=200_000, random_state=0, output_distribution="normal")
    Xtr = qt.fit_transform(np.nan_to_num(tr[feats].values, nan=-1)).astype(np.float32)
    Xte = qt.transform(np.nan_to_num(te[feats].values, nan=-1)).astype(np.float32)
    return torch.from_numpy(Xtr), torch.from_numpy(Xte)


# ---------------- SIGN (Frasca et al. 2020): precomputed directed multi-hop aggregation + MLP ----------------
# Much faster on CPU than message passing per epoch (2 s/epoch for SAGE on 512k nodes); used in 05.
@torch.no_grad()
def sign_features(x, A_in, A_out):
    hi, ho = A_in @ x, A_out @ x
    return torch.cat([x, hi, ho, A_in @ hi, A_out @ ho, A_in @ ho, A_out @ hi], 1)


class SIGN(nn.Module):
    def __init__(self, d_in, d_h=128, dropout=0.2, emb_dim=2):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d_in, d_h), nn.Linear(d_h, d_h)
        self.bottleneck = nn.Linear(d_h, emb_dim)
        self.out = nn.Linear(d_h + emb_dim, 1)
        self.dropout = dropout

    def forward(self, x, *_, return_emb=False):
        h = F.dropout(F.relu(self.l1(x)), self.dropout, self.training)
        h = F.dropout(F.relu(self.l2(h)), self.dropout, self.training)
        z = self.bottleneck(h)
        logit = self.out(torch.cat([h, z], 1)).squeeze(1)
        return (logit, z, h) if return_emb else logit


def train_sampled(model, x, y, loss="bce", pi=None, epochs=100, lr=0.005, seed=0, mask=None, n_neg=50_000):
    """Each epoch: all positives (y=1 within mask) + a fresh uniform sample of n_neg other mask nodes.
    Uniform sampling keeps the nnPU unlabelled risk unbiased; BCE uses balanced pos_weight."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = np.ones(len(y), bool) if mask is None else mask
    P = np.flatnonzero(m & (y == 1))
    N = np.flatnonzero(m & (y == 0))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    yt = torch.from_numpy(y.astype(np.float32))
    for ep in range(epochs):
        model.train()
        idx = torch.from_numpy(np.concatenate([P, rng.choice(N, min(n_neg, len(N)), replace=False)]))
        opt.zero_grad()
        logit = model(x[idx])
        yy = yt[idx]
        if loss == "bce":
            pw = torch.tensor((len(idx) - len(P)) / max(1, len(P)), dtype=torch.float32)
            l = F.binary_cross_entropy_with_logits(logit, yy, pos_weight=pw)
        else:
            l, _ = nnpu_loss(logit, yy, pi)
        l.backward()
        opt.step()
    return model
