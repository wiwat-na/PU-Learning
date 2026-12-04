"""Label-free density filters compared with inverted FLOPTICS (checklist item 5.4).

Every filter is fitted on the training window only and marks a "dense core" of ordinary accounts. To make the
comparison fair, each filter's core is matched to the same training coverage as FLOPTICS (share of training
candidates in the core); test accounts are then assigned with the training-window model.

  kNN2    : distance to the k-th nearest training neighbour in the same 2-D PCA embedding (smaller = denser)
  kNN10   : the same in a 10-D PCA embedding (higher-dimensional density, item 11.1)
  DBSCAN  : sklearn DBSCAN on a training subsample in the 2-D embedding; eps chosen by bisection so that the
            share of subsample points in clusters matches the target coverage; points are assigned to the core
            if a core sample lies within eps
  OPTICS  : sklearn OPTICS on a smaller training subsample (it is much slower), DBSCAN-style extraction with eps
            chosen by bisection to match the coverage; assignment as for DBSCAN using OPTICS core points
"""
import time
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN, OPTICS, cluster_optics_dbscan

K_NN, MIN_SAMPLES = 50, 50
REF_N, DBSCAN_N, OPTICS_N = 100_000, 30_000, 20_000


def _knn_core(Ztr, Zte, coverage, rng):
    ref = Ztr[rng.choice(len(Ztr), min(REF_N, len(Ztr)), replace=False)]
    nn = NearestNeighbors(n_neighbors=K_NN).fit(ref)
    dtr = nn.kneighbors(Ztr, return_distance=True)[0][:, -1]
    thr = np.quantile(dtr, coverage)
    dte = nn.kneighbors(Zte, return_distance=True)[0][:, -1]
    return dtr <= thr, dte <= thr


def _assign(core_pts, eps, Z):
    if len(core_pts) == 0:
        return np.zeros(len(Z), bool)
    d = NearestNeighbors(n_neighbors=1).fit(core_pts).kneighbors(Z)[0][:, 0]
    return d <= eps


def _bisect(cover_fn, lo, hi, target, it=25):
    for _ in range(it):
        mid = (lo + hi) / 2
        if cover_fn(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _dbscan_core(Ztr, Zte, coverage, rng):
    S = Ztr[rng.choice(len(Ztr), min(DBSCAN_N, len(Ztr)), replace=False)]
    d50 = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(S).kneighbors(S)[0][:, -1]

    def fit(eps):
        return DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit(S)

    hi = float(np.quantile(d50, min(0.95, coverage + 0.3)))      # bounded eps keeps DBSCAN's neighbour lists small
    eps = _bisect(lambda e: (fit(e).labels_ >= 0).mean(), 1e-6, hi, coverage, it=16)
    m = fit(eps)
    core_pts = S[m.core_sample_indices_]
    return _assign(core_pts, eps, Ztr), _assign(core_pts, eps, Zte)


def _optics_core(Ztr, Zte, coverage, rng):
    S = Ztr[rng.choice(len(Ztr), min(OPTICS_N, len(Ztr)), replace=False)]
    op = OPTICS(min_samples=MIN_SAMPLES, max_eps=np.inf, cluster_method="dbscan", eps=None).fit(S)

    def lab(eps):
        return cluster_optics_dbscan(reachability=op.reachability_, core_distances=op.core_distances_,
                                     ordering=op.ordering_, eps=eps)

    fin = op.core_distances_[np.isfinite(op.core_distances_)]
    eps = _bisect(lambda e: (lab(e) >= 0).mean(), 1e-6, float(np.quantile(fin, 0.999)), coverage)
    core_pts = S[op.core_distances_ <= eps]
    return _assign(core_pts, eps, Ztr), _assign(core_pts, eps, Zte)


def fit_all(Z2tr, Z2te, Z10tr, Z10te, coverage, seed=0):
    """Return {name: (train_core_mask, test_core_mask, fit_seconds)} for the label-free alternatives."""
    out = {}
    for name, fn, a, b in (("kNN2", _knn_core, Z2tr, Z2te), ("kNN10", _knn_core, Z10tr, Z10te),
                           ("DBSCAN", _dbscan_core, Z2tr, Z2te), ("OPTICS", _optics_core, Z2tr, Z2te)):
        t0 = time.time()
        tr_m, te_m = fn(a, b, coverage, np.random.default_rng(seed))
        out[name] = (tr_m, te_m, time.time() - t0)
        print(f"density filter {name}: train core {tr_m.mean():.3f} test core {te_m.mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
    return out
