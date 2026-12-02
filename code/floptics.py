"""FLOPTICS: grid-based OPTICS clustering, written from scratch from

    W. Sriphum, G. Wills, N. Green. "FLOPTICS: A novel flow cytometry data automated gating
    technique by using of OPTICS clustering technique." COMPLEXIS 2020.

Algorithm (paper, Section 2):
  Step 1  partition every dimension into `bin_size` equal-width bins
  Step 2  keep only the non-empty bins; each bin is one point at its integer grid coordinate
  Step 3  read an unprocessed bin b
  Step 4  if b is a core-bin (|N_eps(b)| >= MinPts): set its core-distance, and for every
          a in N_eps(b) update reachability(a) = max(core-distance(b), dist(a, b)) and
          (re)insert a into OrderSeeds (priority queue ordered by reachability, smallest first);
          mark b processed
  Step 5  read the next bin from OrderSeeds if it is not empty, otherwise the next unprocessed bin
  Step 6  repeat 3-5 until every bin is processed
Clusters are read from the reachability plot by cutting it at eps' (ExtractDBSCAN-Clustering,
Ankerst et al. 1999). The paper picks eps' by eye from the plot; `auto_eps` picks it at the knee
of the sorted reachability curve, and `eps` can still be given by hand.

Only numpy and scipy are needed. Distances are in grid units (1 = one bin width).

Extensions (off by default, NOT in the 2020 paper; they follow its Future Works section):
  weighted=True  a bin's neighbourhood size counts the data points in the neighbour bins rather
                 than the number of bins, so core-bins depend on bin density too.
"""
import heapq
import numpy as np
from scipy.spatial import cKDTree

UNDEFINED = np.inf


class FLOPTICS:
    def __init__(self, bin_size=100, min_pts=10, eps=None, max_eps=6.0, weighted=False):
        """
        bin_size : number of equal-width bins per dimension (paper: 100)
        min_pts  : MinPts (paper: 10)
        eps      : cut level eps' for extracting clusters; None = automatic (knee)
        max_eps  : generating distance used while building the ordering (grid units). Must be
                   >= eps'. A finite value only speeds the run up; reachabilities above it are
                   UNDEFINED (inf), as in the original OPTICS.
        weighted : extension, see module docstring
        """
        self.bin_size, self.min_pts, self.eps = bin_size, min_pts, eps
        self.max_eps, self.weighted = max_eps, weighted

    # ---------- Steps 1-2: grid partitioning ----------
    def _partition(self, X):
        self.lo_ = X.min(0)
        self.hi_ = X.max(0)
        G = self._to_grid(X)
        shape = (self.bin_size,) * X.shape[1]
        key = np.ravel_multi_index(G.T, shape)
        ukey, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        self.bin_keys_ = ukey
        self.bins_ = np.stack(np.unravel_index(ukey, shape), 1).astype(float)
        self.bin_count_ = cnt
        return inv

    def _to_grid(self, X):
        G = np.floor((X - self.lo_) / np.maximum(self.hi_ - self.lo_, 1e-12) * self.bin_size).astype(np.int64)
        return np.clip(G, 0, self.bin_size - 1)

    # ---------- Steps 3-6: OPTICS on bins ----------
    def _optics(self):
        B = self.bins_
        n = len(B)
        tree = cKDTree(B)
        neigh = tree.query_ball_point(B, r=self.max_eps)  # N_eps(b), includes b itself
        w = self.bin_count_ if self.weighted else np.ones(n, int)
        core = np.full(n, UNDEFINED)
        for b in range(n):
            nb = np.asarray(neigh[b])
            d = np.sqrt(((B[nb] - B[b]) ** 2).sum(1))
            o = np.argsort(d)
            cum = np.cumsum(w[nb][o])
            k = np.searchsorted(cum, self.min_pts)  # first position where the count reaches MinPts
            if k < len(o):
                core[b] = d[o[k]]
            neigh[b] = (nb, d)
        reach = np.full(n, UNDEFINED)
        processed = np.zeros(n, bool)
        order = []

        def expand(b):
            nb, d = neigh[b]
            newr = np.maximum(core[b], d)
            for a, r in zip(nb, newr):
                if not processed[a] and r < reach[a]:
                    reach[a] = r
                    heapq.heappush(seeds, (r, a))

        for start in range(n):                      # Step 3 / Step 5 (next unprocessed bin)
            if processed[start]:
                continue
            processed[start] = True
            order.append(start)
            seeds = []
            if np.isfinite(core[start]):            # Step 4
                expand(start)
            while seeds:                            # Step 5: read from OrderSeeds
                r, b = heapq.heappop(seeds)
                if processed[b] or r > reach[b]:
                    continue                        # stale queue entry
                processed[b] = True
                order.append(b)
                if np.isfinite(core[b]):
                    expand(b)
        self.ordering_ = np.asarray(order)
        self.reachability_ = reach
        self.core_distance_ = core

    # ---------- cluster extraction ----------
    def auto_eps(self):
        """Knee of the sorted finite reachability curve (max distance to the chord)."""
        r = np.sort(self.reachability_[np.isfinite(self.reachability_)])
        if len(r) < 3:
            return float(np.sqrt(2))
        x = np.linspace(0, 1, len(r))
        y = (r - r[0]) / max(r[-1] - r[0], 1e-12)
        return float(max(r[int(np.argmax(x - y))], 1.0))

    def extract(self, eps):
        """ExtractDBSCAN-Clustering (Ankerst et al. 1999, Fig. 8) at eps' <= max_eps."""
        lab = np.full(len(self.bins_), -1)
        cid = -1
        for b in self.ordering_:
            if self.reachability_[b] > eps:
                if self.core_distance_[b] <= eps:
                    cid += 1
                    lab[b] = cid
                # else noise
            else:
                lab[b] = cid
        return lab

    def fit(self, X):
        X = np.asarray(X, float)
        inv = self._partition(X)
        self._optics()
        self.eps_ = self.eps if self.eps is not None else self.auto_eps()
        if self.eps_ > self.max_eps:
            raise ValueError("eps must be <= max_eps")
        self.bin_label_ = self.extract(self.eps_)
        self.point_bin_ = inv
        self.labels_ = self.bin_label_[inv]
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_

    def predict(self, X):
        """Assign new points: cluster of their bin if it exists, else of the nearest clustered bin
        within eps', else noise (-1). Uses the grid of the fitted data."""
        X = np.asarray(X, float)
        G = self._to_grid(X).astype(float)
        ok = self.bin_label_ >= 0
        tree = cKDTree(self.bins_[ok])
        d, j = tree.query(G, k=1)
        out = self.bin_label_[ok][j]
        out[d > self.eps_] = -1
        return out

    def plot_reachability(self, ax=None):
        import matplotlib.pyplot as plt
        ax = ax or plt.gca()
        r = self.reachability_[self.ordering_]
        lab = self.bin_label_[self.ordering_]
        finite_max = np.nanmax(np.where(np.isfinite(r), r, np.nan))
        r = np.where(np.isfinite(r), r, finite_max * 1.1)
        ax.bar(np.arange(len(r)), r, width=1.0, color=np.where(lab < 0, "k", "C0"))
        ax.axhline(self.eps_, ls="--", c="r", lw=1)
        ax.set_xlabel("bin (OPTICS order)")
        ax.set_ylabel("reachability distance")
        return ax


if __name__ == "__main__":
    # Reproduces the paper's synthetic set-up (3 bivariate normal clusters, 4 overlap levels, Table 1)
    import time
    from itertools import permutations
    rng = np.random.default_rng(0)
    S = [[[6, 15], [15, 120]], [[2, .3], [.3, 5]], [[3, 2], [2, 10]]]
    M = {1: [(5, 35), (-5, -10), (16, 1)], 2: [(3, 30), (-5, -10), (12, 1)],
         3: [(1, 25), (-5, -10), (8, 1)], 4: [(-1, 20), (-5, -10), (4, 1)]}
    for lvl, means in M.items():
        X = np.vstack([rng.multivariate_normal(m, s, n) for m, s, n in zip(means, S, (5000, 2500, 2500))])
        y = np.repeat([0, 1, 2], [5000, 2500, 2500])
        t = time.time()
        f = FLOPTICS(bin_size=100, min_pts=10).fit(X)
        dt = time.time() - t
        # accuracy as in the paper: best one-to-one mapping of the 3 largest clusters to true labels
        big = [c for c, _ in sorted(((c, (f.labels_ == c).sum()) for c in set(f.labels_) if c >= 0),
                                    key=lambda t: -t[1])[:3]]
        acc = max(np.mean([y[i] == p[big.index(f.labels_[i])] if f.labels_[i] in big else False
                           for i in range(len(y))]) for p in permutations(range(3), len(big)))
        print(f"level {lvl}: bins={len(f.bins_)} eps'={f.eps_:.2f} clusters={f.bin_label_.max() + 1} "
              f"noise={np.mean(f.labels_ < 0):.3f} accuracy={acc:.4f} time={dt * 1000:.0f} ms")
