"""Step 20: runtime and peak memory of the label-free density methods on the same embedding (checklist 11.8).

All methods run on the HI-Small training-window 2-D PCA embedding of the candidate accounts (the same input as the
inverted-FLOPTICS filter), each in its own process so that peak memory (max RSS) is measured per method.
usage: python 20_density_runtime.py   -> results/density_runtime.csv
"""
import os, sys, json, subprocess, time, resource
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("MULE_ROOT", ".")
D = os.environ.get("MULE_D", "./data")
EMB = os.environ.get("MULE_EMB", "/tmp/density_runtime_Z.npy")


def child(method, n):
    sys.path.insert(0, HERE)
    Z = np.load(EMB)
    Z = Z[np.random.default_rng(0).choice(len(Z), min(n, len(Z)), replace=False)]
    base = _hwm()
    t0 = time.time()
    if method == "FLOPTICS":
        from floptics import FLOPTICS
        FLOPTICS(bin_size=100, min_pts=max(10, int(5000 * len(Z) / 400_000)), eps=1.0, weighted=True).fit(Z)
    elif method == "kNN":
        from sklearn.neighbors import NearestNeighbors
        NearestNeighbors(n_neighbors=50).fit(Z).kneighbors(Z)
    elif method == "DBSCAN":
        from sklearn.cluster import DBSCAN
        from sklearn.neighbors import NearestNeighbors
        eps = float(np.quantile(NearestNeighbors(n_neighbors=50).fit(Z[:20000]).kneighbors(Z[:20000])[0][:, -1], 0.2))
        DBSCAN(eps=eps, min_samples=50).fit(Z)
    elif method == "OPTICS":
        from sklearn.cluster import OPTICS
        OPTICS(min_samples=50).fit(Z)
    sec = time.time() - t0
    peak = _hwm()
    print(json.dumps(dict(method=method, n=len(Z), seconds=sec, peak_rss_mb=peak / 1024, extra_rss_mb=(peak - base) / 1024)))


def _hwm():
    """peak resident set size of this process in KB (VmHWM; unlike ru_maxrss it is not inherited across exec)."""
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


if __name__ == "__main__":
    if len(sys.argv) > 2:
        child(sys.argv[1], int(sys.argv[2])); sys.exit()
    import scipy.sparse as sps
    from sklearn.decomposition import PCA
    S = np.load(f"{D}/sign_train.npy", mmap_mode="r")
    C = np.flatnonzero(np.asarray(sps.load_npz(f"{D}/adj_train.npz").sum(1)).ravel() > 0)
    X = np.asarray(S[C])
    np.save(EMB, PCA(2, random_state=0).fit(X[::10]).transform(X))
    del X
    rows = []
    for method, sizes in (("FLOPTICS", (20_000, 100_000, 10**9)), ("kNN", (20_000, 100_000, 10**9)),
                          ("DBSCAN", (20_000, 100_000)), ("OPTICS", (5_000, 20_000))):
        for n in sizes:
            try:
                out = subprocess.run([sys.executable, "-I", __file__, method, str(n)], capture_output=True, text=True,
                                     timeout=3600, env={**os.environ})
                rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
            except Exception as e:
                rows.append(dict(method=method, n=n, error=str(e)[:200]))
            print(rows[-1], flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(f"{ROOT}/results/density_runtime.csv", index=False)
