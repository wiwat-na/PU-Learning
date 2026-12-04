"""Step 16: build features for arbitrary time windows (forward-chaining folds, non-overlapping tuning split).

usage: python 16_build_windows.py SRC_DIR OUT_DIR name:lo:hi [name:lo:hi ...]     (lo, hi in days, hi exclusive)
Writes OUT_DIR/{accounts,tx}.parquet (links to SRC_DIR copies), feat_<name>.parquet, sign_<name>.npy, adj_<name>.npz.
The quantile transform for the SIGN input is fitted on the window called "train" only (no information from later windows).
"""
import sys, os, shutil, importlib.util, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scipy.sparse as sps, torch
from sklearn.preprocessing import QuantileTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("feat02", os.path.join(HERE, "02_features.py"))
feat02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(feat02)
import gnn

SRC, OUT = sys.argv[1], sys.argv[2]
WIN = {a.split(":")[0]: (int(float(a.split(":")[1]) * 1440), int(float(a.split(":")[2]) * 1440)) for a in sys.argv[3:]}
assert "train" in WIN
os.makedirs(OUT, exist_ok=True)
for f in ("accounts.parquet", "tx.parquet"):
    if not os.path.exists(f"{OUT}/{f}"):
        shutil.copy(f"{SRC}/{f}", f"{OUT}/{f}")
tx = pd.read_parquet(f"{SRC}/tx.parquet")
n = len(pd.read_parquet(f"{SRC}/accounts.parquet"))

feats = {}
for name, (lo, hi) in WIN.items():
    f, idx = feat02.snapshot(tx, n, lo, hi)
    w = tx[(tx.t_min >= lo) & (tx.t_min < hi) & (tx.label == 1)]
    yw = np.zeros(n, np.int8); yw[w.s.values] = 1; yw[w.d.values] = 1
    f = f.astype(np.float32); f.insert(0, "y_window", yw[idx]); f.insert(0, "acct_idx", idx)
    f.to_parquet(f"{OUT}/feat_{name}.parquet", index=False)
    feats[name] = f
    print(name, (lo // 1440, hi // 1440), f.shape, "mules", int(f.y_window.sum()), flush=True)

FEATS = [c for c in feats["train"].columns if c not in ("acct_idx", "y_window")]
qt = QuantileTransformer(n_quantiles=200, subsample=200_000, random_state=0, output_distribution="normal")
qt.fit(np.nan_to_num(feats["train"][FEATS].values, nan=-1))
gnn.WINDOWS.update(WIN)
for name, df in feats.items():
    x = torch.from_numpy(qt.transform(np.nan_to_num(df[FEATS].values, nan=-1)).astype(np.float32))
    np.save(f"{OUT}/sign_{name}.npy", gnn.sign_features(x, *gnn.load_graph(name, df, tx)).numpy().astype(np.float32))
    lo, hi = WIN[name]
    pos = np.full(n, -1); pos[df.acct_idx.values] = np.arange(len(df))
    w = tx[(tx.t_min >= lo) & (tx.t_min < hi) & (tx.s != tx.d)]
    A = sps.coo_matrix((np.ones(len(w), np.float32), (pos[w.s.values], pos[w.d.values])), shape=(len(df), len(df))).tocsr()
    sps.save_npz(f"{OUT}/adj_{name}.npz", ((A + A.T) > 0).astype(np.float32).tocsr())
print("ok", OUT)
