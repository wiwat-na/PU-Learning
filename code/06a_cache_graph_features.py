"""Cache 2-hop directed SIGN features (train/val/test windows) and undirected adjacency (train/test).
SIGN blocks: [X, A_in X, A_out X, A_in A_in X, A_out A_out X, A_in A_out X, A_out A_in X]; X = quantile-normal
transformed account features (transformer fitted on the train window)."""
import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, './code')
from common import *
from gnn import load_graph, sign_features
import torch, scipy.sparse as sps
from sklearn.preprocessing import QuantileTransformer
va = pd.read_parquet(f"{D}/feat_val.parquet")
tx = pd.read_parquet(f"{D}/tx.parquet", columns=["t_min", "s", "d"])
qt = QuantileTransformer(n_quantiles=200, subsample=200_000, random_state=0, output_distribution="normal")
qt.fit(np.nan_to_num(tr[FEATS].values, nan=-1))
for name, df in (("train", tr), ("val", va), ("test", te)):
    x = torch.from_numpy(qt.transform(np.nan_to_num(df[FEATS].values, nan=-1)).astype(np.float32))
    np.save(f"{D}/sign_{name}.npy", sign_features(x, *load_graph(name, df, tx)).numpy().astype(np.float32))
def adj(name, df):
    lo, hi = {"train": (0, 5 * DAY), "val": (2 * DAY, 7 * DAY), "test": (5 * DAY, 10 * DAY)}[name]
    pos = np.full(len(acc), -1); pos[df.acct_idx.values] = np.arange(len(df))
    w = tx[(tx.t_min >= lo) & (tx.t_min < hi) & (tx.s != tx.d)]
    A = sps.coo_matrix((np.ones(len(w), np.float32), (pos[w.s.values], pos[w.d.values])), shape=(len(df), len(df))).tocsr()
    return ((A + A.T) > 0).astype(np.float32).tocsr()
for name, df in (("train", tr), ("val", va), ("test", te)):
    sps.save_npz(f"{D}/adj_{name}.npz", adj(name, df))
print("ok")
