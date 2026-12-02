"""Step 2: account features per temporal snapshot (sliding window of W days).

Snapshots (end of day, data cut at 2022-09-10 23:59 because the 09-11..09-18 tail is
~60% laundering, a known AMLworld artefact that would leak the label through time):
  train  window 09-01..09-05
  val    window 09-03..09-07
  test   window 09-06..09-10
Features: own-flow stats (counts, USD amounts, counterparties, payment formats, currencies,
cross-bank, timing) + 1-hop neighbour mean of a subset (a cheap GNN-like aggregation).
"""
import os
import numpy as np, pandas as pd, scipy.sparse as sp

D = os.environ.get("MULE_D", "./data")
DAY = 1440
SNAPS = {"train": (0, 5 * DAY), "val": (2 * DAY, 7 * DAY), "test": (5 * DAY, 10 * DAY)}
FMTS = ["ACH", "Cheque", "Credit Card", "Cash", "Reinvestment", "Wire", "Bitcoin"]


def side_feats(tx, key, other, pre, n):
    g = tx.groupby(key)
    f = pd.DataFrame(index=pd.RangeIndex(n))
    f[pre + "cnt"] = g.size()
    lu = np.log1p(tx.usd)
    tx = tx.assign(lu=lu)
    g = tx.groupby(key)
    f[pre + "usd_sum"] = np.log1p(g.usd.sum())
    f[pre + "lusd_mean"] = g.lu.mean()
    f[pre + "lusd_max"] = g.lu.max()
    f[pre + "lusd_std"] = g.lu.std()
    f[pre + "uniq_cp"] = g[other].nunique()
    f[pre + "uniq_cur"] = g.cur_paid.nunique()
    f[pre + "xcur_frac"] = (tx.cur_paid != tx.cur_recv).groupby(tx[key]).mean()
    f[pre + "xbank_frac"] = (tx.from_bank != tx.to_bank).groupby(tx[key]).mean()
    f[pre + "span_h"] = (g.t_min.max() - g.t_min.min()) / 60
    f[pre + "hour_std"] = ((tx.t_min % DAY) / 60).groupby(tx[key]).std()
    for fm in FMTS:
        f[pre + "fmt_" + fm.replace(" ", "")] = (tx.fmt == fm).groupby(tx[key]).mean()
    return f


def snapshot(tx, n, lo, hi):
    w = tx[(tx.t_min >= lo) & (tx.t_min < hi)]
    nl = w[w.s != w.d]
    active = np.zeros(n, bool)
    active[w.s.values] = True
    active[w.d.values] = True
    f = pd.concat([side_feats(nl, "s", "d", "out_", n), side_feats(nl, "d", "s", "in_", n)], axis=1)
    f["self_cnt"] = w[w.s == w.d].groupby("s").size().reindex(range(n))
    f[["out_cnt", "in_cnt", "self_cnt"]] = f[["out_cnt", "in_cnt", "self_cnt"]].fillna(0)
    f["in_out_ratio"] = np.log1p(f.in_cnt) - np.log1p(f.out_cnt)
    f["flow_balance"] = f.in_usd_sum.fillna(0) - f.out_usd_sum.fillna(0)
    # 1-hop neighbour aggregation (undirected, unweighted mean)
    A = sp.coo_matrix((np.ones(len(nl)), (nl.s.values, nl.d.values)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    deg = np.asarray(A.sum(1)).ravel()
    f["deg"] = deg
    Dinv = sp.diags(1 / np.maximum(deg, 1))
    agg_cols = ["out_cnt", "in_cnt", "out_fmt_ACH", "in_fmt_ACH", "out_lusd_mean", "in_lusd_mean",
                "deg", "out_xbank_frac", "in_uniq_cp", "out_uniq_cp"]
    X = f[agg_cols].fillna(0).values.astype(np.float32)
    f[[f"nb_{c}" for c in agg_cols]] = Dinv @ (A @ X)
    f["nb2_deg"] = Dinv @ (A @ f["nb_deg"].values)
    return f[active], np.flatnonzero(active)


if __name__ == "__main__":
    tx = pd.read_parquet(f"{D}/tx.parquet")
    acc = pd.read_parquet(f"{D}/accounts.parquet")
    n = len(acc)
    for name, (lo, hi) in SNAPS.items():
        f, idx = snapshot(tx, n, lo, hi)
        w = tx[(tx.t_min >= lo) & (tx.t_min < hi) & (tx.label == 1)]
        yw = np.zeros(n, np.int8)
        yw[w.s.values] = 1
        yw[w.d.values] = 1
        f = f.astype(np.float32)
        f.insert(0, "y_window", yw[idx])
        f.insert(0, "acct_idx", idx)
        f.to_parquet(f"{D}/feat_{name}.parquet", index=False)
        print(name, f.shape, "pos in window:", int(f.y_window.sum()), f"rate={f.y_window.mean():.4%}")
