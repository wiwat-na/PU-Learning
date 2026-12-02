"""PaySim (Lopez-Rojas et al. 2016, Kaggle 'Synthetic Financial Datasets For Fraud Detection') as the
second dataset.

Mule label: a customer account (C...) that RECEIVES >= 1 fraudulent transaction (fraud in PaySim is
TRANSFER/CASH_OUT from a taken-over account into a destination account). 8,169 such accounts.
Graph: origin -> destination. Origins almost never repeat (6.35M unique of 6.36M), so the graph is a set of
stars around destination accounts; we therefore use destination-level features plus 1-hop aggregates of
the senders (sender balance before/after, whether the sender was emptied), i.e. the 1-hop part of SIGN.
Windows over `step` (hours, 1..743): train 1-248, test 497-743 (val 249-496 kept for tuning).
Candidates: destination customer accounts active in the window.
NOTE: PaySim balance columns are known to leak the fraud label (e.g. sender emptied to 0). We keep
them (as most papers do) and report it as a limitation; `--nobal` drops every balance feature.
"""
import sys, numpy as np, pandas as pd

SRC = sys.argv[1]
OUT = "./data/paysim"
NOBAL = "--nobal" in sys.argv
import os
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(SRC)
df = df[df.nameDest.str.startswith("C")]               # merchants (M...) are never fraud destinations
df["emptied"] = ((df.oldbalanceOrg > 0) & (df.newbalanceOrig == 0)).astype(np.int8)
df["err_orig"] = df.oldbalanceOrg - df.amount - df.newbalanceOrig
df["err_dest"] = df.oldbalanceDest + df.amount - df.newbalanceDest
df["dest_zero"] = ((df.oldbalanceDest == 0) & (df.newbalanceDest == 0)).astype(np.int8)
df["lamt"] = np.log1p(df.amount)
df["hour"] = df.step % 24
TYPES = ["CASH_OUT", "TRANSFER", "CASH_IN", "DEBIT", "PAYMENT"]
for t in TYPES:
    df["t_" + t] = (df.type == t).astype(np.int8)

first = df[df.isFraud == 1].groupby("nameDest").step.min()
WIN = {"train": (1, 248), "val": (249, 496), "test": (497, 743)}
for name, (lo, hi) in WIN.items():
    w = df[(df.step >= lo) & (df.step <= hi)]
    g = w.groupby("nameDest")
    f = pd.DataFrame({
        "in_cnt": g.size(), "lamt_mean": g.lamt.mean(), "lamt_max": g.lamt.max(), "lamt_std": g.lamt.std(),
        "amt_sum": np.log1p(g.amount.sum()), "span_h": g.step.max() - g.step.min(), "hour_std": g.hour.std(),
        "uniq_src": g.nameOrig.nunique(),
        **{f"frac_{t}": g["t_" + t].mean() for t in TYPES},
    })
    if not NOBAL:
        f = f.assign(src_emptied=g.emptied.mean(), err_orig_mean=g.err_orig.mean(), err_dest_mean=g.err_dest.mean(),
                     dest_zero_frac=g.dest_zero.mean(), src_lbal_mean=np.log1p(g.oldbalanceOrg.mean()),
                     dst_lbal_mean=np.log1p(g.oldbalanceDest.mean()))
    out = w.groupby("nameOrig").agg(out_cnt=("amount", "size"), out_lamt=("lamt", "mean"))
    f = f.join(out, how="left").fillna({"out_cnt": 0})
    yw = g.isFraud.max()
    f.insert(0, "y_window", yw.astype(np.int8))
    f.insert(0, "first_fraud_t", first.reindex(f.index).fillna(-1).values)
    f.index.name = "acct"
    f = f.reset_index()
    f.to_parquet(f"{OUT}/feat_{name}{'_nobal' if NOBAL else ''}.parquet", index=False)
    print(name, f.shape, "pos", int(f.y_window.sum()), f"rate={f.y_window.mean():.4%}")
