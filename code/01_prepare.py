"""Step 1: load IBM AMLworld HI-Small, build account-level labels, pattern map,
USD normalisation, and save a compact parquet + descriptive stats.

Account id = "<bank>_<account>" (the same account number can appear at different banks).
Account label (ground truth) = account appears as sender or receiver in >=1 laundering tx.
first_launder_ts = time of the account's first laundering tx (used for label-delay simulation).
"""
import sys, json, re, os
import numpy as np, pandas as pd

SRC = os.environ.get("MULE_SRC", "./raw/HI-Small_Trans.csv")
PAT = os.environ.get("MULE_PAT", "./raw/HI-Small_Patterns.txt")
OUT = os.environ.get("MULE_D", "./data")
RES = os.environ.get("MULE_R", "./results")

df = pd.read_csv(SRC, dtype=str)
df.columns = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv", "cur_recv",
              "amt_paid", "cur_paid", "fmt", "label"]
df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
df["amt_recv"] = df["amt_recv"].astype(float)
df["amt_paid"] = df["amt_paid"].astype(float)
df["label"] = df["label"].astype(np.int8)
df["src"] = df["from_bank"] + "_" + df["from_acct"]
df["dst"] = df["to_bank"] + "_" + df["to_acct"]

# --- USD normalisation: estimate rate per currency from cross-currency txs paid/received in USD
rates = {"US Dollar": 1.0}
x = df[(df.cur_paid != df.cur_recv) & (df.amt_paid > 0) & (df.amt_recv > 0)]
for cur in df.cur_paid.unique():
    if cur in rates:
        continue
    a = x[(x.cur_paid == cur) & (x.cur_recv == "US Dollar")]
    b = x[(x.cur_recv == cur) & (x.cur_paid == "US Dollar")]
    r = np.concatenate([(a.amt_recv / a.amt_paid).values, (b.amt_paid / b.amt_recv).values])
    rates[cur] = float(np.median(r)) if len(r) else np.nan
df["usd"] = df["amt_paid"] * df["cur_paid"].map(rates)

# --- account index
accts = pd.Index(pd.unique(np.concatenate([df.src.values, df.dst.values])))
df["s"] = accts.get_indexer(df.src).astype(np.int32)
df["d"] = accts.get_indexer(df.dst).astype(np.int32)
df = df.sort_values("ts").reset_index(drop=True)
t0 = df.ts.min()
df["t_min"] = ((df.ts - t0).dt.total_seconds() // 60).astype(np.int32)

# --- patterns: map laundering txs -> pattern type (attempt id)
rows, cur_type, att = [], None, -1
for line in open(PAT):
    line = line.strip()
    if line.startswith("BEGIN"):
        att += 1
        cur_type = re.sub(r"BEGIN LAUNDERING ATTEMPT - ", "", line).split(":")[0].strip()
    elif line.startswith("END") or not line:
        continue
    else:
        p = line.split(",")
        rows.append((pd.Timestamp(p[0].replace("/", "-")), p[1] + "_" + p[2], p[3] + "_" + p[4],
                     float(p[7]), cur_type, att))
pat = pd.DataFrame(rows, columns=["ts", "src", "dst", "amt_paid", "ptype", "attempt"])
m = df[df.label == 1].merge(pat, on=["ts", "src", "dst", "amt_paid"], how="left")
m = m.drop_duplicates(subset=["ts", "src", "dst", "amt_paid"])
n_launder = int(df.label.sum())
n_matched = int(m.ptype.notna().sum())

# --- account table
acc = pd.DataFrame({"acct": accts})
acc["bank"] = acc.acct.str.split("_").str[0]
L = df[df.label == 1]
first_pos = pd.concat([L[["s", "t_min"]].rename(columns={"s": "i"}),
                       L[["d", "t_min"]].rename(columns={"d": "i"})]).groupby("i").t_min.min()
acc["y"] = 0
acc.loc[first_pos.index, "y"] = 1
acc["first_launder_t"] = -1
acc.loc[first_pos.index, "first_launder_t"] = first_pos.values
first_act = pd.concat([df[["s", "t_min"]].rename(columns={"s": "i"}),
                       df[["d", "t_min"]].rename(columns={"d": "i"})]).groupby("i").t_min.min()
acc["first_active_t"] = first_act.reindex(acc.index).values
# pattern type(s) per positive account
mp = m.dropna(subset=["ptype"])
pt = pd.concat([mp[["s", "ptype"]].rename(columns={"s": "i"}), mp[["d", "ptype"]].rename(columns={"d": "i"})])
acc["ptypes"] = pt.groupby("i").ptype.agg(lambda v: "|".join(sorted(set(v)))).reindex(acc.index).fillna("")

df[["t_min", "s", "d", "usd", "amt_paid", "cur_paid", "cur_recv", "fmt", "from_bank", "to_bank", "label"]] \
    .to_parquet(f"{OUT}/tx.parquet", index=False)
acc.to_parquet(f"{OUT}/accounts.parquet", index=False)

# --- descriptive stats
days = (df.ts.max() - t0).total_seconds() / 86400
daily = df.groupby(df.ts.dt.date).agg(n=("label", "size"), launder=("label", "sum"))
stats = {
    "n_tx": len(df), "n_launder_tx": n_launder, "launder_tx_rate": n_launder / len(df),
    "n_accounts": len(acc), "n_pos_accounts": int(acc.y.sum()), "pos_account_rate": float(acc.y.mean()),
    "n_banks": int(acc.bank.nunique()), "time_start": str(t0), "time_end": str(df.ts.max()), "span_days": days,
    "self_loop_frac": float((df.s == df.d).mean()),
    "launder_tx_matched_to_pattern": n_matched,
    "pattern_attempts": int(pat.attempt.nunique()),
    "pattern_tx_by_type": pat.ptype.value_counts().to_dict(),
    "pos_accounts_by_type": acc[acc.ptypes != ""].ptypes.str.split("|").explode().value_counts().to_dict(),
    "pos_accounts_without_pattern": int(((acc.y == 1) & (acc.ptypes == "")).sum()),
    "fmt_dist_all": df.fmt.value_counts(normalize=True).round(4).to_dict(),
    "fmt_dist_launder": df[df.label == 1].fmt.value_counts(normalize=True).round(4).to_dict(),
    "usd_median_all": float(df.usd.median()), "usd_median_launder": float(df[df.label == 1].usd.median()),
    "currency_rates_est": rates,
}
json.dump(stats, open(f"{RES}/descriptive_stats.json", "w"), indent=1, default=str)
daily.to_csv(f"{RES}/daily_counts.csv")
print(json.dumps({k: v for k, v in stats.items() if k not in ("currency_rates_est",)}, indent=1, default=str))
print(daily.to_string())
