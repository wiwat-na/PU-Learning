"""Step 12: tables, figures and significance tests for the paper.

Inputs (results/): main_grid_full.csv, main_grid_nofmt.csv, gnn_grid.csv, paysim_grid_bal.csv,
paysim_grid_nobal.csv (whichever exist).
Outputs (results/paper/):
  table_<name>.md / .csv   mean ± SD AUPRC (and Recall@1%) per scenario, eval = all
  stats_<name>.md          Friedman test over the 12 scenarios (seed-averaged) + Nemenyi critical
                           difference, and paired Wilcoxon signed-rank (scenario x seed pairs) of every
                           method vs BaggingPU with Holm correction
  priors.md                class-prior estimates (EN, BBE) vs truth
  fig_auprc_<name>.png     AUPRC vs known-positive ratio, one panel per delay
"""
import os, glob, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = "./results"
O = f"{R}/paper"
os.makedirs(O, exist_ok=True)
SETS = {"hi_small": "main_grid_full.csv", "hi_small_nofmt": "main_grid_nofmt.csv", "hi_small_gnn": "gnn_grid.csv",
        "paysim": "paysim_grid_bal.csv", "paysim_nobal": "paysim_grid_nobal.csv"}
REF = {"hi_small_gnn": "GNN-Naive"}
# Nemenyi q_alpha (alpha=0.05) for k = 2..10 (Demsar 2006)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


out_md = []
for name, fn in SETS.items():
    fs = sorted(glob.glob(f"{R}/{fn.replace('.csv', '*.csv')}")) if name == "hi_small_gnn" else [f"{R}/{fn}"]
    fs = [f for f in fs if os.path.exists(f)]
    if not fs:
        continue
    df = pd.concat([pd.read_csv(f) for f in fs])
    df = df[df["eval"] == "all"]
    pu = df[df.model.str.contains("Oracle|Supervised") == False]
    ref_rows = df[df.model.str.contains("Oracle|Supervised")]
    if pu.empty or pu.groupby(["delay_days", "c"]).ngroups < 3:
        continue
    # table
    t = pu.groupby(["delay_days", "c", "model"]).agg(m=("auprc", "mean"), sd=("auprc", "std"), n=("auprc", "size"),
                                                    r1=("recall_at_1pct", "mean")).reset_index()
    t["cell"] = t.m.map("{:.3f}".format) + " ± " + t.sd.fillna(0).map("{:.3f}".format)
    piv = t.pivot_table(index=["delay_days", "c"], columns="model", values="cell", aggfunc="first")
    piv_m = t.pivot_table(index=["delay_days", "c"], columns="model", values="m")
    best = piv_m.idxmax(axis=1)
    for idx, b in best.items():
        piv.loc[idx, b] = "**" + piv.loc[idx, b] + "**"
    nseed = int(t.n.max())
    piv = piv.sort_index(ascending=[True, False])
    piv.to_csv(f"{O}/table_{name}.csv")
    ref = ref_rows.groupby("model").auprc.agg(["mean", "std"])
    md = [f"## {name}: AUPRC mean ± SD over {nseed} seeds (test window; best per row in bold)\n",
          "Reference (true labels, no delay): " + "; ".join(f"{k} = {v['mean']:.3f} ± {v['std']:.3f}" for k, v in ref.iterrows()) + "\n",
          piv.reset_index().to_markdown(index=False), ""]
    r1 = t.pivot_table(index=["delay_days", "c"], columns="model", values="r1").sort_index(ascending=[True, False]).round(3)
    md += ["Recall@1% (mean):\n", r1.reset_index().to_markdown(index=False), ""]
    # Friedman + Nemenyi on scenario means
    M = piv_m.dropna(axis=1)
    k, n = M.shape[1], M.shape[0]
    stat, p = friedmanchisquare(*[M[c].values for c in M.columns])
    ranks = pd.Series(np.mean([rankdata(-row) for row in M.values], 0), index=M.columns).sort_values()
    cd = Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * n))
    md += [f"**Friedman** over {n} scenarios, {k} methods: chi2 = {stat:.2f}, p = {p:.2e}. "
           f"Nemenyi CD (alpha 0.05) = {cd:.2f}. Average rank (1 = best):\n",
           ranks.round(2).to_frame("avg_rank").reset_index().to_markdown(index=False), ""]
    # Wilcoxon vs reference
    refm = REF.get(name, "BaggingPU")
    W = pu.pivot_table(index=["delay_days", "c", "seed"], columns="model", values="auprc")
    rows = []
    for mdl in W.columns:
        if mdl == refm:
            continue
        d = (W[mdl] - W[refm]).dropna()
        st = wilcoxon(d) if (d != 0).any() else None
        rows.append(dict(method=mdl, vs=refm, n_pairs=len(d), mean_diff=d.mean(), wins=int((d > 0).sum()),
                         losses=int((d < 0).sum()), p=st.pvalue if st else 1.0))
    wt = pd.DataFrame(rows)
    wt["p_holm"] = holm(wt.p.values)
    wt["sig"] = np.where(wt.p_holm < 0.05, "yes", "no")
    md += [f"**Wilcoxon signed-rank** (paired by scenario x seed) vs {refm}, Holm-corrected:\n",
           wt.round(4).to_markdown(index=False), ""]
    open(f"{O}/stats_{name}.md", "w").write("\n".join(md))
    out_md += md
    # figure
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for j, dly in enumerate(sorted(t.delay_days.unique())):
        tt = t[t.delay_days == dly]
        for mdl in sorted(tt.model.unique()):
            q = tt[tt.model == mdl].sort_values("c")
            ax[j].errorbar(q.c * 100, q.m, yerr=q.sd, marker="o", capsize=3, label=mdl)
        for _, v in ref.iterrows():
            ax[j].axhline(v["mean"], ls="--", c="grey", lw=1)
        ax[j].set_xscale("log"); ax[j].set_xticks([1, 5, 10, 100]); ax[j].set_xticklabels(["1", "5", "10", "100"])
        ax[j].set_title(f"mean label delay = {dly} day(s)"); ax[j].set_xlabel("known positives (%)")
    ax[0].set_ylabel("AUPRC (test window)")
    ax[-1].legend(fontsize=7, loc="upper left")
    plt.tight_layout(); plt.savefig(f"{O}/fig_auprc_{name}.png", dpi=150); plt.close()

# priors
pr = []
for name, fn in SETS.items():
    if not os.path.exists(f"{R}/{fn}"):
        continue
    df = pd.read_csv(f"{R}/{fn}")
    if "pi_EN" not in df:
        continue
    d = df.drop_duplicates(["delay_days", "c", "seed"]).dropna(subset=["pi_EN"])
    for est in ("pi_EN", "pi_BBE"):
        g = d.groupby(["delay_days", "c"]).apply(lambda x: pd.Series(dict(
            est_mean=x[est].mean(), true=x.pi_true.mean(), ratio=np.median(x[est] / x.pi_true))))
        g["dataset"], g["estimator"] = name, est.replace("pi_", "")
        pr.append(g.reset_index())
if pr:
    P = pd.concat(pr)
    md = ["## Class-prior estimates (median ratio estimate / truth; 1.0 = perfect)\n",
          P.pivot_table(index=["dataset", "delay_days", "c"], columns="estimator", values="ratio").round(2)
          .sort_index(ascending=[True, True, False]).reset_index().to_markdown(index=False)]
    open(f"{O}/priors.md", "w").write("\n".join(md))
    out_md += md
# FLOPTICS filter
import json, glob
fm = ["## Inverted FLOPTICS as a label-free filter (mule rate in dense clusters vs noise)\n"]
for f in sorted(glob.glob(f"{R}/*invfloptics_filter_*.json")):
    j = json.load(open(f))
    fm.append(f"- {os.path.basename(f)}: dense core = {j['train_core_frac']:.1%} of train accounts; mule rate core "
              f"{j['train_posrate_core']:.4f} vs noise {j['train_posrate_noise']:.4f} (all {j['train_posrate_all']:.4f}); "
              f"test: core {j['test_core_frac']:.1%}, core {j['test_posrate_core']:.4f} vs noise {j['test_posrate_noise']:.4f}, "
              f"{j['test_pos_share_in_noise']:.1%} of test mules fall in noise")
open(f"{O}/floptics_filter.md", "w").write("\n".join(fm))
out_md += fm
open(f"{O}/ALL_RESULTS.md", "w").write("\n\n".join(out_md))
print("\n".join(out_md))
