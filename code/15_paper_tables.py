"""Step 15: LaTeX tables + figures for the paper (paper/tables/*.tex, paper/figs/*.pdf).
Uses the tuned grids when present (main_grid_full_tuned.csv, paysim_grid_nobal_tuned.csv), else the untuned ones.
usage: python 15_paper_tables.py [untuned]"""
import os, sys, glob, json, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = "./results"
P = "./paper"
os.makedirs(f"{P}/tables", exist_ok=True); os.makedirs(f"{P}/figs", exist_ok=True)
FORCE_UNTUNED = len(sys.argv) > 1 and sys.argv[1] == "untuned"


def pick(base):
    t, u = f"{R}/{base}_tuned.csv", f"{R}/{base}.csv"
    if os.path.exists(t) and not FORCE_UNTUNED:       # use the tuned grid only once it is complete
        k = ["delay_days", "c", "seed"]
        if len(pd.read_csv(t)[k].drop_duplicates()) >= len(pd.read_csv(u)[k].drop_duplicates()):
            return t, True
    return u, False


ORDER = ["Naive", "Spy2step", "BaggingPU", "Random-RN", "InvFL-hard", "BaggingPU+InvFL-filter"]
SHORT = {"Naive": "Naive", "Spy2step": "Spy", "BaggingPU": "BagPU", "Random-RN": "Rand-RN",
         "InvFL-hard": "FL-hard", "BaggingPU+InvFL-filter": "BagPU+FL",
         "GNN-Naive": "Naive", "nnPU-GNN(pi*)": r"nnPU($\pi^*$)", "nnPU-GNN(BBE)": "nnPU(BBE)",
         "nnPU-GNN(EN)": "nnPU(EN)", "PU-GNN-style": "PU-GNN$^\\dagger$", "PU-Detector-style": "PU-Det$^\\dagger$"}
GORDER = ["GNN-Naive", "nnPU-GNN(pi*)", "nnPU-GNN(BBE)", "nnPU-GNN(EN)", "PU-GNN-style", "PU-Detector-style"]
Q05 = {6: 2.850}


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def grid_table(df, order, ref_name, label, caption):
    df = df[df["eval"] == "all"]
    pu = df[~df.model.str.contains("Oracle|Supervised") & df.model.isin(order)]
    ref = df[df.model.str.contains("Oracle|Supervised")].auprc
    g = pu.groupby(["delay_days", "c", "model"]).auprc.agg(["mean", "std"]).reset_index()
    nseed = pu.groupby(["delay_days", "c", "model"]).size().max()
    order = [m for m in order if m in g.model.unique()]
    lines = [r"\begin{table*}[!t]", r"\centering", r"\caption{" + caption + f" Mean $\\pm$ SD over {nseed} seeds; best per row in bold. "
             + f"Reference with all true labels and no delay: {ref.mean():.3f} $\\pm$ {ref.std():.3f}." + "}",
             r"\label{" + label + "}", r"\setlength{\tabcolsep}{4pt}", r"\footnotesize",
             r"\begin{tabular}{cc" + "c" * len(order) + "}", r"\toprule",
             r"Delay & $c$ & " + " & ".join(SHORT[m] for m in order) + r" \\", r"\midrule"]
    for d in sorted(g.delay_days.unique()):
        for c in sorted(g.c.unique(), reverse=True):
            row = g[(g.delay_days == d) & (g.c == c)].set_index("model")
            best = row["mean"].idxmax()
            cells = []
            for m in order:
                v = f"{row.loc[m, 'mean']:.3f}$\\pm${row.loc[m, 'std']:.3f}"
                cells.append(r"\textbf{" + v + "}" if m == best else v)
            lines.append(f"{d} d & {int(c * 100)}\\% & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if d != max(g.delay_days) else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    # stats
    M = g.pivot_table(index=["delay_days", "c"], columns="model", values="mean")[order]
    stat, p = friedmanchisquare(*[M[c].values for c in order])
    ranks = pd.Series(np.mean([rankdata(-r) for r in M.values], 0), index=order)
    k, n = len(order), len(M)
    cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * n))
    # experimental unit = scenario (seed-averaged AUPRC); seeds are repeated draws within a scenario, not independent datasets
    rows = []
    brng = np.random.default_rng(0)
    for m in order:
        if m == ref_name:
            continue
        d = (M[m] - M[ref_name]).dropna().values
        boot = d[brng.integers(0, len(d), (10000, len(d)))].mean(1)
        rows.append(dict(m=m, diff=d.mean(), lo=np.quantile(boot, .025), hi=np.quantile(boot, .975),
                         w=int((d > 0).sum()), l=int((d < 0).sum()), p=wilcoxon(d).pvalue))
    wt = pd.DataFrame(rows); wt["ph"] = holm(wt.p.values)
    return "\n".join(lines), dict(chi2=stat, p=p, ranks=ranks, cd=cd, wil=wt, n=n, k=k)


def stats_table(results, label):
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Significance tests. Friedman test over the 12 scenarios (seed-averaged AUPRC), average rank "
             r"(1 = best) with the Nemenyi critical difference (CD, $\alpha=0.05$), and paired comparisons against the reference "
             r"method with the scenario as the unit: mean paired AUPRC difference with a 95\% bootstrap confidence interval over scenarios, "
             r"scenarios won/lost, and Wilcoxon signed-rank test over the scenario means (Holm-corrected $p$).}",
             r"\label{" + label + "}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lcccc}", r"\toprule", r"Method & Avg. rank & $\Delta$AUPRC [95\% CI] & W/L & $p_{\mathrm{Holm}}$ \\"]
    for name, (st, ref_name) in results.items():
        lines += [r"\midrule", r"\multicolumn{5}{l}{\textit{" + name + f"}}: Friedman $\\chi^2$={st['chi2']:.1f}, $p$={st['p']:.1e}, CD={st['cd']:.2f}" + r"} \\"]
        for m, rk in st["ranks"].sort_values().items():
            if m == ref_name:
                lines.append(f"{SHORT[m]} (ref.) & {rk:.2f} & -- & -- & -- \\\\")
            else:
                r = st["wil"].set_index("m").loc[m]
                lines.append(f"{SHORT[m]} & {rk:.2f} & {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] & {int(r['w'])}/{int(r['l'])} & {r['ph']:.3g} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


meta = {}
V = os.environ.get("MULE_VERSION", "_v2")       # protocol version: "_v2" = non-overlapping tuning split (revision 2)


def pick_v(base, root=R, need=60):
    f = f"{root}/{base}_tuned{V}.csv"
    if V and os.path.exists(f):
        d = pd.read_csv(f)
        if len(d[d.model == "Random-RN"][["delay_days", "c", "seed"]].drop_duplicates()) >= need:
            return f, True
    return None, False


hi_f, hi_t = pick_v("main_grid_full")
if hi_f is None:
    hi_f, hi_t = pick("main_grid_full")
ps_f, ps_t = pick_v("paysim_grid_nobal", need=36)
if ps_f is None:
    ps_f, ps_t = pick("paysim_grid_nobal")
meta.update(hi_tuned=hi_t, paysim_tuned=ps_t)
hi = pd.read_csv(hi_f); ps = pd.read_csv(ps_f)
RL = R + "_li"                                       # LI-Small results (same protocol, tuned)
li = None
_lf = pick_v("main_grid_full", root=RL)[0] or f"{RL}/main_grid_full_tuned.csv"
meta.update(files=dict(hi=hi_f, ps=ps_f, li=_lf))
if os.path.exists(_lf):
    _l = pd.read_csv(_lf)
    if len(_l[_l.model == "Random-RN"][["delay_days", "c", "seed"]].drop_duplicates()) >= 60:
        li = _l
meta.update(li_done=li is not None)
NV = os.environ.get("MULE_NOFMT_VERSION", "_v4")      # v4: ablation re-run with the label-free MinPts rule
nofmt = pd.read_csv(f"{R}/main_grid_nofmt{NV}.csv")
gnn = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/gnn_grid_s*.csv"))])
psb = pd.read_csv(f"{R}/paysim_grid_bal.csv")
tabs, st = {}, {}
tabs["hi"], st["hi"] = grid_table(hi, ORDER, "BaggingPU", "tab:hi", "HI-Small, test-window AUPRC of PU methods on 2-hop graph features (LightGBM).")
tabs["ps"], st["ps"] = grid_table(ps, ORDER, "BaggingPU", "tab:paysim", "PaySim without balance features, test-window AUPRC.")
tabs["nofmt"], st["nofmt"] = grid_table(nofmt, ORDER, "BaggingPU", "tab:nofmt", "Ablation: HI-Small without the payment-format features.")
tabs["gnn"], st["gnn"] = grid_table(gnn, GORDER, "GNN-Naive", "tab:gnn", "HI-Small, neural graph baselines (SIGN-MLP backbone, default settings, not tuned; $^\\dagger$ simplified re-implementations).")
if li is not None:
    tabs["li"], st["li"] = grid_table(li, ORDER, "BaggingPU", "tab:li", "LI-Small (low illicit ratio), test-window AUPRC of PU methods on 2-hop graph features (LightGBM, tuned).")
for k, v in tabs.items():
    open(f"{P}/tables/{k}.tex", "w").write(v)
_sd = {"HI-Small": (st["hi"], "BaggingPU")}
if li is not None:
    _sd["LI-Small"] = (st["li"], "BaggingPU")
open(f"{P}/tables/stats.tex", "w").write(stats_table({**_sd, "PaySim (no balance)": (st["ps"], "BaggingPU"),
                                                       "HI-Small, no payment format": (st["nofmt"], "BaggingPU"),
                                                       "HI-Small, neural": (st["gnn"], "GNN-Naive")}, "tab:stats"))

# prior table: split by delay (0 = SCAR control) and by c, to separate the effect of delay from that of rarity / few labels
pr = []
for name, df in (("HI-Small", hi), ("LI-Small", li), ("PaySim", ps)):
    if df is None:
        continue
    d = df.dropna(subset=["pi_EN"]).drop_duplicates(["delay_days", "c", "seed"])
    for est in ("pi_EN", "pi_BBE"):
        row = dict(ds=name, est=est[3:])
        for k, m in (("full0", (d.c == 1) & (d.delay_days == 0)), ("fullD", (d.c == 1) & (d.delay_days > 0)),
                     ("part0", (d.c < 1) & (d.delay_days == 0)), ("partD", (d.c < 1) & (d.delay_days > 0))):
            row[k] = (d[m][est] / d[m].pi_true).median()
        row["sat"] = (d[d.c < 1][est] >= 0.999).mean()
        pr.append(row)
pr = pd.DataFrame(pr)
L = [r"\begin{table}[!t]", r"\centering", r"\caption{Median class-prior estimate relative to the truth ($\hat\pi/\pi$; 1 = exact), "
     r"separately without delay (SCAR control, $\bar d=0$) and with delay ($\bar d\in\{1,2\}$ days), for complete ($c=100\%$) and "
     r"incomplete ($c<100\%$) labels. ``Sat.'' = share of runs with $c<100\%$ in which the estimate saturated at 1.}", r"\label{tab:prior}",
     r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llccccc}", r"\toprule",
     r" & & \multicolumn{2}{c}{$c=100\%$} & \multicolumn{2}{c}{$c<100\%$} & \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
     r"Dataset & Est. & no delay & delay & no delay & delay & Sat. \\", r"\midrule"]
for _, r in pr.iterrows():
    L.append(f"{r.ds} & {r.est} & {r.full0:.1f} & {r.fullD:.1f} & {r.part0:.1f} & {r.partD:.1f} & {r.sat:.0%} \\\\".replace("%", "\\%"))
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/tables/prior.tex", "w").write("\n".join(L))

# filter vs BaggingPU, broken down by labeled fraction c (Wilcoxon over delay x seed pairs)
FB = [r"\begin{table}[!t]", r"\centering", r"\caption{Effect of the inverted-FLOPTICS filter on \BagPU\ by labeled fraction $c$: "
      r"mean $\Delta$AUPRC, wins/losses over delay$\times$seed runs, and wins/losses over the mean delays after averaging the seeds. "
      r"The runs share one graph and test window, so the counts describe consistency within this benchmark; no significance test is applied.}", r"\label{tab:filterc}",
      r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lcccc}", r"\toprule",
      r"Dataset & $c$ & $\Delta$AUPRC & W/L (runs) & W/L (delays) \\", r"\midrule"]
for name, df in (("HI-Small", hi), ("LI-Small", li), ("PaySim, no bal.", ps), ("HI-Small, no fmt.", nofmt)):
    if df is None:
        continue
    d = df[df["eval"] == "all"] if "eval" in df else df
    pv = d.pivot_table(index=["delay_days", "c", "seed"], columns="model", values="auprc")
    for c in sorted(pv.index.get_level_values("c").unique(), reverse=True):
        x = (pv["BaggingPU+InvFL-filter"] - pv["BaggingPU"]).xs(c, level="c").dropna()
        xd = x.groupby(level="delay_days").mean()
        FB.append(f"{name} & {c * 100:.0f}\\% & {x.mean():+.4f} & {(x > 0).sum()}/{(x < 0).sum()} & {(xd > 0).sum()}/{(xd < 0).sum()} \\\\")
    FB.append(r"\midrule")
FB = FB[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/tables/filterc.tex", "w").write("\n".join(FB))

# FLOPTICS filter table
F = [r"\begin{table}[!t]", r"\centering", r"\caption{Inverted FLOPTICS as a label-free density filter: share of accounts in "
     r"dense clusters (core) and mule rate inside the core versus in the noise region.}", r"\label{tab:filter}", r"\footnotesize",
     r"\setlength{\tabcolsep}{1.6pt}", r"\begin{tabular}{lcccccc}", r"\toprule",
     r" & \multicolumn{3}{c}{Train window} & \multicolumn{3}{c}{Test window} \\", r"Dataset & Core & Rate core & Rate noise & Core & Rate core & Rate noise \\", r"\midrule"]
def _vj(f):
    g = f.replace(".json", f"{V}.json")
    return g if os.path.exists(f"{R}/{g}") else f
for name, f in (("HI-Small", _vj("invfloptics_filter_full.json")), ("HI-Small, no fmt.", f"invfloptics_filter_nofmt{NV}.json"),
                ("LI-Small", _vj("../results_li/invfloptics_filter_full.json")), ("PaySim, no bal.", _vj("paysim_invfloptics_filter_nobal.json"))):
    if not os.path.exists(f"{R}/{f}"):
        continue
    j = json.load(open(f"{R}/{f}"))
    F.append(f"{name} & {j['train_core_frac']:.0%} & {j['train_posrate_core']:.2%} & {j['train_posrate_noise']:.2%} & "
             f"{j['test_core_frac']:.0%} & {j['test_posrate_core']:.2%} & {j['test_posrate_noise']:.2%} \\\\".replace("%", "\\%"))
F += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/tables/filter.tex", "w").write("\n".join(F))

# sensitivity table: HI-Small and PaySim side by side
def _sens_rows(ds):
    f = f"{R}/minpts_sensitivity_{ds}.csv"
    if not os.path.exists(f):
        return []
    d = pd.read_csv(f).sort_values(["bin_size", "min_pts"])
    out = []
    for _, r in d.iterrows():
        if not np.isfinite(r.get("dAUPRC_c10", np.nan)):
            out.append(f"{int(r.bin_size)} & {int(r.min_pts)} & 0\\% & -- & -- & -- & --"); continue
        ratio = r.test_ratio_noise_core
        rs = ">99" if ratio > 99 else f"{ratio:.1f}"
        out.append(f"{int(r.bin_size)} & {int(r.min_pts)} & {r.test_core_frac * 100:.0f}\\% & {rs} & "
                   f"{r.dAUPRC_c10:+.3f} & {r.dAUPRC_c5:+.3f} & {r.dAUPRC_c1:+.3f}")
    return out
H, Q = _sens_rows("hi"), _sens_rows("paysim")
if H or Q:
    n = max(len(H), len(Q)); blank = " & " * 6
    H += [blank] * (n - len(H)); Q += [blank] * (n - len(Q))
    T = [r"\begin{table*}[!t]", r"\centering", r"\caption{Sensitivity of the inverted-FLOPTICS alert filter to the grid size (bins per axis) and MinPts. "
         r"Core: test-window share of accounts in dense clusters; Ratio: mule rate in noise divided by mule rate in core; "
         r"$\Delta$: change in BaggingPU AUPRC when the filter is applied (delay 1 day, $c$ = 10/5/1\%, seeds 0--2). Settings used in the main experiments: HI-Small 100 bins/MinPts 5000; PaySim 100 bins/MinPts 500.}",
         r"\label{tab:sens}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{rrrrrrr@{\hspace{12pt}}rrrrrrr}", r"\toprule",
         r"\multicolumn{7}{c}{HI-Small} & \multicolumn{7}{c}{PaySim (no balance)} \\",
         r"\cmidrule(lr){1-7}\cmidrule(lr){8-14}",
         r"Bins & MinPts & Core & Ratio & $\Delta$@10\% & $\Delta$@5\% & $\Delta$@1\% & Bins & MinPts & Core & Ratio & $\Delta$@10\% & $\Delta$@5\% & $\Delta$@1\% \\",
         r"\midrule"]
    for i, (h, q) in enumerate(zip(H, Q)):
        if i and i % 6 == 0:
            T.append(r"\midrule")
        T.append(h + " & " + q + r" \\")
    T += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(f"{P}/tables/sens.tex", "w").write("\n".join(T))

# figures
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
for a, (df, nm) in zip(ax, ((hi, "HI-Small"), (ps, "PaySim (no balance)"))):
    d = df[(df["eval"] == "all") & (df.model == "BaggingPU")]
    for dl, mk in zip(sorted(d.delay_days.unique()), "osD"):
        q = d[d.delay_days == dl].groupby("c").auprc.agg(["mean", "std"]).reset_index()
        a.errorbar(q.c * 100, q["mean"], yerr=q["std"], marker=mk, capsize=2, ms=3, lw=1, label=f"delay {dl} d")
    a.set_xscale("log"); a.set_xticks([1, 5, 10, 100]); a.set_xticklabels(["1", "5", "10", "100"])
    a.set_xlabel("known positives $c$ (%)"); a.set_ylabel("AUPRC"); a.set_title(nm); a.grid(alpha=.3)
ax[0].legend(frameon=False)
plt.tight_layout(); plt.savefig(f"{P}/figs/delay_vs_c.pdf"); plt.close()
rc = np.load(f"{R}/invfloptics_reachability_full.npy")
r, lab = rc[:, 0], rc[:, 1]
fin = np.isfinite(r); rmax = r[fin].max(); r = np.where(fin, r, rmax * 1.05)
fig, a = plt.subplots(figsize=(3.5, 1.9))
a.bar(np.arange(len(r)), r, width=1.0, color=np.where(lab < 0, "0.6", "C0"), linewidth=0)
a.axhline(1.0, ls="--", c="r", lw=.8)
a.set_xlabel("non-empty grid bin (OPTICS order)"); a.set_ylabel("reachability")
plt.tight_layout(); plt.savefig(f"{P}/figs/reachability_hi.pdf"); plt.close()
json.dump(meta, open(f"{P}/tables/meta.json", "w"))
print("ok", meta)
