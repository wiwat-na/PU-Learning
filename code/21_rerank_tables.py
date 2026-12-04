"""Step 21: tables for the re-ranking experiments of revision 2 (E4: operational metrics, Naive+FL, soft and random
demotion; E5: alternative density filters, runtime and memory). Writes paper/tables/{rerank,budget,densalt}.tex and
supplementary/budget_full.tex; summary in results/rerank_summary.json."""
import os, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ROOT = os.environ.get("MULE_ROOT", ".")
R, P, S = f"{ROOT}/results", f"{ROOT}/paper/tables", f"{ROOT}/supplementary"
V = os.environ.get("MULE_VERSION", "_v2")
DS = [("HI-Small", f"{R}/main_grid_full_tuned{V}.csv", f"{R}/invfloptics_filter_full{V}.json"),
      ("LI-Small", f"{ROOT}/results_li/main_grid_full_tuned{V}.csv", f"{ROOT}/results_li/invfloptics_filter_full{V}.json"),
      ("PaySim", f"{R}/paysim_grid_nobal_tuned{V}.csv", f"{R}/paysim_invfloptics_filter_nobal{V}.json")]
RER = [("BaggingPU", "BagPU (no filter)"), ("BaggingPU+InvFL-filter", "+ FLOPTICS, hard"),
       ("BaggingPU+InvFL-soft0.1", "+ FLOPTICS, soft $\\lambda$=0.1"), ("BaggingPU+InvFL-soft0.3", "+ FLOPTICS, soft $\\lambda$=0.3"),
       ("BaggingPU+kNN2-filter", "+ kNN density (2-D)"), ("BaggingPU+kNN10-filter", "+ kNN density (10-D)"),
       ("BaggingPU+DBSCAN-filter", "+ DBSCAN"), ("BaggingPU+OPTICS-filter", "+ OPTICS"),
       ("BaggingPU+Random-demotion", "+ random demotion"), ("Naive", "Naive (no filter)"), ("Naive+InvFL-filter", "Naive + FLOPTICS, hard")]
CS = (0.01, 0.1, 1.0)
summ = {}
data = {}
for name, f, j in DS:
    if os.path.exists(f):
        d = pd.read_csv(f)
        if len(d[d.model == "Random-RN"][["delay_days", "c", "seed"]].drop_duplicates()) < (36 if name == "PaySim" else 60):
            print("incomplete, skipped:", name); continue
        data[name] = (d[d["eval"] == "all"], json.load(open(j)) if os.path.exists(j) else {})


def cell_stats(d, a, b, c):
    """scenario-level paired difference a - b at labeled fraction c (cells = delay, seed-averaged)."""
    x = d[d.c == c].pivot_table(index=["delay_days", "seed"], columns="model", values="auprc")
    run = (x[a] - x[b]).dropna()
    cell = run.groupby(level=0).mean()
    return float(run.mean()), int((run > 0).sum()), int((run < 0).sum()), cell


# ---- table: AUPRC of re-rankers per dataset and c
T = [r"\begin{table*}[!t]", r"\centering",
     r"\caption{Label-free re-ranking of the alert list. Test-window AUPRC (mean over delays and seeds) of \BagPU\ and Naive with and "
     r"without a filter, by labeled fraction $c$. Every density filter is fitted on the training window without labels and matched to "
     r"the training core coverage of FLOPTICS; hard filters move core accounts below all others, soft filters subtract $\lambda$ from the "
     r"rank-scaled score, and random demotion moves a random set of the same size. W/L: runs in which the filter beats / loses to the "
     r"unfiltered model at $c=1\%$.}", r"\label{tab:rerank}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{l" + "cccc" * len(data) + "}", r"\toprule",
     " & " + " & ".join(r"\multicolumn{4}{c}{" + n + "}" for n in data) + r" \\",
     "".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(data))),
     "Re-ranker & " + " & ".join([r"1\% & 10\% & 100\% & W/L@1\%"] * len(data)) + r" \\", r"\midrule"]
summ["rerank"] = {}
for m, lab in RER:
    cells = []
    for name, (d, _) in data.items():
        g = d[d.model == m].groupby("c").auprc.mean()
        if m in ("BaggingPU", "Naive"):
            wl = "--"
        else:
            ref = "Naive" if m.startswith("Naive") else "BaggingPU"
            mu, w, l, _ = cell_stats(d, m, ref, 0.01)
            wl = f"{w}/{l}"
            summ["rerank"][f"{name}|{m}|0.01"] = dict(diff=mu, w=w, l=l)
            for c in (0.1, 1.0):
                mu2, w2, l2, _ = cell_stats(d, m, ref, c)
                summ["rerank"][f"{name}|{m}|{c}"] = dict(diff=mu2, w=w2, l=l2)
        cells += [f"{g.get(c, np.nan):.3f}" for c in CS] + [wl]
    if m == "Naive":
        T.append(r"\midrule")
    T.append(lab + " & " + " & ".join(cells) + r" \\")
T += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open(f"{P}/rerank.tex", "w").write("\n".join(T))

# ---- table: operational metrics at alert budgets (c = 1%), and false-negative cost of hard demotion
B = [r"\begin{table*}[!t]", r"\centering",
     r"\caption{Operational view at fixed alert budgets with $c=1\%$ (the regime in which the filter is recommended). Recall@$K$ "
     r"(share of all test mules found among the top $K$\% of scored accounts) and precision@$K$, mean over delays and seeds. Demoted: "
     r"share of test mules that the hard filter moves below all other accounts; $\Delta$TP@1\%: change in the number of mules found in "
     r"the top 1\% relative to the unfiltered ranking (mean per run; negative = mules lost).}", r"\label{tab:budget}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{llcccccccccc}", r"\toprule",
     r"Dataset & Model & R@0.1\% & R@0.5\% & R@1\% & R@5\% & P@0.1\% & P@0.5\% & P@1\% & P@5\% & Demoted & $\Delta$TP@1\% \\", r"\midrule"]
summ["budget"] = {}
for name, (d, _) in data.items():
    x = d[d.c == 0.01]
    for m, lab in (("BaggingPU", "BagPU"), ("BaggingPU+InvFL-filter", "BagPU + FL"), ("BaggingPU+InvFL-soft0.3", "BagPU + FL soft 0.3"),
                   ("Naive", "Naive"), ("Naive+InvFL-filter", "Naive + FL")):
        g = x[x.model == m]
        if not len(g):
            continue
        r = [g[f"r_at_{b}pct"].mean() for b in ("0.1", "0.5", "1", "5")]
        p = [g[f"p_at_{b}pct"].mean() for b in ("0.1", "0.5", "1", "5")]
        dem = (g.demoted_mules / g.n_pos).mean() if "demoted_mules" in g and g.demoted_mules.notna().any() else np.nan
        lost = g.lost_tp_at_1pct.mean() if "lost_tp_at_1pct" in g and g.lost_tp_at_1pct.notna().any() else np.nan
        B.append(f"{name} & {lab} & " + " & ".join(f"{v:.3f}" for v in r + p) + " & " +
                 ("--" if np.isnan(dem) else f"{dem * 100:.1f}\\%") + " & " + ("--" if np.isnan(lost) else f"{-lost:+.1f}") + r" \\")
        summ["budget"][f"{name}|{m}"] = dict(r=r, p=p, demoted=dem, lost=lost)
    B.append(r"\midrule")
B = B[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open(f"{P}/budget.tex", "w").write("\n".join(B))

# ---- table: density filters, coverage, mule rates, share of test mules in the core, runtime and memory
rt = pd.read_csv(f"{R}/density_runtime.csv") if os.path.exists(f"{R}/density_runtime.csv") else None
A = [r"\begin{table}[!t]", r"\centering",
     r"\caption{Label-free density filters on the training window, matched to the FLOPTICS core coverage. Core: share of training "
     r"accounts in the core; Ratio: mule rate outside the core divided by the rate inside (training window); In core: share of "
     r"test-window mules inside the core (false-negative risk of hard demotion). Fit: time in seconds to fit the filter and assign "
     r"training and test accounts in the experiment run (kNN against a 100\,000-account reference sample; DBSCAN and OPTICS on "
     r"subsamples of 30\,000 and 20\,000 accounts, including the bisection for the radius; see Table~\ref{tab:runtime} for a controlled comparison).}", r"\label{tab:densalt}", r"\footnotesize",
     r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{llcccc}", r"\toprule", r"Dataset & Filter & Core & Ratio & In core & Fit (s) \\", r"\midrule"]
for name, (_, j) in data.items():
    if not j:
        continue
    rows = [("FLOPTICS", j["train_core_frac"], j["train_posrate_noise"] / max(j["train_posrate_core"], 1e-9),
             1 - j["test_pos_share_in_noise"], j.get("fl_time_s", np.nan))]
    for nm in ("kNN2", "kNN10", "DBSCAN", "OPTICS"):
        if f"{nm}_train_core_frac" in j:
            rows.append((nm.replace("kNN2", "kNN (2-D)").replace("kNN10", "kNN (10-D)"), j[f"{nm}_train_core_frac"],
                         j[f"{nm}_train_posrate_noise"] / max(j[f"{nm}_train_posrate_core"], 1e-9),
                         j[f"{nm}_test_pos_share_in_core"], j[f"{nm}_time_s"]))
    for k, (nm, cov, ratio, inc, sec) in enumerate(rows):
        A.append(f"{name if k == 0 else ''} & {nm} & {cov * 100:.0f}\\% & {ratio:.1f} & {inc * 100:.1f}\\% & {'--' if not np.isfinite(sec) else f'{sec:.0f}'} \\\\")
    A.append(r"\midrule")
A = A[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/densalt.tex", "w").write("\n".join(A))

if rt is not None:
    W = [r"\begin{table}[!t]", r"\centering", r"\caption{Runtime and peak memory (resident set size) of the density methods on the "
         r"HI-Small training embedding (2-D PCA of candidate accounts, computed beforehand and not timed). Each method fits and labels the "
         r"same random sample of accounts (kNN: distance to the 50th neighbour), in a separate process on the same 4-core Intel Xeon (2.1 GHz); "
         r"peak memory is the process high-water mark (VmHWM), including the Python interpreter and libraries.}",
         r"\label{tab:runtime}", r"\footnotesize", r"\begin{tabular}{lrrr}", r"\toprule", r"Method & Accounts & Time (s) & Peak RSS (MB) \\", r"\midrule"]
    for _, r in rt.iterrows():
        if "seconds" in r and pd.notna(r.get("seconds")):
            W.append(f"{r['method']} & {int(r['n']):,} & {r['seconds']:.1f} & {r['peak_rss_mb']:.0f} \\\\")
        else:
            W.append(f"{r['method']} & {int(r['n']):,} & \\multicolumn{{2}}{{c}}{{not completed}} \\\\")
    W += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/runtime.tex", "w").write("\n".join(W))
    summ["runtime"] = rt.to_dict("records")

json.dump(summ, open(f"{R}/rerank_summary.json", "w"), indent=1, default=float)
print("ok", list(data))
