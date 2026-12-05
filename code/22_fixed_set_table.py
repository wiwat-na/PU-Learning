"""Step 22: operational vs fixed candidate set (revision 3). The operational set drops the accounts labeled in
training, so its size and prevalence change with the scenario; the fixed set is the same for every scenario of a
dataset (AMLworld: test accounts with no illicit activity before the end of the training window; PaySim: accounts
that received no fraud in the training window). Reads the *_v3 grids and writes paper/tables/fixedset.tex,
supplementary/fixedset_counts.tex and results/fixedset_summary.json."""
import os, json
import numpy as np, pandas as pd
from scipy.stats import kendalltau

ROOT = os.environ.get("MULE_ROOT", ".")
R, P, S = f"{ROOT}/results", f"{ROOT}/paper/tables", f"{ROOT}/supplementary"
V = os.environ.get("MULE_VERSION", "_v3")
DS = [("HI-Small", f"{R}/main_grid_full_tuned{V}.csv", 60), ("LI-Small", f"{ROOT}/results_li/main_grid_full_tuned{V}.csv", 60),
      ("PaySim", f"{R}/paysim_grid_nobal_tuned{V}.csv", 36)]
SHOW = [("Naive", "Naive"), ("BaggingPU", "BagPU"), ("BaggingPU+InvFL-filter", "BagPU+FL")]
CS = (0.01, 0.05, 0.1, 1.0)
os.makedirs(S, exist_ok=True)

summ, rows, cnt = {}, [], []
for name, f, nfull in DS:
    if not os.path.exists(f):
        print("missing:", name); continue
    d = pd.read_csv(f)
    nsc = len(d[d.model == "Random-RN"][["delay_days", "c", "seed"]].drop_duplicates())
    if nsc < nfull:
        print(f"incomplete ({nsc}/{nfull}), skipped:", name); continue
    d = d[d.model != "OracleBag"]
    op, fx = d[d["eval"] == "all"], d[d["eval"] == "fixed"]
    k = ["model", "delay_days", "c", "seed"]
    m = op.merge(fx, on=k, suffixes=("_op", "_fx"))
    s = summ[name] = {}
    for c in CS:
        mc = m[m.c == c]
        base = mc[mc.model == "Naive"]
        cnt.append((name, c, int(base.n_cand_op.min()), int(base.n_cand_op.max()), int(base.n_pos_op.min()), int(base.n_pos_op.max()),
                    int(base.n_excluded_op.min()), int(base.n_excluded_op.max()), float(base.prevalence_op.mean()),
                    int(base.n_cand_fx.iloc[0]), int(base.n_pos_fx.iloc[0]), int(base.n_excluded_fx.iloc[0]), float(base.prevalence_fx.iloc[0])))
        g = mc.groupby("model")[["auprc_op", "auprc_fx"]].mean()
        tau = kendalltau(g.auprc_op, g.auprc_fx).statistic
        # per-scenario paired comparisons that the paper relies on
        def wins(a, b, col):
            x = mc.pivot_table(index=["delay_days", "seed"], columns="model", values=col)
            return int((x[a] > x[b]).sum()), int(len(x))
        s[str(c)] = dict(tau=float(tau), n_models=int(len(g)), best_op=g.auprc_op.idxmax(), best_fx=g.auprc_fx.idxmax(),
                         max_abs_mean_diff=float((g.auprc_op - g.auprc_fx).abs().max()),
                         naive_gt_bag_op=wins("Naive", "BaggingPU", "auprc_op"), naive_gt_bag_fx=wins("Naive", "BaggingPU", "auprc_fx"),
                         filt_gt_bag_op=wins("BaggingPU+InvFL-filter", "BaggingPU", "auprc_op"),
                         filt_gt_bag_fx=wins("BaggingPU+InvFL-filter", "BaggingPU", "auprc_fx"),
                         **{f"{mm}_op": float(g.auprc_op.get(mm, np.nan)) for mm, _ in SHOW},
                         **{f"{mm}_fx": float(g.auprc_fx.get(mm, np.nan)) for mm, _ in SHOW})
        rows.append((name, c, s[str(c)]))
json.dump(summ, open(f"{R}/fixedset_summary.json", "w"), indent=1)

pct = lambda c: f"{c * 100:g}\\%"
T = [r"\begin{table}[!t]", r"\centering",
     r"\caption{Operational versus fixed candidate set. Operational: test accounts minus those labeled in training (size and "
     r"prevalence vary with the scenario). Fixed: the same accounts for every scenario of a dataset (AMLworld: no illicit "
     r"activity before the end of the training window; PaySim: no fraud received in the training window). AUPRC is the mean "
     r"over delays and seeds; $\tau$ is Kendall's rank correlation of the mean AUPRC of all methods between the two sets; "
     r"W: runs in which BagPU+FL beats BagPU (operational\,/\,fixed) out of 15 runs on AMLworld and 9 on PaySim. Both sets are scored by "
     r"the same models in a repeat run of the main grids; its operational columns differ from the main run used in the other tables by "
     r"at most 0.002 (HI-Small), 0.001 (LI-Small) and 0.005 (PaySim) in mean AUPRC, because multi-threaded LightGBM is not "
     r"bit-for-bit deterministic (Section~\ref{sec:setup}); no win count changes.}",
     r"\label{tab:fixedset}", r"\footnotesize", r"\setlength{\tabcolsep}{1.8pt}",
     r"\begin{tabular}{llcccccccc}", r"\toprule",
     r"& & \multicolumn{2}{c}{Naive} & \multicolumn{2}{c}{BagPU} & \multicolumn{2}{c}{BagPU+FL} & & W \\",
     r"Data & $c$ & op & fix & op & fix & op & fix & $\tau$ & FL$>$Bag \\", r"\midrule"]
prev = None
for name, c, s in rows:
    if prev and prev != name:
        T.append(r"\midrule")
    prev = name
    w = f"{s['filt_gt_bag_op'][0]}\\,/\\,{s['filt_gt_bag_fx'][0]}"
    T.append(f"{name if c == CS[0] else ''} & {pct(c)} & " + " & ".join(
        f"{s[mm + '_op']:.3f} & {s[mm + '_fx']:.3f}" for mm, _ in SHOW) + f" & {s['tau']:.2f} & {w} \\\\")
T += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/fixedset.tex", "w").write("\n".join(T) + "\n")

C = [r"\begin{table}[!t]", r"\centering",
     r"\caption{Size of the evaluation sets. Ranges are over delays and seeds (operational set); the fixed set does not depend "
     r"on the scenario. Excl.: test accounts left out of the set; prev.: share of mules among the candidates.}",
     r"\label{tab:fixedcounts}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
     r"\begin{tabular}{llccccccc}", r"\toprule",
     r"& & \multicolumn{4}{c}{Operational} & \multicolumn{3}{c}{Fixed} \\",
     r"Data & $c$ & candidates & mules & excl. & prev. & candidates & excl. & prev. \\", r"\midrule"]
prev = None
for (name, c, cmin, cmax, pmin, pmax, emin, emax, pr, fc, fp, fe, fpr) in cnt:
    if prev and prev != name:
        C.append(r"\midrule")
    prev = name
    rg = lambda a, b: f"{a:,}" if a == b else f"{a:,}--{b:,}"
    C.append(f"{name if c == CS[0] else ''} & {pct(c)} & {rg(cmin, cmax)} & {rg(pmin, pmax)} & {rg(emin, emax)} & {pr * 100:.2f}\\% & "
             f"{fc:,} & {fe:,} & {fpr * 100:.2f}\\% \\\\")
C += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{S}/fixedset_counts.tex", "w").write("\n".join(C) + "\n")
print(json.dumps(summ, indent=1)[:3000])
