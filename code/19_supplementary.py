"""Step 19: supplementary material with scenario-level results (AUPRC and recall@1%, mean and SD over seeds).

usage: python 19_supplementary.py   -> supplementary/supplementary.tex (compile with pdflatex)
"""
import os
import pandas as pd

ROOT = os.environ.get("MULE_ROOT", ".")
OUT = f"{ROOT}/supplementary"
os.makedirs(OUT, exist_ok=True)
ORDER = ["Naive", "Spy2step", "BaggingPU", "Random-RN", "InvFL-hard", "BaggingPU+InvFL-filter"]
SHORT = dict(zip(ORDER, ["Naive", "Spy", "BagPU", "Rand-RN", "FL-hard", "BagPU+FL"]))
SETS = [("HI-Small (tuned on the non-overlapping split, 5 seeds)", f"{ROOT}/results/main_grid_full_tuned_v2.csv"),
        ("LI-Small (tuned on the non-overlapping split, 5 seeds)", f"{ROOT}/results_li/main_grid_full_tuned_v2.csv"),
        ("PaySim without balance features (tuned, 3 seeds)", f"{ROOT}/results/paysim_grid_nobal_tuned_v2.csv"),
        ("HI-Small without payment-format features (default configuration, 3 seeds)", f"{ROOT}/results/main_grid_nofmt_v4.csv")]
for k in (1, 2, 3):
    SETS.append((f"HI-Small forward-chaining fold {k} (tuned inside the fold, 3 seeds)", f"{ROOT}/results_fc2/f{k}/main_grid_full_tuned_v2.csv"))
for dist in ("uniform", "lognormal", "featdep"):
    nm = {"featdep": "feature-dependent", "lognormal": "log-normal"}.get(dist, dist)
    SETS.append((f"HI-Small, {nm} delay (3 seeds)", f"{ROOT}/results/main_grid_full_tuned_v2_{dist}.csv"))
    SETS.append((f"PaySim, {nm} delay (3 seeds)", f"{ROOT}/results/paysim_grid_nobal_tuned_v2_{dist}.csv"))
SETS += [("HI-Small, earlier protocol with overlapping validation window 3--7 Sep (5 seeds)", f"{ROOT}/results/main_grid_full_tuned.csv"),
         ("LI-Small, earlier protocol with overlapping validation window 3--7 Sep (5 seeds)", f"{ROOT}/results_li/main_grid_full_tuned.csv")]
# revision 3: the same grids scored on the fixed candidate set (same accounts for every scenario of a dataset)
FIXED_SETS = [("HI-Small, fixed candidate set (5 seeds)", f"{ROOT}/results/main_grid_full_tuned_v3.csv"),
              ("LI-Small, fixed candidate set (5 seeds)", f"{ROOT}/results_li/main_grid_full_tuned_v3.csv"),
              ("PaySim without balance features, fixed candidate set (3 seeds)", f"{ROOT}/results/paysim_grid_nobal_tuned_v3.csv")]

L = [r"\documentclass[10pt]{article}", r"\usepackage[margin=1.6cm,landscape]{geometry}", r"\usepackage{booktabs,longtable}",
     r"\title{Supplementary Material: Positive-Unlabeled Learning on Transaction Graphs for Money-Mule Detection under Label Delay}",
     r"\date{}", r"\begin{document}", r"\maketitle",
     r"Each table lists every scenario (mean label delay in days and labeled fraction $c$) with the test-window AUPRC and the recall "
     r"among the top 1\% of scored accounts (R@1\%), as mean (SD) over seeds. Accounts labeled during training are excluded from the test set "
     r"(operational set), except in the last tables, which use the fixed candidate set (Table~\ref{tab:fixedcounts}). "
     r"The oracle is \textsc{BaggingPU} trained with all true labels of the training window and no delay."]
for title, f, ev in [(t, f, "all") for t, f in SETS] + [(t, f, "fixed") for t, f in FIXED_SETS]:
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f)
    if ev not in set(d["eval"]):
        continue
    d = d[d["eval"] == ev]
    orc = d[d.model == "OracleBag"]
    d = d[d.model.isin(ORDER)]
    g = d.groupby(["delay_days", "c", "model"]).agg(a=("auprc", "mean"), asd=("auprc", "std"), r=("recall_at_1pct", "mean"),
                                                     rsd=("recall_at_1pct", "std")).reset_index()
    L += [r"\section*{" + title + "}",
          f"Oracle: AUPRC {orc.auprc.mean():.3f}, R@1\\% {orc.recall_at_1pct.mean():.3f}.\n",
          r"{\scriptsize\setlength{\tabcolsep}{2.5pt}\begin{longtable}{cc" + "cc" * len(ORDER) + "}", r"\toprule",
          r"Delay & $c$ & " + " & ".join(r"\multicolumn{2}{c}{" + SHORT[m] + "}" for m in ORDER) + r" \\",
          r" & & " + " & ".join(["AUPRC & R@1\\%"] * len(ORDER)) + r" \\", r"\midrule"]
    for (dl, c), x in g.groupby(["delay_days", "c"], sort=True):
        x = x.set_index("model")
        cells = []
        for m in ORDER:
            if m in x.index:
                cells += [f"{x.loc[m, 'a']:.3f} ({x.loc[m, 'asd']:.3f})", f"{x.loc[m, 'r']:.3f} ({x.loc[m, 'rsd']:.3f})"]
            else:
                cells += ["--", "--"]
        L.append(f"{dl} d & {c * 100:g}\\% & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{longtable}}"]
if os.path.exists(f"{OUT}/fixedset_counts.tex"):
    L += [r"\section*{Size of the operational and fixed candidate sets}", open(f"{OUT}/fixedset_counts.tex").read()]
L.append(r"\end{document}")
open(f"{OUT}/supplementary.tex", "w").write("\n".join(L))
print("ok", OUT)
