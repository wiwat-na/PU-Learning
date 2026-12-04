"""Step 18: tables for the robustness checks (SCAR check, PU-AUROC tuning validity, forward chaining,
delay distributions, non-overlapping tuning). Writes paper/tables/{scar,tunecheck,forward,delaydist}.tex and
results/revision_summary.json. Skips any table whose inputs are missing."""
import os, json, numpy as np, pandas as pd
from scipy.stats import kendalltau, wilcoxon, friedmanchisquare

ROOT = "."
R, P = f"{ROOT}/results", f"{ROOT}/paper/tables"
SHORT = {"Naive": "Naive", "Spy2step": "Spy", "BaggingPU": "BagPU", "Random-RN": "Rand-RN",
         "InvFL-hard": "FL-hard", "BaggingPU+InvFL-filter": "BagPU+FL"}
ORDER = ["Naive", "Spy2step", "BaggingPU", "Random-RN", "InvFL-hard", "BaggingPU+InvFL-filter"]
summ = {}


def write(name, lines):
    open(f"{P}/{name}.tex", "w").write("\n".join(lines))


# ---- SCAR check
f = f"{R}/scar_check.csv"
if os.path.exists(f):
    d = pd.read_csv(f)
    if os.path.exists(f"{R}/scar_check_featdep.csv"):
        d = pd.concat([d, pd.read_csv(f"{R}/scar_check_featdep.csv").query("delay > 0")])
    g = d.groupby(["dataset", "dist", "delay", "c"])[["frac_labelled", "auc_features", "auc_first_time"]].mean().reset_index()
    T = [r"\begin{table}[!t]", r"\centering",
         r"\caption{How far label delay moves the labeling mechanism from SCAR. Among the true mules of the training window, "
         r"AUROC of a cross-validated classifier separating labeled from not-yet-labeled mules using the account features "
         r"(0.5 = SCAR) and using the first illicit time alone. Mean over 3 seeds; $c=100\%$ except the random control.}",
         r"\label{tab:scar}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{llcccc}", r"\toprule",
         r"Dataset & Delay & Mean & Labeled & AUROC feat. & AUROC time \\", r"\midrule"]
    for ds in ("HI-Small", "LI-Small", "PaySim"):
        x = g[g.dataset == ds]
        for _, r in x.iterrows():
            lab = "none, $c$=10\\%" if r.delay == 0 else {"exp": "exponential", "uniform": "uniform", "lognormal": "log-normal", "featdep": "feature-dep."}[r.dist]
            T.append(f"{ds} & {lab} & {int(r.delay)} d & {r.frac_labelled * 100:.0f}\\% & {r.auc_features:.2f} & {r.auc_first_time:.2f} \\\\")
        T.append(r"\midrule")
    T = T[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("scar", T)
    summ["scar"] = g.to_dict("records")

# ---- PU-AUROC tuning validity
rows = []
for ds, f in (("HI-Small", f"{R}/tuning_hi_v2.csv"), ("LI-Small", f"{ROOT}/results_li/tuning_li_v2.csv"),
              ("PaySim", f"{R}/tuning_paysim_v2.csv")):
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f)
    for (m, c, s), g in d.groupby(["method", "c", "seed"]):
        sel = g.loc[g.pu_auroc.idxmax()]
        rows.append(dict(ds=ds, c=c, tau_roc=kendalltau(g.pu_auroc, g.true_auroc).statistic,
                         tau_prc=kendalltau(g.pu_auroc, g.true_auprc).statistic,
                         loss=(g.true_auprc.max() - sel.true_auprc) / g.true_auprc.max(),
                         spread=(g.true_auprc.max() - g.true_auprc.min()) / g.true_auprc.max(), npos=g.n_val_pos.mean()))
if rows:
    o0 = pd.DataFrame(rows)
    o = o0.groupby(["ds", "c"]).mean(numeric_only=True).reset_index()
    o["tau_roc_sd"] = o0.groupby(["ds", "c"]).tau_roc.std().values
    T = [r"\begin{table}[!t]", r"\centering",
         r"\caption{Validity of PU-AUROC for hyper-parameter selection on the validation window. Kendall $\tau$ between the PU-AUROC "
         r"ranking of the 6 configurations and their ranking by true AUROC and true AUPRC; AUPRC lost by the PU-AUROC choice relative to the "
         r"best configuration, and the best-to-worst spread for reference. Non-overlapping split (AMLworld: train 1--3, validate 4--5 Sep); "
         r"mean (SD for $\tau$) over 4 methods $\times$ 5 tuning seeds; Pos.: mean number of validation PU positives. With fewer than 10, "
         r"the pre-specified default configuration is used instead of the PU-AUROC choice.}",
         r"\label{tab:tunecheck}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lcccccc}", r"\toprule",
         r"Dataset & $c$ & Pos. & $\tau$ (AUROC) & $\tau$ (AUPRC) & Loss & Spread \\", r"\midrule"]
    for ds in o.ds.unique():
        for _, r in o[o.ds == ds].sort_values("c", ascending=False).iterrows():
            T.append(f"{ds} & {r.c * 100:.0f}\\% & {r.npos:.0f} & {r.tau_roc:.2f} ({r.tau_roc_sd:.2f}) & {r.tau_prc:.2f} & {r.loss * 100:.0f}\\% & {r.spread * 100:.0f}\\% \\\\")
        T.append(r"\midrule")
    T = T[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tunecheck", T)
    summ["tunecheck"] = o.to_dict("records")


# ---- forward chaining
def stats_block(q, ref="BaggingPU"):
    """Unit = cell (all index levels except seed, seed-averaged): seeds are not independent datasets."""
    lv = [n for n in q.index.names if n != "seed"]
    p = q.groupby(level=lv).mean()
    rk = p.rank(axis=1, ascending=False).mean()
    fr = friedmanchisquare(*[p[c] for c in p.columns]).pvalue
    out, brng = {}, np.random.default_rng(0)
    for m in q.columns:
        if m == ref:
            continue
        x = (p[m] - p[ref]).values
        b = x[brng.integers(0, len(x), (10000, len(x)))].mean(1)
        out[m] = dict(rank=rk[m], d=x.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975),
                      w=int((x > 0).sum()), l=int((x < 0).sum()), p=wilcoxon(x).pvalue)
    ms = [m for m in out]; ph = np.minimum(1, np.maximum.accumulate([(len(ms) - i) * out[m]["p"] for i, m in enumerate(sorted(ms, key=lambda m: out[m]["p"]))]))
    for m, v in zip(sorted(ms, key=lambda m: out[m]["p"]), ph):
        out[m]["ph"] = v
    out[ref] = dict(rank=rk[ref])
    return out, fr


fc = [f"{ROOT}/results_fc2/f{k}/main_grid_full_tuned_v2.csv" for k in (1, 2, 3)]
FC_TUNED_IN_FOLD = all(os.path.exists(f) for f in fc)
if not FC_TUNED_IN_FOLD:
    fc = [f"{ROOT}/results_fc/f{k}/main_grid_full_tuned.csv" for k in (1, 2, 3)]
if all(os.path.exists(f) for f in fc):
    D = []
    for k, f in enumerate(fc, 1):
        d = pd.read_csv(f); d = d[d["eval"] == "all"]; d["fold"] = k; D.append(d)
    d = pd.concat(D)
    orc = d[d.model == "OracleBag"].groupby("fold").auprc.mean()
    q = d[d.model != "OracleBag"].pivot_table(index=["fold", "delay_days", "c", "seed"], columns="model", values="auprc")[ORDER]
    st, fr = stats_block(q)
    m = q.groupby(level=[0, 2]).mean()
    T = [r"\begin{table*}[!t]", r"\centering",
         r"\caption{Rolling forward-chaining evaluation on HI-Small: three folds with a 4-day training window followed by the next "
         r"2 days as test window (no overlap). Mean AUPRC over delays of 0 and 2 days and 3 seeds; " + ("hyper-parameters tuned inside each fold on an inner split (train on the first three days, validate on the fourth; "
         "pre-specified default when the validation day has fewer than 10 PU positives)" if FC_TUNED_IN_FOLD else "hyper-parameters selected on the main split") + r". Bottom: "
         r"average rank over the 18 fold$\times$delay$\times c$ cells (Friedman $p$=" + f"{fr:.1e}" + r"); mean paired difference "
         r"to \BagPU\ over the 18 cells with 95\% bootstrap CI and cells won/lost; Wilcoxon test over the cells, Holm-corrected.}", r"\label{tab:forward}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lcc" + "c" * len(ORDER) + "}", r"\toprule",
         r"Fold (train $\rightarrow$ test) & Oracle & $c$ & " + " & ".join(SHORT[x] for x in ORDER) + r" \\", r"\midrule"]
    names = {1: "1--4 $\\rightarrow$ 5--6 Sep", 2: "3--6 $\\rightarrow$ 7--8 Sep", 3: "5--8 $\\rightarrow$ 9--10 Sep"}
    for k in (1, 2, 3):
        for j, c in enumerate((1.0, 0.1, 0.01)):
            row = m.loc[(k, c)]
            best = row.max()
            cells = [(f"\\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}") for v in row.values]
            T.append(f"{names[k] if j == 0 else ''} & {f'{orc[k]:.3f}' if j == 0 else ''} & {c * 100:.0f}\\% & " + " & ".join(cells) + r" \\")
        T.append(r"\midrule")
    T.append(r"\multicolumn{3}{l}{Average rank} & " + " & ".join(f"{st[x]['rank']:.2f}" for x in ORDER) + r" \\")
    T.append(r"\multicolumn{3}{l}{$\Delta$ vs \BagPU\ (W/L)} & " + " & ".join(
        ("--" if x == "BaggingPU" else f"{st[x]['d']:+.3f} ({st[x]['w']}/{st[x]['l']})") for x in ORDER) + r" \\")
    T.append(r"\multicolumn{3}{l}{95\% CI of $\Delta$} & " + " & ".join(
        ("--" if x == "BaggingPU" else f"[{st[x]['lo']:+.3f}, {st[x]['hi']:+.3f}]") for x in ORDER) + r" \\")
    T.append(r"\multicolumn{3}{l}{$p_{\mathrm{Holm}}$} & " + " & ".join(("--" if x == "BaggingPU" else f"{st[x]['ph']:.2g}") for x in ORDER) + r" \\")
    T += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write("forward", T)
    fl = {}
    for c in (1.0, 0.1, 0.01):
        x = (q["BaggingPU+InvFL-filter"] - q["BaggingPU"]).xs(c, level="c")
        fl[str(c)] = dict(d=x.mean(), w=int((x > 0).sum()), l=int((x < 0).sum()))
    summ["forward"] = dict(friedman_p=fr, oracle=orc.to_dict(), stats=st, filter_by_c=fl)

# ---- delay distributions (HI-Small, and PaySim if present)
blocks = []
for ds, base, alt in (("HI-Small", f"{R}/main_grid_full_tuned_v2.csv", f"{R}/main_grid_full_tuned_v2_{{}}.csv"),
                      ("PaySim", f"{R}/paysim_grid_nobal_tuned_v2.csv", f"{R}/paysim_grid_nobal_tuned_v2_{{}}.csv")):
    have = [x for x in ("uniform", "lognormal", "featdep") if os.path.exists(alt.format(x))]
    if not have:
        continue
    for dist, f in [("exponential", base)] + [(x, alt.format(x)) for x in have]:
        d = pd.read_csv(f); d = d[(d["eval"] == "all") & d.delay_days.isin([1, 2]) & d.c.isin([1.0, 0.1, 0.01]) & (d.seed < 3)]
        if dist != "exponential":
            k = d[d.model == "Random-RN"][["delay_days", "c", "seed"]].drop_duplicates()
            if len(k) < 18:
                continue
        q = d[d.model != "OracleBag"].pivot_table(index=["delay_days", "c", "seed"], columns="model", values="auprc")[ORDER]
        blocks.append((ds, dist, q))
if blocks:
    T = [r"\begin{table*}[!t]", r"\centering",
         r"\caption{Robustness to the shape of the delay distribution (same mean): exponential (main results), uniform on $[0, 2\bar d]$ and "
         r"heavy-tailed log-normal ($\sigma=1$), and a feature-dependent exponential delay whose mean shrinks with the mule's activity "
         r"(busy mules are discovered sooner). Mean AUPRC over mean delays of 1 and 2 days and 3 seeds per labeled fraction, and average rank "
         r"over the 6 delay$\times c$ cells.}", r"\label{tab:delaydist}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{llc" + "c" * len(ORDER) + "}", r"\toprule",
         r"Dataset & Delay shape & $c$ & " + " & ".join(SHORT[x] for x in ORDER) + r" \\", r"\midrule"]
    summ["delaydist"] = {}
    for ds, dist, q in blocks:
        m = q.groupby(level="c").mean()
        for j, c in enumerate((1.0, 0.1, 0.01)):
            row = m.loc[c]; best = row.max()
            cells = [(f"\\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}") for v in row.values]
            dn = {"featdep": "feature-dep.", "lognormal": "log-normal"}.get(dist, dist)
            T.append(f"{ds if j == 0 else ''} & {dn if j == 0 else ''} & {c * 100:.0f}\\% & " + " & ".join(cells) + r" \\")
        rk = q.groupby(level=[0, 1]).mean().rank(axis=1, ascending=False).mean()
        T.append(r" & & rank & " + " & ".join(f"{rk[x]:.2f}" for x in ORDER) + r" \\")
        T.append(r"\midrule")
        summ["delaydist"][f"{ds}/{dist}"] = dict(mean_by_c=m.round(4).to_dict(), rank=rk.round(2).to_dict())
    T = T[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    write("delaydist", T)

# ---- protocol comparison: overlapping validation window (revision 1) vs non-overlapping split (revision 2), all scenarios
summ["protocol"] = {}
for ds, fa, fb, pa, pb in (("HI-Small", f"{R}/main_grid_full_tuned.csv", f"{R}/main_grid_full_tuned_v2.csv",
                            f"{R}/tuned_params_hi.json", f"{R}/tuned_params_hi_v2.json"),
                           ("LI-Small", f"{ROOT}/results_li/main_grid_full_tuned.csv", f"{ROOT}/results_li/main_grid_full_tuned_v2.csv",
                            f"{ROOT}/results_li/tuned_params_li.json", f"{ROOT}/results_li/tuned_params_li_v2.json")):
    if not (os.path.exists(fa) and os.path.exists(fb)):
        continue
    sel = lambda d: d[(d["eval"] == "all") & d.model.isin(ORDER)].pivot_table(index=["delay_days", "c", "seed"], columns="model", values="auprc")[ORDER]
    qa, qb = sel(pd.read_csv(fa)), sel(pd.read_csv(fb))
    idx = qa.index.intersection(qb.index)
    if len(idx) < 60:
        continue
    ca, cb = qa.loc[idx].groupby(level=[0, 1]).mean(), qb.loc[idx].groupby(level=[0, 1]).mean()
    dd = (cb - ca).values.ravel()
    bt = np.random.default_rng(0)
    boot = [dd[bt.integers(0, len(dd), len(dd))].mean() for _ in range(5000)]
    a0, b0 = json.load(open(pa)), json.load(open(pb))
    summ["protocol"][ds] = dict(mean_diff=float(dd.mean()), ci=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                                wins=int((dd > 0).sum()), losses=int((dd < 0).sum()), p=float(wilcoxon(dd).pvalue),
                                rank_overlap=ca.rank(axis=1, ascending=False).mean().round(2).to_dict(),
                                rank_v2=cb.rank(axis=1, ascending=False).mean().round(2).to_dict(),
                                n_choices_changed=int(sum(a0[m][c] != b0[m][c] for m in a0 if not m.startswith("_") for c in a0[m])),
                                n_choices=int(sum(len(a0[m]) for m in a0 if not m.startswith("_"))))

json.dump(summ, open(f"{R}/revision_summary.json", "w"), indent=1, default=float)
print(json.dumps({k: (v if k != "scar" else "...") for k, v in summ.items()}, indent=1, default=float)[:4000])
