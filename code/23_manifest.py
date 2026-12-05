"""Step 23: manifest of the raw result files behind the paper's tables (path, rows, size, SHA-256), so that a reader can
check that a re-run or a downloaded copy matches the files used for the paper. Writes results/MANIFEST.md."""
import os, hashlib, glob
import pandas as pd

ROOT = os.environ.get("MULE_ROOT", ".")
FILES = (["results/main_grid_full_tuned_v2.csv", "results_li/main_grid_full_tuned_v2.csv", "results/paysim_grid_nobal_tuned_v2.csv",
          "results/main_grid_nofmt_v4.csv", "results/main_grid_full_tuned_v3.csv", "results_li/main_grid_full_tuned_v3.csv",
          "results/paysim_grid_nobal_tuned_v3.csv", "results/tuned_params_hi_v2.json", "results_li/tuned_params_li_v2.json",
          "results/tuned_params_paysim_v2.json", "results/invfloptics_filter_full_v2.json", "results_li/invfloptics_filter_full_v2.json",
          "results/paysim_invfloptics_filter_nobal_v2.json", "results/invfloptics_filter_nofmt_v4.json", "results/density_runtime.csv",
          "results/tuning_hi_v2.csv", "results_li/tuning_li_v2.csv", "results/tuning_paysim_v2.csv", "results/scar_check.csv",
          "results/scar_check_featdep.csv"]
         + [f"results_fc2/f{k}/{n}" for k in (1, 2, 3) for n in ("main_grid_full_tuned_v2.csv", "tuned_params_hi_v2.json", "tuning_hi_v2.csv")]
         + [f"results/main_grid_full_tuned_v2_{d}.csv" for d in ("uniform", "lognormal", "featdep")]
         + [f"results/paysim_grid_nobal_tuned_v2_{d}.csv" for d in ("uniform", "lognormal", "featdep")])
L = ["# Result manifest", "", "Raw result files used for the tables of the paper. `rows` counts data rows of a CSV.", "",
     "| File | Rows | Bytes | SHA-256 |", "|---|---|---|---|"]
for f in FILES:
    p = f"{ROOT}/{f}"
    if not os.path.exists(p):
        L.append(f"| {f} | missing | | |"); continue
    b = open(p, "rb").read()
    rows = len(pd.read_csv(p)) if f.endswith(".csv") else ""
    L.append(f"| {f} | {rows} | {len(b)} | `{hashlib.sha256(b).hexdigest()}` |")
open(f"{ROOT}/results/MANIFEST.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
