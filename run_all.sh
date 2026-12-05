#!/usr/bin/env bash
# Reproduces every result in the paper. Run from the repository root.
# Put the raw files in ./raw first (see README). Total CPU time is roughly 12-15 hours;
# each step can also be run on its own.
set -e
mkdir -p raw data results paper/tables paper/figs

## 1. IBM AMLworld HI-Small
python code/01_prepare.py                       # labels, USD rates, descriptive stats
python code/02_features.py                      # train/val/test window features
python code/06a_cache_graph_features.py         # 2-hop directed SIGN features + adjacency
python code/08_main_grid.py full 5              # main grid, default hyper-parameters
python code/08_main_grid.py nofmt 3             # ablation without payment-format features (first version, MinPts fixed at 5000; the paper uses the section 8 re-run)
python code/14_tune.py hi                       # PU-only tuning on the validation window
python code/08_main_grid.py full 5 tuned        # main grid, tuned (add "resume" to continue an interrupted run)
python code/09_gnn_baselines.py 0
python code/09_gnn_baselines.py 1
python code/09_gnn_baselines.py 2
python code/13_minpts_sensitivity.py hi         # FLOPTICS MinPts x bin-size sensitivity

## 2. PaySim (mule = destination of a fraudulent transfer)
python code/10_paysim_prepare.py raw/PS_20174392719_1491204439457_log.csv
python code/10_paysim_prepare.py raw/PS_20174392719_1491204439457_log.csv --nobal
python code/11_paysim_grid.py bal 3
python code/11_paysim_grid.py nobal 3
python code/14_tune.py paysim
python code/11_paysim_grid.py nobal 3 tuned
python code/13_minpts_sensitivity.py paysim

## 3. IBM AMLworld LI-Small (same scripts, other folders)
mkdir -p data_li results_li
export MULE_SRC=raw/LI-Small_Trans.csv MULE_PAT=raw/LI-Small_Patterns.txt
export MULE_D=./data_li MULE_R=./results_li MULE_TAG=li
python code/01_prepare.py
python code/02_features.py
python code/06a_cache_graph_features.py
python code/14_tune.py li
python code/08_main_grid.py full 5 tuned
unset MULE_SRC MULE_PAT MULE_D MULE_R MULE_TAG

## 4. Tables, statistics and figures for the paper
python code/12_analysis.py
python code/15_paper_tables.py

## 5. Revision checks (leakage-free forward chaining, non-overlapping tuning, delay shapes, SCAR, tuning validity)
# 5a. strict forward chaining on HI-Small: 3 rolling folds (days counted from 1 Sep, hi exclusive)
python code/16_build_windows.py ./data ./fc_f1 train:0:4 test:4:6
python code/16_build_windows.py ./data ./fc_f2 train:2:6 test:6:8
python code/16_build_windows.py ./data ./fc_f3 train:4:8 test:8:10
for k in 1 2 3; do
  mkdir -p results_fc/f$k; cp results/tuned_params_hi.json results_fc/f$k/tuned_params_fc.json
  TEND=$((2 * k + 2))
  MULE_D=./fc_f$k MULE_R=./results_fc/f$k MULE_TAG=fc MULE_TEND_DAYS=$TEND MULE_DELAYS=0,2 MULE_CS=1.0,0.1,0.01 \
    python code/08_main_grid.py full 3 tuned
done
# 5b. non-overlapping tuning split (train 1-3 Sep, validate 4-5 Sep) and its effect on the test window
python code/16_build_windows.py ./data ./fc_tune train:0:3 val:3:5
MULE_D=./fc_tune MULE_TEND_DAYS=3 MULE_TVA_DAYS=5 MULE_OUT=_nonoverlap python code/14_tune.py hi
cp results/tuned_params_hi_nonoverlap.json results/tuned_params_hinonov.json
MULE_DELAYS=1 MULE_CS=1.0,0.1,0.01 MULE_TAG=hinonov MULE_OUT=_nonoverlap python code/08_main_grid.py full 3 tuned
# 5c. delay distributions of the same mean: uniform on [0, 2d] and log-normal (sigma = 1)
for dist in uniform lognormal; do
  MULE_DELAY_DIST=$dist MULE_OUT=_$dist MULE_DELAYS=1,2 MULE_CS=1.0,0.1,0.01 python code/08_main_grid.py full 3 tuned
  MULE_DELAY_DIST=$dist MULE_OUT=_$dist MULE_DELAYS=1,2 MULE_CS=1.0,0.1,0.01 python code/11_paysim_grid.py nobal 3 tuned
done
# 5d. SCAR check and revision tables
HI_D=./data LI_D=./data_li python code/17_scar_check.py
python code/18_revision_tables.py

## 6. Protocol v2 used in the paper: non-overlapping tuning split, tuning inside forward-chaining folds,
##    re-ranking variants and density baselines (E1, E2, E4, E5, E7)
# 6a. tuning splits inside the training window (AMLworld: train 1-3 Sep, validate 4-5 Sep), 5 tuning seeds;
#     forward-chaining folds get an inner split (first three days -> fourth day of the fold's training window)
python code/16_build_windows.py ./data ./fc_tune train:0:3 val:3:5
python code/16_build_windows.py ./data_li ./fc_li_tune train:0:3 val:3:5
python code/16_build_windows.py ./data ./fc_in1 train:0:3 val:3:4
python code/16_build_windows.py ./data ./fc_in2 train:2:5 val:5:6
python code/16_build_windows.py ./data ./fc_in3 train:4:7 val:7:8
MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_v2 python code/14_tune.py paysim
MULE_D=./fc_tune MULE_TEND_DAYS=3 MULE_TVA_DAYS=5 MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_v2 python code/14_tune.py hi
MULE_D=./fc_li_tune MULE_TEND_DAYS=3 MULE_TVA_DAYS=5 MULE_TSEEDS=100,101,102,103,104 MULE_OUT=_v2 python code/14_tune.py li
for k in 1 2 3; do
  mkdir -p results_fc2/f$k
  MULE_D=./fc_in$k MULE_R=./results_fc2/f$k MULE_TEND_DAYS=$((2 * k + 1)) MULE_TVA_DAYS=$((2 * k + 2)) MULE_OUT=_v2 python code/14_tune.py hi
done
# 6b. main grids (also log Naive+filter, soft and random demotion, kNN/DBSCAN/OPTICS filters and alert-budget metrics)
MULE_D=./data MULE_TP=results/tuned_params_hi_v2.json MULE_OUT=_v2 python code/08_main_grid.py full 5 tuned
MULE_D=./data_li MULE_R=./results_li MULE_TAG=li MULE_TP=results_li/tuned_params_li_v2.json MULE_OUT=_v2 python code/08_main_grid.py full 5 tuned
MULE_TP=results/tuned_params_paysim_v2.json MULE_OUT=_v2 python code/11_paysim_grid.py nobal 3 tuned
# 6c. forward-chaining folds with in-fold tuning
for k in 1 2 3; do
  MULE_DENSITY=0 MULE_D=./fc_f$k MULE_R=./results_fc2/f$k MULE_TAG=fc MULE_TP=results_fc2/f$k/tuned_params_hi_v2.json \
    MULE_TEND_DAYS=$((2 * k + 2)) MULE_DELAYS=0,2 MULE_CS=1.0,0.1,0.01 MULE_OUT=_v2 python code/08_main_grid.py full 3 tuned
done
# 6d. delay shapes, including the activity-dependent delay, and the SCAR check for it
for dist in uniform lognormal featdep; do
  MULE_D=./data MULE_DELAY_DIST=$dist MULE_DELAYS=1,2 MULE_CS=1.0,0.1,0.01 MULE_DENSITY=0 MULE_TP=results/tuned_params_hi_v2.json \
    MULE_OUT=_v2_$dist python code/08_main_grid.py full 3 tuned
  MULE_DELAY_DIST=$dist MULE_DELAYS=1,2 MULE_CS=1.0,0.1,0.01 MULE_DENSITY=0 MULE_TP=results/tuned_params_paysim_v2.json \
    MULE_OUT=_v2_$dist python code/11_paysim_grid.py nobal 3 tuned
done
HI_D=./data LI_D=./data_li SCAR_DISTS=featdep SCAR_OUT=_featdep python code/17_scar_check.py
# 6e. runtime and peak memory of the density methods, then all tables and the supplementary material
MULE_D=./data python code/20_density_runtime.py
MULE_VERSION=_v2 python code/15_paper_tables.py
python code/18_revision_tables.py
python code/21_rerank_tables.py
python code/19_supplementary.py

## 7. Revision 3: the same grids, also scored on a fixed candidate set (eval == "fixed" in the CSVs)
##    The v2 grids above give the numbers of the main tables; these re-runs add the fixed set and its counts.
##    Set MULE_DETERMINISTIC=1 for bit-identical re-runs (see REPRODUCIBILITY.md); the paper used the default.
MULE_D=./data MULE_TP=results/tuned_params_hi_v2.json MULE_OUT=_v3 python code/08_main_grid.py full 5 tuned
MULE_D=./data_li MULE_R=./results_li MULE_TAG=li MULE_TP=results_li/tuned_params_li_v2.json MULE_OUT=_v3 python code/08_main_grid.py full 5 tuned
MULE_TP=results/tuned_params_paysim_v2.json MULE_OUT=_v3 python code/11_paysim_grid.py nobal 3 tuned
MULE_VERSION=_v3 python code/22_fixed_set_table.py
python code/19_supplementary.py

## 8. Revision 4: the shortcut ablation with the label-free MinPts rule applied (as in all other experiments),
##    tables, supplementary material and a manifest (SHA-256) of the result files behind the tables
MULE_D=./data MULE_OUT=_v4 python code/08_main_grid.py nofmt 3
MULE_VERSION=_v2 python code/15_paper_tables.py
python code/19_supplementary.py
python code/23_manifest.py
