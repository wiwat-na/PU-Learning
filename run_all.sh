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
python code/08_main_grid.py nofmt 3             # ablation without payment-format features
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
