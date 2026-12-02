# PU Learning on Transaction Graphs for Money-Mule Detection under Label Delay

Code for the paper *"Positive-Unlabeled Learning on Transaction Graphs for Money-Mule Detection under Label Delay: A Benchmark and a Label-Free Density Filter"* by Mehtabhorn Obthong and Wiwat Sriphum (submitted to IEEE Access).

The code simulates **label delay** (exponential, mean 0/1/2 days) and **incomplete labels** (only a fraction c = 100/10/5/1% of discovered mules is labeled) on time-split transaction graphs, and benchmarks positive-unlabeled (PU) learners on directed two-hop graph features. It also contains our implementation of **FLOPTICS** (grid-based OPTICS clustering), used in an inverted role as a label-free filter for alert ranking.

## Data (not included)

All datasets are public. Download them and put the files in `raw/`:

| Dataset | Source | Files |
|---|---|---|
| IBM AMLworld HI-Small, LI-Small | Kaggle: *IBM Transactions for Anti Money Laundering (AML)* (Altman et al., NeurIPS 2023) | `HI-Small_Trans.csv`, `HI-Small_Patterns.txt`, `LI-Small_Trans.csv`, `LI-Small_Patterns.txt` |
| PaySim | Kaggle: *Synthetic Financial Datasets For Fraud Detection* (Lopez-Rojas et al., 2016) | `PS_20174392719_1491204439457_log.csv` |

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

## Reproducing the paper

Run every step from the repository root:

```bash
bash run_all.sh
```

`run_all.sh` lists each step in order with a comment; steps can be run one at a time. All experiments run on CPU (about 12-15 hours in total on a 4-core machine with 16 GB RAM). Intermediate files go to `data/`, results to `results/`, and the LaTeX tables and figures to `paper/tables/` and `paper/figs/`.

## Code overview

| File | Purpose |
|---|---|
| `code/floptics.py` | FLOPTICS: grid partitioning + OPTICS on non-empty bins, reachability plot, cluster extraction; optional `weighted=True` extension (core condition counts points, not bins). `python code/floptics.py` runs a synthetic demo. |
| `code/common.py` | Shared protocol: label-delay scenarios, LightGBM helper, evaluation (AUPRC, recall@1%). |
| `code/gnn.py` | Graph loading, SIGN features, SIGN-MLP, nnPU loss. |
| `code/01_prepare.py` | Account labels, USD normalisation, pattern map, descriptive statistics. |
| `code/02_features.py` | Account features for the train (1-5 Sep), validation (3-7 Sep) and test (6-10 Sep) windows. Data after 10 Sep are cut (generator tail artefact). |
| `code/06a_cache_graph_features.py` | Directed two-hop SIGN features and adjacency matrices. |
| `code/08_main_grid.py` | Main experiment: Naive, BaggingPU, Spy two-step, Random-RN, InvFL-hard, BaggingPU+InvFL-filter, oracle; class-prior estimates (Elkan-Noto, BBE). |
| `code/09_gnn_baselines.py` | Neural baselines (SIGN-MLP backbone): supervised, naive, nnPU with true/BBE/EN priors, simplified PU-GNN-style and PU-Detector-style models. |
| `code/10_paysim_prepare.py`, `code/11_paysim_grid.py` | PaySim preparation (with and without balance features) and experiment grid. |
| `code/13_minpts_sensitivity.py` | Sensitivity of the FLOPTICS filter to MinPts and bin size. |
| `code/14_tune.py` | Hyper-parameter selection on the validation window using PU labels only (PU-AUROC). |
| `code/12_analysis.py`, `code/15_paper_tables.py` | Friedman/Nemenyi and Holm-corrected Wilcoxon tests, LaTeX tables, figures. |
| `code/exploratory/` | Earlier exploratory experiments reported as negative findings (FLOPTICS on low-dimensional embeddings, first baselines). Not needed to reproduce the paper. |

Environment variables `MULE_D`, `MULE_R`, `MULE_TAG`, `MULE_SRC` and `MULE_PAT` switch the scripts to another AMLworld graph (see the LI-Small section of `run_all.sh`).

## Citation

If you use this code, please cite the paper (full reference to be added after publication) and the original FLOPTICS papers:

- W. Sriphum, G. B. Wills, and N. G. Green, "FLOPTICS: A novel automated gating technique for flow cytometry data," *Int. J. Organ. Collect. Intell.*, vol. 12, pp. 1-21, 2022.
- W. Sriphum, G. Wills, and N. Green, "FLOPTICS: A novel flow cytometry data automated gating technique by using of OPTICS clustering technique," in *Proc. COMPLEXIS*, 2020.

## License

MIT (see `LICENSE`).
