# Reproducibility log

This file records how the results in the paper were produced: the software, the seeds, the commands and the checks that were run, and how much the numbers vary when a run is repeated.

## Software and hardware

| Item | Version |
|---|---|
| Python | 3.13.18 |
| numpy | 2.5.3 |
| pandas | 3.0.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| lightgbm | 4.7.0 |
| pyarrow | 26.0.1 |
| matplotlib | 3.11.2 |
| torch (CPU only) | 2.15.0 |
| python-igraph | 1.0.0 |

The same versions are pinned in `requirements.txt`. All runs used a 4-core Intel Xeon at 2.1 GHz with 15 GB of RAM and no GPU. LightGBM uses 4 threads (`num_threads=4`).

## Code version

- The first public version of this repository is commit `c5ccd30`. It contains the code for protocol v2 (sections 1 to 6 of `run_all.sh`).
- Revision 3 adds the following on top of `c5ccd30`:
  - the fixed candidate set, in `common.py` and `11_paysim_grid.py`;
  - `22_fixed_set_table.py` and section 7 of `run_all.sh`;
  - the opt-in deterministic mode (`MULE_DETERMINISTIC`);
  - this file.
- The default settings in revision 3 produce the same scores as `c5ccd30`, up to the run-to-run variation described below.

## Data

| Dataset | Source | Window used |
|---|---|---|
| AMLworld HI-Small and LI-Small | IBM synthetic AML data | 1 to 10 Sep 2022; later days are cut because of the end-of-data artefact |
| PaySim | Synthetic mobile-money log | Hourly steps up to 743; test window steps 497 to 743 |

The data are not included. `run_all.sh` section 1 shows where to place the raw files.

## Seeds

- **Test runs:**
  - LightGBM methods on HI-Small and LI-Small use seeds 0 to 4.
  - PaySim, the ablation, the forward-chaining folds, the delay shapes and the neural models use seeds 0 to 2.
  - A seed fixes the delay draw, the label draw, the bagging subsamples and the LightGBM seed (`seed*10+k` for bag member `k`).
  - In `11_paysim_grid.py` the scenario RNG is `default_rng(1000*seed + int(100*c) + 7*delay)`. The scenario RNG in `08_main_grid.py`/`common.py` is built the same way.
- **Tuning runs:** seeds 100 to 104, which do not overlap with the test seeds.
- **Fixed by design:**
  - The quantile transform and PCA use `random_state=0`.
  - FLOPTICS is deterministic.
  - The random-demotion placebo uses its own RNG, `default_rng(10000 + 100*seed + int(100*c) + 7*delay)`.

## Commands

All commands are in `run_all.sh`, in order.

| Section | What it produces | Approximate time on the machine above |
|---|---|---|
| 1 to 5 | Data preparation, first grids and validity checks | 12 to 15 hours |
| 6 | Protocol v2: all main tables of the paper | About 17 hours |
| 7 | Fixed candidate set (revision 3) | About 6 hours |

Long runs were executed in chunks. `08_main_grid.py` and `14_tune.py` accept `resume`, which skips scenarios already written to the output CSV. Every scenario seeds its own RNG, so a resumed run draws the same labels and subsamples as an uninterrupted one (model scores can still differ slightly, see below).

## Checks that were run

1. **Leakage assertions:**
   - `14_tune.py` asserts that the tuning training window ends before the validation window. It also records the windows in the parameter file (`_windows`).
   - `08_main_grid.py` asserts that the tuning validation window ends no later than the training cut-off.
   - `common.evaluate` asserts that no account labeled in training is scored in the test set.
   - All three assertions pass on every run reported in the paper. A negative test with a deliberately overlapping tuning window stopped with `AssertionError` as expected, and one HI-Small scenario re-run through the asserted scripts reproduced its stored AUPRC.
2. **Fixed candidate set:** the fixed set has the same size, positives and prevalence in every scenario of a dataset, by construction. HI-Small has 370,698 candidates, of which 3,063 are mules (0.83%); PaySim has 168,624 candidates, of which 2,690 are positives (1.60%). The counts are in `supplementary/fixedset_counts.tex`. A first revision-3 run on AMLworld defined the set incorrectly (accounts that were never illicit are coded `-1` and were dropped), which the size check caught; the AMLworld grids were re-run with the corrected definition, and only the corrected files are used.
3. **Re-run comparison:** the v2 grids were run a second time as part of section 7, and the scores on the operational set were compared run by run (next section).

## Run-to-run variation

LightGBM is not bit-for-bit deterministic with several threads under its default settings. Two things change the result:

- the order in which floating-point sums are added up across threads;
- which histogram method LightGBM picks automatically (column-wise or row-wise), because that choice depends on a timing test.

These effects matter when a model has very few positive examples, as in bagging at c = 1%, where a single different split can change the ranking. We checked this directly. On PaySim features with 30 positives and 20,000 unlabeled accounts:

- two identical 4-thread fits gave different predictions;
- two fits with `deterministic=True, force_col_wise=True` gave identical predictions;
- two single-thread fits also gave identical predictions.

### Effect on the reported results

We compared the v2 run with a repeat of the same grids (the first revision-3 run, whose operational-set rows are unaffected by the fixed-set error above).

| Comparison | Size of the difference |
|---|---|
| Naive, Naive + FLOPTICS, oracle, all methods at c = 100% | Identical |
| Bagging-based methods at c = 1%, per run | Up to 0.031 AUPRC (HI-Small) and 0.027 (PaySim) |
| Bagging-based methods at c = 5% and 10%, per run | At most 0.005 |
| Means over runs | Differ by at most 0.003 (HI-Small) and 0.005 (PaySim) |

The paired win counts the paper relies on are identical in both runs at every c, on both datasets:
- Naive versus BagPU;
- BagPU + FLOPTICS versus BagPU.

The conclusions therefore do not depend on this variation. It is of the same order as the seed-to-seed spread, which the paper already reports.

### Bit-identical re-runs

To get bit-identical re-runs, set `MULE_DETERMINISTIC=1`. This adds `deterministic=True, force_col_wise=True` to every LightGBM call.

The paper's numbers were produced without this flag. With it, the results will differ from the paper by about the amounts in the table above, but they will be exactly repeatable.

## Where each table comes from

| Script | Tables |
|---|---|
| `15_paper_tables.py` with `MULE_VERSION=_v2` | Main grids, statistics and the filter-by-c table |
| `18_revision_tables.py` | SCAR, tuning check, forward chaining, delay shapes |
| `21_rerank_tables.py` | Re-ranking, alert budgets, density filters, runtime |
| `22_fixed_set_table.py` (reads the `_v3` grids) | Fixed candidate set |
| `19_supplementary.py` | Supplementary material |
