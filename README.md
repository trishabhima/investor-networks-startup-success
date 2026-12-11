# Investor Networks and Startup Success: reproduction guide

Question: does an investor's position in the funding network predict startup success, beyond the startup's own
facts and its investors' history? Three-model ablation (plus a control), each run with logistic regression and
XGBoost, on the 2013 Crunchbase export (Dan Nguyen dataset). Author: Trisha Bhima.

## Quick start
```
pip install -r requirements.txt
cp /path/to/crunchbase-{companies,investments,rounds,acquisitions}.csv data/raw/    # or: bash run_all.sh /path/to/raw
bash run_all.sh
python src/11_check_reproduction.py /path/to/another/copy_of_this_repo    # optional: compare two runs
```
`run_all.sh` rebuilds every file in `data/processed/` and `results/` from the four raw CSVs. It overwrites existing
files. Seeds are fixed (`SEED = 0`), so the same package versions give the same numbers. Step 07 asserts the label
counts (8,062 companies, 641 positives; train 5,157 / 414; test 2,905 / 227) and stops if they differ.

## What each step does
| Step | Script | Output |
| --- | --- | --- |
| 01 | `src/01_join_clean.py` | `companies_clean.csv`, `investments_clean.csv` (reads `data/raw/*.csv` as latin-1) |
| 02 | `src/02_features_model1.py` | `features_m1.csv`: startup facts known at first funding |
| 04 | `src/04_features_model2.py` | `features_m2.csv`: investor history from deals before first funding, plus `inv_has_records` |
| 06 | `src/06_features_model3.py` | network centrality from a co-investment graph rebuilt at quarterly snapshots. Four variants, see below |
| (inline) | in `run_all.sh` | `features_ctrl.csv`: just `inv_has_records`, for the control model |
| 07 | `src/07_build_labels.py` | `labels_h3.csv` (primary), `labels_h5.csv`, `labels_fo24.csv`, `labels_old.csv` |
| 08 | `run_final.sh` -> `src/08_eval_design.py` | `results/<design>__<model>_metrics.json` and `_test_predictions.csv` |
| 09 | `src/09_paired_contrasts.py` | `results/paired_contrasts.csv`: paired bootstrap differences with 95% intervals |
| 10 | `src/10_shap_lift.py` | `results/shap_*.csv`, `results/lift_curves_h3.csv` |
| check | `src/11_check_reproduction.py` | compares two runs file by file |

Other scripts: `src/03_train_eval.py` holds the learners and hyperparameters (imported by step 08);
`src/06b_verify_model3.py` is the independent brute-force check of the Model 3 features.
## Design
- Models: Model 1 = structured facts; Control = Model 1 + has-investor-records flag; Model 2 = + investor history;
  Model 3 = + network centrality. Each is run with logistic regression and XGBoost.
- Every feature uses only information dated on or before the company's first funding date.
- Primary label (`h3`): acquired within 3 years of first funding, companies first funded by 2010-10-02.
  Train = first funded 2008 or earlier; test = 2009-2010.
- Model 3 variants (step 06): `features_m3_unw.csv` unweighted PageRank (primary); `features_m3.csv` weighted;
  `features_m3_trail5.csv` trailing 5-year window; `features_m3_cb.csv` closeness + betweenness (sampled estimates).
- Checks: H = 5 years (`h5`), follow-on round within 24 months (`fo24`), original exit-vs-closed label with cutoffs
  2011 and 2009 (`old2011`, `old2009`), companies with investor records only (`h3_records`).
- `h3_val__*` results are a train-only validation run (train <= 2007, validate on 2008) used for debugging.

## Notes and limits
- The test cohorts were run once with frozen code. Rerunning unchanged code reproduces the same results. Changing code
  or choices and rerunning on the test cohorts is a second look at the test data and should be disclosed.
- Closeness and betweenness are sampled estimates (300 pivots / 200 sources) and are not independently verified.
- Data limits: Crunchbase selection and back-fill, no closure or IPO dates, and the data ends in October 2013.
- SHAP uses XGBoost's built-in `pred_contribs` (exact tree SHAP), because the `shap` package fails to parse the
  `base_score` of XGBoost 3.x. The `shap` package is not needed.
- Decisions and reasoning are in the project docs: `comps_decision_log.md`, `comps_plan_risk_check.md`,
  `comps_results_new_primary.md`.

## Verified clean rerun (2026-12-10)
Repeated on Python 3.10.12 in a fresh virtual environment with the pinned `requirements.txt` (code + raw CSVs only):
all results matched the saved ones (`RESULT: OK, reproduced`). Python 3.10 and 3.12 both give identical numbers.

### Earlier verified rerun (2026-11-12)
Code plus the four raw CSVs only, in a fresh folder, then `run_all.sh`: all 72 `data/processed` and `results` files
matched the saved ones to 1e-9 (`src/11_check_reproduction.py`). Runtime: about 4 minutes in total on 4 cores; steps 01-06
together about 1 minute, step 08 about 1-2 minutes, step 09 about 75 s, step 10 about 1 s.
Files in `results/` that `run_all.sh` does NOT regenerate: `h3_val__*` (train-only validation run used for debugging;
`python src/08_eval_design.py --validate ...`) and the unprefixed `model1/2/3_*` and `*_inv_subset_*` files
(earlier exploratory runs from the first design).
