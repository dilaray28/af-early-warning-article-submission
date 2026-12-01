# Early warning of atrial fibrillation from RR intervals

This repository has the code behind the results, figures and Supporting Information tables of the article. It has two stages:

1. **Stage 1:** a ridge logistic-regression hazard model on 26 heart-rate-variability features.
2. **Stage 2:** five elastic-net models, one for each prediction horizon:
   - Detector: 30 s
   - Short-Term: 5 min
   - Clinical: 10 min
   - Early Warning: 2–12 min
   - Monitor: 20 min

The models are trained on SHDB-AF and evaluated on the SHDB-AF holdout and seven external datasets: LTAFDB, MIT-BIH AFDB, CPSC2021, LT-ECG, LT-PPG, IRIDIA-AF and Icentia11k.

## Contents

| Folder | Contents |
|---|---|
| `staging/code/` | All scripts (listed below) |
| `staging/run_output/models/` | The final Stage-1 and Stage-2 models |
| `staging/run_output/final_E2F/` | The result tables (CSV) and figures (PNG) used in the article |
| `staging/data_cohorts/` | Icentia11k patient IDs used in the analysis |

The databases themselves are public and are not included. To set up and run:

- Set the dataset locations in `staging/code/main/paths.py` and at the top of the window-building scripts.
- Every script writes its output under `staging/run_output/`.
- Most scripts refuse to overwrite existing outputs.

**Requirements:** Python 3.12 with numpy, pandas, scikit-learn, scipy, matplotlib, joblib, pyarrow and wfdb.

## Order of steps

1. **Window files**
   1. `iridia/I0_build_iridia_windows.py`
   2. `featfix/F3_external_windows.py`
   3. `icentia/08_icentia_build_and_score.py`
   4. `featfix/F4_icentia_windows.py`. Then use its output folder `run_output/icentia/windows_featfix/` as `run_output/icentia/windows/`.
2. **Main pipeline:** `main/01_features.py`, `02_stage1_hazard.py`, `03b_stage2_final.py`, `04_scores.py`, `05_evaluate.py`.
3. **External scoring:** `experiments/min30/E1_externals_min30.py`, then `experiments/min30/E2_icentia_min30.py`.
4. **Evaluation:**
   1. `final_E2F/F05_evaluate_E2F.py` and `F09_icentia_evaluate_E2F.py`
   2. `F10_evaluate_ep85.py`
   3. `F13_evaluate_ep85_delay60.py` and `F14_robustness_ep85_delay60.py`
   4. `persistence_ep85.py`, then `short_delay_ep85.py`
   5. `paper_numbers.py`, then `lift_exact80.py`, `lift_exact80_icentia_now.py` and `prevalence_matched_lift.py`
   6. `af_density_check.py`, the three `ablation_stages/` scripts and `T2_tsne_E.py`
5. **Figures:** `paper_figures_print.py`, `paper_fig03_alerts_v3.py`, `paper_fig04_coeff.py`.

## Scripts

### `staging/code/library/`

| Script | What it does |
|---|---|
| `common.py` | Defines the shared feature lists, the Stage-2 elastic-net pipeline, the scoring rule and the data loaders. |
| `metrics.py` | Provides window-level metrics (ROC-AUC, PR-AUC, recall, lift), the 80%-recall threshold, the refractory rule and false-alarm counting. |
| `metrics2.py` | Provides the alarm state with a switch-off band and the episode-level evaluation of an alarm state. |

### `staging/code/main/`

| Script | What it does |
|---|---|
| `paths.py` | Sets the input and output locations. |
| `01_features.py` | Builds per-window feature tables: 26 RR features, 72 rolling trend features, time to the next AF onset and labels for the five horizons. |
| `02_stage1_hazard.py` | Trains the Stage-1 ridge hazard model on the SHDB-AF training patients and scores all datasets. |
| `03_stage2_insample.py` | Trains the five Stage-2 elastic-net models and their training thresholds. |
| `03b_stage2_final.py` | Runs `03_stage2_insample.py` with the final SGD setting and checks that the result matches the saved model. |
| `04_scores.py` | Scores every window with the final models, applying rolling-max smoothing. |
| `05_evaluate.py` | Evaluates windows and episodes with training and dataset-calibrated thresholds; the external scoring step uses it. |

### `staging/code/featfix/` and `staging/code/iridia/`

| Script | What it does |
|---|---|
| `F3_external_windows.py` | Recomputes 7 base RR features of the external window files with the training-set definitions. |
| `F4_icentia_windows.py` | Does the same for the Icentia11k window files. |
| `I0_build_iridia_windows.py` | Builds the IRIDIA-AF window file, with AF episodes taken from the raw rhythm labels. |

### `staging/code/icentia/`

| Script | What it does |
|---|---|
| `08_icentia_build_and_score.py` | Builds Icentia11k windows from the raw annotations and scores them. |
| `09_icentia_evaluate.py` | Evaluates Icentia11k at the window and episode level. |

### `staging/code/experiments/`

| Script | What it does |
|---|---|
| `min30/E1_externals_min30.py` | Drops external windows with fewer than 30 RR intervals and scores the rest with the final models. |
| `min30/E2_icentia_min30.py` | Does the same for Icentia11k. |
| `shdb_filters/G2_score_and_compare.py` | Scores external window files with the final models; `E1_externals_min30.py` calls it. |

### `staging/code/final_E2F/`: evaluation

| Script | What it does |
|---|---|
| `rules_E2F.py` | Provides the shared episode-level rules: timelines, onset detection within the horizon, lead time, false alarms and leave-one-patient-out thresholds. |
| `threshold_sweep_option_a.py` | Provides the alarm-state and random-shift functions that the evaluation scripts load. |
| `ab_points_option_a.py` | Provides the episode-peak functions used to set thresholds by episode sensitivity. |
| `episode_target_90.py` | Provides the leave-one-patient-out threshold function. |
| `threshold_2x2_unified.py` | Provides the model setting, patient weights and training out-of-fold scoring code used by `persistence_ep85.py`. |
| `persistence_ep85.py` | Saves the training out-of-fold scores used for the holdout thresholds in the turn-off delay comparison. |
| `trend_gate_ep85.py` | Provides the score-trend function used by `confirm_offdelay_ep85.py`. |
| `confirm_offdelay_ep85.py` | Holds the switch-off comparison code that `short_delay_ep85.py` reuses. |
| `short_delay_ep85.py` | Compares turn-off delays of 10 s, 30 s, 60 s and 2 min (Table S4). |
| `F05_evaluate_E2F.py` | Computes window-level results at 80% window recall for all datasets except Icentia11k. |
| `F09_icentia_evaluate_E2F.py` | Computes the same results for Icentia11k. |
| `F10_evaluate_ep85.py` | Sets the alert thresholds at 85% episode sensitivity (Table S5). |
| `F13_evaluate_ep85_delay60.py` | Computes episode-level results of the final alert rule for every dataset and mode (Figure 3, Table S9). |
| `F14_robustness_ep85_delay60.py` | Runs the random-shift comparison, bootstrap confidence intervals and threshold-transfer check (Figure 3, Note S1, Table S9). |
| `af_density_check.py` | Measures AF recurrence: onsets per hour and the share of sinus-rhythm windows within 20 min before an onset (Table S10). |
| `paper_numbers.py` | Computes ROC-AUC, PR-AUC, the share of positive windows, dataset sizes, training-window counts, coefficients and the 26-feature ablation (Figure 2, Tables S3, S6 and S7). |
| `lift_exact80.py` | Computes lift at exactly 80% window recall from each dataset's precision–recall curve (Figure 2, Table S6). |
| `lift_exact80_icentia_now.py` | Computes the same lift for Icentia11k. |
| `prevalence_matched_lift.py` | Recomputes external lift at the holdout's share of pre-AF windows (Table S8). |
| `ablation_stages/ablation_stages.py` | Runs the stage ablation on the SHDB-AF holdout: Stage 1 alone, Stage 2 without hazard features and both stages (Table S7). |
| `ablation_stages/ablation_matched.py` | Runs the same ablation at matched window recall (Table S7). |
| `ablation_stages/ablation_external.py` | Runs the same ablation on the external datasets (Table S7). |
| `T2_tsne_E.py` | Analyzes differences between datasets: a dataset classifier, the pre-AF shift of each feature and cosine similarity between datasets (Note S2, Table S11). |

### `staging/code/final_E2F/`: figures

| Script | What it does |
|---|---|
| `paper_figures.py` | Defines the shared figure settings (feature labels, colors). |
| `paper_figures_print.py` | Draws Figure 2 (window-level heatmap) and Figure S1 (coefficients of 15 features). |
| `paper_fig03_alerts_v3.py` | Draws Figure 3 (false alarms, lead time, model versus random alerts) and Figure S2 (ECG versus wrist PPG). |
| `paper_fig04_coeff.py` | Draws Figure 4 (coefficients of the 6 most influential features). |

### `staging/code/supplementary/`

| Script | What it does |
|---|---|
| `05_tsne.py` | Implements the t-SNE used by `T2_tsne_E.py`. |
