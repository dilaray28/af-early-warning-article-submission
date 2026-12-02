# Early warning of atrial fibrillation from RR intervals

This repository has the code behind the results, figures and Supporting Information of the article. The model has two stages:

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
| `AFPredictionScripts/code/` | All scripts (listed below) |
| `AFPredictionScripts/run_output/models/` | The final Stage-1 and Stage-2 models |
| `AFPredictionScripts/run_output/corrected_datasets/final_tables_v2/` | The result tables (CSV) of the article |
| `AFPredictionScripts/run_output/article_figures/` | Figures 2–4 and S1–S4 of the article |
| `AFPredictionScripts/run_output/curves/` | The points of the ROC and precision–recall curves of Figure S1 |
| `AFPredictionScripts/run_output/final_E2F/` | The tables written by the `final_E2F` scripts, which the result tables of the article build on |
| `AFPredictionScripts/data_cohorts/` | Icentia11k patient IDs used in the analysis |

For CPSC2021, LT-ECG and LT-PPG, the tables in `final_E2F/` were computed from the stored window files. The article uses the window files built by `cpsc2021_afib/` and `lt_all_patients/`; their results are in `corrected_datasets/final_tables_v2/`.

The databases themselves are public and are not included. To set up and run:

- Set the dataset locations in `AFPredictionScripts/code/main/paths.py` and at the top of the window-building scripts.
- Every script writes its output under `AFPredictionScripts/run_output/`.
- Most scripts refuse to overwrite existing outputs.

**Requirements:** Python 3.12 with numpy, pandas, scikit-learn, scipy, matplotlib, joblib, pyarrow, wfdb and h5py.

## Order of steps

1. **Window files**
   1. `iridia/I0_build_iridia_windows.py`
   2. `featfix/F3_external_windows.py`
   3. `icentia/08_icentia_build_and_score.py`
   4. `featfix/F4_icentia_windows.py`. Then use its output folder `run_output/icentia/windows_featfix/` as `run_output/icentia/windows/`.
   5. `cpsc2021_afib/C1_build_cpsc2021_afib_windows.py`, once with the argument `afonly` and once with `afib`
   6. `lt_all_patients/L1_build_lt_missing_patients.py build`
2. **Main pipeline:** `main/01_features.py`, `02_stage1_hazard.py`, `03b_stage2_final.py`, `04_scores.py`, `05_evaluate.py`.
3. **External scoring**
   1. `experiments/min30/E1_externals_min30.py`, then `experiments/min30/E2_icentia_min30.py`
   2. `cpsc2021_afib/C2_score_cpsc2021_afib.py`, once with the argument `afonly` and once without, then `C8_af_only_without_flutter_patients.py`
   3. `lt_all_patients/L2_score_lt_all.py`
4. **Evaluation**
   1. `final_E2F/F05_evaluate_E2F.py` and `F09_icentia_evaluate_E2F.py`
   2. `F10_evaluate_ep85.py`
   3. `F13_evaluate_ep85_delay60.py` and `F14_robustness_ep85_delay60.py`
   4. `persistence_ep85.py`, then `short_delay_ep85.py`
   5. `paper_numbers.py`, then `lift_exact80.py`, `lift_exact80_icentia_now.py` and `prevalence_matched_lift.py`
   6. `af_density_check.py`, the three `ablation_stages/` scripts and `T2_tsne_E.py`
   7. `cpsc2021_afib/C9_robustness_without_flutter_patients.py`, then `corrected_datasets/R1`, `R2` and `R2b`
   8. `corrected_datasets/R3b_final_tables_cpsc74.py`, which writes the result tables of the article
5. **Figures**
   1. `corrected_datasets/R4b_figures_cpsc74.py` (Figures 2, 3 and S4)
   2. `final_E2F/paper_fig04_coeff.py` (Figure 4) and `final_E2F/paper_figures_print.py` (Figure S3)
   3. `curves/W1_roc_pr_curves.py`, then `curves/W2_roc_pr_curves_tall.py` (Figure S1)
   4. `example_patient/E2_example_alert.py` (Figure S2)

## Scripts

### `AFPredictionScripts/code/library/`

| Script | What it does |
|---|---|
| `common.py` | Defines the shared feature lists, the Stage-2 elastic-net pipeline, the scoring rule and the data loaders. |
| `metrics.py` | Provides window-level metrics (ROC-AUC, PR-AUC, recall, lift), the 80%-recall threshold, the refractory rule and false-alarm counting. |
| `metrics2.py` | Provides the alarm state with a switch-off band and the episode-level evaluation of an alarm state. |
| `window_hrv.py` | Computes the 26 base RR features of one window; the window-building scripts `C1` and `L1` use it. |

### `AFPredictionScripts/code/main/`

| Script | What it does |
|---|---|
| `paths.py` | Sets the input and output locations. |
| `01_features.py` | Builds per-window feature tables: 26 RR features, 72 rolling trend features, time to the next AF onset and labels for the five horizons. |
| `02_stage1_hazard.py` | Trains the Stage-1 ridge hazard model on the SHDB-AF training patients and scores all datasets. |
| `03_stage2_insample.py` | Trains the five Stage-2 elastic-net models and their training thresholds. |
| `03b_stage2_final.py` | Runs `03_stage2_insample.py` with the final SGD setting and checks that the result matches the saved model. |
| `04_scores.py` | Scores every window with the final models, applying rolling-max smoothing. |
| `05_evaluate.py` | Evaluates windows and episodes with training and dataset-calibrated thresholds; the external scoring step uses it. |

### `AFPredictionScripts/code/featfix/` and `AFPredictionScripts/code/iridia/`

| Script | What it does |
|---|---|
| `F3_external_windows.py` | Recomputes 7 base RR features of the external window files with the training-set definitions. |
| `F4_icentia_windows.py` | Does the same for the Icentia11k window files. |
| `I0_build_iridia_windows.py` | Builds the IRIDIA-AF window file, with AF episodes taken from the raw rhythm labels. |

### `AFPredictionScripts/code/icentia/`

| Script | What it does |
|---|---|
| `08_icentia_build_and_score.py` | Builds Icentia11k windows from the raw annotations and scores them. |
| `09_icentia_evaluate.py` | Evaluates Icentia11k at the window and episode level. |

### `AFPredictionScripts/code/cpsc2021_afib/`

| Script | What it does |
|---|---|
| `C1_build_cpsc2021_afib_windows.py` | Builds the CPSC2021 window file with AF taken from the rhythm annotations. Mode `afonly` counts AF only; mode `afib` counts AF or atrial flutter. |
| `C2_score_cpsc2021_afib.py` | Scores those windows with the final models. |
| `C8_af_only_without_flutter_patients.py` | Removes the two patients with atrial flutter from the AF-only scores; 74 patients remain (the CPSC2021 cohort of the article). |
| `C9_robustness_without_flutter_patients.py` | Runs the random-shift comparison and confidence intervals of `F14` for that cohort (Table S6). |

### `AFPredictionScripts/code/lt_all_patients/`

| Script | What it does |
|---|---|
| `L1_build_lt_missing_patients.py` | Builds the LT-ECG and LT-PPG window files with all patients (45 and 42). |
| `L2_score_lt_all.py` | Scores those windows with the final models. |

### `AFPredictionScripts/code/experiments/`

| Script | What it does |
|---|---|
| `min30/E1_externals_min30.py` | Drops external windows with fewer than 30 RR intervals and scores the rest with the final models. |
| `min30/E2_icentia_min30.py` | Does the same for Icentia11k. |
| `shdb_filters/G2_score_and_compare.py` | Scores external window files with the final models; `E1_externals_min30.py` calls it. |

### `AFPredictionScripts/code/final_E2F/`: evaluation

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
| `short_delay_ep85.py` | Compares turn-off delays of 10 s, 30 s, 60 s and 2 min. |
| `F05_evaluate_E2F.py` | Computes window-level results at 80% window recall for all datasets except Icentia11k. |
| `F09_icentia_evaluate_E2F.py` | Computes the same results for Icentia11k. |
| `F10_evaluate_ep85.py` | Sets the alert thresholds at 85% episode sensitivity. |
| `F13_evaluate_ep85_delay60.py` | Computes episode-level results of the final alert rule for every dataset and mode (Figure 3, Table S6). |
| `F14_robustness_ep85_delay60.py` | Runs the random-shift comparison, bootstrap confidence intervals and threshold-transfer check (Figure 3, Note S1, Table S6). |
| `af_density_check.py` | Measures AF recurrence: onsets per hour and the share of sinus-rhythm windows within 20 min before an onset. |
| `paper_numbers.py` | Computes ROC-AUC, PR-AUC, the share of positive windows, dataset sizes, training-window counts, coefficients and the 26-feature ablation (Figure 2, Tables S1, S3, S4 and S5). |
| `lift_exact80.py` | Computes lift at exactly 80% window recall from each dataset's precision–recall curve (Figure 2, Table S4). |
| `lift_exact80_icentia_now.py` | Computes the same lift for Icentia11k. |
| `prevalence_matched_lift.py` | Recomputes external lift at the holdout's share of pre-AF windows. |
| `ablation_stages/ablation_stages.py` | Runs the stage ablation on the SHDB-AF holdout: Stage 1 alone, Stage 2 without hazard features and both stages (Table S5). |
| `ablation_stages/ablation_matched.py` | Runs the same ablation at matched window recall. |
| `ablation_stages/ablation_external.py` | Runs the same ablation on the external datasets. |
| `T2_tsne_E.py` | Analyzes differences between datasets: a dataset classifier, the pre-AF shift of each feature and cosine similarity between datasets. |

### `AFPredictionScripts/code/corrected_datasets/`: result tables of the article

| Script | What it does |
|---|---|
| `R1_robustness_corrected_datasets.py` | Runs the random-shift comparison and confidence intervals of `F14` for the CPSC2021 and LT window files built by `C1` and `L1`. |
| `R2_af_density_corrected_datasets.py`, `R2b_af_density_cpsc74.py` | Compute the AF recurrence statistics of `af_density_check.py` for the same files. |
| `R3b_final_tables_cpsc74.py` | Writes the result tables of the article: the rows of CPSC2021, LT-ECG and LT-PPG are replaced by the results of the 74-patient CPSC2021 cohort and of LT-ECG and LT-PPG with all patients (Tables S1, S4 and S6). |
| `R4b_figures_cpsc74.py` | Draws Figures 2, 3 and S4 from those tables. |

### `AFPredictionScripts/code/final_E2F/`: figures

| Script | What it does |
|---|---|
| `paper_figures.py` | Defines the shared figure settings (feature labels, colors). |
| `paper_figures_print.py` | Draws the window-level heatmap (Figure 2) and the coefficients of 15 features (Figure S3). |
| `paper_fig03_alerts_v3.py` | Draws false alarms, lead time and model versus random alerts (Figure 3) and ECG versus wrist PPG (Figure S4). |
| `paper_fig04_coeff.py` | Draws Figure 4 (coefficients of the 6 most influential features). |

### `AFPredictionScripts/code/curves/` and `AFPredictionScripts/code/example_patient/`

| Script | What it does |
|---|---|
| `curves/W1_roc_pr_curves.py` | Computes the ROC and precision–recall curves of every dataset and mode and checks their ROC-AUC and PR-AUC against the result tables. |
| `curves/W2_roc_pr_curves_tall.py` | Draws Figure S1 from the saved curves. |
| `example_patient/E2_example_alert.py` | Draws Figure S2: the scores, the alert switch-on times and the RR intervals before the first AF onset of one holdout recording. |

### `AFPredictionScripts/code/supplementary/`

| Script | What it does |
|---|---|
| `05_tsne.py` | Implements the t-SNE used by `T2_tsne_E.py`. |
