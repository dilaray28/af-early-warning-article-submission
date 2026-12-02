"""Input and output locations of the pipeline. Set the paths to your own copies of the datasets before running;
every output is written under AFPredictionScripts/run_output."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "library"))
HEART = r"C:\Users\<user>\Heart"
SHDB_DIR = (r"C:\Users\<user>\Downloads\shdb-af-a-japanese-holter-ecg-database-of-atrial-fibrillation-1.0.1"
            r"\shdb-af-a-japanese-holter-ecg-database-of-atrial-fibrillation-1.0.1")
WINDOW_FILES = {  # dataset: (stored window file, reference of the stored time_to_next_af_sec, excluded patients)
    "SHDB": (SHDB_DIR + r"\shdbaf_windows_recordgrid_atrisk_hazard20s_hist_PLUS99_RECREATED.parquet", "end", None),
    "LTAFDB": (HEART + r"\ltafdb_windows.parquet", "start", None),
    "MIT-BIH": (HEART + r"\mitbih_afdb_windows.parquet", "start", None),
    "CPSC2021": (HEART + r"\cpsc2021_windows.parquet", "start", None),
    # all LT-ECG / LT-PPG patients are included
    "LT-ECG": (HEART + r"\zenodo_ecgppg_windows.parquet", "start", None),
    "LT-PPG": (HEART + r"\zenodo_ppg_windows.parquet", "start", None),
}
# time reference verified against the raw annotations: raw_data_checks/V1_tte_reference_all.py, X1, X2
HOLDOUT_REF = HEART + r"\paper_checks\stage1_overlap_holdout.csv"
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "run_output"))
for sub in ("features", "hazard", "models", "scores", "results"): os.makedirs(os.path.join(OUT, sub), exist_ok=True)
# IRIDIA-AF, all 167 patients: window file built from the raw IRIDIA
# records by code/iridia/I0_build_iridia_windows.py (run it before 01); time to onset measured from the window end
IRIDIA_DIR = r"C:\Users\<user>\Downloads\iridia-af-records-v1.0.1\iridia-af-records-v1.0.1"
WINDOW_FILES["IRIDIA-AF"] = (os.path.join(OUT, "windows", "IRIDIA-AF_windows.parquet"), "end", None)
# The external window files above use different definitions for 7 base RR features
# than the SHDB training file. external_features/F3_external_windows.py writes copies with those 7 features recomputed from the
# raw beats under the training definitions (all other columns unchanged); the pipeline reads these copies.
# The original files (above) stay untouched and are still the input of F3.
ORIGINAL_WINDOW_FILES = dict(WINDOW_FILES)
for _n in ("LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG"):
    WINDOW_FILES[_n] = (os.path.join(OUT, "windows", f"{_n}_windows.parquet"),) + WINDOW_FILES[_n][1:]
