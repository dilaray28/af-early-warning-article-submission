"""Evaluation of all datasets except Icentia11k at 80% window recall (training thresholds and thresholds calibrated
within each dataset). Its window-level columns (ROC-AUC, lift, window recall) are read by F10_evaluate_ep85.py and
paper_numbers.py.
Output: run_output/final_E2F/results/evaluation_fixed_and_calibrated.csv"""
import os, sys, time
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, lopo80, detection, false_alarms
sys.stdout.reconfigure(encoding="utf-8")
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); OUTD = os.path.join(RUN, "final_E2F", "results"); os.makedirs(OUTD, exist_ok=True)
OUTF = os.path.join(OUTD, "evaluation_fixed_and_calibrated.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", 0, 30, "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", 0, 300, "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", 0, 600, "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", 120, 600, "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", 0, 1200, "mo")}
FIX = joblib.load(os.path.join(RUN, "models", "stage2_A_insample_hazard.joblib"))["thresholds"]
E_SCORES = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
rows = []
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "LT-ECG", "CPSC2021", "LT-PPG", "IRIDIA-AF"):
    t0 = time.time(); fn = name.replace(" ", "_") + ".parquet"
    path = os.path.join(E_SCORES, fn) if os.path.exists(os.path.join(E_SCORES, fn)) else os.path.join(RUN, "scores", fn)
    f = pd.read_parquet(path); code = pd.factorize(f.tl.values)[0]; assert (np.diff(code) >= 0).all()
    uid = f.UID.astype(str).values
    T = Timeline(code, uid, f.win_end_sec.values.astype(float), f.tte_end.values.astype(float), f.next_onset.values.astype(float))
    for m, (lbl, lead, H, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); y = f[lbl].values.astype(int); ok = ~np.isnan(ps)
        roc = roc_auc_score(y[ok], ps[ok])
        for tag, thr in (("fixed", np.full(len(f), FIX[m])), ("calibrated", lopo80(uid, ok, ps, y))):
            yy, pp, tt = y[ok], ps[ok], thr[ok]; flag = pp >= tt; prev = yy.mean()
            r = dict(dataset=name, model=m, threshold=tag, thr_value=np.nanmedian(thr), roc=roc,
                     window_recall=flag[yy == 1].mean() * 100, lift=yy[flag].mean() / prev if flag.any() else np.nan)
            r.update(detection(T, ok, ps, thr, lead, H)); r.update(false_alarms(T, ok, ps, thr, lead, H)); rows.append(r)
    print(f"{name} done ({time.time() - t0:.0f}s) [{path}]", flush=True)
R = pd.DataFrame(rows); R.to_csv(OUTF, index=False)
SH = {"Detector 30 s": "Detector (30 s)", "Short-Term 5 min": "Short-Term (5 min)", "Clinical 10 min": "Clinical (10 min)",
      "Early Warning 2-12 min": "Early Warning (2–12 min)", "Monitor 20 min": "Monitor (20 min)"}
main = R[((R.dataset == "SHDB holdout") & (R.threshold == "fixed")) | ((R.dataset != "SHDB holdout") & (R.threshold == "calibrated"))]
L = ["# Main table (SHDB holdout: fixed training thresholds; others: site-calibrated)", "",
     "False alarms: hysteresis ±0.05, Fix 1 + Fix 2, refractory = own window, per all scored hours. Recall, lead time and "
     "time in warning: score ≥ threshold. Code: code/final_E2F/F05_evaluate_E2F.py.", "",
     "| Dataset | Model | ROC | Lift | Window recall | Episodes | Episode recall | Patient recall | Mean lead (min) | False alarms/h | Time in warning |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in main.itertuples():
    L.append(f"| {r.dataset} | {SH[r.model]} | {r.roc:.3f} | {r.lift:.2f} | {r.window_recall:.1f}% | {r.episodes:,} | {r.episode_recall:.1f}% | "
             f"{r.patient_recall:.1f}% | {r.mean_lead:.1f} | {r.fa_h:.2f} | {r.time_in_warning:.1f}% |")
open(os.path.join(OUTD, "table_main_E2F.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("written", OUTF)
