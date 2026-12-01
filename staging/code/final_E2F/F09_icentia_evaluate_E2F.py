"""Window-level evaluation of Icentia11k, same rules as F05_evaluate_E2F.py, with ROC-AUC within AF patients and a
patient-level AUC. Read by paper_numbers.py.
Output: run_output/final_E2F/icentia/evaluation_icentia_E2F.csv"""
import os, sys, glob, time
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, lopo80, detection, false_alarms
sys.stdout.reconfigure(encoding="utf-8")
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); OUTD = os.path.join(RUN, "final_E2F", "icentia"); os.makedirs(OUTD, exist_ok=True)
OUTF = os.path.join(OUTD, "evaluation_icentia_E2F.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
SRC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", 0, 30, "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", 0, 300, "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", 0, 600, "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", 120, 600, "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", 0, 1200, "mo")}
FIX = joblib.load(os.path.join(RUN, "models", "stage2_A_insample_hazard.joblib"))["thresholds"]
t0 = time.time()
f = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(SRC, "part-*.parquet")))], ignore_index=True)
for c in ("UID", "tl", "seg", "group"): f[c] = f[c].astype("category")
f = f.sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
uid = f.UID.astype(str).values; code = f.tl.cat.codes.values.astype(np.int64)
T = Timeline(code, uid, f.win_end_sec.values.astype(float), f.tte_end.values.astype(float), f.next_onset.values.astype(float))
isaf_w = (f.group == "AF").values; grp_pt = f.groupby("UID", observed=True).group.first().astype(str) == "AF"
print(f"{len(f):,} windows, {f.UID.nunique()} patients [{time.time() - t0:.0f}s]", flush=True)
rows = []
for m, (lbl, lead, H, s) in MODELS.items():
    ps = f[f"ins_{s}"].values.astype(float); y = f[lbl].values.astype(int); ok = ~np.isnan(ps)
    roc = roc_auc_score(y[ok], ps[ok]); roc_af = roc_auc_score(y[ok & isaf_w], ps[ok & isaf_w])
    med = pd.Series(ps[ok]).groupby(uid[ok]).median(); pauc = roc_auc_score(grp_pt.reindex(med.index), med)
    for tag, thr in (("fixed", np.full(len(f), FIX[m])), ("calibrated", lopo80(uid, ok, ps, y))):
        yy, pp, tt = y[ok], ps[ok], thr[ok]; flag = pp >= tt; prev = yy.mean()
        r = dict(dataset="Icentia11k", model=m, threshold=tag, thr_value=np.nanmedian(thr), roc=roc, roc_af_only=roc_af, patient_auc=pauc,
                 window_recall=flag[yy == 1].mean() * 100, lift=yy[flag].mean() / prev if flag.any() else np.nan)
        r.update(detection(T, ok, ps, thr, lead, H)); r.update(false_alarms(T, ok, ps, thr, lead, H)); rows.append(r)
        print(f"{m} {tag} done [{time.time() - t0:.0f}s]", flush=True)
R = pd.DataFrame(rows); R.to_csv(OUTF, index=False)
L = ["# Icentia11k", "",
     "| Threshold | Model | ROC | ROC AF pts only | Patient AUC | Window recall | Lift | Episodes | Episode recall | Patient recall | Mean lead (min) | False alarms/h | Time in warning |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in R.itertuples():
    L.append(f"| {r.threshold} | {r.model} | {r.roc:.3f} | {r.roc_af_only:.3f} | {r.patient_auc:.3f} | {r.window_recall:.1f}% | {r.lift:.2f} | {r.episodes:,} | "
             f"{r.episode_recall:.1f}% | {r.patient_recall:.1f}% | {r.mean_lead:.1f} | {r.fa_h:.2f} | {r.time_in_warning:.1f}% |")
open(os.path.join(OUTD, "table_icentia_E2F.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("written", OUTF)
