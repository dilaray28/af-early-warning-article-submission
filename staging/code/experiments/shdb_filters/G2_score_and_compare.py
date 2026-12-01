"""Scores external window files with the final models (no retraining): main/01_features.py on the given window files,
hazard features from the final Stage-1 model, then main/04_scores.py and main/05_evaluate.py. Called by
experiments/min30/E1_externals_min30.py, which sets the input and output folders."""
import os, sys, types, shutil, time
import numpy as np, pandas as pd, joblib
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
MAIN, LIB = os.path.join(CODE, "main"), os.path.join(CODE, "library"); sys.path.insert(0, LIB); sys.path.insert(0, MAIN)
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); X = os.path.join(RUN, "experiments", "shdb_filters")
ALL = ["LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG"]
EXT = sys.argv[1:] or ALL   # optional: datasets to run
SUF = "" if EXT == ALL else "_" + "_".join(EXT)
OUT = os.path.join(X, "pipeline" + SUF); assert not os.path.exists(OUT), "exists - not overwriting"
import paths as real
P = types.ModuleType("paths"); P.OUT = OUT; P.HOLDOUT_REF = real.HOLDOUT_REF
P.WINDOW_FILES = {n: (os.path.join(X, "windows", f"{n}_windows.parquet"),) + real.WINDOW_FILES[n][1:] for n in EXT}
assert all(os.path.exists(v[0]) for v in P.WINDOW_FILES.values()), "G1 output missing"
sys.modules["paths"] = P
for sub in ("features", "hazard", "models", "scores", "results"): os.makedirs(os.path.join(OUT, sub))
shutil.copy(os.path.join(RUN, "results", "evaluation_fixed_and_calibrated.csv"), os.path.join(X, f"reference_evaluation_current{SUF}.csv"))
for m in ("hazard_A.joblib", "stage2_A_insample_hazard.joblib"): shutil.copy(os.path.join(RUN, "models", m), os.path.join(OUT, "models", m))
from common import BASE26
t0 = time.time()


def run(s, edits=()):
    src = open(os.path.join(MAIN, s), encoding="utf-8").read()
    for old, new in edits: assert src.count(old) == 1, (s, old); src = src.replace(old, new)
    print(f"=== {s} [{time.time() - t0:.0f}s]", flush=True); exec(compile(src, s, "exec"), {"__name__": "__main__", "__file__": os.path.join(MAIN, s)})


run("01_features.py")
final = joblib.load(os.path.join(OUT, "models", "hazard_A.joblib"))["model"]
for name in EXT:   # main/02 lines 54-58 (external datasets, final Stage-1 model, no imputation)
    ext = pd.read_parquet(os.path.join(OUT, "features", f"{name}.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
    c_ = ext[BASE26].notna().all(axis=1).values; pe = np.full(len(ext), np.nan); pe[c_] = final.predict_proba(ext.loc[c_, BASE26])[:, 1]
    out = pd.DataFrame({"tl": ext.tl.values, "win_end_sec": ext.win_end_sec.values, "haz20_last": pe})
    out["haz20_max_5m"] = out.groupby("tl", sort=False).haz20_last.transform(lambda s: s.rolling(30, min_periods=1).max())
    out["haz_sdnn_interaction"] = out.haz20_max_5m.values * ext.rr_sdnn.values
    out["haz_stability_interaction"] = out.haz20_max_5m.values * ext.rr_sdnn_rollstd6.values
    out.to_parquet(os.path.join(OUT, "hazard", f"{name}_A.parquet"), index=False)
LOOP = "(" + "".join(f'"{n}", ' for n in EXT) + ")"
run("04_scores.py", [('for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):', f"for name in {LOOP}:")])
run("05_evaluate.py", [('for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "LT-ECG", "CPSC2021", "LT-PPG", "IRIDIA-AF"):', f"for name in {LOOP}:")])

N = pd.read_csv(os.path.join(OUT, "results", "evaluation_fixed_and_calibrated.csv"))
R = pd.read_csv(os.path.join(X, f"reference_evaluation_current{SUF}.csv"))
m = R.merge(N, on=["dataset", "model", "threshold"], suffixes=("_c", "_n")); m = m[m.threshold == "calibrated"]
cols = [("roc", "ROC", 3), ("lift", "Lift", 2), ("window_recall", "Win. recall %", 1), ("episodes", "Episodes", 0),
        ("episode_recall", "Ep. recall %", 1), ("patient_recall", "Pt. recall %", 1), ("mean_lead", "Lead (min)", 1),
        ("fa_h", "FA/h", 2), ("time_in_warning", "Time in warning %", 1)]
L = ["# SHDB beat filters on the external datasets", "",
     "Current = external windows as now (RR 0.25-2.0 s, windows with >= 10 RR). New = SHDB builder's filters (RR 0.25-2.5 s, "
     "windows with < 30 RR dropped). Same installed models, no retraining; site-calibrated thresholds (main-table setting). "
     "Cells: current → new.", ""]
for n in EXT:
    g = os.path.join(X, "windows", f"G1_{n}.md")
    if os.path.exists(g): L += [l for l in open(g, encoding="utf-8").read().splitlines() if l.startswith("- ")][1:3]
sc = {}
for n in EXT:
    a = pd.read_parquet(os.path.join(RUN, "scores", f"{n}.parquet"), columns=["ok_det"]); b = pd.read_parquet(os.path.join(OUT, "scores", f"{n}.parquet"), columns=["ok_det"])
    sc[n] = f"{int(a.ok_det.sum()):,} → {int(b.ok_det.sum()):,}"
L += ["", "Windows scored by the Detector: " + "; ".join(f"{n} {v}" for n, v in sc.items()), "",
      "| Dataset | Model | " + " | ".join(c[1] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
order = {n: i for i, n in enumerate(EXT)}; m = m.assign(o=m.dataset.map(order)).sort_values(["o"], kind="stable")
for _, r in m.iterrows():
    L.append(f"| {r.dataset} | {r.model} | " + " | ".join(f"{r[c + '_c']:.{d}f} → {r[c + '_n']:.{d}f}" for c, _, d in cols) + " |")
txt = "\n".join(L) + "\n"; open(os.path.join(X, f"G2_results{SUF}.md"), "w", encoding="utf-8").write(txt); print(txt)
