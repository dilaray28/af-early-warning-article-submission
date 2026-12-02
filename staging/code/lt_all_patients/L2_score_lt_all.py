"""L2: score the LT-ECG-ALL and LT-PPG-ALL windows (L1) with the final models, no retraining. Same steps as the other
external datasets (experiments/min30/E1_externals_min30.py + experiments/shdb_filters/G2_score_and_compare.py):
windows with < 30 RR dropped; main/01_features (trends, labels), Stage-1 hazard from the final model, main/04_scores
and main/05_evaluate run unchanged. Everything is written under run_output/lt_all_patients/ (refuses to overwrite)."""
import os, sys, types, shutil, time
import numpy as np, pandas as pd, joblib
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
MAIN, LIB = os.path.join(CODE, "main"), os.path.join(CODE, "library"); sys.path.insert(0, LIB); sys.path.insert(0, MAIN)
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); X = os.path.join(RUN, "lt_all_patients"); NAMES = ["LT-ECG-ALL", "LT-PPG-ALL"]
OUT = os.path.join(X, "pipeline"); W = os.path.join(X, "windows"); assert not os.path.exists(OUT) and not os.path.exists(W), "exists - not overwriting"
os.makedirs(W)
for n in NAMES:
    st = pd.read_parquet(os.path.join(X, "windows_all", f"{n}_windows.parquet")); keep = st.rr_n >= 30
    st[keep].reset_index(drop=True).to_parquet(os.path.join(W, f"{n}_windows.parquet"), index=False)
    print(f"{n}: windows {len(st):,}; kept (>= 30 RR) {keep.sum():,} ({keep.mean()*100:.2f}%); patients {st.UID.nunique()} -> {st[keep].UID.nunique()}", flush=True)
import paths as real
P = types.ModuleType("paths"); P.OUT = OUT; P.HOLDOUT_REF = real.HOLDOUT_REF
P.WINDOW_FILES = {n: (os.path.join(W, f"{n}_windows.parquet"), "start", None) for n in NAMES}; sys.modules["paths"] = P
for sub in ("features", "hazard", "models", "scores", "results"): os.makedirs(os.path.join(OUT, sub))
for m in ("hazard_A.joblib", "stage2_A_insample_hazard.joblib"): shutil.copy(os.path.join(RUN, "models", m), os.path.join(OUT, "models", m))
from common import BASE26
t0 = time.time()


def run(s, edits=()):
    src = open(os.path.join(MAIN, s), encoding="utf-8").read()
    for old, new in edits: assert src.count(old) == 1, (s, old); src = src.replace(old, new)
    print(f"=== {s} [{time.time() - t0:.0f}s]", flush=True); exec(compile(src, s, "exec"), {"__name__": "__main__", "__file__": os.path.join(MAIN, s)})


run("01_features.py")
final = joblib.load(os.path.join(OUT, "models", "hazard_A.joblib"))["model"]
for name in NAMES:
    ext = pd.read_parquet(os.path.join(OUT, "features", f"{name}.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
    c_ = ext[BASE26].notna().all(axis=1).values; pe = np.full(len(ext), np.nan); pe[c_] = final.predict_proba(ext.loc[c_, BASE26])[:, 1]
    out = pd.DataFrame({"tl": ext.tl.values, "win_end_sec": ext.win_end_sec.values, "haz20_last": pe})
    out["haz20_max_5m"] = out.groupby("tl", sort=False).haz20_last.transform(lambda s: s.rolling(30, min_periods=1).max())
    out["haz_sdnn_interaction"] = out.haz20_max_5m.values * ext.rr_sdnn.values
    out["haz_stability_interaction"] = out.haz20_max_5m.values * ext.rr_sdnn_rollstd6.values
    out.to_parquet(os.path.join(OUT, "hazard", f"{name}_A.parquet"), index=False)
LOOP = "(" + "".join(f'"{n}", ' for n in NAMES) + ")"
run("04_scores.py", [('for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):', f"for name in {LOOP}:")])
run("05_evaluate.py", [('for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "LT-ECG", "CPSC2021", "LT-PPG", "IRIDIA-AF"):', f"for name in {LOOP}:")])
print("done", flush=True)
