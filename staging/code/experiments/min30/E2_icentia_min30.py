"""Icentia11k: drops windows with fewer than 30 RR intervals, scores the remaining windows with the final models
(icentia/08 scoring code) and evaluates them (icentia/09).
Output: run_output/experiments/min30/icentia_pipeline/icentia/ (scores/part-*.parquet, evaluation)"""
import os, sys, types, glob, time, shutil, importlib
import pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); X = os.path.join(RUN, "experiments", "min30"); OUT = os.path.join(X, "icentia_pipeline")
if __name__ == "__main__": assert not os.path.exists(OUT), "exists - not overwriting"
sys.path.insert(0, os.path.join(CODE, "library")); sys.path.insert(0, os.path.join(CODE, "main")); sys.path.insert(0, os.path.join(CODE, "icentia"))
P = types.ModuleType("paths"); P.OUT = OUT; sys.modules["paths"] = P
b = importlib.import_module("08_icentia_build_and_score")
WIN = os.path.join(RUN, "icentia", "windows")


def one(path):
    grp = dict(pd.read_csv(os.path.join(b.STG, "data_cohorts", "icentia_final_cohort_ids.csv"), dtype={"UID": str}).values)
    w = pd.read_parquet(path); w["UID"] = w.UID.astype(str); n0 = len(w); n10 = int((w.rr_n >= 10).sum())
    w = w[w.rr_n >= 30].reset_index(drop=True)
    s = b.score(w.copy()); s["group"] = s.UID.map(grp)
    s.to_parquet(os.path.join(b.IOUT, "scores", os.path.basename(path)), index=False)
    return os.path.basename(path), n0, n10, len(w)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); t0 = time.time()
    os.makedirs(os.path.join(OUT, "models")); os.makedirs(os.path.join(b.IOUT, "scores"))
    for m in ("hazard_A.joblib", "stage2_A_insample_hazard.joblib"): shutil.copy(os.path.join(RUN, "models", m), os.path.join(OUT, "models", m))
    parts = sorted(glob.glob(os.path.join(WIN, "part-*.parquet"))); R = []
    with Pool(5) as pool:
        for i, r in enumerate(pool.imap_unordered(one, parts)): R.append(r); print(f"{i + 1}/{len(parts)} {r} [{time.time() - t0:.0f}s]", flush=True)
    s9 = os.path.join(CODE, "icentia", "09_icentia_evaluate.py")
    exec(compile(open(s9, encoding="utf-8").read(), s9, "exec"), {"__name__": "__main__", "__file__": s9})
    N = pd.read_csv(os.path.join(b.IOUT, "evaluation_icentia_v1.csv")); Rf = pd.read_csv(os.path.join(RUN, "icentia", "evaluation_icentia_v1.csv"))
    m = Rf.merge(N, on=["model", "threshold"], suffixes=("_c", "_n")); m = m[m.threshold == "calibrated"]
    cols = [("roc", "ROC", 3), ("lift", "Lift", 2), ("window_recall", "Win. recall %", 1), ("episodes", "Episodes", 0), ("episode_recall", "Ep. recall %", 1),
            ("patient_recall", "Pt. recall %", 1), ("mean_lead", "Lead (min)", 1), ("fa_h", "FA/h", 2), ("time_in_warning", "Time in warning %", 1)]
    n0, n10, nk = (sum(r[i] for r in R) for i in (1, 2, 3))
    L = ["# Icentia11k: windows with < 30 RR dropped", "",
         "Windows (RR 0.25-2.0 s) with < 30 RR dropped (SHDB-AF training rule). Final models, no retraining; "
         "site-calibrated thresholds. Cells: all windows → windows with >= 30 RR.", "",
         f"- windows {n0:,}; scorable now (>= 10 RR) {n10:,}; kept (>= 30 RR) {nk:,}; scorable windows dropped (10-29 RR) {n10 - nk:,}", "",
         "| Model | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    L += [f"| {r.model} | " + " | ".join(f"{r[c + '_c']:.{d}f} → {r[c + '_n']:.{d}f}" for c, _, d in cols) + " |" for _, r in m.iterrows()]
    txt = "\n".join(L) + "\n"; open(os.path.join(X, "E2_icentia_results.md"), "w", encoding="utf-8").write(txt); print(txt)
