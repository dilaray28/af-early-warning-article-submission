"""Step 4: model scores per window: hazard features from the Stage-1 model, no-signal rule (the window and its
5 predecessors have RR features), Stage-2 probabilities for the five horizons, rolling-max-6 smoothing per timeline;
unscored windows are empty. SHDB-AF: holdout patients only.
Output: run_output/scores/<dataset>.parquet"""
import os, sys, time
import numpy as np, pandas as pd, joblib
from paths import OUT
from common import FEATS, BASE26, predict_used
sys.stdout.reconfigure(encoding="utf-8")
MODELS = {"Detector 30 s": "det", "Short-Term 5 min": "st", "Clinical 10 min": "cl", "Early Warning 2-12 min": "ew", "Monitor 20 min": "mo"}
LBL = ["label_af_lead0_within_30s", "label_af_lead0_within_300s", "label_af_lead0_within_600s", "label_af_lead120_within_600s", "label_af_lead0_within_1200s"]
HAZ = ["haz20_last", "haz20_max_5m", "haz_sdnn_interaction", "haz_stability_interaction"]
S2 = joblib.load(os.path.join(OUT, "models", "stage2_A_insample_hazard.joblib"))
t0 = time.time()
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    base = "SHDB" if name == "SHDB holdout" else name
    f = pd.read_parquet(os.path.join(OUT, "features", f"{base}.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
    h = pd.read_parquet(os.path.join(OUT, "hazard", f"{base}_A.parquet")); assert (h.tl.values == f.tl.values).all()
    for c in HAZ: f[c] = h[c].values
    if name == "SHDB holdout": f = f[h.split.values == "holdout"].reset_index(drop=True)
    # scoring rule (no imputation): each model scores a window iff every feature it USES
    # (non-zero coefficient) is available (common.predict_used). Per-model scored windows: ok_<model>;
    # ok = scored by at least one model. Evaluation takes each model's scored windows from its own score (not NaN).
    anyok = np.zeros(len(f), bool)
    for m, s in MODELS.items():
        okm, p = predict_used(S2["models"][m], f); q = np.full(len(f), np.nan); q[okm] = p
        q = pd.Series(q).groupby(f.tl.values).transform(lambda z: z.rolling(6, min_periods=1).max()).to_numpy(copy=True)
        q[~okm] = np.nan; f[f"ins_{s}"] = q; f[f"ok_{s}"] = okm; anyok |= okm
    f["ok"] = anyok
    keep = ["UID", "tl", "win_end_sec", "tte_end", "next_onset", "ok"] + [f"ok_{s}" for s in MODELS.values()] + LBL + [f"ins_{s}" for s in MODELS.values()]
    out = f[keep].copy(); out["UID"] = out.UID.astype(str)
    out.to_parquet(os.path.join(OUT, "scores", name.replace(" ", "_") + ".parquet"), index=False)
    print(f"{name}: {len(out):,} windows, scored " + ", ".join(f"{s} {out[f'ok_{s}'].mean()*100:.2f}%" for s in MODELS.values()) + f"  [{time.time()-t0:.0f}s]", flush=True)
