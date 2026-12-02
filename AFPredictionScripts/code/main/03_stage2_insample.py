"""Step 3: Stage-2 elastic-net models for the five prediction horizons (SGD, alpha 0.01, l1_ratio 0.5, balanced
classes, patient weights 1/sqrt(n)), trained on the SHDB-AF training patients with the Stage-1 hazard features.
Also stores the training thresholds at 80% window recall (5-fold out-of-fold, rolling-max-6 smoothing).
Output: run_output/models/stage2_A_insample_hazard.joblib"""
import os, sys, time
import numpy as np, pandas as pd, joblib
from sklearn.metrics import precision_recall_curve
from paths import OUT
from common import FEATS, BASE26, make_pipe
sys.stdout.reconfigure(encoding="utf-8")
MODELS = {"Detector 30 s": "label_af_lead0_within_30s", "Short-Term 5 min": "label_af_lead0_within_300s",
          "Clinical 10 min": "label_af_lead0_within_600s", "Early Warning 2-12 min": "label_af_lead120_within_600s",
          "Monitor 20 min": "label_af_lead0_within_1200s"}
HAZ = ["haz20_last", "haz20_max_5m", "haz_sdnn_interaction", "haz_stability_interaction"]
t0 = time.time()
f = pd.read_parquet(os.path.join(OUT, "features", "SHDB.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
h = pd.read_parquet(os.path.join(OUT, "hazard", "SHDB_A.parquet")); assert (h.tl.values == f.tl.values).all()
f["split"] = h.split.values; f["fold"] = h.fold.values
hz = joblib.load(os.path.join(OUT, "models", "hazard_A.joblib"))["model"]
# NO IMPUTATION: hazard only for complete windows; Stage 2 trained only on windows that pass the
# no-signal rule (window + 5 predecessors complete), i.e. exactly the windows that are scored at evaluation.
cpl = f[BASE26].notna().all(axis=1).values; p = np.full(len(f), np.nan); p[cpl] = hz.predict_proba(f.loc[cpl, BASE26])[:, 1]; f["haz20_last"] = p
f["haz20_max_5m"] = pd.Series(p).groupby(f.tl.values).transform(lambda s: s.rolling(30, min_periods=1).max()).values
f["haz_sdnn_interaction"] = f.haz20_max_5m * f.rr_sdnn; f["haz_stability_interaction"] = f.haz20_max_5m * f.rr_sdnn_rollstd6
f["ok"] = (pd.Series(cpl.astype(float)).groupby(f.tl.values).transform(lambda s: s.rolling(7, min_periods=7).min()) == 1).values   # window + 6 predecessors
tr = f[f.split == "train"].reset_index(drop=True); okt = tr.ok.values
assert not np.isnan(tr.loc[okt, FEATS].values).any(), "scored training windows must have no missing feature"
print(f"Stage-2 training windows: {okt.sum():,} of {len(tr):,} (no-signal rule)", flush=True)
Xt = tr.loc[okt, FEATS].values; trk = tr[okt].reset_index(drop=True)


def soft_w(u):
    n = pd.Series(u).map(pd.Series(u).value_counts()).values; w = 1 / np.sqrt(n); return w / w.mean()


def thr80(y, p):
    _, rec, th = precision_recall_curve(y, p); i = np.where(rec[:-1] >= 0.80)[0]; return float(th[i[np.argmax(th[i])]])


models, thr = {}, {}
for m, lbl in MODELS.items():
    oof_k = np.zeros(len(trk))
    for k in range(5):
        a = trk.fold.values != k
        oof_k[~a] = make_pipe().fit(Xt[a], trk.loc[a, lbl].values, clf__sample_weight=soft_w(trk.UID.values[a])).predict_proba(Xt[~a])[:, 1]
    oof = np.full(len(tr), np.nan); oof[okt] = oof_k   # unscored windows stay empty; smoothing as in 04
    sm = pd.Series(oof).groupby(tr.tl.values).transform(lambda s: s.rolling(6, min_periods=1).max()).to_numpy()
    thr[m] = thr80(tr.loc[okt, lbl].values, sm[okt])
    models[m] = make_pipe().fit(Xt, trk[lbl].values, clf__sample_weight=soft_w(trk.UID.values))
    print(f"{m:24s} fixed threshold {thr[m]:.4f}  [{time.time()-t0:.0f}s]", flush=True)
joblib.dump({"models": models, "thresholds": thr}, os.path.join(OUT, "models", "stage2_A_insample_hazard.joblib"))
