"""Stage ablation on the SHDB-AF holdout (Table S5):
  Stage 1 only : the hazard score (current value and its 5-min maximum) as the alert score
  Stage 2 only : Stage-2 elastic-net retrained without the 4 hazard features (26 base + 72 trend), same setting,
                 training windows and patient weights as the final models
  Stage 1 + 2  : the final models
Thresholds at 80% window recall on the training patients; all variants evaluated on the same holdout windows.
Output: run_output/final_E2F/supplementary/ablation_stages/ablation_stages_holdout.csv"""
import os, sys, time
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
C = r"C:\Users\<user>\Heart\af-early-warning-article-submission\AFPredictionScripts\code"
sys.path.insert(0, os.path.join(C, "main")); sys.path.insert(0, os.path.join(C, "library"))
from paths import OUT
import common
from common import FEATS, BASE26
SETTING = dict(learning_rate="adaptive", eta0=0.001, random_state=5)
make_pipe = lambda: common.make_pipe().set_params(**{f"clf__{k}": v for k, v in SETTING.items()})
SAVE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "run_output", "final_E2F", "supplementary", "ablation_stages"))
MODELS = {"Detector 30 s": "label_af_lead0_within_30s", "Short-Term 5 min": "label_af_lead0_within_300s",
          "Clinical 10 min": "label_af_lead0_within_600s", "Early Warning 2-12 min": "label_af_lead120_within_600s",
          "Monitor 20 min": "label_af_lead0_within_1200s"}
HAZ = ["haz20_last", "haz20_max_5m", "haz_sdnn_interaction", "haz_stability_interaction"]
F98 = [c for c in FEATS if c not in HAZ]; assert len(F98) == 98
t0 = time.time()
f = pd.read_parquet(os.path.join(OUT, "features", "SHDB.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
h = pd.read_parquet(os.path.join(OUT, "hazard", "SHDB_A.parquet")); assert (h.tl.values == f.tl.values).all()
f["split"] = h.split.values; f["fold"] = h.fold.values
hz = joblib.load(os.path.join(OUT, "models", "hazard_A.joblib"))["model"]
cpl = f[BASE26].notna().all(axis=1).values; p = np.full(len(f), np.nan); p[cpl] = hz.predict_proba(f.loc[cpl, BASE26])[:, 1]; f["haz20_last"] = p
f["haz20_max_5m"] = pd.Series(p).groupby(f.tl.values).transform(lambda s: s.rolling(30, min_periods=1).max()).values
f["haz_sdnn_interaction"] = f.haz20_max_5m * f.rr_sdnn; f["haz_stability_interaction"] = f.haz20_max_5m * f.rr_sdnn_rollstd6
f["ok"] = (pd.Series(cpl.astype(float)).groupby(f.tl.values).transform(lambda s: s.rolling(7, min_periods=7).min()) == 1).values
tr = f[f.split == "train"].reset_index(drop=True); ho = f[f.split == "holdout"].reset_index(drop=True)
okt, okh = tr.ok.values, ho.ok.values
trk = tr[okt].reset_index(drop=True)


def soft_w(u):
    n = pd.Series(u).map(pd.Series(u).value_counts()).values; w = 1 / np.sqrt(n); return w / w.mean()


def thr80(y, p):
    _, rec, th = precision_recall_curve(y, p); i = np.where(rec[:-1] >= 0.80)[0]; return float(th[i[np.argmax(th[i])]])


def smooth(v, tl): return pd.Series(v).groupby(tl).transform(lambda s: s.rolling(6, min_periods=1).max()).to_numpy()


def place(vals, ok, n): q = np.full(n, np.nan); q[ok] = vals; return q


def metrics(y, ps, thr):
    prev = y.mean(); flag = ps >= thr
    return dict(roc=roc_auc_score(y, ps), pr_auc=average_precision_score(y, ps), lift=y[flag].mean() / prev,
                window_recall=flag[y == 1].mean() * 100, prevalence=prev * 100)


S2 = joblib.load(os.path.join(OUT, "models", "stage2_A_insample_hazard.joblib"))
rows = []
for m, lbl in MODELS.items():
    yh = ho.loc[okh, lbl].values.astype(int)
    # Stage 1 only (current value, and 5-min maximum)
    for name, col in (("Stage 1 only (hazard, current)", "haz20_last"), ("Stage 1 only (hazard, 5-min max)", "haz20_max_5m")):
        st = smooth(place(tr.loc[okt, col].values, okt, len(tr)), tr.tl.values); th = thr80(tr.loc[okt, lbl].values, st[okt])
        sh = smooth(place(ho.loc[okh, col].values, okh, len(ho)), ho.tl.values)
        rows.append(dict(model=m, variant=name, threshold=th, **metrics(yh, sh[okh], th)))
    # Stage 2 only (98 features, no hazard), thresholds from 5-fold OOF
    Xt = trk[F98].values; oof_k = np.zeros(len(trk))
    for k in range(5):
        a = trk.fold.values != k
        oof_k[~a] = make_pipe().fit(Xt[a], trk.loc[a, lbl].values, clf__sample_weight=soft_w(trk.UID.values[a])).predict_proba(Xt[~a])[:, 1]
    th = thr80(trk[lbl].values, smooth(place(oof_k, okt, len(tr)), tr.tl.values)[okt])
    mdl = make_pipe().fit(Xt, trk[lbl].values, clf__sample_weight=soft_w(trk.UID.values))
    sh = smooth(place(mdl.predict_proba(ho.loc[okh, F98].values)[:, 1], okh, len(ho)), ho.tl.values)
    rows.append(dict(model=m, variant="Stage 2 only (98 features, no hazard)", threshold=th, **metrics(yh, sh[okh], th)))
    # Stage 1 + 2 (installed final model and threshold)
    sh = smooth(place(S2["models"][m].predict_proba(ho.loc[okh, FEATS].values)[:, 1], okh, len(ho)), ho.tl.values)
    rows.append(dict(model=m, variant="Stage 1 + Stage 2 (final model)", threshold=S2["thresholds"][m], **metrics(yh, sh[okh], S2["thresholds"][m])))
    print(m, f"[{time.time()-t0:.0f}s]", flush=True)
R = pd.DataFrame(rows); R.to_csv(os.path.join(SAVE, "ablation_stages_holdout.csv"), index=False)
print(R.round(3).to_string(index=False))
print("holdout windows evaluated:", int(okh.sum()))
