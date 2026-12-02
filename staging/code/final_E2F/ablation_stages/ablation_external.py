"""Stage ablation on the external datasets (footnote of Table S5), no retraining (all models trained on the 78 SHDB-AF training
patients): one-stage model on the 26 HRV features, Stage 2 without hazard features, Stage 1 alone (current value and
5-min maximum), and the final models. All variants on the same windows; PR-AUC, lift at 50/80/90% recall, prevalence.
Output: run_output/final_E2F/supplementary/ablation_stages/external/ablation_external.csv"""
import os, sys, glob, time, types, importlib
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
C = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(C, "main")); sys.path.insert(0, os.path.join(C, "library")); sys.path.insert(0, os.path.join(C, "icentia"))
import paths
import common
from common import FEATS, BASE26
sys.stdout.reconfigure(encoding="utf-8")
RUN = paths.OUT; STG = os.path.abspath(os.path.join(C, ".."))
OUTD = os.path.join(RUN, "final_E2F", "supplementary", "ablation_stages", "external")
assert not os.path.exists(os.path.join(OUTD, "ablation_external.csv")), "exists - not overwriting"
os.makedirs(OUTD, exist_ok=True)
SETTING = dict(learning_rate="adaptive", eta0=0.001, random_state=5)
make_pipe = lambda: common.make_pipe().set_params(**{f"clf__{k}": v for k, v in SETTING.items()})
MODELS = {"Detector 30 s": "label_af_lead0_within_30s", "Short-Term 5 min": "label_af_lead0_within_300s",
          "Clinical 10 min": "label_af_lead0_within_600s", "Early Warning 2-12 min": "label_af_lead120_within_600s",
          "Monitor 20 min": "label_af_lead0_within_1200s"}
HAZ = ["haz20_last", "haz20_max_5m", "haz_sdnn_interaction", "haz_stability_interaction"]
F98 = [c for c in FEATS if c not in HAZ]; assert len(F98) == 98 and len(BASE26) == 26
t0 = time.time()
S2 = joblib.load(os.path.join(RUN, "models", "stage2_A_insample_hazard.joblib"))
HZ = joblib.load(os.path.join(RUN, "models", "hazard_A.joblib"))["model"]


def soft_w(u):
    n = pd.Series(u).map(pd.Series(u).value_counts()).values; w = 1 / np.sqrt(n); return w / w.mean()


# ---- the two retrained variants: final fits on the SHDB training patients (identical to the holdout runs) ----
MP = os.path.join(OUTD, "ablation_variant_models.joblib")
if os.path.exists(MP): VM = joblib.load(MP)
else:
    f = pd.read_parquet(os.path.join(RUN, "features", "SHDB.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
    h = pd.read_parquet(os.path.join(RUN, "hazard", "SHDB_A.parquet")); assert (h.tl.values == f.tl.values).all()
    f["split"] = h.split.values
    cpl = f[BASE26].notna().all(axis=1).values; p = np.full(len(f), np.nan); p[cpl] = HZ.predict_proba(f.loc[cpl, BASE26])[:, 1]; f["haz20_last"] = p
    f["haz20_max_5m"] = pd.Series(p).groupby(f.tl.values).transform(lambda s: s.rolling(30, min_periods=1).max()).values
    f["haz_sdnn_interaction"] = f.haz20_max_5m * f.rr_sdnn; f["haz_stability_interaction"] = f.haz20_max_5m * f.rr_sdnn_rollstd6
    f["ok"] = (pd.Series(cpl.astype(float)).groupby(f.tl.values).transform(lambda s: s.rolling(7, min_periods=7).min()) == 1).values
    trk = f[(f.split == "train") & f.ok].reset_index(drop=True); VM = {}
    for m, lbl in MODELS.items():
        for v, cols in (("26", BASE26), ("98", F98)):
            VM[(m, v)] = make_pipe().fit(trk[cols].values, trk[lbl].values, clf__sample_weight=soft_w(trk.UID.values))
        print(f"trained {m} [{time.time()-t0:.0f}s]", flush=True)
        open(os.path.join(OUTD, "progress.log"), "a", encoding="utf-8").write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  variant models trained: {m}\n")
    joblib.dump(VM, MP); del f, h, trk


def smooth(v, tl): return pd.Series(v).groupby(tl).transform(lambda s: s.rolling(6, min_periods=1).max()).to_numpy()


def scores(df):
    """df: one dataset, sorted by tl/win_end, with all 102 inputs computed (NaN where missing). Returns compact table."""
    ok = df[FEATS].notna().all(axis=1).values; tl = df.tl.astype(str).values; out = {"UID": df.UID.astype(str).values[ok]}
    def put(v):
        q = np.full(len(df), np.nan); q[ok] = v; return smooth(q, tl)[ok].astype(np.float32)
    out["haz_now"] = put(df.loc[ok, "haz20_last"].values); out["haz_max"] = put(df.loc[ok, "haz20_max_5m"].values)
    for m, lbl in MODELS.items():
        out[f"{m}|label"] = df.loc[ok, lbl].values.astype(np.int8)
        out[f"{m}|one26"] = put(VM[(m, "26")].predict_proba(df.loc[ok, BASE26].values)[:, 1])
        out[f"{m}|s2only"] = put(VM[(m, "98")].predict_proba(df.loc[ok, F98].values)[:, 1])
        out[f"{m}|final"] = put(S2["models"][m].predict_proba(df.loc[ok, FEATS].values)[:, 1])
    return pd.DataFrame(out)


def lift_at(y, p, r):
    _, rec, th = precision_recall_curve(y, p); i = np.where(rec[:-1] >= r)[0]; t = th[i[np.argmax(th[i])]]
    fl = p >= t; return y[fl].mean() / y.mean(), fl[y == 1].mean() * 100


VAR = {"one26": "One-stage (26 HRV)", "s2only": "Stage 2 only (98, no hazard)", "haz_now": "Stage 1 only: hazard now",
       "haz_max": "Stage 1 only: 5-min max", "final": "Stage 1 + 2 (final)"}


LOG = os.path.join(OUTD, "progress.log")


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  [{time.time()-t0:.0f}s]  {msg}"
    print(line, flush=True); open(LOG, "a", encoding="utf-8").write(line + "\n")


def evaluate(name, S):
    rows = []
    log(f"{name}: scoring done ({S.UID.nunique()} patients, {len(S):,} windows); evaluating")
    for m in MODELS:
        y = S[f"{m}|label"].values.astype(int)
        for k, v in VAR.items():
            p = S[k].values if k.startswith("haz") else S[f"{m}|{k}"].values
            r = dict(dataset=name, model=m, variant=v, patients=S.UID.nunique(), windows=len(y), prevalence=y.mean() * 100,
                     pr_auc=average_precision_score(y, p))
            for rr in (0.5, 0.8, 0.9):
                l, wr = lift_at(y, p, rr); r[f"lift_at_{int(rr*100)}"] = l; r[f"recall_reached_{int(rr*100)}"] = wr
            if k == "final": r["roc_check"] = roc_auc_score(y, p)
            rows.append(r)
        fin = rows[-1]; log(f"{name} | {m} done: final PR-AUC {fin['pr_auc']:.3f}, lift@80 {fin['lift_at_80']:.2f}, ROC check {fin['roc_check']:.3f}")
    log(f"{name}: all 5 models done")
    return rows


ROWS = []
P30 = os.path.join(RUN, "experiments", "min30", "pipeline")
for name, fdir, hdir in [("LTAFDB", P30, P30), ("MIT-BIH", P30, P30), ("CPSC2021", P30, P30), ("LT-ECG", P30, P30),
                         ("LT-PPG", P30, P30), ("IRIDIA-AF", RUN, RUN)]:
    df = pd.read_parquet(os.path.join(fdir, "features", f"{name}.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
    h = pd.read_parquet(os.path.join(hdir, "hazard", f"{name}_A.parquet")); assert (h.tl.values == df.tl.values).all() and len(h) == len(df)
    for c in HAZ: df[c] = h[c].values
    ROWS += evaluate(name, scores(df)); del df, h
    pd.DataFrame(ROWS).to_csv(os.path.join(OUTD, "ablation_external_partial.csv"), index=False)

# ---- Icentia11k: windows with >= 30 RR, final cohort, trends + hazard exactly as icentia/08 score() ----
P = types.ModuleType("paths"); P.OUT = os.path.join(OUTD, "_icentia_tmp"); sys.modules["paths"] = P
b = importlib.import_module("08_icentia_build_and_score"); sys.modules["paths"] = paths
coh = set(pd.read_csv(os.path.join(STG, "data_cohorts", "icentia_final_cohort_ids.csv"), dtype={"UID": str}).UID)
parts = []
for pth in sorted(glob.glob(os.path.join(RUN, "icentia", "windows", "part-*.parquet"))):
    w = pd.read_parquet(pth); w["UID"] = w.UID.astype(str); w = w[(w.rr_n >= 30) & w.UID.isin(coh)].reset_index(drop=True)
    if not len(w): continue
    w = w.sort_values(["tl", "win_end_sec"]).reset_index(drop=True); w = pd.concat([w, b.trends(w)], axis=1)
    okb = w[b.CORE].notna().all(axis=1).values; p = np.full(len(w), np.nan)
    if okb.any(): p[okb] = HZ.predict_proba(w.loc[okb, b.CORE])[:, 1]
    w["haz20_last"] = p; w["haz20_max_5m"] = pd.Series(p).groupby(w.tl.values).transform(lambda s: s.rolling(30, min_periods=1).max()).values
    w["haz_sdnn_interaction"] = w.haz20_max_5m * w.rr_sdnn; w["haz_stability_interaction"] = w.haz20_max_5m * w.rr_sdnn_rollstd6
    parts.append(scores(w)); log(f"Icentia11k {os.path.basename(pth)} scored: {len(parts[-1]):,} windows"); del w
ROWS += evaluate("Icentia11k", pd.concat(parts, ignore_index=True)); del parts
R = pd.DataFrame(ROWS); R.to_csv(os.path.join(OUTD, "ablation_external.csv"), index=False)
os.remove(os.path.join(OUTD, "ablation_external_partial.csv"))
print(R.round(3).to_string(index=False))
print(f"done [{time.time()-t0:.0f}s]")
