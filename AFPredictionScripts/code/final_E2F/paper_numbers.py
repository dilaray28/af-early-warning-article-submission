"""Window-level numbers for the paper (Figure 2, Tables S1, S3, S4 and S5): ROC-AUC, PR-AUC, share of positive windows,
patients / AF patients / episodes per dataset, Stage-2 training-window counts, the final models' standardized
coefficients, and the 26-feature ablation on the SHDB-AF holdout (Stage 2 retrained on the 26 base RR features only).
Output: run_output/final_E2F/paper/ (paper_numbers.csv, coefficients.csv, ablation.csv)"""
import os, sys, glob
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score, average_precision_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "library"))
sys.path.insert(0, os.path.join(HERE, "..", "main"))
from common import FEATS, BASE26, make_pipe
RUN = os.path.abspath(os.path.join(HERE, "..", "..", "run_output")); FE = os.path.join(RUN, "final_E2F"); OUTD = os.path.join(FE, "paper"); os.makedirs(OUTD, exist_ok=True)
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", 0, 30, "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", 0, 300, "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", 0, 600, "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", 120, 600, "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", 0, 1200, "mo")}
SETTING = dict(learning_rate="adaptive", eta0=0.001, random_state=5)
OFF = pd.concat([pd.read_csv(os.path.join(FE, "results", "evaluation_fixed_and_calibrated.csv")), pd.read_csv(os.path.join(FE, "icentia", "evaluation_icentia_E2F.csv"))])
E_SC = os.path.join(RUN, "experiments", "min30", "pipeline", "scores"); I_SC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")


def load(name):
    if name == "Icentia11k":
        cols = ["UID", "tl", "group", "tte_end", "next_onset"] + [f"ins_{v[3]}" for v in MODELS.values()] + [v[0] for v in MODELS.values()]
        return pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(glob.glob(os.path.join(I_SC, "part-*.parquet")))], ignore_index=True)
    fn = name.replace(" ", "_") + ".parquet"; p = os.path.join(E_SC, fn)
    return pd.read_parquet(p if os.path.exists(p) else os.path.join(RUN, "scores", fn))


rows = []
for name in ["SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF", "Icentia11k"]:
    f = load(name); uid = f.UID.astype(str)
    on = f[f.tte_end > 0][["UID", "tl", "next_onset"]].drop_duplicates()
    base = dict(dataset=name, patients=uid.nunique(), af_patients=on.UID.nunique(), onsets=len(on))
    if name == "Icentia11k": base["af_group_patients"] = f[f.group.astype(str) == "AF"].UID.nunique(); base["nonaf_group_patients"] = f[f.group.astype(str) != "AF"].UID.nunique()
    for m, (lbl, lead, H, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); y = f[lbl].values.astype(int); ok = ~np.isnan(ps)
        r = dict(base, model=m, windows=int(ok.sum()), positives_pct=y[ok].mean() * 100, roc=roc_auc_score(y[ok], ps[ok]), pr_auc=average_precision_score(y[ok], ps[ok]))
        o = OFF[(OFF.dataset == name) & (OFF.model == m) & (OFF.threshold == ("fixed" if name == "SHDB holdout" else "calibrated"))].iloc[0]
        assert abs(r["roc"] - o.roc) < 1e-9, (name, m)
        for k in ("thr_value", "lift", "window_recall", "episodes", "episode_recall", "patient_recall", "mean_lead", "median_lead", "fa_h", "fa_h_interictal", "time_in_warning", "alarms_per_h"):
            r[k] = o[k]
        rows.append(r)
    print(name, "done", flush=True); del f
P = pd.DataFrame(rows); P.to_csv(os.path.join(OUTD, "paper_numbers.csv"), index=False)

# Stage-2 training windows (as main/03)
f = pd.read_parquet(os.path.join(RUN, "features", "SHDB.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
h = pd.read_parquet(os.path.join(RUN, "hazard", "SHDB_A.parquet")); assert (h.tl.values == f.tl.values).all()
for c in ("haz20_last", "haz20_max_5m", "haz_sdnn_interaction", "haz_stability_interaction"): pass
hz = joblib.load(os.path.join(RUN, "models", "hazard_A.joblib"))["model"]
cpl = f[BASE26].notna().all(axis=1).values; p = np.full(len(f), np.nan); p[cpl] = hz.predict_proba(f.loc[cpl, BASE26])[:, 1]; f["haz20_last"] = p
f["haz20_max_5m"] = pd.Series(p).groupby(f.tl.values).transform(lambda s: s.rolling(30, min_periods=1).max()).values
f["haz_sdnn_interaction"] = f.haz20_max_5m * f.rr_sdnn; f["haz_stability_interaction"] = f.haz20_max_5m * f.rr_sdnn_rollstd6
f["ok"] = (pd.Series(cpl.astype(float)).groupby(f.tl.values).transform(lambda s: s.rolling(7, min_periods=7).min()) == 1).values
f["split"] = h.split.values
tr = f[(f.split == "train") & f.ok].reset_index(drop=True); ho = f[f.split == "holdout"].reset_index(drop=True)
train_info = dict(train_patients=tr.UID.nunique(), train_windows=len(tr), all_train_windows=int((f.split == "train").sum()),
                  **{f"train_pos_pct_{v[3]}": tr[v[0]].mean() * 100 for v in MODELS.values()})
print(train_info, flush=True)

# coefficients of the final models (standardized features)
S2 = joblib.load(os.path.join(RUN, "models", "stage2_A_insample_hazard.joblib"))
C = pd.DataFrame({m: S2["models"][m].named_steps["clf"].coef_.ravel() for m in MODELS}, index=FEATS)
C["mean_abs"] = C[list(MODELS)].abs().mean(1); C = C.sort_values("mean_abs", ascending=False); C.to_csv(os.path.join(OUTD, "coefficients.csv"))
nz = (C[list(MODELS)] != 0).sum()

# ablation: Stage 2 on the 26 base features only (same setting, same training windows)
def soft_w(u):
    n = pd.Series(u).map(pd.Series(u).value_counts()).values; w = 1 / np.sqrt(n); return w / w.mean()
sc = pd.read_parquet(os.path.join(RUN, "scores", "SHDB_holdout.parquet"))
assert len(sc) == len(ho) and (sc.tl.values == ho.tl.values).all()
abl = []
for m, (lbl, lead, H, s) in MODELS.items():
    pipe = make_pipe().set_params(**{f"clf__{k}": v for k, v in SETTING.items()})
    pipe.fit(tr[BASE26].values, tr[lbl].values, clf__sample_weight=soft_w(tr.UID.values))
    q = np.full(len(ho), np.nan); okb = ho[BASE26].notna().all(axis=1).values; q[okb] = pipe.predict_proba(ho.loc[okb, BASE26].values)[:, 1]
    q = pd.Series(q).groupby(ho.tl.values).transform(lambda z: z.rolling(6, min_periods=1).max()).to_numpy()
    ok = ~np.isnan(sc[f"ins_{s}"].values) & ~np.isnan(q); y = ho[lbl].values.astype(int)
    full = roc_auc_score(y[ok], sc[f"ins_{s}"].values[ok]); b26 = roc_auc_score(y[ok], q[ok])
    abl.append(dict(model=m, roc_26=b26, roc_102=full, gain=full - b26, windows=int(ok.sum()))); print(abl[-1], flush=True)
A = pd.DataFrame(abl); A.to_csv(os.path.join(OUTD, "ablation.csv"), index=False)

L = ["# Paper numbers", "", f"Stage-2 training: {train_info}", "", "Non-zero coefficients per model: " + ", ".join(f"{k} {v}" for k, v in nz.items()), "",
     "## Top 15 features by mean |coefficient|", "", C.head(15).round(3).to_markdown(), "", "## Ablation (SHDB holdout ROC-AUC)", "", A.round(3).to_markdown(index=False), ""]
open(os.path.join(OUTD, "paper_numbers.md"), "w", encoding="utf-8").write("\n".join(L)); print("written")
