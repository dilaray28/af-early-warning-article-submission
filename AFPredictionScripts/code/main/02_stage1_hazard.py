"""Step 2: Stage-1 hazard model. Ridge logistic regression (C = 0.1, balanced classes) on the 26 base RR features;
label = AF onset within 20 s of the window end. Trained on the 78 SHDB-AF training patients (patient-grouped 80/20
split, GroupShuffleSplit random_state = 3); scores the holdout and every external dataset.
Output: run_output/models/hazard_A.joblib, run_output/hazard/<dataset>_A.parquet"""
import os, sys, time
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from paths import OUT, HOLDOUT_REF
from common import BASE26
sys.stdout.reconfigure(encoding="utf-8")
FD, HD, MD = (os.path.join(OUT, s) for s in ("features", "hazard", "models"))


def pipe():
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler()),
                     ("lr", LogisticRegression(penalty="l2", C=0.1, class_weight="balanced", solver="lbfgs", max_iter=2000))])


def hazard_features(df, p):
    out = pd.DataFrame({"tl": df.tl.values, "win_end_sec": df.win_end_sec.values, "haz20_last": p})
    out["haz20_max_5m"] = out.groupby("tl", sort=False).haz20_last.transform(lambda s: s.rolling(30, min_periods=1).max())
    out["haz_sdnn_interaction"] = out.haz20_max_5m.values * df.rr_sdnn.values
    out["haz_stability_interaction"] = out.haz20_max_5m.values * df.rr_sdnn_rollstd6.values
    return out


t0 = time.time()
shdb = pd.read_parquet(os.path.join(FD, "SHDB.parquet"))
tr_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=3).split(shdb, groups=shdb.UID))
train_uids = np.array(sorted(shdb.UID.iloc[tr_i].unique())); test_uids = set(shdb.UID.iloc[te_i])
assert set(pd.read_csv(HOLDOUT_REF, dtype={"UID": str}).UID.astype(str)) == set(map(str, test_uids)), "holdout differs from the reference split"
fold_of = {u: k for k, (_, va) in enumerate(GroupKFold(n_splits=5).split(train_uids, groups=train_uids)) for u in train_uids[va]}
elig = shdb.sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
is_tr = elig.UID.isin(train_uids).values
y = ((elig.tte_end > 0) & (elig.tte_end <= 20)).astype(int).values
# NO IMPUTATION: windows without all 26 base RR features are neither used for training nor scored
cpl = elig[BASE26].notna().all(axis=1).values
risk = is_tr & (elig.followup_time_sec.values >= 20) & cpl
p = np.full(len(elig), np.nan); fold = elig.UID.map(fold_of).values
for k in range(5):
    m = pipe().fit(elig.loc[risk & (fold != k), BASE26], y[risk & (fold != k)]); sel = is_tr & (fold == k) & cpl
    p[sel] = m.predict_proba(elig.loc[sel, BASE26])[:, 1]
final = pipe().fit(elig.loc[risk, BASE26], y[risk])
joblib.dump({"model": final, "features": BASE26, "variant": "A"}, os.path.join(MD, "hazard_A.joblib"))
p[~is_tr & cpl] = final.predict_proba(elig.loc[~is_tr & cpl, BASE26])[:, 1]
hf = hazard_features(elig, p); hf["split"] = np.where(is_tr, "train", "holdout"); hf["fold"] = fold
hf.to_parquet(os.path.join(HD, "SHDB_A.parquet"), index=False)
print(f"SHDB: {len(train_uids)} training / {len(test_uids)} holdout patients (reference split reproduced)  [{time.time()-t0:.0f}s]", flush=True)
for name in ("LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    ext = pd.read_parquet(os.path.join(FD, f"{name}.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
    c_ = ext[BASE26].notna().all(axis=1).values; pe = np.full(len(ext), np.nan)
    pe[c_] = final.predict_proba(ext.loc[c_, BASE26])[:, 1]   # no imputation: incomplete windows get no hazard
    hazard_features(ext, pe).to_parquet(os.path.join(HD, f"{name}_A.parquet"), index=False)
    print(f"{name}: {len(ext):,} windows scored  [{time.time()-t0:.0f}s]", flush=True)
