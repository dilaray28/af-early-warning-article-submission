"""Shared definitions: the 26 base RR features, the 102 Stage-2 features (26 base + 72 rolling trends + 4 hazard
features), the Stage-2 elastic-net pipeline (make_pipe), the no-signal scoring rule and data loaders used by all steps."""
import re
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit

HEART = r"C:\Users\<user>\Heart"
OUT = HEART + r"\paper_checks"
SHDB_DIR = (r"C:\Users\<user>\Downloads\shdb-af-a-japanese-holter-ecg-database-of-atrial-fibrillation-1.0.1"
            r"\shdb-af-a-japanese-holter-ecg-database-of-atrial-fibrillation-1.0.1")
SHDB_PATH = SHDB_DIR + r"\shdbaf_windows_recordgrid_atrisk_hazard20s_hist_PLUS99_RECREATED.parquet"
REFERENCE_MODEL = joblib.load(HEART + r"\japan80_seed3.joblib")
FEATS = REFERENCE_MODEL["Detector_30s"]["features"]
UID, T = "UID", "win_start_sec"

MODELS = {  # name: (label, horizon_sec, display, threshold)
    "Detector_30s":           ("label_af_lead0_within_30s",    30,   "Detector 30 s",            0.80202),
    "Champion_300s":          ("label_af_lead0_within_300s",   300,  "Short-Term 5 min",         0.59727),
    "Clinical_600s":          ("label_af_lead0_within_600s",   600,  "Clinical 10 min",          0.50458),
    "EarlyWarning_120s_600h": ("label_af_lead120_within_600s", 600,  "Early Warning 2\u201312 min", 0.42756),
    "Monitor_1200s":          ("label_af_lead0_within_1200s",  1200, "Monitor 20 min",           0.48784),
}

HAZ = ["haz20_last", "haz20_max_5m", "haz_sdnn_interaction", "haz_stability_interaction"]
TREND_RE = re.compile(r"_(rollmean|rollstd|rollmin|rollmax|delta|slope)6$")
BASE26 = [f for f in FEATS if f not in HAZ and not TREND_RE.search(f)]
TREND72 = [f for f in FEATS if TREND_RE.search(f)]


def group_of(f):
    return "hazard" if f in HAZ else ("trend" if TREND_RE.search(f) else "window")


BASE_NAMES = {
    "rr_n": "Beat count", "rr_mean": "Mean RR", "rr_median": "Median RR", "rr_sdnn": "SDNN",
    "rr_cv": "RR CV", "rr_iqr": "RR IQR", "rr_skew": "RR skewness", "rr_kurt": "RR kurtosis",
    "rr_min": "Min RR", "rr_max": "Max RR", "rr_range": "RR range", "rr_p5": "RR 5th pct",
    "rr_p95": "RR 95th pct", "rr_frac_short": "Frac. short RR", "rr_frac_long": "Frac. long RR",
    "rr_rmssd": "RMSSD", "rr_pnn50": "pNN50", "drr_std": "SD \u0394RR", "drr_max": "Max |\u0394RR|",
    "drr_p95": "95th pct |\u0394RR|", "rr_jump_rate": "Jump rate", "rr_mean_diff": "Mean |\u0394RR|",
    "rr_sd_diff": "SD \u0394\u0394RR", "rr_sd1": "SD1", "rr_sd2": "SD2", "rr_sd1_sd2": "SD1/SD2",
    "haz20_last": "Hazard (current)", "haz20_max_5m": "Hazard 5-min max",
    "haz_sdnn_interaction": "Hazard max \u00d7 SDNN",
    "haz_stability_interaction": "Hazard max \u00d7 SDNN 60-s SD",
}
STAT_NAMES = {"rollmean": "60-s mean", "rollstd": "60-s SD", "rollmin": "60-s min",
              "rollmax": "60-s max", "delta": "60-s change", "slope": "60-s slope"}


def readable(f):
    if f in BASE_NAMES:
        return BASE_NAMES[f]
    m = TREND_RE.search(f)
    base = f[:m.start()]
    return f"{BASE_NAMES.get(base, base)} ({STAT_NAMES[m.group(1)]})"


def prep(df):
    df = df[df["at_risk"] == 1].copy()
    if "haz_sdnn_interaction" not in df.columns:
        df["haz_sdnn_interaction"] = df["haz20_max_5m"] * df["rr_sdnn"]
    if "haz_stability_interaction" not in df.columns:
        df["haz_stability_interaction"] = df["haz20_max_5m"] * df["rr_sdnn_rollstd6"]
    return df.sort_values([UID, T]).reset_index(drop=True)


def load_shdb_split(full=False):
    raw = pd.read_parquet(SHDB_PATH)
    shdb = prep(raw)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=3).split(shdb, groups=shdb[UID]))
    out = (shdb.iloc[tr], shdb.iloc[te])
    return (out + (raw,)) if full else out


def soft_weights(df):
    n = df.groupby(UID)[UID].transform("count")
    w = 1.0 / np.sqrt(n)
    return (w / w.mean()).values


def smooth(df, p, k=6):
    tmp = df[[UID, T]].copy()
    tmp["p"] = p
    return tmp.groupby(UID)["p"].transform(lambda x: x.rolling(k, min_periods=1).max()).values


def make_pipe():
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import SGDClassifier
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler()),
        ("clf", SGDClassifier(loss="log_loss", penalty="elasticnet", alpha=0.01, l1_ratio=0.5,
                              class_weight="balanced", max_iter=1000, tol=1e-4, random_state=42, n_jobs=-1)),
    ])


def used_features(pipe, feats=None):
    """Boolean mask over FEATS: features with a non-zero Stage-2 coefficient (the ones the model actually uses)."""
    import numpy as np
    return np.abs(pipe.named_steps["clf"].coef_.ravel()) > 0


def predict_used(pipe, df, feats=None):
    """Scoring rule: a model scores a window iff every feature it USES (non-zero coefficient) is
    available; nothing is imputed. Zero-weight features cannot change the prediction, so a missing one is set to 0
    (verified below: a different placeholder gives the identical prediction). Returns (scored mask, probabilities)."""
    import numpy as np
    feats = feats or FEATS; u = used_features(pipe)
    A = df[feats].to_numpy(dtype=float); okm = ~np.isnan(A[:, u]).any(axis=1)
    X = A[okm]; X[np.isnan(X)] = 0.0; p = pipe.predict_proba(X)[:, 1] if len(X) else np.zeros(0)
    if len(X):
        X2 = A[okm]; X2[np.isnan(X2)] = 1e3
        assert np.allclose(p, pipe.predict_proba(X2)[:, 1]), "a zero-weight feature changed the prediction"
    return okm, p


def find_onsets(grp):
    t = grp["time_to_next_af_sec"].values
    w = grp[T].values
    onsets = []
    for i in range(len(t)):
        if 0 < t[i] <= 20:
            o = w[i] + t[i]
            if not onsets or (o - onsets[-1]) > 60:
                onsets.append(o)
    return onsets
