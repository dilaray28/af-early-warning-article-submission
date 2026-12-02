"""Step 5: window- and episode-level evaluation of the scores with the training thresholds and with thresholds
calibrated within each dataset (leave-one-patient-out, 80% window recall). Used by the external-dataset scoring run
(experiments/shdb_filters/G2_score_and_compare.py).
Output: run_output/results/evaluation_fixed_and_calibrated.csv"""
import os, sys
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
from paths import OUT
from metrics2 import alarm_state, evaluate_state
sys.stdout.reconfigure(encoding="utf-8")
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", 0, 30, "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", 0, 300, "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", 0, 600, "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", 120, 600, "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", 0, 1200, "mo")}
FIX = joblib.load(os.path.join(OUT, "models", "stage2_A_insample_hazard.joblib"))["thresholds"]


def arrays(f):
    return dict(tl=f.tl.values, uid=f.UID.astype(str).values, we=f.win_end_sec.values.astype(float),
                d=f.tte_end.values.astype(float), nx=f.next_onset.values.astype(float), ok=f.ok.values.astype(bool))


def lopo80(uid, ok, ps, y):
    m = ok & (y == 1); pv, pu = ps[m], uid[m]; o = np.argsort(pv); pv, pu = pv[o], pu[o]; N = len(pv); th = {}
    for u in np.unique(uid):
        own = np.flatnonzero(pu == u); k = int(np.floor(0.2 * (N - len(own))))
        if not len(own): th[u] = pv[k]; continue
        lo, hi = k, N - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if mid - np.searchsorted(own, mid, side="right") + 1 >= k + 1: hi = mid
            else: lo = mid + 1
        th[u] = pv[lo]
    return pd.Series(uid).map(th).to_numpy(dtype=float)


def first_in(tab, c, lo, hi):
    out = np.full(len(c), np.nan); key = tab.c.values * 1e9 + tab.w.values
    j = np.searchsorted(key, c * 1e9 + lo, side="right"); jj = np.minimum(j, len(key) - 1)
    hit = (j < len(key)) & (key[jj] <= c * 1e9 + hi); out[hit] = tab.w.values[jj[hit]]; return out


rows = []
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "LT-ECG", "CPSC2021", "LT-PPG", "IRIDIA-AF"):
    f = pd.read_parquet(os.path.join(OUT, "scores", name.replace(" ", "_") + ".parquet"))
    arr0 = arrays(f); code = pd.factorize(arr0["tl"])[0]; we, nx, d, uid = arr0["we"], arr0["nx"], arr0["d"], arr0["uid"]
    on = pd.DataFrame({"c": code[d > 0], "o": nx[d > 0], "u": uid[d > 0]}).drop_duplicates(["c", "o"])
    c, o, ou = on.c.values, on.o.values, on.u.values
    for m, (lbl, lead, H, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); y = f[lbl].values.astype(int)
        ok = ~np.isnan(ps); arr = dict(arr0, ok=ok)   # this model's scored windows (used-feature rule)
        Sc = pd.DataFrame({"c": code[ok], "w": we[ok]}).sort_values(["c", "w"])
        roc = roc_auc_score(y[ok], ps[ok]); lo, hi = o - lead - H, o - lead; obs = ~np.isnan(first_in(Sc, c, lo, hi))
        for tag, thr in (("fixed", np.full(len(f), FIX[m])), ("calibrated", lopo80(uid, ok, ps, y))):
            st = alarm_state(code, we, ok, ps, thr, h=0.05)
            e = evaluate_state(**arr, ps=ps, y=y, thr=thr, lead=lead, H=H, state=st, with_auc=False)
            A = pd.DataFrame({"c": code[st & ok], "w": we[st & ok]}).sort_values(["c", "w"]); fa = first_in(A, c, lo, hi)
            det = ~np.isnan(fa) & obs; lt = (o[det] - fa[det]) / 60; pt = pd.Series(det[obs]).groupby(ou[obs]).any()
            rows.append(dict(dataset=name, model=m, threshold=tag, thr_value=np.nanmedian(thr), roc=roc, window_recall=e["window_recall"],
                             lift=e["lift_thr"], episodes=int(obs.sum()), episode_recall=det.sum() / obs.sum() * 100,
                             patient_recall=pt.mean() * 100, mean_lead=lt.mean(), median_lead=np.median(lt), fa_h=e["fa_h_horizon"],
                             time_in_warning=e["time_in_warning"], alarm_ppv=e["alarm_ppv"]))
        print(f"{name} {m} done", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "results", "evaluation_fixed_and_calibrated.csv"), index=False)
