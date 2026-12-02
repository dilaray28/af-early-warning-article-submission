"""Icentia11k window- and episode-level evaluation (same rules as main/05_evaluate.py), with ROC-AUC within AF
patients and a patient-level AUC. Run by experiments/min30/E2_icentia_min30.py.
Output: run_output/icentia/evaluation_icentia_v1.csv"""
import os, sys, glob
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "main"))
from paths import OUT
from metrics2 import alarm_state, evaluate_state
sys.stdout.reconfigure(encoding="utf-8")
IOUT = os.path.join(OUT, "icentia")
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", 0, 30, "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", 0, 300, "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", 0, 600, "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", 120, 600, "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", 0, 1200, "mo")}
SH = {"Detector 30 s": "Detector (30 s)", "Short-Term 5 min": "Short-Term (5 min)", "Clinical 10 min": "Clinical (10 min)",
      "Early Warning 2-12 min": "Early Warning (2–12 min)", "Monitor 20 min": "Monitor (20 min)"}
FIX = joblib.load(os.path.join(OUT, "models", "stage2_A_insample_hazard.joblib"))["thresholds"]

f = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(IOUT, "scores", "part-*.parquet")))], ignore_index=True)
for c in ("UID", "tl", "seg", "group"): f[c] = f[c].astype("category")
f = f.sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
print(f"{len(f):,} windows, {f.UID.nunique()} patients ({(f.groupby('UID', observed=True).group.first() == 'AF').sum()} AF), scored {f.ok.mean()*100:.1f}%", flush=True)
uid = f.UID.astype(str).values; arr = dict(tl=f.tl.astype(str).values, uid=uid, we=f.win_end_sec.values.astype(float),
                                           d=f.tte_end.values.astype(float), nx=f.next_onset.values.astype(float), ok=f.ok.values.astype(bool))
code = f.tl.cat.codes.values.astype(np.int64); we, ok, nx, d = arr["we"], arr["ok"], arr["nx"], arr["d"]
isaf_w = (f.group == "AF").values; grp_pt = f.groupby("UID", observed=True).group.first().astype(str) == "AF"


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


on = pd.DataFrame({"c": code[d > 0], "o": nx[d > 0], "u": uid[d > 0]}).drop_duplicates(["c", "o"]); c, o, ou = on.c.values, on.o.values, on.u.values
arr0 = arr
rows = []
for m, (lbl, lead, H, s) in MODELS.items():
    ps = f[f"ins_{s}"].values.astype(float); y = f[lbl].values.astype(int)
    ok = ~np.isnan(ps); arr = dict(arr0, ok=ok)   # this model's scored windows (used-feature rule)
    Sc = pd.DataFrame({"c": code[ok], "w": we[ok]}).sort_values(["c", "w"])
    roc = roc_auc_score(y[ok], ps[ok]); roc_af = roc_auc_score(y[ok & isaf_w], ps[ok & isaf_w])
    med = pd.Series(ps[ok]).groupby(uid[ok]).median(); pauc = roc_auc_score(grp_pt.reindex(med.index), med)
    lo, hi = o - lead - H, o - lead; obs = ~np.isnan(first_in(Sc, c, lo, hi))
    for tag, thr in (("fixed", np.full(len(f), FIX[m])), ("calibrated", lopo80(uid, ok, ps, y))):
        st = alarm_state(code, we, ok, ps, thr, h=0.05)
        e = evaluate_state(**arr, ps=ps, y=y, thr=thr, lead=lead, H=H, state=st, with_auc=False)
        A = pd.DataFrame({"c": code[st & ok], "w": we[st & ok]}).sort_values(["c", "w"]); fa = first_in(A, c, lo, hi)
        det = ~np.isnan(fa) & obs; lt = (o[det] - fa[det]) / 60; pt = pd.Series(det[obs]).groupby(ou[obs]).any()
        rows.append(dict(dataset="Icentia (v1)", model=m, threshold=tag, thr_value=np.nanmedian(thr), roc=roc, roc_af_only=roc_af,
                         patient_auc=pauc, window_recall=e["window_recall"], lift=e["lift_thr"], episodes=int(obs.sum()),
                         episode_recall=det.sum() / obs.sum() * 100, patient_recall=pt.mean() * 100, mean_lead=lt.mean(),
                         median_lead=np.median(lt), fa_h=e["fa_h_horizon"], time_in_warning=e["time_in_warning"], alarm_ppv=e["alarm_ppv"]))
        r = rows[-1]
        print(f"{m:24s} {tag:10s} ROC {roc:.3f} (AF only {roc_af:.3f}, patient AUC {pauc:.3f}) | thr {r['thr_value']:.3f} | win recall {r['window_recall']:.0f}% "
              f"lift {r['lift']:.2f} | episodes {r['episodes']:,} recall {r['episode_recall']:.0f}% pt {r['patient_recall']:.0f}% | lead {r['mean_lead']:.1f}/{r['median_lead']:.1f} | "
              f"FA/h {r['fa_h']:.2f} | TIW {r['time_in_warning']:.0f}% | PPV {r['alarm_ppv']:.0f}%", flush=True)
res = pd.DataFrame(rows); res.to_csv(os.path.join(IOUT, "evaluation_icentia_v1.csv"), index=False)
out = ["| Threshold | Model | ROC | ROC AF pts only | Patient AUC | Threshold value | Window recall | Lift | Episodes | Episode recall | Patient recall | Mean lead (min) | Median lead (min) | False alarms/h | Alarm on | Alarm PPV |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in res.itertuples():
    out.append(f"| {r.threshold} | {SH[r.model]} | {r.roc:.3f} | {r.roc_af_only:.3f} | {r.patient_auc:.3f} | {r.thr_value:.3f} | {r.window_recall:.0f}% | {r.lift:.2f} | "
               f"{r.episodes:,} | {r.episode_recall:.0f}% | {r.patient_recall:.0f}% | {r.mean_lead:.1f} | {r.median_lead:.1f} | {r.fa_h:.2f} | {r.time_in_warning:.0f}% | {r.alarm_ppv:.0f}% |")
open(os.path.join(IOUT, "table_icentia_v1.md"), "w", encoding="utf-8").write("\n".join(out)); print("written table_icentia_v1.md")
