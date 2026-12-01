"""Alert thresholds at 85% episode sensitivity (Table S5). SHDB-AF holdout: from the 78 training patients' 5-fold
out-of-fold episode peaks. External datasets: leave-one-patient-out within each dataset. Alert ON when score >=
threshold, OFF when score < threshold - 0.05; refractory = the model's prediction horizon.
Output: run_output/final_E2F/results_ep85/evaluation_ep85.csv (thresholds read by F13 and F14)"""
import os, sys, glob, time
import numpy as np, pandas as pd, joblib
from sklearn.metrics import precision_recall_curve
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library")); sys.path.insert(0, os.path.join(CODE, "main"))
from rules_E2F import Timeline, first_in, BIG
from metrics import _refractory
import common
from common import FEATS, BASE26
sys.stdout.reconfigure(encoding="utf-8")
src = open(os.path.join(HERE, "threshold_sweep_option_a.py"), encoding="utf-8").read(); exec(src[src.index("def state("):src.index("def run(")]); BAND = 0.05
src2 = open(os.path.join(HERE, "ab_points_option_a.py"), encoding="utf-8").read(); exec(src2[src2.index("def episode_peaks("):src2.index("def episode80(")])
src3 = open(os.path.join(HERE, "episode_target_90.py"), encoding="utf-8").read(); exec(src3[src3.index("def lopo_q("):src3.index("rows = []")])
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); OUTD = os.path.join(RUN, "final_E2F", "results_ep85")
OUTF = os.path.join(OUTD, "evaluation_ep85.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
os.makedirs(OUTD, exist_ok=True); LOG = os.path.join(OUTD, "progress.log"); t0 = time.time()
TARGET = 0.85
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", 0, 30, "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", 0, 300, "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", 0, 600, "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", 120, 600, "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", 0, 1200, "mo")}
SETTING = dict(learning_rate="adaptive", eta0=0.001, random_state=5)
make_pipe = lambda: common.make_pipe().set_params(**{f"clf__{k}": v for k, v in SETTING.items()})
FIX = joblib.load(os.path.join(RUN, "models", "stage2_A_insample_hazard.joblib"))["thresholds"]
HZ = joblib.load(os.path.join(RUN, "models", "hazard_A.joblib"))["model"]
OFF = pd.read_csv(os.path.join(RUN, "final_E2F", "results", "evaluation_fixed_and_calibrated.csv"))
OFF = OFF[((OFF.dataset == "SHDB holdout") & (OFF.threshold == "fixed")) | ((OFF.dataset != "SHDB holdout") & (OFF.threshold == "calibrated"))]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  [{time.time()-t0:.0f}s]  {msg}"; print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")


def soft_w(u):
    n = pd.Series(u).map(pd.Series(u).value_counts()).values; w = 1 / np.sqrt(n); return w / w.mean()


def thr80(y, p):
    _, rec, th = precision_recall_curve(y, p); i = np.where(rec[:-1] >= 0.80)[0]; return float(th[i[np.argmax(th[i])]])


def pooled_q(peaks, target):
    s = np.sort(peaks); return float(s[int(np.floor((1 - target) * len(s)))])


# ---- SHDB training out-of-fold scores (exactly as 03 / 03b) -> holdout thresholds ----
f = pd.read_parquet(os.path.join(RUN, "features", "SHDB.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
h = pd.read_parquet(os.path.join(RUN, "hazard", "SHDB_A.parquet")); assert (h.tl.values == f.tl.values).all()
f["split"] = h.split.values; f["fold"] = h.fold.values
cpl = f[BASE26].notna().all(axis=1).values; p = np.full(len(f), np.nan); p[cpl] = HZ.predict_proba(f.loc[cpl, BASE26])[:, 1]; f["haz20_last"] = p
f["haz20_max_5m"] = pd.Series(p).groupby(f.tl.values).transform(lambda s: s.rolling(30, min_periods=1).max()).values
f["haz_sdnn_interaction"] = f.haz20_max_5m * f.rr_sdnn; f["haz_stability_interaction"] = f.haz20_max_5m * f.rr_sdnn_rollstd6
f["ok"] = (pd.Series(cpl.astype(float)).groupby(f.tl.values).transform(lambda s: s.rolling(7, min_periods=7).min()) == 1).values
tr = f[f.split == "train"].reset_index(drop=True); del f; okt = tr.ok.values
Xt = tr.loc[okt, FEATS].values; trk = tr[okt].reset_index(drop=True)
ctr = pd.factorize(tr.tl.values)[0]; utr = tr.UID.astype(str).values
Ttr = Timeline(ctr, utr, tr.win_end_sec.values.astype(float), tr.tte_end.values.astype(float), tr.next_onset.values.astype(float))
HOLD = {}
for m, (lbl, lead, H, s) in MODELS.items():
    oof_k = np.zeros(len(trk))
    for k in range(5):
        a = trk.fold.values != k
        oof_k[~a] = make_pipe().fit(Xt[a], trk.loc[a, lbl].values, clf__sample_weight=soft_w(trk.UID.values[a])).predict_proba(Xt[~a])[:, 1]
    oof = np.full(len(tr), np.nan); oof[okt] = oof_k
    sm = pd.Series(oof).groupby(tr.tl.values).transform(lambda x: x.rolling(6, min_periods=1).max()).to_numpy()
    assert abs(thr80(tr.loc[okt, lbl].values, sm[okt]) - FIX[m]) < 1e-9, m
    pk = episode_peaks(Ttr, ~np.isnan(sm), sm, lead, H); pk = pk[np.isfinite(pk)]
    HOLD[m] = pooled_q(pk, TARGET)
    log(f"holdout threshold {m}: {HOLD[m]:.4f} (85% of {len(pk)} training episodes; window-80 check OK)")
del tr, trk, Xt


def run(name, f, code):
    uid = f.UID.astype(str).values
    T = Timeline(code, uid, f.win_end_sec.values.astype(float), f.tte_end.values.astype(float), f.next_onset.values.astype(float))
    rows = []
    for m, (lbl, lead, H, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps); sh = shifted_patient(uid, ok, ps)
        if name == "SHDB holdout": thr = np.full(len(f), HOLD[m])
        else:
            pk = episode_peaks(T, ok, ps, lead, H); obs = np.isfinite(pk)
            th = lopo_q(T.ou[obs], pk[obs], np.unique(uid), TARGET); thr = pd.Series(uid).map(th).to_numpy(dtype=float)
        r = dict(dataset=name, model=m, threshold_median=float(np.nanmedian(thr)), threshold_min=float(np.nanmin(thr)), threshold_max=float(np.nanmax(thr)))
        r.update(evaluate(T, ok, state(code, ok, ps, thr), lead, H)); c = evaluate(T, ok, state(code, ok, sh, thr), lead, H)
        r.update(chance_sens=c["episode_sens"], chance_sens_per_patient=c["episode_sens_per_patient"], chance_time_in_warning=c["time_in_warning"],
                 gap=r["episode_sens"] - c["episode_sens"])
        o = OFF[(OFF.dataset == name) & (OFF.model == m)]
        if len(o): r.update(roc_auc=float(o.roc.iloc[0]), lift_old_operating_point=float(o.lift.iloc[0]), window_recall_old_operating_point=float(o.window_recall.iloc[0]))
        rows.append(r)
        log(f"{name} | {m}: thr {r['threshold_median']:.3f}, sens {r['episode_sens']:.1f}% (per-pt {r['episode_sens_per_patient']:.1f}%, >=80%: {r['patients_ge80']}) "
            f"vs chance {r['chance_sens']:.1f}% (gap {r['gap']:+.1f}), TiW {r['time_in_warning']:.1f}%, FA/h {r['fa_h_reach']:.2f}, "
            f"precision {r['precision_reach']:.1f}%, lead {r['mean_lead']:.1f} min")
    return rows


ROWS = []; E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    fn = name.replace(" ", "_") + ".parquet"; p = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    f = pd.read_parquet(p); code = pd.factorize(f.tl.values)[0]; assert (np.diff(code) >= 0).all()
    ROWS += run(name, f, code); pd.DataFrame(ROWS).to_csv(os.path.join(OUTD, "evaluation_ep85_partial.csv"), index=False)
    log(f"{name}: all 5 models done")
SRC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")
f = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(SRC, "part-*.parquet")))], ignore_index=True)
for c in ("UID", "tl", "seg", "group"): f[c] = f[c].astype("category")
f = f.sort_values(["tl", "win_end_sec"]).reset_index(drop=True); log(f"Icentia11k loaded: {len(f):,} windows")
ROWS += run("Icentia11k", f, f.tl.cat.codes.values.astype(np.int64)); log("Icentia11k: all 5 models done")
R = pd.DataFrame(ROWS); R.to_csv(OUTF, index=False); os.remove(os.path.join(OUTD, "evaluation_ep85_partial.csv"))
SH = {"Detector 30 s": "Detector (30 s)", "Short-Term 5 min": "Short-Term (5 min)", "Clinical 10 min": "Clinical (10 min)",
      "Early Warning 2-12 min": "Early Warning (2–12 min)", "Monitor 20 min": "Monitor (20 min)"}
L = ["# Evaluation at 85% episode sensitivity, one alarm (on at threshold, off 0.05 below), own-period refractory", "",
     "SHDB holdout: threshold from training out-of-fold episodes; others: leave-one-patient-out. Chance = patient-level time shift. "
     "Code: code/final_E2F/F10_evaluate_ep85.py.", "",
     "| Dataset | Model | ROC | Threshold | Episodes | Episode sens. | Per-patient | Pts ≥80% | Chance | Gap | Time in warning | FA/h | Precision | Lead (min) |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in R.itertuples():
    L.append(f"| {r.dataset} | {SH[r.model]} | {getattr(r, 'roc_auc', float('nan')):.3f} | {r.threshold_median:.3f} | {r.episodes:,} | {r.episode_sens:.1f}% | "
             f"{r.episode_sens_per_patient:.1f}% | {r.patients_ge80} | {r.chance_sens:.1f}% | {r.gap:+.1f} | {r.time_in_warning:.1f}% | {r.fa_h_reach:.2f} | "
             f"{r.precision_reach:.1f}% | {r.mean_lead:.1f} |")
open(os.path.join(OUTD, "table_ep85.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); log("written " + OUTF)
