"""Episode-level results of the final alert rule for every dataset and mode (Figure 3, Table S6). Alert ON when
the smoothed score >= threshold; OFF after 6 consecutive scored windows (60 s) below threshold - 0.05; thresholds from
F10_evaluate_ep85.py; refractory = the model's prediction horizon. Reports episode sensitivity (pooled and per patient),
patient recall, false alarms per hour, precision and median / mean lead time.
Output: run_output/final_E2F/results_ep85/delay60/evaluation_ep85_delay60.csv"""
import os, sys, glob, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, first_in, BIG
from metrics import _refractory
sys.stdout.reconfigure(encoding="utf-8")
src = open(os.path.join(HERE, "threshold_sweep_option_a.py"), encoding="utf-8").read(); exec(src[src.index("def shifted_patient("):src.index("def run(")])
src2 = open(os.path.join(HERE, "ab_points_option_a.py"), encoding="utf-8").read(); exec(src2[src2.index("def episode_peaks("):src2.index("def episode80(")])
src3 = open(os.path.join(HERE, "episode_target_90.py"), encoding="utf-8").read(); exec(src3[src3.index("def lopo_q("):src3.index("rows = []")])
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); BASE = os.path.join(RUN, "final_E2F", "results_ep85"); OUTD = os.path.join(BASE, "delay60")
os.makedirs(OUTD, exist_ok=True); OUTF = os.path.join(OUTD, "evaluation_ep85_delay60.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
BAND = 0.05; M_OFF = 6; LOG = os.path.join(OUTD, "progress.log"); t0 = time.time()
MODELS = {"Detector 30 s": (0, 30, "det"), "Short-Term 5 min": (0, 300, "st"), "Clinical 10 min": (0, 600, "cl"),
          "Early Warning 2-12 min": (120, 600, "ew"), "Monitor 20 min": (0, 1200, "mo")}
EV = pd.read_csv(os.path.join(BASE, "evaluation_ep85.csv")); HOLD = EV[EV.dataset == "SHDB holdout"].set_index("model").threshold_median.to_dict(); REF = EV.set_index(["dataset", "model"])


def log(m):
    s = time.strftime("%Y-%m-%d %H:%M:%S") + f"  [{time.time()-t0:.0f}s]  " + m; print(s, flush=True); open(LOG, "a", encoding="utf-8").write(s + "\n")


def runlen(b, start):
    g = np.cumsum(~b | start); r = pd.Series(b.astype(np.int64)).groupby(g).cumsum().to_numpy(); return np.where(b, r, 0)


def alarm(T, ok, ps, thr, m):
    with np.errstate(invalid="ignore"):
        on = ok & (ps >= thr); below = ~ok | (ps < thr - BAND)
    off = runlen(below, T.start_row) >= m; ev = np.full(len(ps), np.nan); ev[on] = 1.0; ev[off & ~on] = 0.0
    return pd.Series(ev).groupby(T.code).ffill().fillna(0).to_numpy() > 0.5


def extras(T, ok, st, lead, H):
    code, we = T.code, T.we; lo, hi = T.o - lead - H, T.o - lead
    Sc = pd.DataFrame({"c": code[ok], "w": we[ok]}).sort_values(["c", "w"]); obs = ~np.isnan(first_in(Sc, T.c, lo, hi))
    on = st & ok; A = pd.DataFrame({"c": code[on], "w": we[on]}).sort_values(["c", "w"]); fa = first_in(A, T.c, lo, hi)
    det = ~np.isnan(fa) & obs; lt = (T.o[det] - fa[det]) / 60; pr = pd.Series(det[obs]).groupby(T.ou[obs]).any()
    prev = np.r_[False, st[:-1]]; prev[T.start_row] = False; sw = np.flatnonzero(st & ~prev); rid = np.cumsum(st & ~prev); rid[~st] = 0
    key = pd.Series(rid[on], index=pd.MultiIndex.from_arrays([code[on], we[on]]))
    runs = np.array([key.get((cc, ww)) for cc, ww in zip(T.c[det], fa[det])], dtype=float)
    t_sw = pd.Series(we[sw], index=np.arange(1, len(sw) + 1)).reindex(runs).to_numpy()
    j = np.searchsorted(T.keys, T.wk + lead, side="left"); jj = np.minimum(j, len(T.keys) - 1)
    useful = (j < len(T.keys)) & (T.keys[jj] // BIG == code) & (T.keys[jj] - T.wk <= lead + H)
    return dict(median_lead=float(np.median(lt)) if det.any() else np.nan, patient_recall=pr.mean() * 100, af_patients=len(pr),
                warned_notification_inside_period=(t_sw > lo[det]).mean() * 100 if det.any() else np.nan,
                median_notification_to_onset_min=float(np.median((T.o[det] - t_sw) / 60)) if det.any() else np.nan,
                unnecessary_warning=(st & ok & ~useful)[ok].mean() * 100)


def run(name, f, code):
    uid = f.UID.astype(str).values
    T = Timeline(code, uid, f.win_end_sec.values.astype(float), f.tte_end.values.astype(float), f.next_onset.values.astype(float)); rows = []
    for m, (lead, H, s) in MODELS.items():
        t1 = time.time(); ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps)
        if name == "SHDB holdout": thr = np.full(len(f), HOLD[m])
        else:
            pk = episode_peaks(T, ok, ps, lead, H); ob = np.isfinite(pk)
            th = lopo_q(T.ou[ob], pk[ob], np.unique(uid), 0.85); thr = pd.Series(uid).map(th).to_numpy(dtype=float)
        if name == "SHDB holdout":                                   # check: 10-s turn-off reproduces evaluation_ep85.csv
            e1 = evaluate(T, ok, alarm(T, ok, ps, thr, 1), lead, H); q = REF.loc[(name, m)]
            d_ = max(abs(q.episode_sens - e1["episode_sens"]), abs(q.fa_h_reach - e1["fa_h_reach"]), abs(q.time_in_warning - e1["time_in_warning"]))
            log(f"CHECK {name} | {m}: 10-s turn-off reproduces evaluation_ep85: {'YES' if d_ < 1e-6 else f'NO (max diff {d_:.4f})'}")
        st = alarm(T, ok, ps, thr, M_OFF); r = dict(dataset=name, model=m, threshold_median=float(np.nanmedian(thr)), threshold_min=float(np.nanmin(thr)),
                                                    threshold_max=float(np.nanmax(thr)))
        r.update(evaluate(T, ok, st, lead, H)); r.update(extras(T, ok, st, lead, H))
        c = evaluate(T, ok, alarm(T, ok, shifted_patient(uid, ok, ps), thr, M_OFF), lead, H)
        r.update(chance_sens=c["episode_sens"], chance_time_in_warning=c["time_in_warning"], gap=r["episode_sens"] - c["episode_sens"]); rows.append(r)
        log(f"{name} | {m}: sens {r['episode_sens']:.1f}% (chance {r['chance_sens']:.1f}%, gap {r['gap']:+.1f}), TiW {r['time_in_warning']:.1f}%, "
            f"FA/h {r['fa_h_reach']:.2f} (strict {r['fa_h_strict']:.2f}), median lead {r['median_lead']:.1f} min, patient recall {r['patient_recall']:.0f}%, "
            f"notification inside period {r['warned_notification_inside_period']:.0f}%, median notification->onset {r['median_notification_to_onset_min']:.0f} min | DONE in {time.time()-t1:.0f}s")
    return rows


ROWS = []; E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    fn = name.replace(" ", "_") + ".parquet"; p = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    f = pd.read_parquet(p); code = pd.factorize(f.tl.values)[0]; assert (np.diff(code) >= 0).all()
    ROWS += run(name, f, code); pd.DataFrame(ROWS).to_csv(OUTF.replace(".csv", "_partial.csv"), index=False); log(f"{name}: ALL MODELS DONE")
SRC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")
f = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(SRC, "part-*.parquet")))], ignore_index=True)
for c in ("UID", "tl", "seg", "group"): f[c] = f[c].astype("category")
f = f.sort_values(["tl", "win_end_sec"]).reset_index(drop=True); log(f"Icentia11k loaded: {len(f):,} windows")
ROWS += run("Icentia11k", f, f.tl.cat.codes.values.astype(np.int64)); log("Icentia11k: ALL MODELS DONE")
pd.DataFrame(ROWS).to_csv(OUTF, index=False); os.remove(OUTF.replace(".csv", "_partial.csv")); log(f"written {OUTF}")
