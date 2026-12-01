"""Episode-peak functions used by the final evaluation scripts (loaded from this file by F10, F13, F14 and
af_density_check.py): the highest score in each episode's prediction horizon, used to set thresholds by episode
sensitivity. Run on its own, it compares thresholds at 80% window recall and 80% episode sensitivity."""
import os, sys, glob, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, lopo80, first_in, BIG
from metrics import _refractory
sys.stdout.reconfigure(encoding="utf-8")
src = open(os.path.join(HERE, "threshold_sweep_option_a.py"), encoding="utf-8").read()
exec(src[src.index("def state("):src.index("def run(")])          # state, shifted_patient, evaluate (BAND below)
BAND = 0.05
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); SUP = os.path.join(RUN, "final_E2F", "supplementary")
OUTD = os.path.join(SUP, "ab_points_option_a"); OUTF = os.path.join(OUTD, "ab_points_option_a.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
os.makedirs(OUTD, exist_ok=True); LOG = os.path.join(OUTD, "progress.log"); t0 = time.time()
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", 0, 30, "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", 0, 300, "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", 0, 600, "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", 120, 600, "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", 0, 1200, "mo")}
WAIT = os.path.join(SUP, "threshold_sweep_option_a", "threshold_sweep_option_a.csv")


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  [{time.time()-t0:.0f}s]  {msg}"; print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")


def episode_peaks(T, ok, ps, lead, H):
    key = T.code.astype(np.float64) * 1e9 + T.we; v = np.where(ok, ps, np.nan)
    lo = np.searchsorted(key, T.c * 1e9 + T.o - lead - H, side="right"); hi = np.searchsorted(key, T.c * 1e9 + T.o - lead, side="right")
    return np.array([np.nanmax(v[a:b]) if b > a and np.isfinite(v[a:b]).any() else np.nan for a, b in zip(lo, hi)])


def episode80(T, uid, ok, ps, lead, H):
    pk = episode_peaks(T, ok, ps, lead, H); obs = np.isfinite(pk); pts = np.unique(uid)
    U = np.r_[T.ou[obs], pts]; P = np.r_[pk[obs], np.full(len(pts), np.nan)]
    th = lopo80(U, np.r_[np.ones(obs.sum(), bool), np.zeros(len(pts), bool)], P, np.r_[np.ones(obs.sum(), int), np.zeros(len(pts), int)])
    m = pd.Series(th, index=U).groupby(level=0).first(); return pd.Series(uid).map(m).to_numpy(dtype=float)


def run(name, f, code, hold=None):
    uid = f.UID.astype(str).values
    T = Timeline(code, uid, f.win_end_sec.values.astype(float), f.tte_end.values.astype(float), f.next_onset.values.astype(float))
    rows = []
    for m, (lbl, lead, H, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); y = f[lbl].values.astype(int); ok = ~np.isnan(ps); sh = shifted_patient(uid, ok, ps)
        if hold is not None:
            TH = {"A": np.full(len(f), hold[(m, "W")]), "B": np.full(len(f), hold[(m, "E")])}
        else:
            TH = {"A": lopo80(uid, ok, ps, y), "B": episode80(T, uid, ok, ps, lead, H)}
        for v, thr in TH.items():
            r = dict(dataset=name, model=m, version=v, thr_median=float(np.nanmedian(thr))); r.update(evaluate(T, ok, state(code, ok, ps, thr), lead, H))
            c = evaluate(T, ok, state(code, ok, sh, thr), lead, H)
            r.update(chance_sens=c["episode_sens"], chance_time_in_warning=c["time_in_warning"], gap=r["episode_sens"] - c["episode_sens"]); rows.append(r)
            log(f"{name} | {m} | Version {v}: thr {r['thr_median']:.3f}, sens {r['episode_sens']:.1f}% vs chance {r['chance_sens']:.1f}% (gap {r['gap']:+.1f}), "
                f"TiW {r['time_in_warning']:.1f}%, FA/h {r['fa_h_reach']:.2f}, precision {r['precision_reach']:.1f}%")
    return rows


X = pd.read_csv(os.path.join(SUP, "threshold_2x2", "threshold_2x2.csv")); X = X[X.policy == "a"]
hold = {}
for m in MODELS:
    hold[(m, "W")] = float(X[(X.model == m) & X.threshold_rule.str.startswith("W_train")].thr_median.iloc[0])
    hold[(m, "E")] = float(X[(X.model == m) & X.threshold_rule.str.startswith("E_train (")].thr_median.iloc[0])
ROWS = []; E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    fn = name.replace(" ", "_") + ".parquet"; p = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    f = pd.read_parquet(p); code = pd.factorize(f.tl.values)[0]; assert (np.diff(code) >= 0).all()
    ROWS += run(name, f, code, hold if name == "SHDB holdout" else None); pd.DataFrame(ROWS).to_csv(os.path.join(OUTD, "ab_points_option_a_partial.csv"), index=False)
    log(f"{name}: all 5 models done")
while not os.path.exists(WAIT): time.sleep(30)
SRC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")
f = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(SRC, "part-*.parquet")))], ignore_index=True)
for c in ("UID", "tl", "seg", "group"): f[c] = f[c].astype("category")
f = f.sort_values(["tl", "win_end_sec"]).reset_index(drop=True); log(f"Icentia11k loaded: {len(f):,} windows")
ROWS += run("Icentia11k", f, f.tl.cat.codes.values.astype(np.int64)); log("Icentia11k: all 5 models done")
pd.DataFrame(ROWS).to_csv(OUTF, index=False); os.remove(os.path.join(OUTD, "ab_points_option_a_partial.csv")); log("written " + OUTF)
