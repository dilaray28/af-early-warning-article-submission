"""Random-alert comparison and robustness checks for the final alert rule (Figure 3, Note S1, Table S6):
  1. episode sensitivity on all onsets and on onsets with >= 30 / >= 60 min of scored history before them
  2. random shift: K circular shifts of each patient's scores (offset uniform in 10-90% of the patient's scored
     windows); mean random sensitivity and p = (1 + #shifts >= model) / (K + 1); K = 200 (100 for LT-ECG and
     IRIDIA-AF, 20 for Icentia11k)
  3. patient-level 95% bootstrap confidence intervals (2,000 resamples)
  4. training thresholds applied unchanged to every external dataset
Output: run_output/final_E2F/results_ep85/robustness_delay60/robustness_ep85_delay60.csv"""
import os, sys, glob, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, first_in, BIG
from metrics import _refractory
sys.stdout.reconfigure(encoding="utf-8")
src = open(os.path.join(HERE, "threshold_sweep_option_a.py"), encoding="utf-8").read(); exec(src[src.index("def state("):src.index("def run(")]); BAND = 0.05

def state(code, ok, ps, thr, m=6):          # final alert rule: 60-s turn-off delay (overrides the 10-s version above)
    start = np.r_[True, code[1:] != code[:-1]]
    with np.errstate(invalid="ignore"):
        on = ok & (ps >= thr); below = ~ok | (ps < thr - BAND)
    g = np.cumsum(~below | start); rl = pd.Series(below.astype(np.int64)).groupby(g).cumsum().to_numpy(); off = np.where(below, rl, 0) >= m
    ev = np.full(len(ps), np.nan); ev[on] = 1.0; ev[off & ~on] = 0.0
    return pd.Series(ev).groupby(code).ffill().fillna(0).to_numpy() > 0.5
src2 = open(os.path.join(HERE, "ab_points_option_a.py"), encoding="utf-8").read(); exec(src2[src2.index("def episode_peaks("):src2.index("def episode80(")])
src3 = open(os.path.join(HERE, "episode_target_90.py"), encoding="utf-8").read(); exec(src3[src3.index("def lopo_q("):src3.index("rows = []")])
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); BASE = os.path.join(RUN, "final_E2F", "results_ep85")
OUTD = os.path.join(BASE, "robustness_delay60"); OUTF = os.path.join(OUTD, "robustness_ep85_delay60.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
os.makedirs(OUTD, exist_ok=True); LOG = os.path.join(OUTD, "progress.log"); t0 = time.time(); RNG = np.random.default_rng(20261128)
MODELS = {"Detector 30 s": (0, 30, "det"), "Short-Term 5 min": (0, 300, "st"), "Clinical 10 min": (0, 600, "cl"),
          "Early Warning 2-12 min": (120, 600, "ew"), "Monitor 20 min": (0, 1200, "mo")}
EV = pd.read_csv(os.path.join(BASE, "evaluation_ep85.csv")); HOLD = EV[EV.dataset == "SHDB holdout"].set_index("model").threshold_median.to_dict()
K = {"LT-ECG": 100, "IRIDIA-AF": 100, "Icentia11k": 20}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  [{time.time()-t0:.0f}s]  {msg}"; print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")


def detect(T, ok, st, lead, H):
    lo, hi = T.o - lead - H, T.o - lead
    Sc = pd.DataFrame({"c": T.code[ok], "w": T.we[ok]}).sort_values(["c", "w"]); obs = ~np.isnan(first_in(Sc, T.c, lo, hi))
    A = pd.DataFrame({"c": T.code[st & ok], "w": T.we[st & ok]}).sort_values(["c", "w"]); det = ~np.isnan(first_in(A, T.c, lo, hi)) & obs
    return obs, det


def shifted_random(uid, ok, ps):
    out = ps.copy(); ix = np.flatnonzero(ok)
    for _, pos in pd.Series(np.arange(len(ix))).groupby(uid[ix]).indices.items():
        n = len(pos)
        if n > 1: out[ix[pos]] = np.roll(ps[ix[pos]], int(RNG.integers(max(1, n // 10), max(2, 9 * n // 10))))
    return out


def history_min(T, f, ok):
    """Minutes of scored history before each onset (same recording), aligned to T.c / T.o."""
    d = f.tte_end.values.astype(float); m = ok & (d > 0)
    hst = pd.DataFrame({"c": T.code[m], "o": np.round(f.next_onset.values[m].astype(float)), "h": d[m] / 60}).groupby(["c", "o"]).h.max()
    return pd.Series(list(zip(T.c, np.round(T.o)))).map(hst).fillna(0).to_numpy()


def boot(pid, obs, det, detc, n=2000):
    g = pd.DataFrame({"p": pid[obs], "d": det[obs].astype(int), "c": detc[obs].astype(int)}).groupby("p").agg(n=("d", "size"), d=("d", "sum"), c=("c", "sum"))
    a = g.to_numpy(float); idx = RNG.integers(0, len(a), size=(n, len(a))); s = a[idx].sum(axis=1)
    sens = s[:, 1] / s[:, 0] * 100; gap = (s[:, 1] - s[:, 2]) / s[:, 0] * 100
    return np.percentile(sens, [2.5, 97.5]), np.percentile(gap, [2.5, 97.5])


def run(name, f, code):
    uid = f.UID.astype(str).values
    T = Timeline(code, uid, f.win_end_sec.values.astype(float), f.tte_end.values.astype(float), f.next_onset.values.astype(float))
    rows = []
    for m, (lead, H, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps); hist = history_min(T, f, ok)
        if name == "SHDB holdout": thr = np.full(len(f), HOLD[m])
        else:
            pk = episode_peaks(T, ok, ps, lead, H); ob = np.isfinite(pk)
            th = lopo_q(T.ou[ob], pk[ob], np.unique(uid), 0.85); thr = pd.Series(uid).map(th).to_numpy(dtype=float)
        st = state(code, ok, ps, thr); obs, det = detect(T, ok, st, lead, H)
        _, detc = detect(T, ok, state(code, ok, shifted_patient(uid, ok, ps), thr), lead, H)
        r = dict(dataset=name, model=m, thresholds="calibrated (holdout: training)")
        for lab, sel in (("all", obs), ("lead30", obs & (hist >= 30)), ("lead60", obs & (hist >= 60))):
            r[f"episodes_{lab}"] = int(sel.sum()); r[f"sens_{lab}"] = det[sel].mean() * 100 if sel.any() else np.nan
            r[f"chance_half_{lab}"] = detc[sel].mean() * 100 if sel.any() else np.nan
        ci_s, ci_g = boot(T.ou, obs, det, detc); r.update(sens_ci_lo=ci_s[0], sens_ci_hi=ci_s[1], gap_ci_lo=ci_g[0], gap_ci_hi=ci_g[1])
        kk = K.get(name, 200); ch_all, ch_l30 = [], []
        for _ in range(kk):
            _, dr = detect(T, ok, state(code, ok, shifted_random(uid, ok, ps), thr), lead, H)
            ch_all.append(dr[obs].mean() * 100); sel = obs & (hist >= 30); ch_l30.append(dr[sel].mean() * 100 if sel.any() else np.nan)
        ch_all, ch_l30 = np.array(ch_all), np.array(ch_l30)
        r.update(n_shifts=kk, chance_random_mean_all=ch_all.mean(), chance_random_p95_all=np.percentile(ch_all, 95),
                 p_value_all=(1 + (ch_all >= r["sens_all"]).sum()) / (kk + 1),
                 chance_random_mean_lead30=np.nanmean(ch_l30) if np.isfinite(ch_l30).any() else np.nan,
                 p_value_lead30=(1 + (ch_l30 >= r["sens_lead30"]).sum()) / (kk + 1) if np.isfinite(r["sens_lead30"]) else np.nan)
        rows.append(r)
        log(f"{name} | {m}: sens all {r['sens_all']:.1f}% [{ci_s[0]:.1f}-{ci_s[1]:.1f}] (n {r['episodes_all']}), lead30 {r['sens_lead30']:.1f}% (n {r['episodes_lead30']}), "
            f"lead60 {r['sens_lead60']:.1f}% (n {r['episodes_lead60']}); random chance {r['chance_random_mean_all']:.1f}% (p {r['p_value_all']:.3f}); "
            f"gap CI [{ci_g[0]:.1f}, {ci_g[1]:.1f}]")
        if name != "SHDB holdout":   # 4. no local recalibration
            thr0 = np.full(len(f), HOLD[m]); r0 = dict(dataset=name, model=m, thresholds="fixed (SHDB training, no recalibration)")
            r0.update(evaluate(T, ok, state(code, ok, ps, thr0), lead, H)); c0 = evaluate(T, ok, state(code, ok, shifted_patient(uid, ok, ps), thr0), lead, H)
            r0.update(sens_all=r0["episode_sens"], chance_half_all=c0["episode_sens"]); rows.append(r0)
            log(f"{name} | {m} | fixed training threshold {HOLD[m]:.3f}: sens {r0['episode_sens']:.1f}% vs chance {c0['episode_sens']:.1f}%, "
                f"TiW {r0['time_in_warning']:.1f}%, FA/h {r0['fa_h_reach']:.2f}")
    return rows


ROWS = []; E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("SHDB holdout", "MIT-BIH", "LTAFDB", "CPSC2021", "LT-PPG", "LT-ECG", "IRIDIA-AF"):
    fn = name.replace(" ", "_") + ".parquet"; p = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    f = pd.read_parquet(p); code = pd.factorize(f.tl.values)[0]; assert (np.diff(code) >= 0).all()
    ROWS += run(name, f, code); pd.DataFrame(ROWS).to_csv(os.path.join(OUTD, "robustness_ep85_delay60_partial.csv"), index=False)
    log(f"{name}: all 5 models done")
SRC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")
f = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(SRC, "part-*.parquet")))], ignore_index=True)
for c in ("UID", "tl", "seg", "group"): f[c] = f[c].astype("category")
f = f.sort_values(["tl", "win_end_sec"]).reset_index(drop=True); log(f"Icentia11k loaded: {len(f):,} windows")
ROWS += run("Icentia11k", f, f.tl.cat.codes.values.astype(np.int64)); log("Icentia11k: all 5 models done")
pd.DataFrame(ROWS).to_csv(OUTF, index=False); os.remove(os.path.join(OUTD, "robustness_ep85_delay60_partial.csv")); log("written " + OUTF)
