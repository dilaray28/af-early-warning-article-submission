"""Alarm-state and random-shift functions used by the final evaluation scripts (the functions are loaded from this
file by F10, F13, F14 and others): alarm ON when score >= threshold, OFF when score < threshold - 0.05; each patient's
scores circularly shifted for the random-alert comparison. Run on its own, it evaluates a sweep of thresholds."""
import os, sys, glob, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, first_in, BIG
from metrics import _refractory
sys.stdout.reconfigure(encoding="utf-8")
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); OUTD = os.path.join(RUN, "final_E2F", "supplementary", "threshold_sweep_option_a")
OUTF = os.path.join(OUTD, "threshold_sweep_option_a.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
os.makedirs(OUTD, exist_ok=True); LOG = os.path.join(OUTD, "progress.log"); t0 = time.time()
MODELS = {"Detector 30 s": (0, 30, "det"), "Short-Term 5 min": (0, 300, "st"), "Clinical 10 min": (0, 600, "cl"),
          "Early Warning 2-12 min": (120, 600, "ew"), "Monitor 20 min": (0, 1200, "mo")}
Q = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70); BAND = 0.05
SUP = os.path.join(RUN, "final_E2F", "supplementary")
WAIT = [os.path.join(SUP, "threshold_sweep", "threshold_sweep.csv"), os.path.join(SUP, "chance_patient_shift", "chance_patient_shift.csv")]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  [{time.time()-t0:.0f}s]  {msg}"; print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")


def state(code, ok, ps, thr):
    with np.errstate(invalid="ignore"):
        on = ok & (ps >= thr); off = ~ok | (ps < thr - BAND)
    ev = np.full(len(ps), np.nan); ev[on] = 1.0; ev[off & ~on] = 0.0
    return pd.Series(ev).groupby(code).ffill().fillna(0).to_numpy() > 0.5


def shifted_patient(uid, ok, ps):
    out = ps.copy(); ix = np.flatnonzero(ok)
    for _, pos in pd.Series(np.arange(len(ix))).groupby(uid[ix]).indices.items():
        n = len(pos)
        if n > 1: out[ix[pos]] = np.roll(ps[ix[pos]], n // 2)
    return out


def evaluate(T, ok, st, lead, H):
    lo, hi = T.o - lead - H, T.o - lead
    Sc = pd.DataFrame({"c": T.code[ok], "w": T.we[ok]}).sort_values(["c", "w"]); obs = ~np.isnan(first_in(Sc, T.c, lo, hi))
    A = pd.DataFrame({"c": T.code[st & ok], "w": T.we[st & ok]}).sort_values(["c", "w"]); fa = first_in(A, T.c, lo, hi)
    det = ~np.isnan(fa) & obs; lt = (T.o[det] - fa[det]) / 60
    pp = pd.Series(det[obs]).groupby(T.ou[obs]).mean()
    code, we, wk, keys = T.code, T.we, T.wk, T.keys; W = lead + H
    prev = np.r_[False, st[:-1]]; prev[T.start_row] = False; sw = np.flatnonzero(st & ~prev); ak = wk[sw]
    j = np.searchsorted(keys, ak + lead, side="left"); jj = np.minimum(j, len(keys) - 1)
    hit = (j < len(keys)) & (keys[jj] // BIG == code[sw]) & (keys[jj] - ak <= W)
    j3 = np.searchsorted(keys, wk + lead, side="left"); jj3 = np.minimum(j3, len(keys) - 1)
    in_int = st & ok & (j3 < len(keys)) & (keys[jj3] // BIG == code) & (keys[jj3] - wk < W)
    run_id = np.cumsum(st & ~prev); run_id[~st] = 0
    reach = np.isfinite(pd.Series(we[in_int]).groupby(run_id[in_int]).min().reindex(np.arange(1, len(sw) + 1)).to_numpy())
    keep = _refractory(code[sw], we[sw], W); hours = ok.sum() * 10 / 3600
    out = dict(episodes=int(obs.sum()), episode_sens=det.sum() / obs.sum() * 100, episode_sens_per_patient=pp.mean() * 100,
               patients_ge80=f"{int((pp >= 0.8).sum())}/{len(pp)}", mean_lead=lt.mean() if det.any() else np.nan,
               time_in_warning=st[ok].mean() * 100)
    for tag, corr in (("strict", hit), ("reach", hit | reach)):
        cens = ~corr & (we[sw] + W > T.end_t[code[sw]]); fal = ~corr & ~cens
        c, f_ = int((corr & keep).sum()), int((fal & keep).sum())
        out[f"fa_h_{tag}"] = f_ / hours; out[f"precision_{tag}"] = c / max(c + f_, 1) * 100
    return out


def run(name, f, code):
    uid = f.UID.astype(str).values
    T = Timeline(code, uid, f.win_end_sec.values.astype(float), f.tte_end.values.astype(float), f.next_onset.values.astype(float))
    rows = []
    for m, (lead, H, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps); sh = shifted_patient(uid, ok, ps); v = ps[ok]
        for q in Q:
            thr = float(np.quantile(v, 1 - q))
            r = dict(dataset=name, model=m, raw_share_above=int(q * 100), threshold=thr); r.update(evaluate(T, ok, state(code, ok, ps, thr), lead, H))
            c = evaluate(T, ok, state(code, ok, sh, thr), lead, H)
            r.update(chance_sens=c["episode_sens"], chance_sens_per_patient=c["episode_sens_per_patient"], chance_time_in_warning=c["time_in_warning"],
                     gap=r["episode_sens"] - c["episode_sens"]); rows.append(r)
        b = max(rows[-len(Q):], key=lambda x: x["gap"])
        log(f"{name} | {m} done: largest gap {b['gap']:+.0f} at time in warning {b['time_in_warning']:.0f}% "
            f"(sens {b['episode_sens']:.0f}% vs chance {b['chance_sens']:.0f}%, FA/h {b['fa_h_reach']:.2f})")
    return rows


ROWS = []; E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    fn = name.replace(" ", "_") + ".parquet"; p = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    f = pd.read_parquet(p); code = pd.factorize(f.tl.values)[0]; assert (np.diff(code) >= 0).all()
    ROWS += run(name, f, code); pd.DataFrame(ROWS).to_csv(os.path.join(OUTD, "threshold_sweep_option_a_partial.csv"), index=False)
    log(f"{name}: all 5 models done")
for w_ in WAIT:
    while not os.path.exists(w_): time.sleep(30)
SRC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")
f = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(SRC, "part-*.parquet")))], ignore_index=True)
for c in ("UID", "tl", "seg", "group"): f[c] = f[c].astype("category")
f = f.sort_values(["tl", "win_end_sec"]).reset_index(drop=True); log(f"Icentia11k loaded: {len(f):,} windows")
ROWS += run("Icentia11k", f, f.tl.cat.codes.values.astype(np.int64)); log("Icentia11k: all 5 models done")
pd.DataFrame(ROWS).to_csv(OUTF, index=False); os.remove(os.path.join(OUTD, "threshold_sweep_option_a_partial.csv")); log("written " + OUTF)
