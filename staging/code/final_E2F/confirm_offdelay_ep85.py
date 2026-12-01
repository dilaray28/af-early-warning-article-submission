"""Comparison code for alarm switch-off rules at 85% episode sensitivity; its setup and functions are reused by
short_delay_ep85.py."""
import os, sys, glob, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, first_in, BIG
from metrics import _refractory
sys.stdout.reconfigure(encoding="utf-8")
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); OUTD = os.path.join(RUN, "final_E2F", "supplementary", "confirm_offdelay")
os.makedirs(OUTD, exist_ok=True); OUTF = os.path.join(OUTD, "confirm_offdelay_ep85.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
PERS = os.path.join(RUN, "final_E2F", "supplementary", "persistence")
BAND = 0.05; TARGET = 85.0; t0 = time.time(); LOG = os.path.join(OUTD, "progress.log"); ITER = 13
src = open(os.path.join(HERE, "threshold_sweep_option_a.py"), encoding="utf-8").read(); exec(src[src.index("def shifted_patient("):src.index("def run(")])
p = open(os.path.join(HERE, "persistence_ep85.py"), encoding="utf-8").read(); exec(p[p.index("\ndef runlen("):p.index("\ndef state_km(")])
q = open(os.path.join(HERE, "trend_gate_ep85.py"), encoding="utf-8").read(); exec(q[q.index("\ndef slope("):q.index("\ndef gated(")])
MODELS = {"Detector 30 s": (0, 30, "det", 3), "Short-Term 5 min": (0, 300, "st", 30), "Clinical 10 min": (0, 600, "cl", 60),
          "Early Warning 2-12 min": (120, 600, "ew", 72), "Monitor 20 min": (0, 1200, "mo", 120)}


def log(m):
    s = time.strftime("%Y-%m-%d %H:%M:%S") + f"  [{time.time()-t0:.0f}s]  " + m; print(s, flush=True); open(LOG, "a", encoding="utf-8").write(s + "\n")


def alarm(T, ok, ps, thr, off_rule, mh, sl):
    with np.errstate(invalid="ignore"):
        on = ok & (ps >= thr); below = ~ok | (ps < thr - BAND)
    if off_rule == "current": off = below
    elif off_rule == "fixed delay": off = runlen(below, T.start_row) >= mh
    else: off = (below & (sl < -1e-9)) | (runlen(below, T.start_row) >= mh)
    ev = np.full(len(ps), np.nan); ev[on] = 1.0; ev[off & ~on] = 0.0
    return pd.Series(ev).groupby(T.code).ffill().fillna(0).to_numpy() > 0.5


def sens(T, ok, st, lead, H, notif):
    """Episode sensitivity, median lead, patient recall; notif=True counts only notified alarms."""
    code, we = T.code, T.we; on = st & ok
    if notif:
        prev = np.r_[False, st[:-1]]; prev[T.start_row] = False; sw = np.flatnonzero(st & ~prev)
        keep = _refractory(code[sw], we[sw], lead + H); rid = np.cumsum(st & ~prev); rid[~st] = 0
        on = on & np.isin(rid, np.flatnonzero(keep) + 1)
    lo, hi = T.o - lead - H, T.o - lead
    Sc = pd.DataFrame({"c": code[ok], "w": we[ok]}).sort_values(["c", "w"]); obs = ~np.isnan(first_in(Sc, T.c, lo, hi))
    A = pd.DataFrame({"c": code[on], "w": we[on]}).sort_values(["c", "w"]); fa = first_in(A, T.c, lo, hi)
    det = ~np.isnan(fa) & obs; lt = (T.o[det] - fa[det]) / 60; pr = pd.Series(det[obs]).groupby(T.ou[obs]).any()
    return det.sum() / obs.sum() * 100, (float(np.median(lt)) if det.any() else np.nan), pr.mean() * 100


def match(T, ok, ps, lead, H, off_rule, mh, sl, notif):
    lo, hi = 0.0, 1.0
    for _ in range(ITER):
        mid = (lo + hi) / 2; s = sens(T, ok, alarm(T, ok, ps, mid, off_rule, mh, sl), lead, H, notif)[0]
        lo, hi = (mid, hi) if s >= TARGET else (lo, mid)
    return lo


def measure(T, ok, ps, uid, thr, lead, H, off_rule, mh, sl, notif):
    st = alarm(T, ok, ps, thr, off_rule, mh, sl); s, med, pr = sens(T, ok, st, lead, H, notif); e = evaluate(T, ok, st, lead, H)
    s_other = sens(T, ok, st, lead, H, not notif)[0]
    sh = shifted_patient(uid, ok, ps); slh = slope(T.code, sh, 30) if off_rule == "trend" else None
    c = sens(T, ok, alarm(T, ok, sh, thr, off_rule, mh, slh), lead, H, notif)[0]
    return dict(threshold=thr, sens=s, chance=c, gap=s - c, sens_other_definition=s_other, median_lead=med, patient_recall=pr,
                fa_h=e["fa_h_reach"], time_in_warning=e["time_in_warning"])


VERS = [(d, o_) for d in ("Current", "Notified") for o_ in ("current", "fixed delay", "trend")]
o = pd.read_parquet(os.path.join(PERS, "training_oof_scores.parquet")); ctr = pd.factorize(o.tl.values)[0]; utr = o.UID.values
Ttr = Timeline(ctr, utr, o.win_end_sec.values.astype(float), o.tte_end.values.astype(float), o.next_onset.values.astype(float))
ROWS = []


def run(name, f, code, train=False):
    uid = f.UID.astype(str).values
    T = Timeline(code, uid, f.win_end_sec.values.astype(float), f.tte_end.values.astype(float), f.next_onset.values.astype(float))
    for mm, (lead, H, s, mh) in MODELS.items():
        t1 = time.time(); ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps); sl = slope(T.code, ps, 30)
        if train: ptr = o[f"oof_{s}"].values.astype(float); okr = ~np.isnan(ptr); sltr = slope(Ttr.code, ptr, 30)
        for d, off_rule in VERS:
            notif = d == "Notified"
            thr = match(Ttr, okr, ptr, lead, H, off_rule, mh, sltr, notif) if train else match(T, ok, ps, lead, H, off_rule, mh, sl, notif)
            r = measure(T, ok, ps, uid, thr, lead, H, off_rule, mh, sl, notif); r.update(dataset=name, model=mm, sensitivity_definition=d, switch_off=off_rule)
            ROWS.append(r)
            log(f"{name} | {mm} | {d} + {off_rule}: thr {thr:.3f}, sens {r['sens']:.1f}% (chance {r['chance']:.1f}%, gap {r['gap']:+.1f}), FA/h {r['fa_h']:.2f}, "
                f"TiW {r['time_in_warning']:.1f}%, median lead {r['median_lead']:.1f} min, patient recall {r['patient_recall']:.0f}%")
        log(f"{name} | {mm} | DONE in {time.time()-t1:.0f}s")
    pd.DataFrame(ROWS).to_csv(OUTF.replace(".csv", "_partial.csv"), index=False); log(f"{name}: ALL MODELS DONE")


g = pd.read_parquet(os.path.join(RUN, "scores", "SHDB_holdout.parquet")); run("SHDB holdout", g, pd.factorize(g.tl.values)[0], train=True)
E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    fn = name.replace(" ", "_") + ".parquet"; pth = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    f = pd.read_parquet(pth); run(name, f, pd.factorize(f.tl.values)[0])
SRC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")
f = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(os.path.join(SRC, "part-*.parquet")))], ignore_index=True)
for c in ("UID", "tl", "seg", "group"): f[c] = f[c].astype("category")
f = f.sort_values(["tl", "win_end_sec"]).reset_index(drop=True); log(f"Icentia11k loaded: {len(f):,} windows")
run("Icentia11k", f, f.tl.cat.codes.values.astype(np.int64))
pd.DataFrame(ROWS).to_csv(OUTF, index=False); os.remove(OUTF.replace(".csv", "_partial.csv")); log(f"written {OUTF}")
