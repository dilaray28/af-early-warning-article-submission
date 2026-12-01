"""Training out-of-fold scores of the SHDB-AF training patients (5-fold, final model setting), saved for setting
the holdout thresholds of the turn-off delay comparison; also evaluates alarm switch-on and switch-off persistence.
Output: run_output/final_E2F/supplementary/persistence/ (training_oof_scores.parquet, persistence_ep85.csv)"""
import os, sys, time
import numpy as np, pandas as pd, joblib
from sklearn.metrics import precision_recall_curve
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library")); sys.path.insert(0, os.path.join(CODE, "main"))
from rules_E2F import Timeline, first_in, BIG
from metrics import _refractory
import common
from common import FEATS, BASE26
sys.stdout.reconfigure(encoding="utf-8")
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); OUTD = os.path.join(RUN, "final_E2F", "supplementary", "persistence")
os.makedirs(OUTD, exist_ok=True); OUTF = os.path.join(OUTD, "persistence_ep85.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
LOG = os.path.join(OUTD, "progress.log"); t0 = time.time(); BAND = 0.05; TARGET = 85.0
src = open(os.path.join(HERE, "threshold_sweep_option_a.py"), encoding="utf-8").read()
exec(src[src.index("def shifted_patient("):src.index("def run(")])                 # shifted_patient, evaluate
u = open(os.path.join(HERE, "threshold_2x2_unified.py"), encoding="utf-8").read()
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", 0, 30, "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", 0, 300, "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", 0, 600, "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", 120, 600, "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", 0, 1200, "mo")}
exec(u[u.index("SETTING = dict("):u.index("def log(")])                               # SETTING, make_pipe, FIX, HZ
exec(u[u.index("def soft_w("):u.index("def episode_peaks(")])                         # soft_w, thr80
VARIANTS = [(k, m) for k in (1, 2, 3) for m in (1, 3, 6)]
EV = pd.read_csv(os.path.join(RUN, "final_E2F", "results_ep85", "evaluation_ep85.csv")); HOLD = EV[EV.dataset == "SHDB holdout"].set_index("model").threshold_median.to_dict()


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  [{time.time()-t0:.0f}s]  {msg}"; print(line, flush=True); open(LOG, "a", encoding="utf-8").write(line + "\n")


def runlen(b, start):
    g = np.cumsum(~b | start); r = pd.Series(b.astype(np.int64)).groupby(g).cumsum().to_numpy(); return np.where(b, r, 0)


def state_km(code, start, ok, ps, thr, k, m):
    with np.errstate(invalid="ignore"):
        above = ok & (ps >= thr); below = ~ok | (ps < thr - BAND)
    on = runlen(above, start) >= k; off = runlen(below, start) >= m
    ev = np.full(len(ps), np.nan); ev[on] = 1.0; ev[off & ~on] = 0.0
    return pd.Series(ev).groupby(code).ffill().fillna(0).to_numpy() > 0.5


def notified(T, ok, st, lead, H):
    code, we = T.code, T.we
    prev = np.r_[False, st[:-1]]; prev[T.start_row] = False; sw = np.flatnonzero(st & ~prev)
    keep = _refractory(code[sw], we[sw], lead + H); run_id = np.cumsum(st & ~prev); run_id[~st] = 0
    on_kept = st & ok & np.isin(run_id, np.flatnonzero(keep) + 1)
    lo, hi = T.o - lead - H, T.o - lead
    Sc = pd.DataFrame({"c": code[ok], "w": we[ok]}).sort_values(["c", "w"]); obs = ~np.isnan(first_in(Sc, T.c, lo, hi))
    A = pd.DataFrame({"c": code[on_kept], "w": we[on_kept]}).sort_values(["c", "w"]); fa = first_in(A, T.c, lo, hi)
    det = ~np.isnan(fa) & obs; lt = (T.o[det] - fa[det]) / 60
    return det.sum() / obs.sum() * 100, (float(np.median(lt)) if det.any() else np.nan), int(obs.sum())


def match(T, ok, ps, lead, H, k, m):
    """Highest threshold with notification sensitivity >= TARGET (bisection; sensitivity falls as the threshold rises)."""
    lo, hi = 0.0, 1.0
    for _ in range(16):
        mid = (lo + hi) / 2; s, _, _ = notified(T, ok, state_km(T.code, T.start_row, ok, ps, mid, k, m), lead, H)
        lo, hi = (mid, hi) if s >= TARGET else (lo, mid)
    return lo


def measure(T, ok, ps, uid, thr, lead, H, k, m):
    st = state_km(T.code, T.start_row, ok, ps, thr, k, m); s, med, n = notified(T, ok, st, lead, H); e = evaluate(T, ok, st, lead, H)
    sh = shifted_patient(uid, ok, ps); c, _, _ = notified(T, ok, state_km(T.code, T.start_row, ok, sh, thr, k, m), lead, H)
    return dict(threshold=thr, episodes=n, notified_sens=s, chance=c, gap=s - c, median_lead=med, fa_h=e["fa_h_reach"], time_in_warning=e["time_in_warning"])


# ---- training out-of-fold scores (exactly as threshold_2x2_unified.py / 03b), saved for reuse ----
exec(u[u.index("# ---- training out-of-fold scores"):u.index("# ---- holdout ----")])
pd.DataFrame({"tl": tr.tl.values, "UID": tr.UID.astype(str).values, "win_end_sec": tr.win_end_sec.values, "tte_end": tr.tte_end.values,
              "next_onset": tr.next_onset.values, **{f"oof_{v[3]}": OOF[mm] for mm, v in MODELS.items()}}).to_parquet(os.path.join(OUTD, "training_oof_scores.parquet"))
log("training out-of-fold scores rebuilt and saved")
ROWS = []

# ---- 1) selection on training ----
CHOICE = {}
for mm, (lbl, lead, H, s) in MODELS.items():
    okr = ~np.isnan(OOF[mm]); best = None
    for k, m in VARIANTS:
        thr = match(Ttr, okr, OOF[mm], lead, H, k, m); r = measure(Ttr, okr, OOF[mm], utr, thr, lead, H, k, m)
        r.update(stage="training (selection)", dataset="SHDB training OOF", model=mm, k=k, m=m); ROWS.append(r)
        log(f"TRAIN | {mm} | k={k} m={m}: thr {thr:.3f}, notified sens {r['notified_sens']:.1f}% (chance {r['chance']:.1f}%), FA/h {r['fa_h']:.2f}, "
            f"TiW {r['time_in_warning']:.1f}%, median lead {r['median_lead']:.1f} min")
        if best is None or r["fa_h"] < best[0]: best = (r["fa_h"], k, m, thr)
    CHOICE[mm] = best; log(f"TRAIN | {mm} | training choice: k={best[1]} m={best[2]} (FA/h {best[0]:.2f}); DONE")
    pd.DataFrame(ROWS).to_csv(OUTF.replace(".csv", "_partial.csv"), index=False)

# ---- 2) SHDB holdout with training thresholds ----
g = pd.read_parquet(os.path.join(RUN, "scores", "SHDB_holdout.parquet")); code = pd.factorize(g.tl.values)[0]; uid = g.UID.astype(str).values
T = Timeline(code, uid, g.win_end_sec.values.astype(float), g.tte_end.values.astype(float), g.next_onset.values.astype(float))
TRTHR = {(r["model"], r["k"], r["m"]): r["threshold"] for r in ROWS}
exec(src[src.index("def state("):src.index("def shifted_patient(")])                  # reference alarm, for the check below
for mm, (lbl, lead, H, s) in MODELS.items():
    ps = g[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps); thr = np.full(len(g), HOLD[mm])
    same = (state(code, ok, ps, thr) == state_km(code, T.start_row, ok, ps, thr, 1, 1)).all()
    log(f"CHECK | {mm} | k=1 m=1 reproduces the reference alarm on the holdout: {'YES' if same else 'NO'}")
for mm, (lbl, lead, H, s) in MODELS.items():
    ps = g[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps)
    for k, m in VARIANTS:
        r = measure(T, ok, ps, uid, TRTHR[(mm, k, m)], lead, H, k, m); r.update(stage="holdout (training threshold)", dataset="SHDB holdout", model=mm, k=k, m=m,
                                                                                training_choice=(k, m) == CHOICE[mm][1:3]); ROWS.append(r)
        log(f"HOLDOUT | {mm} | k={k} m={m}{' (training choice)' if r['training_choice'] else ''}: notified sens {r['notified_sens']:.1f}% "
            f"(chance {r['chance']:.1f}%), FA/h {r['fa_h']:.2f}, TiW {r['time_in_warning']:.1f}%, median lead {r['median_lead']:.1f} min")
    log(f"HOLDOUT | {mm} | DONE")
pd.DataFrame(ROWS).to_csv(OUTF.replace(".csv", "_partial.csv"), index=False)

# ---- 3) external datasets, each variant matched to 85% notification sensitivity within the dataset ----
E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    fn = name.replace(" ", "_") + ".parquet"; p = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    f = pd.read_parquet(p); code = pd.factorize(f.tl.values)[0]; uid = f.UID.astype(str).values
    T = Timeline(code, uid, f.win_end_sec.values.astype(float), f.tte_end.values.astype(float), f.next_onset.values.astype(float))
    for mm, (lbl, lead, H, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps)
        for k, m in VARIANTS:
            thr = match(T, ok, ps, lead, H, k, m); r = measure(T, ok, ps, uid, thr, lead, H, k, m)
            r.update(stage="external (matched 85%)", dataset=name, model=mm, k=k, m=m, training_choice=(k, m) == CHOICE[mm][1:3]); ROWS.append(r)
            log(f"{name} | {mm} | k={k} m={m}: thr {thr:.3f}, notified sens {r['notified_sens']:.1f}% (chance {r['chance']:.1f}%), FA/h {r['fa_h']:.2f}, "
                f"TiW {r['time_in_warning']:.1f}%, median lead {r['median_lead']:.1f} min")
        log(f"{name} | {mm} | DONE")
    pd.DataFrame(ROWS).to_csv(OUTF.replace(".csv", "_partial.csv"), index=False); log(f"{name}: ALL MODELS DONE")
pd.DataFrame(ROWS).to_csv(OUTF, index=False); os.remove(OUTF.replace(".csv", "_partial.csv")); log(f"written {OUTF}")
