"""Score-trend function (least-squares slope over recent windows) used by confirm_offdelay_ep85.py. Run on its own,
it evaluates an alarm that may switch on only when the score is rising."""
import os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, first_in, BIG
from metrics import _refractory
sys.stdout.reconfigure(encoding="utf-8")
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); OUTD = os.path.join(RUN, "final_E2F", "supplementary", "persistence")
OUTF = os.path.join(OUTD, "trend_gate_ep85.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
BAND = 0.05; TARGET = 85.0; t0 = time.time(); LOG = os.path.join(OUTD, "trend_gate.log")
src = open(os.path.join(HERE, "threshold_sweep_option_a.py"), encoding="utf-8").read(); exec(src[src.index("def shifted_patient("):src.index("def run(")])
p = open(os.path.join(HERE, "persistence_ep85.py"), encoding="utf-8").read(); exec(p[p.index("\ndef log("):p.index("\n# ---- training out-of-fold")])
MODELS = {"Detector 30 s": (0, 30, "det", 3), "Short-Term 5 min": (0, 300, "st", 30), "Clinical 10 min": (0, 600, "cl", 60),
          "Early Warning 2-12 min": (120, 600, "ew", 72), "Monitor 20 min": (0, 1200, "mo", 120)}


def slope(code, ps, L):
    y = pd.Series(ps).groupby(code).ffill().to_numpy(); x = np.arange(len(y), dtype=float); grp = pd.Series(code)
    r = lambda v: pd.Series(v).groupby(code).rolling(L, min_periods=L).sum().reset_index(level=0, drop=True).sort_index().to_numpy()
    sy, sxy, sx, sxx = r(y), r(x * y), r(x), r(x * x)
    with np.errstate(invalid="ignore", divide="ignore"): return (L * sxy - sx * sy) / (L * sxx - sx * sx)


def gated(ps, sl):
    """Scores with the gate applied to switching ON: windows that are not rising cannot switch the alarm on; they can keep it
    on (score stays as is for the OFF rule). Implemented by two arrays: on-score (masked) and off-score (unchanged)."""
    return np.where(sl > 0, ps, -np.inf)


def state_gate(code, start, ok, ps, thr, m, sl):
    with np.errstate(invalid="ignore"):
        above = ok & (ps >= thr) & ((sl > 0) if sl is not None else True); below = ~ok | (ps < thr - BAND)
    on = above; off = runlen(below, start) >= m
    ev = np.full(len(ps), np.nan); ev[on] = 1.0; ev[off & ~on] = 0.0
    return pd.Series(ev).groupby(code).ffill().fillna(0).to_numpy() > 0.5


def run_one(T, ok, ps, uid, lead, H, m, sl, thr=None):
    st_f = lambda q, t: state_gate(T.code, T.start_row, ok, q, t, m, sl)
    if thr is None:
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = (lo + hi) / 2; s, _, _ = notified(T, ok, st_f(ps, mid), lead, H); lo, hi = (mid, hi) if s >= TARGET else (lo, mid)
        thr = lo
    st = st_f(ps, thr); s, med, n = notified(T, ok, st, lead, H); e = evaluate(T, ok, st, lead, H)
    sh = shifted_patient(uid, ok, ps); slh = None if sl is None else slope(T.code, sh, LCUR)
    c, _, _ = notified(T, ok, state_gate(T.code, T.start_row, ok, sh, thr, m, slh), lead, H)
    return dict(threshold=thr, notified_sens=s, chance=c, gap=s - c, median_lead=med, fa_h=e["fa_h_reach"], time_in_warning=e["time_in_warning"])


o = pd.read_parquet(os.path.join(OUTD, "training_oof_scores.parquet")); ctr = pd.factorize(o.tl.values)[0]; utr = o.UID.values
Ttr = Timeline(ctr, utr, o.win_end_sec.values.astype(float), o.tte_end.values.astype(float), o.next_onset.values.astype(float))
g = pd.read_parquet(os.path.join(RUN, "scores", "SHDB_holdout.parquet")); code = pd.factorize(g.tl.values)[0]; uid = g.UID.astype(str).values
T = Timeline(code, uid, g.win_end_sec.values.astype(float), g.tte_end.values.astype(float), g.next_onset.values.astype(float))
ROWS = []
for mm, (lead, H, s, mh) in MODELS.items():
    ptr = o[f"oof_{s}"].values.astype(float); okr = ~np.isnan(ptr); ph = g[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ph)
    for m in (1, mh):
        for L in (0, 6, 12, 30):
            LCUR = L; sltr = None if L == 0 else slope(Ttr.code, ptr, L); slh = None if L == 0 else slope(T.code, ph, L)
            a = run_one(Ttr, okr, ptr, utr, lead, H, m, sltr); b = run_one(T, ok, ph, uid, lead, H, m, slh, thr=a["threshold"])
            ROWS.append(dict(model=mm, off_delay_windows=m, trend_window_min=L / 6, **{f"train_{k}": v for k, v in a.items()}, **{f"holdout_{k}": v for k, v in b.items() if k != "threshold"}))
            log(f"{mm} | off-delay {m*10} s | trend {'none' if L == 0 else f'{L/6:.0f} min'}: thr {a['threshold']:.3f} | TRAIN FA/h {a['fa_h']:.2f} TiW {a['time_in_warning']:.1f}% | "
                f"HOLDOUT sens {b['notified_sens']:.1f}% (chance {b['chance']:.1f}%) FA/h {b['fa_h']:.2f} TiW {b['time_in_warning']:.1f}% lead {b['median_lead']:.1f}")
    log(f"{mm} | DONE")
pd.DataFrame(ROWS).to_csv(OUTF, index=False); log(f"written {OUTF}")
