"""Leave-one-patient-out threshold function (lopo_q) used by the final evaluation scripts: each patient's threshold
reaches a target share of the other patients' episode peaks. Run on its own, it evaluates a 90% target."""
import os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, first_in, BIG
from metrics import _refractory
sys.stdout.reconfigure(encoding="utf-8")
src = open(os.path.join(HERE, "threshold_sweep_option_a.py"), encoding="utf-8").read()
exec(src[src.index("def state("):src.index("def run(")]); BAND = 0.05
src2 = open(os.path.join(HERE, "ab_points_option_a.py"), encoding="utf-8").read()
exec(src2[src2.index("def episode_peaks("):src2.index("def episode80(")])
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); OUTD = os.path.join(RUN, "final_E2F", "supplementary", "episode_target_90")
OUTF = os.path.join(OUTD, "episode_target_90.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"; os.makedirs(OUTD, exist_ok=True)
MODELS = {"Detector 30 s": (0, 30, "det"), "Short-Term 5 min": (0, 300, "st"), "Clinical 10 min": (0, 600, "cl"),
          "Early Warning 2-12 min": (120, 600, "ew"), "Monitor 20 min": (0, 1200, "mo")}
TARGET = 0.90


def lopo_q(U, P, pts, target):
    """Per patient: highest threshold reached by >= target of the OTHER patients' episode peaks (lopo80 logic)."""
    o = np.argsort(P); pv, pu = P[o], U[o]; N = len(pv); th = {}
    for u in pts:
        own = np.flatnonzero(pu == u); k = int(np.floor((1 - target) * (N - len(own))))
        if not len(own): th[u] = pv[k]; continue
        lo, hi = k, N - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if mid - np.searchsorted(own, mid, side="right") + 1 >= k + 1: hi = mid
            else: lo = mid + 1
        th[u] = pv[lo]
    return th


rows = []; E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    fn = name.replace(" ", "_") + ".parquet"; p = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    f = pd.read_parquet(p); code = pd.factorize(f.tl.values)[0]; uid = f.UID.astype(str).values
    T = Timeline(code, uid, f.win_end_sec.values.astype(float), f.tte_end.values.astype(float), f.next_onset.values.astype(float))
    for m, (lead, H, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps); sh = shifted_patient(uid, ok, ps)
        pk = episode_peaks(T, ok, ps, lead, H); obs = np.isfinite(pk)
        th = lopo_q(T.ou[obs], pk[obs], np.unique(uid), TARGET); thr = pd.Series(uid).map(th).to_numpy(dtype=float)
        r = dict(dataset=name, model=m, target=TARGET, thr_median=float(np.nanmedian(thr))); r.update(evaluate(T, ok, state(code, ok, ps, thr), lead, H))
        c = evaluate(T, ok, state(code, ok, sh, thr), lead, H)
        r.update(chance_sens=c["episode_sens"], gap=r["episode_sens"] - c["episode_sens"]); rows.append(r)
        print(f"{name} | {m}: thr {r['thr_median']:.3f}, sens {r['episode_sens']:.1f}% (per-pt {r['episode_sens_per_patient']:.1f}%) vs chance {r['chance_sens']:.1f}%, "
              f"TiW {r['time_in_warning']:.1f}%, FA/h {r['fa_h_reach']:.2f}", flush=True)
pd.DataFrame(rows).to_csv(OUTF, index=False); print("written", OUTF)
