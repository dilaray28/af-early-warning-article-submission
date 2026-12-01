"""AF recurrence (Table S10): in recordings with at least one AF onset, scored hours, onsets per hour, median time
between onsets and the share of sinus-rhythm windows within 20 min before an onset.
Output: run_output/final_E2F/supplementary/af_density/af_density.csv"""
import os, sys, glob, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, first_in, BIG
sys.stdout.reconfigure(encoding="utf-8")
s2 = open(os.path.join(HERE, "ab_points_option_a.py"), encoding="utf-8").read(); exec(s2[s2.index("def episode_peaks("):s2.index("def episode80(")])
s3 = open(os.path.join(HERE, "episode_target_90.py"), encoding="utf-8").read(); exec(s3[s3.index("def lopo_q("):s3.index("rows = []")])
src = open(os.path.join(HERE, "F13_evaluate_ep85_delay60.py"), encoding="utf-8").read(); exec(src[src.index("def runlen("):src.index("def extras(")], globals())
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); BASE = os.path.join(RUN, "final_E2F", "results_ep85")
OUTD = os.path.join(RUN, "final_E2F", "supplementary", "af_density"); os.makedirs(OUTD, exist_ok=True); BAND = 0.05; M_OFF = 6
F13 = pd.read_csv(os.path.join(BASE, "delay60", "evaluation_ep85_delay60.csv")).set_index(["dataset", "model"]); HOLD = F13.loc["SHDB holdout"].threshold_median.to_dict()
ROWS = []


def run(name, f, code):
    uid = f.UID.astype(str).values; we = f.win_end_sec.values.astype(float); nx = f.next_onset.values.astype(float)
    T = Timeline(code, uid, we, f.tte_end.values.astype(float), nx)
    for m, (lead, H, s) in {"Detector 30 s": (0, 30, "det"), "Monitor 20 min": (0, 1200, "mo")}.items():
        ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps)
        if name == "SHDB holdout": thr = np.full(len(f), HOLD[m])
        else:
            pk = episode_peaks(T, ok, ps, lead, H); ob = np.isfinite(pk)
            th = lopo_q(T.ou[ob], pk[ob], np.unique(uid), 0.85); thr = pd.Series(uid).map(th).to_numpy(dtype=float)
        st = alarm(T, ok, ps, thr, M_OFF)
        lo, hi = T.o - lead - H, T.o - lead
        Sc = pd.DataFrame({"c": code[ok], "w": we[ok]}).sort_values(["c", "w"]); obs = ~np.isnan(first_in(Sc, T.c, lo, hi))
        recs = np.unique(T.c[obs]); inrec = np.isin(code, recs) & ok
        hours = inrec.sum() * 10 / 3600; n_on = int(obs.sum())
        # gaps between consecutive onsets, in scored minutes: count scored windows between onset k and k+1 within a recording
        oc, oo = T.c[obs], T.o[obs]; order = np.lexsort((oo, oc)); oc, oo = oc[order], oo[order]
        gaps = []
        for c in recs:
            o = oo[oc == c]
            if len(o) < 2: continue
            w = np.sort(we[(code == c) & ok])
            for a, b in zip(o[:-1], o[1:]): gaps.append(((w > a) & (w <= b)).sum() * 10 / 60)
        tte = nx - we; pos20 = inrec & (tte > 0) & (tte <= 1200)
        r = dict(dataset=name, model=m, recordings_with_onsets=len(recs), onsets=n_on, scored_hours_in_those=round(hours, 1),
                 onsets_per_scored_hour=round(n_on / hours, 2), median_gap_between_onsets_min=round(float(np.median(gaps)), 1) if gaps else np.nan,
                 share_gap_le_20min=round(float(np.mean(np.array(gaps) <= 20)) * 100, 0) if gaps else np.nan,
                 share_windows_within_20min_before_onset=round(pos20.sum() / inrec.sum() * 100, 1),
                 time_in_warning_in_those_recordings=round(st[inrec].mean() * 100, 1), time_in_warning_whole_dataset=round(st[ok].mean() * 100, 1),
                 share_of_scored_time_in_those_recordings=round(inrec.sum() / ok.sum() * 100, 1))
        ROWS.append(r); print(r, flush=True)


E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    fn = name.replace(" ", "_") + ".parquet"; p = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    f = pd.read_parquet(p); run(name, f, pd.factorize(f.tl.values)[0])
SRC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")
cols = ["UID", "tl", "seg", "group", "win_end_sec", "tte_end", "next_onset", "ins_det", "ins_mo"]
f = pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(glob.glob(os.path.join(SRC, "part-*.parquet")))], ignore_index=True)
for c in ("UID", "tl", "seg", "group"): f[c] = f[c].astype("category")
f = f.sort_values(["tl", "win_end_sec"]).reset_index(drop=True); run("Icentia11k", f, f.tl.cat.codes.values.astype(np.int64))
pd.DataFrame(ROWS).to_csv(os.path.join(OUTD, "af_density.csv"), index=False); print("written")
