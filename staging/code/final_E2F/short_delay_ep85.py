"""Turn-off delay (Table S4): the alert switches off only after the score has been below threshold - 0.05 for m
consecutive windows, m = 1, 3, 6, 12 (10 s, 30 s, 60 s, 2 min). Thresholds at 85% episode sensitivity: SHDB-AF holdout
from the training out-of-fold scores; external datasets within each dataset. All datasets except Icentia11k.
Output: run_output/final_E2F/supplementary/confirm_offdelay/short_delay_ep85.csv"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, first_in, BIG
from metrics import _refractory
sys.stdout.reconfigure(encoding="utf-8")
c = open(os.path.join(HERE, "confirm_offdelay_ep85.py"), encoding="utf-8").read()
c = c.replace('OUTF = os.path.join(OUTD, "confirm_offdelay_ep85.csv")', 'OUTF = os.path.join(OUTD, "short_delay_ep85.csv")').replace('"progress.log"', '"short_delay.log"')
exec(c[c.index("import os, sys, glob, time"):c.index("VERS = [")])
o = pd.read_parquet(os.path.join(PERS, "training_oof_scores.parquet")); ctr = pd.factorize(o.tl.values)[0]; utr = o.UID.values
Ttr = Timeline(ctr, utr, o.win_end_sec.values.astype(float), o.tte_end.values.astype(float), o.next_onset.values.astype(float))
ROWS = []; E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "IRIDIA-AF", "LT-ECG", "LT-PPG", "CPSC2021"):
    fn = name.replace(" ", "_") + ".parquet"; pth = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    f = pd.read_parquet(pth); code = pd.factorize(f.tl.values)[0]; uid = f.UID.astype(str).values
    T = Timeline(code, uid, f.win_end_sec.values.astype(float), f.tte_end.values.astype(float), f.next_onset.values.astype(float))
    for mm, (lead, H, s, _) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps)
        for m in (1, 3, 6, 12):
            if name == "SHDB holdout":
                ptr = o[f"oof_{s}"].values.astype(float); thr = match(Ttr, ~np.isnan(ptr), ptr, lead, H, "fixed delay", m, None, False)
            else: thr = match(T, ok, ps, lead, H, "fixed delay", m, None, False)
            r = measure(T, ok, ps, uid, thr, lead, H, "fixed delay", m, None, False); r.update(dataset=name, model=mm, off_delay_s=m * 10); ROWS.append(r)
            log(f"{name} | {mm} | off after {m*10} s low: thr {thr:.3f}, sens {r['sens']:.1f}% (chance {r['chance']:.1f}%, gap {r['gap']:+.1f}), FA/h {r['fa_h']:.2f}, "
                f"TiW {r['time_in_warning']:.1f}%, lead {r['median_lead']:.1f}")
pd.DataFrame(ROWS).to_csv(OUTF, index=False); log(f"written {OUTF}")
