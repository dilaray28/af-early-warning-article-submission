"""Lift at exactly 80% window recall (Figure 2, Table S4), read from each dataset's precision-recall curve by
linear interpolation at the target recall (as Do et al., J Med Internet Res 2026;28:e72083); lift = precision / share
of positive windows. Also reports the step version (highest threshold reaching >= 80% recall).
Output: run_output/final_E2F/paper/lift_exact80.csv"""
import os, glob, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
HERE = os.path.dirname(os.path.abspath(__file__)); RUN = os.path.abspath(os.path.join(HERE, "..", "..", "run_output"))
OUTF = os.path.join(RUN, "final_E2F", "paper", "lift_exact80.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
PN = pd.read_csv(os.path.join(RUN, "final_E2F", "paper", "paper_numbers.csv"))
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", "mo")}


def lifts(y, p, r=0.80):
    prec, rec, th = precision_recall_curve(y, p); prev = y.mean()
    o = np.argsort(rec); rr, pp = rec[o], prec[o]            # recall ascending (keep last point per recall)
    interp = float(np.interp(r, rr, pp))
    i = np.where(rec[:-1] >= r)[0]; t = th[i[np.argmax(th[i])]]; step = y[p >= t].mean()
    return interp / prev, step / prev


rows = []


def do(name, f):
    for m, (lbl, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps); y = f[lbl].values[ok].astype(int); p = ps[ok]
        li, ls = lifts(y, p); roc, ap = roc_auc_score(y, p), average_precision_score(y, p)
        ref = PN[(PN.dataset == name) & (PN.model == m)]
        chk = (abs(ref.roc.iloc[0] - roc) < 1e-6 and abs(ref.pr_auc.iloc[0] - ap) < 1e-6) if len(ref) else None
        rows.append(dict(dataset=name, model=m, lift_exact80_interp=li, lift_exact80_step=ls, roc=roc, pr_auc=ap,
                         lift_old_operating=float(ref.lift.iloc[0]) if len(ref) else np.nan, matches_paper_numbers=chk))
        print(f"{name} | {m}: lift@80 interp {li:.2f} step {ls:.2f} (old {rows[-1]['lift_old_operating']:.2f}); ROC/PR match paper_numbers.csv: {chk}", flush=True)


E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    fn = name.replace(" ", "_") + ".parquet"; p = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    do(name, pd.read_parquet(p, columns=[c for c, _ in MODELS.values()] + [f"ins_{s}" for _, s in MODELS.values()]))
pd.DataFrame(rows).to_csv(OUTF.replace(".csv", "_partial.csv"), index=False)
SRC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")
cols = [c for c, _ in MODELS.values()] + [f"ins_{s}" for _, s in MODELS.values()]
do("Icentia11k", pd.concat([pd.read_parquet(q, columns=cols) for q in sorted(glob.glob(os.path.join(SRC, "part-*.parquet")))], ignore_index=True))
pd.DataFrame(rows).to_csv(OUTF, index=False); os.remove(OUTF.replace(".csv", "_partial.csv")); print("written", OUTF)
