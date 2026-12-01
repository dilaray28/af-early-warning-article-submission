"""Prevalence-matched lift (Table S8). Lift at 80% window recall depends on the share of positive windows pi:
precision = r*pi / (r*pi + FPR*(1-pi)), where FPR at recall r = 0.80 does not depend on pi. Each external dataset's lift
is recomputed at the SHDB-AF holdout's share for the same mode: lift_matched = r / (r*pi_h + FPR*(1-pi_h)).
FPR at 80% recall by linear interpolation on the ROC curve; the same formula at the dataset's own share must reproduce
lift_exact80.csv.
Output: run_output/final_E2F/supplementary/prevalence_matched_lift/prevalence_matched_lift.csv"""
import os, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve
HERE = os.path.dirname(os.path.abspath(__file__)); RUN = os.path.abspath(os.path.join(HERE, "..", "..", "run_output"))
OUTD = os.path.join(RUN, "final_E2F", "supplementary", "prevalence_matched_lift"); os.makedirs(OUTD, exist_ok=True)
OUTF = os.path.join(OUTD, "prevalence_matched_lift.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
P = os.path.join(RUN, "final_E2F", "paper")
LX = pd.concat([pd.read_csv(os.path.join(P, f)) for f in ("lift_exact80.csv", "lift_exact80_icentia.csv") if os.path.exists(os.path.join(P, f))])
LX = LX.drop_duplicates(["dataset", "model"]).set_index(["dataset", "model"]).lift_exact80_interp
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", "mo")}
COLS = [c for c, _ in MODELS.values()] + [f"ins_{s}" for _, s in MODELS.values()]
R = 0.80; PREV_H = {}; rows = []


def fpr_at(y, p):
    fpr, tpr, _ = roc_curve(y, p); return float(np.interp(R, tpr, fpr))


def do(name, f):
    for m, (lbl, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps); y = f[lbl].values[ok].astype(int); p = ps[ok]
        pi = y.mean(); fp = fpr_at(y, p)
        if name == "SHDB holdout": PREV_H[m] = pi
        ph = PREV_H[m]
        own = R / (R * pi + fp * (1 - pi)); matched = R / (R * ph + fp * (1 - ph))
        rows.append(dict(dataset=name, model=m, share_pre_af_pct=pi * 100, holdout_share_pct=ph * 100, fpr_at_80=fp,
                         lift_exact80=LX.get((name, m), np.nan), lift_own_formula=own, lift_at_holdout_share=matched,
                         max_possible_lift_own=1 / pi))
        r = rows[-1]; print(f"{name} | {m}: share {pi*100:.2f}% (holdout {ph*100:.2f}%), FPR@80 {fp:.3f}, lift exact80 "
                            f"{r['lift_exact80']:.2f} / formula {own:.2f} -> at holdout share {matched:.2f}", flush=True)


E = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")
for name in ("SHDB holdout", "LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF"):
    fn = name.replace(" ", "_") + ".parquet"; q = os.path.join(E, fn) if os.path.exists(os.path.join(E, fn)) else os.path.join(RUN, "scores", fn)
    do(name, pd.read_parquet(q, columns=COLS))
pd.DataFrame(rows).to_csv(OUTF.replace(".csv", "_partial.csv"), index=False)
SRC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")
do("Icentia11k", pd.concat([pd.read_parquet(q, columns=COLS) for q in sorted(glob.glob(os.path.join(SRC, "part-*.parquet")))], ignore_index=True))
pd.DataFrame(rows).to_csv(OUTF, index=False); os.remove(OUTF.replace(".csv", "_partial.csv")); print("written", OUTF)
