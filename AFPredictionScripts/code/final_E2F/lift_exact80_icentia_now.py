"""Icentia11k part of lift_exact80.py (same function and columns).
Output: run_output/final_E2F/paper/lift_exact80_icentia.csv"""
import os, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
RUN = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "run_output"))
OUT = os.path.join(RUN, "final_E2F", "paper", "lift_exact80_icentia.csv"); assert not os.path.exists(OUT)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lift_exact80.py"), encoding="utf-8").read()
exec(src[src.index("def lifts("):src.index("rows = []")])
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", "mo")}
SRC = os.path.join(RUN, "experiments", "min30", "icentia_pipeline", "icentia", "scores")
cols = [c for c, _ in MODELS.values()] + [f"ins_{s}" for _, s in MODELS.values()]
f = pd.concat([pd.read_parquet(q, columns=cols) for q in sorted(glob.glob(os.path.join(SRC, "part-*.parquet")))], ignore_index=True)
rows = []
for m, (lbl, s) in MODELS.items():
    ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps); y = f[lbl].values[ok].astype(int); p = ps[ok]
    li, ls = lifts(y, p); rows.append(dict(dataset="Icentia11k", model=m, lift_exact80_interp=li, lift_exact80_step=ls, roc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False); print("written", OUT)
