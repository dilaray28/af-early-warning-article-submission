"""W1: ROC curves and precision-recall curves of the five modes on the SHDB-AF holdout and the seven external datasets
(window level), computed from the final score files, saved for W2 and drawn in a wide layout.
Top row: ROC curves. Bottom row: precision-recall curves with precision shown as lift (precision divided by the
dataset's share of pre-AF windows), so that datasets with different shares can be compared; the value at 80% recall is
the lift of Figure 2 / Table S4. Check: ROC-AUC and PR-AUC recomputed here must equal the values of the article
(run_output/corrected_datasets/final_tables_v2/paper_numbers.csv).
Usage: W1_roc_pr_curves.py [output folder name] [folder of an earlier run, to redraw without recomputing]
(default run_output/curves; not overwritten)."""
import os, sys, glob, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__)); RUN = os.path.abspath(os.path.join(HERE, "..", "..", "run_output")); sys.stdout.reconfigure(encoding="utf-8")
OUTD = os.path.join(RUN, sys.argv[1] if len(sys.argv) > 1 else "curves"); assert not os.path.exists(OUTD), "exists - not overwriting"; os.makedirs(OUTD); t0 = time.time()
M30 = os.path.join(RUN, "experiments", "min30")
FILES = {"SHDB holdout": [os.path.join(RUN, "scores", "SHDB_holdout.parquet")], "LTAFDB": [os.path.join(M30, "pipeline", "scores", "LTAFDB.parquet")],
         "MIT-BIH": [os.path.join(M30, "pipeline", "scores", "MIT-BIH.parquet")],
         "CPSC2021": [os.path.join(RUN, "cpsc2021_af_only", "without_flutter_patients", "scores", "CPSC2021-AF-74.parquet")],
         "LT-ECG": [os.path.join(RUN, "lt_all_patients", "pipeline", "scores", "LT-ECG-ALL.parquet")], "LT-PPG": [os.path.join(RUN, "lt_all_patients", "pipeline", "scores", "LT-PPG-ALL.parquet")],
         "IRIDIA-AF": [os.path.join(RUN, "scores", "IRIDIA-AF.parquet")], "Icentia11k": sorted(glob.glob(os.path.join(M30, "icentia_pipeline", "icentia", "scores", "part-*.parquet")))}
MODES = {"Detector 30 s": ("ins_det", "label_af_lead0_within_30s", "Detector (30 s)"), "Short-Term 5 min": ("ins_st", "label_af_lead0_within_300s", "Short-Term (5 min)"),
         "Clinical 10 min": ("ins_cl", "label_af_lead0_within_600s", "Clinical (10 min)"), "Early Warning 2-12 min": ("ins_ew", "label_af_lead120_within_600s", "Early Warning (2–12 min)"),
         "Monitor 20 min": ("ins_mo", "label_af_lead0_within_1200s", "Monitor (20 min)")}
COL = {"SHDB holdout": "#000000", "LTAFDB": "#257de0", "MIT-BIH": "#f47230", "CPSC2021": "#00b894", "LT-ECG": "#f2a600", "LT-PPG": "#ee7fac", "IRIDIA-AF": "#008a17", "Icentia11k": "#6a4ce2"}
NAME = {"SHDB holdout": "SHDB-AF holdout"}
REF = pd.read_csv(os.path.join(RUN, "corrected_datasets", "final_tables_v2", "paper_numbers.csv")).set_index(["dataset", "model"])
FG = np.r_[np.logspace(-4, -2, 60), np.linspace(0.0101, 1, 300)]; RG = np.linspace(0.02, 1, 197); C, rows = {}, []
REUSE = os.path.join(RUN, sys.argv[2]) if len(sys.argv) > 2 else None            # optional: redraw from the curves saved by an earlier run of this script
for ds, paths in ([] if REUSE else FILES.items()):
    assert paths and all(os.path.exists(p) for p in paths), ds
    for m, (s, lab, _) in MODES.items():
        d = pd.concat([pd.read_parquet(p, columns=[s, lab]) for p in paths], ignore_index=True); p_ = d[s].to_numpy(dtype=float); ok = ~np.isnan(p_); y = d[lab].to_numpy()[ok].astype(np.int8); p_ = p_[ok]; del d
        fpr, tpr, _ = roc_curve(y, p_); prec, rec, _ = precision_recall_curve(y, p_); o = np.argsort(rec, kind="stable"); share = y.mean()
        roc, ap = roc_auc_score(y, p_), average_precision_score(y, p_); r = REF.loc[(ds, m)]; ok_ = abs(roc - r.roc) < 5e-4 and abs(ap - r.pr_auc) < 5e-4
        C[(ds, m)] = (np.interp(FG, fpr, tpr), np.interp(RG, rec[o], prec[o]) / share)
        rows.append(dict(dataset=ds, model=m, windows=len(y), share_pct=100 * share, roc=roc, roc_paper=r.roc, pr_auc=ap, pr_auc_paper=r.pr_auc, matches_paper=ok_, lift_at_80=float(np.interp(0.80, rec[o], prec[o]) / share)))
        print(f"[{time.time()-t0:.0f}s] {ds} | {m}: ROC {roc:.3f} (paper {r.roc:.3f}), PR-AUC {ap:.3f} (paper {r.pr_auc:.3f}) {'OK' if ok_ else 'DIFFERENT'}", flush=True)
if REUSE:
    Z = np.load(os.path.join(REUSE, "curves.npz")); C = {(ds, m): (Z[f"{ds}|{m}|roc"], Z[f"{ds}|{m}|pr"]) for ds in FILES for m in MODES}
    rows = pd.read_csv(os.path.join(REUSE, "curve_check.csv")).to_dict("records")
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUTD, "curve_check.csv"), index=False); assert R.matches_paper.all(), "values differ from the paper"
np.savez_compressed(os.path.join(OUTD, "curves.npz"), FG=FG, RG=RG, **{f"{ds}|{m}|roc": v[0] for (ds, m), v in C.items()}, **{f"{ds}|{m}|pr": v[1] for (ds, m), v in C.items()})   # the plotted points

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7})
fig, ax = plt.subplots(2, 5, figsize=(7.0, 4.25), dpi=300); order = [d for d in FILES if d != "SHDB holdout"] + ["SHDB holdout"]
for j, (m, (_, _, title)) in enumerate(MODES.items()):
    a, b = ax[0, j], ax[1, j]; a.plot([0, 1], [0, 1], color="#000000", lw=0.6, ls=(0, (3, 3)), zorder=1); b.axhline(1, color="#000000", lw=0.6, ls=(0, (3, 3)), zorder=1); b.axvline(0.8, color="#000000", lw=0.5, ls=(0, (1, 2)), zorder=1)
    for ds in order:
        k = dict(color=COL[ds], lw=1.5 if ds == "SHDB holdout" else 1.0, zorder=4 if ds == "SHDB holdout" else 3, solid_joinstyle="round"); a.plot(FG, C[(ds, m)][0], **k); b.plot(RG, C[(ds, m)][1], **k)
    a.set_title(title, fontsize=8, pad=3); b.set_title(title, fontsize=8, pad=3); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([0, 0.5, 1]); a.set_yticks([0, 0.5, 1]); a.set_xticklabels(["0", "0.5", "1"]); a.set_aspect("equal")
    b.set_yscale("log"); b.set_xlim(0, 1); b.set_ylim(0.7, 300); b.set_xticks([0, 0.5, 0.8, 1]); b.set_xticklabels(["0", "0.5", "0.8", "1"]); b.set_yticks([1, 10, 100]); b.set_yticklabels(["1", "10", "100"]); b.minorticks_off()
    a.set_xlabel("False-positive rate", fontsize=8, labelpad=1); b.set_xlabel("Recall", fontsize=8, labelpad=1)
    for q in (a, b):
        q.tick_params(labelsize=8, length=2.5, pad=2)
        for sname in ("top", "right"): q.spines[sname].set_visible(False)
        if j: q.set_yticklabels([])
ax[0, 0].set_yticklabels(["0", "0.5", "1"]); ax[0, 0].set_ylabel("True-positive rate", fontsize=8); ax[1, 0].set_ylabel("Lift (precision ÷ share\nof pre-AF windows)", fontsize=8)
fig.legend(handles=[Line2D([0], [0], color=COL[d], lw=1.8 if d == "SHDB holdout" else 1.3, label=NAME.get(d, d)) for d in FILES], loc="lower center", ncol=8, frameon=False, fontsize=8, handlelength=1.3, columnspacing=1.0, handletextpad=0.4, bbox_to_anchor=(0.5, -0.005))
fig.subplots_adjust(left=0.085, right=0.995, top=0.885, bottom=0.155, wspace=0.12, hspace=0.80)
# the two halves: a heading above each row and a rule between them
y_top = ax[0, 0].get_position().y1 + 0.062; y_bot = ax[1, 0].get_position().y1 + 0.062; y_rule = y_bot + 0.035
fig.text(0.008, y_top, "ROC curves", fontsize=9, fontweight="bold", ha="left", va="center")
fig.text(0.008, y_bot, "Precision–recall curves", fontsize=9, fontweight="bold", ha="left", va="center")
fig.add_artist(Line2D([0.008, 0.995], [y_rule, y_rule], color="#000000", lw=0.7, transform=fig.transFigure))
fig.savefig(os.path.join(OUTD, "roc_pr_curves_wide.png"), dpi=300, facecolor="white"); print(f"saved {OUTD} [{time.time()-t0:.0f}s]")
