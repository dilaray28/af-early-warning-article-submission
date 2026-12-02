"""W2: Figure S1 - the ROC and precision-recall curves of W1 in a tall layout for a portrait page: ROC curves in a 2 x 3
block on top, precision-recall curves (precision shown as lift) in a 2 x 3 block below; the sixth cell of the upper
block holds the legend. Drawn from the curves saved by W1 (run_output/<W1 folder>/curves.npz); nothing is recomputed.
Usage: W2_roc_pr_curves_tall.py [output folder name] [W1 folder]  (defaults curves_tall, curves; not overwritten)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__)); RUN = os.path.abspath(os.path.join(HERE, "..", "..", "run_output")); sys.stdout.reconfigure(encoding="utf-8")
OUTD = os.path.join(RUN, sys.argv[1] if len(sys.argv) > 1 else "curves_tall"); assert not os.path.exists(OUTD), "exists - not overwriting"; os.makedirs(OUTD)
Z = np.load(os.path.join(RUN, sys.argv[2] if len(sys.argv) > 2 else "curves", "curves.npz")); FG, RG = Z["FG"], Z["RG"]
MODES = {"Detector 30 s": "Detector (30 s)", "Short-Term 5 min": "Short-Term (5 min)", "Clinical 10 min": "Clinical (10 min)", "Early Warning 2-12 min": "Early Warning (2–12 min)", "Monitor 20 min": "Monitor (20 min)"}
COL = {"SHDB holdout": "#000000", "LTAFDB": "#257de0", "MIT-BIH": "#f47230", "CPSC2021": "#00b894", "LT-ECG": "#f2a600", "LT-PPG": "#ee7fac", "IRIDIA-AF": "#008a17", "Icentia11k": "#6a4ce2"}
NAME = {"SHDB holdout": "SHDB-AF holdout"}; order = [d for d in COL if d != "SHDB holdout"] + ["SHDB holdout"]
plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8})
fig = plt.figure(figsize=(7.0, 8.7), dpi=300)
L, R, WS = 0.085, 0.99, 0.055; pw = (R - L - 2 * WS) / 3                        # three columns
ph = 0.148; Y = [0.795, 0.560, 0.283, 0.048]                                    # bottoms of the four panel rows
pos = lambda r, c: [L + c * (pw + WS), Y[r], pw, ph]
for blk, key in ((0, "roc"), (1, "pr")):
    for j, (m, title) in enumerate(MODES.items()):
        r, c = 2 * blk + j // 3, j % 3; a = fig.add_axes(pos(r, c)); a.set_title(title, fontsize=8.5, pad=4)
        if key == "roc": a.plot([0, 1], [0, 1], color="#000000", lw=0.7, ls=(0, (3, 3)), zorder=1)
        else: a.axhline(1, color="#000000", lw=0.7, ls=(0, (3, 3)), zorder=1); a.axvline(0.8, color="#000000", lw=0.6, ls=(0, (1, 2)), zorder=1)
        for ds in order: a.plot(FG if key == "roc" else RG, Z[f"{ds}|{m}|{key}"], color=COL[ds], lw=2.0 if ds == "SHDB holdout" else 1.3, zorder=4 if ds == "SHDB holdout" else 3, solid_joinstyle="round")
        if key == "roc":
            a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([0, 0.25, 0.5, 0.75, 1]); a.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"]); a.set_yticks([0, 0.25, 0.5, 0.75, 1]); a.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"] if c == 0 else [])
            a.set_xlabel("False-positive rate", labelpad=2)
            if c == 0: a.set_ylabel("True-positive rate")
        else:
            a.set_yscale("log"); a.set_xlim(0, 1); a.set_ylim(0.7, 300); a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1]); a.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"]); a.set_yticks([1, 10, 100]); a.set_yticklabels(["1", "10", "100"] if c == 0 else []); a.minorticks_off()
            a.set_xlabel("Recall", labelpad=2)
            if c == 0: a.set_ylabel("Lift (precision ÷ share\nof pre-AF windows)")
        a.tick_params(labelsize=8.5, length=3, pad=2)
        for s in ("top", "right"): a.spines[s].set_visible(False)
lg = fig.add_axes(pos(1, 2)); lg.axis("off")
lg.legend(handles=[Line2D([0], [0], color=COL[d], lw=2.2 if d == "SHDB holdout" else 1.6, label=NAME.get(d, d)) for d in COL], loc="center", frameon=False, fontsize=8.5, handlelength=1.8, labelspacing=0.45)
nt = fig.add_axes(pos(3, 2)); nt.axis("off")
nt.text(0.5, 0.5, "Dashed line: random ranking\nDotted line: 80% recall", fontsize=8.5, ha="center", va="center", linespacing=1.6)
fig.text(0.008, Y[0] + ph + 0.045, "ROC curves", fontsize=9, fontweight="bold", ha="left", va="center")
fig.text(0.008, Y[2] + ph + 0.045, "Precision–recall curves", fontsize=9, fontweight="bold", ha="left", va="center")
yr = Y[2] + ph + 0.068; fig.add_artist(Line2D([0.008, 0.992], [yr, yr], color="#000000", lw=0.8, transform=fig.transFigure))
fig.savefig(os.path.join(OUTD, "Figure_S1_roc_pr_curves.png"), dpi=300, facecolor="white"); print("saved", OUTD)
