"""Figure 4: standardized elastic-net coefficients of the 6 features with the largest mean absolute coefficient
across the five modes (values from paper/coefficients.csv). 3.3 x 1.7 in, 300 dpi, 8-pt text.
Outputs: paper/print/Yilmaz_fig04.png (+ _large), fig04_coeff_values.csv"""
import os, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); PAP = os.path.abspath(os.path.join(HERE, "..", "..", "run_output", "final_E2F", "paper"))
OUT = os.path.join(PAP, "print"); FS = 8
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": FS, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS})
MOD = ["Detector 30 s", "Short-Term 5 min", "Clinical 10 min", "Early Warning 2-12 min", "Monitor 20 min"]
LBL = ["Detector (30 s)", "Short-Term (5 min)", "Clinical (10 min)", "Early Warning (2–12 min)", "Monitor (20 min)"]
CC = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]          # same five colours as the 15-feature figure
SHORT = {"haz20_max_5m": "Hazard, 5-min max", "haz_sdnn_interaction": "Hazard x SDNN", "haz20_last": "Hazard, current",
         "rr_n": "Beat count", "rr_cv_rollmin6": "RR CV, rolling min", "rr_cv_rollstd6": "RR CV, rolling SD"}
C = pd.read_csv(os.path.join(PAP, "coefficients.csv"), index_col=0)
assert np.allclose(C.mean_abs, C[MOD].abs().mean(axis=1)); C = C.sort_values("mean_abs", ascending=False).head(6)
assert list(C.index) == list(SHORT), f"top 6 differ: {list(C.index)}"
fig = plt.figure(figsize=(3.3, 1.7)); ax = fig.add_axes([0.305, 0.205, 0.675, 0.775]); n = len(C); h = 0.16
for k, m in enumerate(MOD): ax.barh(np.arange(n) + (k - 2) * h, C[m].values, height=h, color=CC[k], label=LBL[k], lw=0)
for i in range(n - 1): ax.axhline(i + 0.5, color="#e2e2e2", lw=0.4)
ax.axvline(0, color="black", lw=0.6); ax.set_yticks(np.arange(n)); ax.set_yticklabels([SHORT[f] for f in C.index], fontsize=FS)
ax.set_ylim(n - 0.5, -0.5); ax.set_xlim(-0.14, 0.70); ax.set_xticks([0, 0.2, 0.4, 0.6])
ax.set_xlabel("Standardized coefficient", fontsize=FS, labelpad=1); ax.tick_params(axis="y", length=0, pad=2); ax.tick_params(axis="x", length=2, pad=1)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.legend(loc="lower right", fontsize=FS, frameon=False, handlelength=0.9, handleheight=0.6, handletextpad=0.35, labelspacing=0.12,
          borderaxespad=0.1, borderpad=0.1)
main = os.path.join(OUT, "Yilmaz_fig04.png"); fig.savefig(main, dpi=300, facecolor="white"); shutil.copyfile(main, main.replace(".png", "_large.png"))
T = C[MOD + ["mean_abs"]].copy(); T.index = [SHORT[f] for f in C.index]; T.to_csv(os.path.join(OUT, "fig04_coeff_values.csv"))
print("saved", main); print(T.round(3).to_string())
