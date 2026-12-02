"""Shared figure settings (feature labels, colors, model names) loaded by paper_figures_print.py."""
import os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
HERE = os.path.dirname(os.path.abspath(__file__)); OUTD = os.path.abspath(os.path.join(HERE, "..", "..", "run_output", "final_E2F", "paper"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix"})
P = pd.read_csv(os.path.join(OUTD, "paper_numbers.csv"))
MOD = ["Detector 30 s", "Short-Term 5 min", "Clinical 10 min", "Early Warning 2-12 min", "Monitor 20 min"]
ROWL = ["Detector\n(30 s)", "Short-Term\n(5 min)", "Clinical\n(10 min)", "Early Warning\n(2–12 min)", "Monitor\n(20 min)"]
GC = {"Holter ECG": "#2b7bba", "Ambulatory ECG": "#2ca02c", "Wearable ECG": "#e67e00", "PPG (optical)": "#8e44ad"}
COLS = [("SHDB holdout", "SHDB", "Japan", "Holter ECG"), ("LTAFDB", "LTAFDB", "USA", "Holter ECG"), ("MIT-BIH", "MIT-BIH", "USA", "Holter ECG"),
        ("IRIDIA-AF", "IRIDIA-AF", "Belgium", "Holter ECG"), ("LT-ECG", "LT-ECG", "Lithuania", "Ambulatory ECG"), ("CPSC2021", "CPSC2021", "China", "Ambulatory ECG"),
        ("Icentia11k", "Icentia11k", "Canada", "Wearable ECG"), ("LT-PPG", "LT-PPG", "Lithuania", "PPG (optical)")]
cmap = plt.get_cmap("Blues"); lo, hi = 0.50, 0.95
fig, ax = plt.subplots(figsize=(13.2, 6.9)); ax.set_xlim(-1.75, len(COLS) - 0.4); ax.set_ylim(len(MOD) + 1.35, -1.25); ax.axis("off")
for j, (ds, lab, country, grp) in enumerate(COLS):
    x = j + (0.25 if j > 0 else 0)
    ax.text(x, -0.95, country, ha="center", va="center", fontsize=15)
    ax.text(x, -0.62, lab, ha="center", va="center", fontsize=16, fontweight="bold", color=GC[grp])
    for i, m in enumerate(MOD):
        r = P[(P.dataset == ds) & (P.model == m)].iloc[0]
        v = (r.roc - lo) / (hi - lo); col = cmap(0.15 + 0.75 * np.clip(v, 0, 1))
        ax.add_patch(Rectangle((x - 0.46, i - 0.47), 0.92, 0.94, color=col, ec="white", lw=1.5))
        tc = "white" if v > 0.62 else "black"
        ax.text(x, i - 0.22, f"{r.roc:.3f}", ha="center", va="center", fontsize=14, fontweight="bold", color=tc)
        ax.text(x, i + 0.02, f"{r.lift:.1f}×", ha="center", va="center", fontsize=13, color=tc)
        ax.text(x, i + 0.26, f"PR {r.pr_auc:.3f}", ha="center", va="center", fontsize=13, color=tc)
for i, l in enumerate(ROWL): ax.text(-0.6, i, l, ha="right", va="center", fontsize=15)
ax.plot([0.6, 0.6], [-1.1, len(MOD) - 0.1], ls="--", color="#999999", lw=1.2)
ax.text(0, len(MOD) - 0.05, "Internal\nholdout", ha="center", va="top", fontsize=12, style="italic")
ax.text((1.25 + len(COLS) - 0.75) / 2, len(MOD) - 0.05, "External validation (no retraining)", ha="center", va="top", fontsize=12, style="italic")
ax.text((len(COLS) - 1) / 2, len(MOD) + 0.55, "Each cell:  ROC-AUC (bold)  |  Lift×  |  PR-AUC", ha="center", va="center", fontsize=13, style="italic")
for k, (g, c) in enumerate(GC.items()):
    xx = 0.4 + k * 1.75
    ax.add_patch(Rectangle((xx, len(MOD) + 0.95), 0.32, 0.22, color=c)); ax.text(xx + 0.42, len(MOD) + 1.06, g, va="center", fontsize=13)
fig.savefig(os.path.join(OUTD, "fig2_heatmap.png"), dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---- coefficients (Figure S3) ----
BASE = {"rr_n": "Beat Count", "rr_mean": "Mean RR", "rr_median": "Median RR", "rr_sdnn": "SDNN", "rr_cv": "RR CV", "rr_iqr": "Interquartile Range",
        "rr_skew": "Skewness", "rr_kurt": "Kurtosis", "rr_min": "Minimum RR", "rr_max": "Maximum RR", "rr_range": "RR Range", "rr_p5": "5th Percentile RR",
        "rr_p95": "95th Percentile RR", "rr_frac_short": "Fraction Short RR", "rr_frac_long": "Fraction Long RR", "rr_rmssd": "RMSSD", "rr_pnn50": "pNN50",
        "drr_std": "SD ΔRR", "drr_max": "Max ΔRR", "drr_p95": "95th Percentile ΔRR", "rr_jump_rate": "Jump Rate", "rr_mean_diff": "Mean RR Drift",
        "rr_sd_diff": "SD RR Drift", "rr_sd1": "Poincaré SD1", "rr_sd2": "Poincaré SD2", "rr_sd1_sd2": "SD1/SD2",
        "haz20_last": "Hazard Score (current)", "haz20_max_5m": "Hazard Score (5-min max)", "haz_sdnn_interaction": "Hazard x SDNN",
        "haz_stability_interaction": "Hazard x SDNN Stability"}
STAT = {"rollmean": "rolling mean", "rollstd": "rolling SD", "rollmin": "rolling minimum", "rollmax": "rolling maximum", "delta": "60-s change", "slope": "slope"}


def nice(f):
    if f in BASE: return BASE[f]
    m = re.search(r"_(rollmean|rollstd|rollmin|rollmax|delta|slope)6$", f); return f"{BASE.get(f[:m.start()], f[:m.start()])} ({STAT[m.group(1)]})"


C = pd.read_csv(os.path.join(OUTD, "coefficients.csv"), index_col=0).head(15)
LBL = ["Detector (30 s)", "Short-Term (5 min)", "Clinical (10 min)", "Early Warning (2-12 min)", "Monitor (20 min)"]
CC = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]
fig, ax = plt.subplots(figsize=(10, 8.2)); n = len(C); h = 0.15
for k, m in enumerate(MOD):
    ax.barh(np.arange(n) + (k - 2) * h, C[m].values, height=h, color=CC[k], label=LBL[k])
for i in range(n - 1): ax.axhline(i + 0.5, color="#dddddd", lw=0.8)
ax.axvline(0, color="black", lw=0.8); ax.set_yticks(np.arange(n)); ax.set_yticklabels([nice(f) for f in C.index], fontsize=15); ax.invert_yaxis()
ax.set_xlabel("Standardized Coefficient", fontsize=15); ax.tick_params(axis="x", labelsize=14)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(loc="lower right", fontsize=13, frameon=False)
fig.savefig(os.path.join(OUTD, "fig3_coeff.png"), dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig); print("figures written")
