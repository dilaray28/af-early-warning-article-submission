"""Print-size figures (8-pt text, single column 3.3 in, double column 7 in):
  Figure 2: window-level heatmap, ROC-AUC, PR-AUC and lift at 80% window recall (lift_exact80*.csv, paper_numbers.csv)
  Figure S3: elastic-net coefficients of the 15 most influential features (coefficients.csv)
Output: run_output/final_E2F/paper/print/ (fig2_heatmap_v8.png = Yilmaz_fig02.png; fig3_coeff.png =
Yilmaz_supplemental02_large.png)"""
import os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
HERE = os.path.dirname(os.path.abspath(__file__)); RUN = os.path.abspath(os.path.join(HERE, "..", "..", "run_output"))
PAP = os.path.join(RUN, "final_E2F", "paper"); OUT = os.path.join(PAP, "print"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.labelsize": 8, "ytick.labelsize": 8})
DPI = 600
MOD = ["Detector 30 s", "Short-Term 5 min", "Clinical 10 min", "Early Warning 2-12 min", "Monitor 20 min"]

# ---------------- Figure 2: heatmap, 7.0 in ----------------
P = pd.read_csv(os.path.join(PAP, "paper_numbers.csv"))
L = pd.concat([pd.read_csv(os.path.join(PAP, f)) for f in ("lift_exact80_partial.csv", "lift_exact80_icentia.csv") if os.path.exists(os.path.join(PAP, f))]
              + ([pd.read_csv(os.path.join(PAP, "lift_exact80.csv"))] if os.path.exists(os.path.join(PAP, "lift_exact80.csv")) else []), ignore_index=True)
LIFT = L.drop_duplicates(["dataset", "model"]).set_index(["dataset", "model"]).lift_exact80_interp.to_dict()
ROWL = ["Detector\n(30 s)", "Short-Term\n(5 min)", "Clinical\n(10 min)", "Early Warning\n(2–12 min)", "Monitor\n(20 min)"]
GC = {"Holter ECG": "#2b7bba", "Ambulatory ECG": "#2ca02c", "Wearable ECG": "#e67e00", "PPG (optical)": "#8e44ad"}
COLS = [("SHDB holdout", "SHDB", "Japan", "Holter ECG"), ("LTAFDB", "LTAFDB", "USA", "Holter ECG"), ("MIT-BIH", "MIT-BIH", "USA", "Holter ECG"),
        ("IRIDIA-AF", "IRIDIA-AF", "Belgium", "Holter ECG"), ("LT-ECG", "LT-ECG", "Lithuania", "Ambulatory ECG"), ("CPSC2021", "CPSC2021", "China", "Ambulatory ECG"),
        ("Icentia11k", "Icentia11k", "Canada", "Wearable ECG"), ("LT-PPG", "LT-PPG", "Lithuania", "PPG (optical)")]
cmap = plt.get_cmap("Blues"); lo, hi = 0.50, 0.95
XR = len(COLS) - 0.45 + 0.25                                   # right edge of the heatmap
fig = plt.figure(figsize=(7.0, 2.72)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(-1.72, XR + 2.0); ax.set_ylim(len(MOD) + 0.32, -1.25)
for j, (ds, lab, country, grp) in enumerate(COLS):
    x = j + (0.25 if j > 0 else 0)
    ax.text(x, -0.98, country, ha="center", va="center", fontsize=8)
    ax.text(x, -0.66, lab, ha="center", va="center", fontsize=8, fontweight="bold", color=GC[grp])
    for i, m in enumerate(MOD):
        r = P[(P.dataset == ds) & (P.model == m)].iloc[0]
        v = (r.roc - lo) / (hi - lo); col = cmap(0.15 + 0.75 * np.clip(v, 0, 1)); tc = "white" if v > 0.62 else "black"
        ax.add_patch(Rectangle((x - 0.47, i - 0.47), 0.94, 0.94, color=col, ec="white", lw=1.0))
        ax.text(x, i - 0.26, f"{r.roc:.3f}", ha="center", va="center", fontsize=8, fontweight="bold", color=tc)
        ax.text(x, i + 0.0, f"{LIFT[(ds, m)]:.1f}×", ha="center", va="center", fontsize=8, color=tc)
        ax.text(x, i + 0.26, f"PR {r.pr_auc:.3f}", ha="center", va="center", fontsize=8, color=tc)
for i, l in enumerate(ROWL): ax.text(-0.56, i, l, ha="right", va="center", fontsize=8, linespacing=1.0)
ax.plot([0.625, 0.625], [-1.1, len(MOD) - 0.4], ls="--", color="#999999", lw=0.6)
ax.text(0, len(MOD) - 0.25, "Internal holdout", ha="center", va="top", fontsize=8, style="italic")
ax.text((1.25 + len(COLS) - 0.75) / 2, len(MOD) - 0.25, "External validation (no retraining)", ha="center", va="top", fontsize=8, style="italic")
# right-hand side: signal-type legend (vertical) and a key cell
x0 = XR + 0.28; fig.canvas.draw(); rend = fig.canvas.get_renderer(); inv = ax.transData.inverted(); right = []
ax.text(x0, 0.0, "Signal type", ha="left", va="center", fontsize=8, fontweight="bold")
for k, (g, c) in enumerate(GC.items()):
    y = 0.5 + k * 0.5; ax.add_patch(Rectangle((x0, y - 0.13), 0.22, 0.26, color=c)); t = ax.text(x0 + 0.32, y, g, va="center", fontsize=8)
    right.append(inv.transform((t.get_window_extent(rend).x1, 0))[0])
kx, ky = x0 + 0.72, 3.6; kw = 1.42
ax.text(x0, ky - 0.75, "Each cell", ha="left", va="center", fontsize=8, fontweight="bold")
ax.add_patch(Rectangle((kx - kw / 2, ky - 0.47), kw, 0.94, facecolor="#eef3f8", edgecolor="#9fb6cc", lw=0.6))
ax.text(kx, ky - 0.26, "ROC-AUC", ha="center", va="center", fontsize=8, fontweight="bold")
ax.text(kx, ky + 0.0, "Lift at 80% recall", ha="center", va="center", fontsize=8)
ax.text(kx, ky + 0.26, "PR-AUC", ha="center", va="center", fontsize=8)
assert max(right) < XR + 1.95 and kx + kw / 2 < XR + 1.95, ("right-hand panel too wide", max(right))
fig.savefig(os.path.join(OUT, "fig2_heatmap_v8.png"), dpi=DPI, facecolor="white"); plt.close(fig)

# ---------------- Figure S3: coefficients, 3.3 in ----------------
src = open(os.path.join(HERE, "paper_figures.py"), encoding="utf-8").read(); exec(src[src.index("BASE = {"):src.index("C = pd.read_csv")])
C = pd.read_csv(os.path.join(PAP, "coefficients.csv"), index_col=0).head(15)
LBL = ["Detector (30 s)", "Short-Term (5 min)", "Clinical (10 min)", "Early Warning (2–12 min)", "Monitor (20 min)"]
CC = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728"]
fig = plt.figure(figsize=(3.3, 3.55)); ax = fig.add_axes([0.445, 0.115, 0.535, 0.74]); n = len(C); h = 0.16
for k, m in enumerate(MOD): ax.barh(np.arange(n) + (k - 2) * h, C[m].values, height=h, color=CC[k], label=LBL[k], lw=0)
for i in range(n - 1): ax.axhline(i + 0.5, color="#e2e2e2", lw=0.4)
ax.axvline(0, color="black", lw=0.6); ax.set_yticks(np.arange(n)); ax.set_yticklabels([nice(f) for f in C.index], fontsize=8); ax.invert_yaxis()
ax.set_ylim(n - 0.5, -0.5); ax.set_xlabel("Standardized coefficient", fontsize=8, labelpad=2); ax.tick_params(axis="y", length=0, pad=2)
ax.tick_params(axis="x", length=2, pad=1.5); ax.set_xticks([0, 0.2, 0.4, 0.6])
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.005),
           handlelength=1.0, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.2)
fig.savefig(os.path.join(OUT, "fig3_coeff.png"), dpi=DPI, facecolor="white"); plt.close(fig)

# ---------------- Figure 1: schematic ECG, 3.3 in ----------------
def beat(t, p=True):
    g = lambda mu, s, a: a * np.exp(-((t - mu) ** 2) / (2 * s ** 2))
    return (g(-0.17, 0.025, 0.13) if p else 0) + g(-0.03, 0.008, -0.10) + g(0, 0.010, 1.0) + g(0.03, 0.009, -0.22) + g(0.24, 0.045, 0.27)
fs = 500; T = 3.2; tt = np.arange(0, T, 1 / fs)
sin_r = np.arange(0.35, T, 0.82); rng = np.random.default_rng(3); af_r = np.cumsum(np.r_[0.25, rng.uniform(0.38, 0.95, 8)]); af_r = af_r[af_r < T - 0.15]
sinus = sum(beat(tt - r) for r in sin_r); af = sum(beat(tt - r, p=False) for r in af_r) + 0.035 * np.sin(2 * np.pi * 6.3 * tt) + 0.02 * np.sin(2 * np.pi * 9.1 * tt + 1)
fig, axs = plt.subplots(1, 2, figsize=(3.3, 1.18)); fig.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=0.70, wspace=0.08)
for ax, sig, rr, title in ((axs[0], sinus, sin_r, "Sinus rhythm: RR regular"), (axs[1], af, af_r, "AF: RR irregular, no P waves")):
    for g in np.arange(0, T, 0.04): ax.axvline(g, color="#f6c9c9", lw=0.25, zorder=0)
    for g in np.arange(-0.4, 1.3, 0.1): ax.axhline(g, color="#f6c9c9", lw=0.25, zorder=0)
    for g in np.arange(0, T, 0.2): ax.axvline(g, color="#ee9a9a", lw=0.4, zorder=0)
    for g in np.arange(-0.4, 1.3, 0.5): ax.axhline(g, color="#ee9a9a", lw=0.4, zorder=0)
    ax.plot(tt, sig, color="black", lw=0.6); ax.set_xlim(0, T); ax.set_ylim(-0.4, 1.25); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.5)
    for a, b in zip(rr[:-1], rr[1:]):
        ax.annotate("", xy=(b, 1.42), xytext=(a, 1.42), xycoords="data", annotation_clip=False, arrowprops=dict(arrowstyle="<->", lw=0.5, color="#1f4e79", shrinkA=0, shrinkB=0))
    ax.text(T / 2, 1.78, title, ha="center", va="bottom", fontsize=8, transform=ax.transData, clip_on=False)
r0 = sin_r[1]
for lab, (dx, y) in {"P": (-0.17, 0.27), "Q": (-0.10, -0.24), "R": (0.10, 1.02), "S": (0.10, -0.33), "T": (0.24, 0.44)}.items():
    axs[0].text(r0 + dx, y, lab, fontsize=8, ha="center", va="center", color="#1f4e79", fontweight="bold")
fig.savefig(os.path.join(OUT, "fig1_ecg.png"), dpi=DPI, facecolor="white"); plt.close(fig)

# ---------------- TOC graphic, 7.0 x 3.5 cm ----------------
W, Hh = 7.0 / 2.54, 3.5 / 2.54; fig = plt.figure(figsize=(W, Hh))
a1 = fig.add_axes([0.03, 0.56, 0.94, 0.30]); a2 = fig.add_axes([0.03, 0.12, 0.94, 0.38])
t = np.linspace(0, 30, 600); onset = 24
rr = 0.85 + 0.02 * np.sin(t) + np.where(t > 14, 0.004 * (t - 14) * rng.normal(0, 1, len(t)), 0.01 * rng.normal(0, 1, len(t)))
rr = np.where(t >= onset, 0.62 + 0.18 * rng.uniform(-1, 1, len(t)), rr)
a1.plot(t, rr, color="black", lw=0.6); a1.axvspan(onset, 30, color="#d62728", alpha=0.15, lw=0)
a1.text(27, 0.97, "AF", ha="center", va="center", fontsize=7, color="#d62728", fontweight="bold"); a1.text(1, 0.98, "RR intervals", fontsize=7, va="center")
risk = 1 / (1 + np.exp(-(t - 17) / 1.6)); risk = np.where(t >= onset, np.nan, risk)
a2.plot(t, risk, color="#1f77b4", lw=1.0); a2.axhline(0.6, color="#555555", lw=0.5, ls="--"); a2.axvspan(18.3, onset, color="#ff7f0e", alpha=0.25, lw=0)
a2.text(21.1, 0.25, "early\nwarning", ha="center", va="center", fontsize=7, color="#b35900", linespacing=0.9); a2.text(1, 0.85, "AF risk score", fontsize=7, va="center", color="#1f77b4")
a2.axvline(onset, color="#d62728", lw=0.6)
for a in (a1, a2):
    a.set_xlim(0, 30); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_visible(False)
a1.set_ylim(0.35, 1.1); a2.set_ylim(0, 1.05)
fig.text(0.5, 0.02, "30 s – 20 min before onset, from RR intervals alone", ha="center", va="bottom", fontsize=6.5)
fig.savefig(os.path.join(OUT, "toc_graphic.png"), dpi=DPI, facecolor="white"); plt.close(fig)
print("written to", OUT)
