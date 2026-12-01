"""Figure 3 (episode level): A false alarms per hour, B median lead time, C episode sensitivity of the model versus
randomly timed alerts (holdout bar, external median with range); x axis = prediction horizon (0.5, 5, 10, 2-12, 20 min).
Also Figure S2 (ECG versus wrist PPG in the same patients). 3.3 in wide, 300 dpi, 8-pt text.
Inputs: evaluation_ep85_delay60.csv, robustness_ep85_delay60.csv.
Outputs: paper/print/Yilmaz_fig03_v3.png (+ _large), Yilmaz_supplemental01_v3_large.png, fig03_v3_panelC_values.csv"""
import os, shutil
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
HERE = os.path.dirname(os.path.abspath(__file__)); RUN = os.path.abspath(os.path.join(HERE, "..", "..", "run_output", "final_E2F"))
OUTD = os.path.join(RUN, "paper", "print")
FS = 8
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": FS, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.labelsize": FS, "ytick.labelsize": FS,
                     "axes.titlesize": FS, "axes.labelsize": FS, "legend.fontsize": FS})
MOD = ["Detector 30 s", "Short-Term 5 min", "Clinical 10 min", "Early Warning 2-12 min", "Monitor 20 min"]
XL = ["0.5", "5", "10", "2–12", "20"]   # prediction horizon in minutes
EXT = ["LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG", "IRIDIA-AF", "Icentia11k"]
E = pd.read_csv(os.path.join(RUN, "results_ep85", "delay60", "evaluation_ep85_delay60.csv")).set_index(["dataset", "model"])
R = pd.read_csv(os.path.join(RUN, "results_ep85", "robustness_delay60", "robustness_ep85_delay60.csv"))
R = R[R.thresholds.str.startswith("calib")].set_index(["dataset", "model"]).chance_random_mean_all
assert all((d, m) in R.index for d in EXT + ["SHDB holdout"] for m in MOD), "random-alert results incomplete"
DARK, EXTC, ECG, PPG, WH = "#3f1f8c", "#8a63d2", "#263238", "#d32f2f", "#555555"
x = np.arange(len(MOD)); w = 0.36; EB = dict(lw=0.7, capsize=1.6, ecolor=WH)


def ext(col, m): v = np.array([E.loc[(d, m), col] for d in EXT]); return v.mean(), v.min(), v.max()


def style(ax):
    ax.set_xticks(x); ax.set_xticklabels(XL, fontsize=FS); ax.tick_params(axis="x", length=0, pad=2); ax.tick_params(axis="y", length=2, pad=1, labelsize=FS)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.4); ax.set_axisbelow(True)


def bars(ax, col, title, ylab, ylim=None):
    h = [E.loc[("SHDB holdout", m), col] for m in MOD]; e = [ext(col, m) for m in MOD]
    ax.bar(x - w / 2, h, w, color=DARK, lw=0)
    ax.bar(x + w / 2, [a for a, _, _ in e], w, color=EXTC, lw=0, yerr=[[a - lo for a, lo, _ in e], [hi - a for a, _, hi in e]], error_kw=EB)
    ax.set_title(title, fontsize=FS, fontweight="bold", pad=3); ax.set_ylabel(ylab, fontsize=FS, labelpad=1)
    if ylim: ax.set_ylim(*ylim)


def lollipop(ax, xs, model, random_, color, ms=16):
    for xi, a, b in zip(xs, random_, model): ax.plot([xi, xi], [a, b], color=color, lw=1.1, zorder=2)
    ax.scatter(xs, random_, s=ms, facecolor="white", edgecolor=color, lw=1.0, zorder=4)
    ax.scatter(xs, model, s=ms, color=color, zorder=5)


# ---------------- Figure 3 ----------------
fig = plt.figure(figsize=(3.3, 3.75)); gs = fig.add_gridspec(2, 2, left=0.115, right=0.985, bottom=0.10, top=0.84, wspace=0.44, hspace=0.42)
axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
bars(axs[0], "fa_h_reach", "False alarms", "Per hour")
bars(axs[1], "median_lead", "Lead time", "Minutes before onset")
ax = axs[2]; rows = []
hm = [E.loc[("SHDB holdout", m), "episode_sens"] for m in MOD]; hr = [R.loc[("SHDB holdout", m)] for m in MOD]
lollipop(ax, x - 0.18, hm, hr, DARK)
em, er = [], []
for xi, m in zip(x + 0.18, MOD):
    mv = np.array([E.loc[(d, m), "episode_sens"] for d in EXT]); rv = np.array([R.loc[(d, m)] for d in EXT])
    for v in (rv, mv):   # whiskers centred on the point they describe, drawn behind the markers
        ax.errorbar(xi, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt="none", zorder=1, elinewidth=EB["lw"], capsize=EB["capsize"], ecolor=WH)
    em.append(mv.mean()); er.append(rv.mean())
    rows.append(dict(mode=XL[MOD.index(m)], model=m, holdout_model=E.loc[("SHDB holdout", m), "episode_sens"], holdout_random=R.loc[("SHDB holdout", m)],
                     external_model_mean=mv.mean(), external_model_min=mv.min(), external_model_max=mv.max(),
                     external_random_mean=rv.mean(), external_random_min=rv.min(), external_random_max=rv.max()))
lollipop(ax, x + 0.18, em, er, EXTC)
ax.set_xlabel("Prediction horizon (min)", fontsize=FS, labelpad=1); ax.set_ylim(0, 100); ax.set_title("Model vs random", fontsize=FS, fontweight="bold", pad=3); ax.set_ylabel("Episodes warned (%)", fontsize=FS, labelpad=1)
for i, ax in enumerate(axs):
    style(ax); ax.text(-0.25 if i < 2 else -0.115, 1.02, "ABC"[i], transform=ax.transAxes, fontsize=FS, fontweight="bold", ha="left", va="bottom")
h1 = [Patch(color=DARK, label="SHDB-AF holdout"), Line2D([], [], marker="o", color="#333333", lw=0, markersize=4, label="Model alerts"),
      Patch(color=EXTC, label="External (7)"), Line2D([], [], marker="o", color="#333333", markerfacecolor="white", lw=0, markersize=4, label="Random alerts")]
fig.legend(handles=h1, loc="upper center", ncol=2, fontsize=FS, frameon=False, bbox_to_anchor=(0.53, 1.0), handlelength=1.2, columnspacing=1.6, handletextpad=0.4)
main = os.path.join(OUTD, "Yilmaz_fig03_v3.png"); large = os.path.join(OUTD, "Yilmaz_fig03_v3_large.png")
fig.savefig(main, dpi=300, facecolor="white"); shutil.copyfile(main, large); print("saved", main, "and", large)
pd.DataFrame(rows).to_csv(os.path.join(OUTD, "fig03_v3_panelC_values.csv"), index=False)

# ---------------- Supplementary figure 1: ECG vs wrist PPG ----------------
fig, ax = plt.subplots(figsize=(3.3, 2.5)); fig.subplots_adjust(left=0.115, right=0.985, bottom=0.095, top=0.73)
lollipop(ax, x - 0.18, [E.loc[("LT-ECG", m), "episode_sens"] for m in MOD], [R.loc[("LT-ECG", m)] for m in MOD], ECG)
lollipop(ax, x + 0.18, [E.loc[("LT-PPG", m), "episode_sens"] for m in MOD], [R.loc[("LT-PPG", m)] for m in MOD], PPG)
ax.set_ylim(0, 100); ax.set_ylabel("Episodes warned (%)", fontsize=FS, labelpad=1); style(ax)
ax.set_title("ECG vs wrist PPG (same patients)", fontsize=FS, fontweight="bold", pad=3)
h2 = [Line2D([], [], color=ECG, lw=1.4, label="LT-ECG"), Line2D([], [], marker="o", color="#333333", lw=0, markersize=4, label="Model alerts"),
      Line2D([], [], color=PPG, lw=1.4, label="LT-PPG"), Line2D([], [], marker="o", color="#333333", markerfacecolor="white", lw=0, markersize=4, label="Random alerts")]
fig.legend(handles=h2, loc="upper center", ncol=2, fontsize=FS, frameon=False, bbox_to_anchor=(0.53, 1.0), handlelength=1.2, columnspacing=1.6, handletextpad=0.4)
sup = os.path.join(OUTD, "Yilmaz_supplemental01_v3_large.png"); fig.savefig(sup, dpi=300, facecolor="white"); print("saved", sup)
