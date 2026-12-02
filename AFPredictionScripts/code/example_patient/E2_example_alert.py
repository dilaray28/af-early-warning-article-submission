"""E2: Figure S2 - example of an alert before AF onset: two highlighted modes with the time their alert switched on, the
other modes thin; mean RR interval with its standard-deviation band below.
Data: SHDB-AF holdout recording 043, its first AF onset. Scores = the final holdout scores
(run_output/scores/SHDB_holdout.parquet, already smoothed); thresholds = the holdout thresholds (training out-of-fold,
85% episode sensitivity); alert = the final rule (on at the threshold, off after 60 s more than 0.05 below it), computed
over the whole recording. A score is plotted at the end of its 120-s window, the time at which it is available.
Highlighted: Early Warning (2-12 min) and Short-Term (5 min). Mean RR and SDNN per window: the SHDB-AF window file.
Usage: E2_example_alert.py [output folder name] [recording] [onset, minutes]  (default run_output/example_patient, 043,
first onset; not overwritten)."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, "..")); RUN = os.path.abspath(os.path.join(CODE, "..", "run_output"))
sys.path.insert(0, os.path.join(CODE, "main")); import paths
sys.stdout.reconfigure(encoding="utf-8")
OUTD = os.path.join(RUN, sys.argv[1] if len(sys.argv) > 1 else "example_patient"); assert not os.path.exists(OUTD), "exists - not overwriting"; os.makedirs(OUTD)
REC = sys.argv[2] if len(sys.argv) > 2 else "043"; ONSET_MIN = float(sys.argv[3]) if len(sys.argv) > 3 else None; BAND, M_OFF = 0.05, 6     # optional: another recording / onset (minutes)
MODES = {"Detector": ("ins_det", "Detector 30 s", 0, 30), "Short-Term": ("ins_st", "Short-Term 5 min", 0, 300), "Clinical": ("ins_cl", "Clinical 10 min", 0, 600),
         "Early Warning": ("ins_ew", "Early Warning 2-12 min", 120, 600), "Monitor": ("ins_mo", "Monitor 20 min", 0, 1200)}
COL = {"Detector": "#4A148C", "Short-Term": "#1565C0", "Clinical": "#4DB6AC", "Monitor": "#FFA040", "Early Warning": "#D32F2F"}          # colors of the five modes
STYLE = {"Early Warning": dict(lw=4.0, alpha=1.0, zorder=5), "Short-Term": dict(lw=2.5, alpha=1.0, zorder=4), "Detector": dict(lw=0.9, alpha=0.35, zorder=2),
         "Clinical": dict(lw=0.8, alpha=0.32, zorder=1), "Monitor": dict(lw=0.8, alpha=0.32, zorder=1)}
ORDER = ("Clinical", "Monitor", "Detector", "Short-Term", "Early Warning"); RED = "#C62828"; RR_COL = "#1565C0"
F_LAB, F_TICK, F_LEG, F_ANN = 26, 22, 24, 26

f = pd.read_parquet(os.path.join(RUN, "scores", "SHDB_holdout.parquet")); f["UID"] = f.UID.astype(str)
g = f[f.UID == REC].sort_values("win_end_sec").reset_index(drop=True); assert g.tl.nunique() == 1 and len(g)
EV = pd.read_csv(os.path.join(RUN, "final_E2F", "results_ep85", "evaluation_ep85.csv")); THR = EV[EV.dataset == "SHDB holdout"].set_index("model").threshold_median.to_dict()
we = g.win_end_sec.values.astype(float); ons = np.sort(g.next_onset.dropna().unique()); onset = float(ons[0] if ONSET_MIN is None else ons[np.argmin(np.abs(ons / 60 - ONSET_MIN))]); om = onset / 60
w = pd.read_parquet(paths.WINDOW_FILES["SHDB"][0], columns=["UID", "win_start_sec", "at_risk", "rr_mean", "rr_sdnn"]); w["UID"] = w.UID.astype(str)
w = w[(w.UID == REC) & (w.at_risk == 1)].assign(win_end_sec=lambda d: d.win_start_sec + 120.0); g = g.merge(w[["win_end_sec", "rr_mean", "rr_sdnn"]], on="win_end_sec", how="left"); assert g.rr_mean.notna().all()


def alarm(ps, thr):          # the final alert rule (as final_E2F/F13), one recording
    ok = ~np.isnan(ps); st = np.zeros(len(ps), bool); state, run = False, 0
    for i in range(len(ps)):
        on = ok[i] and ps[i] >= thr; below = (not ok[i]) or ps[i] < thr - BAND; run = run + 1 if below else 0
        if on: state = True
        elif run >= M_OFF: state = False
        st[i] = state
    return st


t = we / 60; t0, t1 = om - 25, om + 35; z = (t >= t0) & (t <= t1); L = [f"# Example alert: SHDB-AF holdout recording {REC}, first AF onset at {om:.1f} min of the recording", ""]; ON = {}
for name, (col, key, lead, H) in MODES.items():
    ps = g[col].values.astype(float); st = alarm(ps, THR[key]); j = np.flatnonzero(we <= onset)[-1]; k = j
    while st[j] and k > 0 and st[k - 1]: k -= 1
    ON[name] = (onset - we[k]) / 60 if st[j] else np.nan
    inh = st & ~np.isnan(ps) & (we > onset - lead - H) & (we <= onset - lead); pl = (onset - we[inh].min()) / 60 if inh.any() else np.nan
    L.append(f"{name}: threshold {THR[key]:.3f}; alert on at the onset: {'yes' if st[j] else 'no'}; that alert switched on {ON[name]:.1f} min before the onset; lead time as in Table S6 (first alert-on window inside the horizon): {pl:.1f} min")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white"})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(16, 10.1), gridspec_kw={"height_ratios": [1.7, 1.0], "hspace": 0.05})
for name in ORDER: a1.plot(t[z], g[MODES[name][0]].values[z], color=COL[name], **STYLE[name])
a1.axvline(om, color=RED, lw=3.5, alpha=0.45, zorder=6); a2.axvline(om, color=RED, lw=3.0, alpha=0.40, zorder=6)
for name, y, dx, dy in (("Early Warning", 1.12, 0.0, 0.03), ("Short-Term", 0.975, -3.0, 0.016)):
    ft = om - ON[name]; a1.axvline(ft, color=COL[name], lw=1.5, ls=":", alpha=0.85, zorder=4)
    a1.annotate("", xy=(om, y), xytext=(ft, y), arrowprops=dict(arrowstyle="<->", color=COL[name], lw=1.8), zorder=7)
    a1.text((ft + om) / 2 + dx, y + dy, f"Alert {ON[name]:.1f} min before onset", ha="center", va="bottom", fontsize=F_ANN, color=COL[name], fontweight="bold", zorder=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))
a1.set_xlim(t0, t1); a1.set_ylim(0.0, 1.28); a1.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); a1.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.0"])
a1.set_ylabel("Predicted risk of AF onset", fontsize=F_LAB); a1.tick_params(labelbottom=False, labelsize=F_TICK); a1.grid(alpha=0.10, linewidth=0.8)
a1.legend(handles=[Line2D([0], [0], color=COL["Early Warning"], lw=4.0, label="Early Warning (2–12 min)"), Line2D([0], [0], color=COL["Short-Term"], lw=2.5, label="Short-Term (5 min)"),
                   Line2D([0], [0], color="#555", lw=0.9, alpha=0.5, label="Other modes")], loc="upper right", fontsize=F_LEG, frameon=False, handlelength=1.6, handletextpad=0.6, labelspacing=0.20, bbox_to_anchor=(1.0, 1.02))
a1.text(om + 0.4, 0.06, "AF onset", ha="left", va="bottom", fontsize=F_TICK, color=RED, fontweight="bold", zorder=9)
rm, rs = 1000 * g.rr_mean.values[z], 1000 * g.rr_sdnn.values[z]; tz = t[z]
a2.plot(tz, rm, color=RR_COL, lw=2.8, alpha=0.92, label="Mean RR interval"); a2.fill_between(tz, rm - rs, rm + rs, alpha=0.13, color=RR_COL, label="±1 SD (SDNN)")
lk = (tz >= om - 15) & (tz <= om - 3); k = int(np.argmin(np.gradient(rm[lk], tz[lk])))
a2.annotate("Faster, less regular heartbeat", xy=(tz[lk][k], rm[lk][k]), xytext=(t0 + 1, rm.min() - 60), fontsize=F_TICK, color="#444", style="italic", ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color="#888", lw=1.6, connectionstyle="arc3,rad=-0.30"), bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#aaa", linewidth=1.0, alpha=0.45), zorder=8)
a2.set_xlim(t0, t1); a2.set_ylabel("RR interval (ms)", fontsize=F_LAB, color=RR_COL); a2.set_xlabel("Recording time (minutes)", fontsize=F_LAB)
a2.tick_params(axis="y", labelcolor=RR_COL, labelsize=F_TICK); a2.tick_params(axis="x", labelsize=F_TICK); a2.grid(alpha=0.10, linewidth=0.8)
a2.legend(loc="upper right", fontsize=F_LEG, frameon=False, bbox_to_anchor=(1.0, 0.62))
plt.subplots_adjust(top=0.975, bottom=0.095, left=0.085, right=0.985)
fig.savefig(os.path.join(OUTD, "Figure_S2_example_alert.png"), dpi=150); L += ["", f"figure: 16 x 10.1 in at 150 dpi; windows shown: {int(z.sum())}"]
open(os.path.join(OUTD, "example_alert.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L)); print("saved", OUTD)
