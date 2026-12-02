"""IRIDIA-AF window file: window RR features from the IRIDIA-AF window build; AF episodes derived from the raw
rr_labels with per-file time offsets; windows whose start or midpoint lies in AF are dropped (as for every dataset);
time to the next onset measured from the window end.
Output: run_output/windows/IRIDIA-AF_windows.parquet"""
import os, sys, glob, time
import numpy as np, pandas as pd, h5py
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "main"))
import paths
from common import BASE26
sys.stdout.reconfigure(encoding="utf-8"); t0 = time.time()
B = paths.IRIDIA_DIR
SRC = os.path.join(B, "iridia_HAZCOMPLETE_v3_WITH_hazard20s_AND_preds_ALL4_WITH_LABELS1200_LEAD120.parquet")
DST = paths.WINDOW_FILES["IRIDIA-AF"][0]; os.makedirs(os.path.dirname(DST), exist_ok=True)
cols = ["UID", "win_start_sec", "win_end_sec", "at_risk", "time_to_next_af_sec"] + BASE26
W = pd.read_parquet(SRC, columns=cols).sort_values(["UID", "win_end_sec"]).reset_index(drop=True)
keep, tte = np.zeros(len(W), bool), np.full(len(W), np.nan)
for rec, idx in W.groupby("UID").indices.items():
    files = sorted(glob.glob(os.path.join(B, rec, f"{rec}_rr_*.h5"))); rr = [h5py.File(p, "r")["rr"][:].astype(float) for p in files]
    loc = [np.concatenate([[0.0], np.cumsum(x) / 1000]) for x in rr]; off = np.cumsum([0.0] + [x.sum() / 1000 for x in rr])[:-1]
    lab = pd.read_csv(os.path.join(B, rec, f"{rec}_rr_labels.csv"))
    t = lambda f, i: off[f] + loc[f][min(int(i), len(loc[f]) - 1)]
    on = np.array([t(f, i) for f, i in zip(lab.start_file_index, lab.start_rr_index)]); en = np.array([t(f, i) for f, i in zip(lab.end_file_index, lab.end_rr_index)])
    ws, we = W.win_start_sec.values[idx], W.win_end_sec.values[idx]; mid = (ws + we) / 2; inaf = np.zeros(len(idx), bool)
    for a, b in zip(on, en): inaf |= ((ws >= a) & (ws < b)) | ((mid >= a) & (mid < b))
    so = np.sort(on); j = np.searchsorted(so, we, side="right")
    tte[idx] = np.where(j < len(so), so[np.minimum(j, len(so) - 1)] - we, np.nan); keep[idx] = ~inaf
cor = W.copy(); cor["time_to_next_af_sec"] = tte; cor["at_risk"] = 1; cor = cor[keep][cols]
cor.to_parquet(DST, index=False)
print(f"IRIDIA-AF: {len(cor):,} windows, {cor.UID.nunique()} patients -> {DST}  [{time.time()-t0:.0f}s]", flush=True)
REF = os.path.join(paths.OUT, "iridia_full", "iridia_windows_corrected.parquet")
if os.path.exists(REF):
    r = pd.read_parquet(REF); a = pd.read_parquet(DST)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), r.reset_index(drop=True))
    print("CHECK passed: identical to I1's corrected window file", flush=True)
