"""Step 1: per-window feature tables for every dataset.
  * timeline = (patient, recording) when a patient has several recordings whose clocks restart, else patient
  * AF onset times from the stored time to the next AF onset
  * tte_end = time from the window end to the next onset strictly after it; labels: lead < tte_end <= lead + horizon
  * contains_af = an onset falls inside the window
  * 72 rolling trend features (6 windows) per timeline on windows before AF
Output: run_output/features/<dataset>.parquet"""
import os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view as swv
from paths import WINDOW_FILES, OUT
from common import BASE26
sys.stdout.reconfigure(encoding="utf-8")
K = 6
DYN = ["rr_mean", "rr_sdnn", "rr_rmssd", "rr_cv", "rr_jump_rate", "rr_sd1", "rr_sd2", "rr_pnn50", "rr_range", "drr_std", "drr_max", "rr_mean_diff"]
LABELS = {"label_af_lead0_within_30s": (0, 30), "label_af_lead0_within_300s": (0, 300), "label_af_lead0_within_600s": (0, 600),
          "label_af_lead0_within_1200s": (0, 1200), "label_af_lead120_within_600s": (120, 600)}


def trends(df):
    pos = df.groupby("tl", sort=False).cumcount().to_numpy(); out = {}
    t = np.arange(K, dtype=float); tc = t - t.mean(); den = (tc ** 2).sum()
    for c in DYN:
        x = df[c].to_numpy(dtype=float); W = swv(x, K); pad = np.full(K - 1, np.nan); ok = pos >= K - 1
        for s, v in {"rollmean": W.mean(1), "rollstd": W.std(1), "rollmin": W.min(1), "rollmax": W.max(1),
                     "slope": (W - W.mean(1, keepdims=True)) @ tc / den}.items():
            v = np.concatenate([pad, v]); v[~ok] = np.nan; out[f"{c}_{s}{K}"] = v
        d = np.full(len(x), np.nan); d[K:] = x[K:] - x[:-K]; d[pos < K] = np.nan; out[f"{c}_delta{K}"] = d
    return pd.DataFrame(out, index=df.index)


for name, (path, ref, bad) in WINDOW_FILES.items():
    t0 = time.time(); cols = pq.read_schema(path).names
    need = ["UID", "win_start_sec", "win_end_sec", "at_risk", "time_to_next_af_sec"] + BASE26 + [c for c in ("record_id", "followup_time_sec") if c in cols]
    df = pd.read_parquet(path, columns=need)
    if bad: df = df[~df.UID.isin(bad)]
    multi = "record_id" in df and df.duplicated(["UID", "win_start_sec"]).any()
    df["tl"] = (df.UID.astype(str) + "|" + df.record_id.astype(str)) if multi else df.UID.astype(str)
    df = df.sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
    stored = df.time_to_next_af_sec.to_numpy(dtype=float)
    onset = (df.win_start_sec if ref == "start" else df.win_end_sec).to_numpy() + stored
    code = pd.Categorical(df.tl).codes.astype(np.int64); BIG = 1e8; fin = np.isfinite(onset)
    keys = np.unique(code[fin] * BIG + np.round(onset[fin], 3))
    def nxt(t):
        j = np.searchsorted(keys, code * BIG + t, side="right"); jj = np.minimum(j, len(keys) - 1)
        good = (j < len(keys)) & (np.floor(keys[jj] / BIG + 1e-9).astype(np.int64) == code)
        return np.where(good, keys[jj] - code * BIG, np.nan)
    we = df.win_end_sec.to_numpy(dtype=float); ws = df.win_start_sec.to_numpy(dtype=float)
    df["next_onset"] = nxt(we); df["tte_end"] = df.next_onset - we
    n_ws = nxt(ws); contains = np.isfinite(n_ws) & (n_ws <= we)
    if name == "SHDB":
        last_af_end = df.win_end_sec.where(df.at_risk == 0).groupby(df.tl).ffill()
        contains |= (df.win_end_sec - last_af_end).to_numpy() < 120
        df["contains_af"] = contains; df = df[df.at_risk == 1].reset_index(drop=True)
    else:
        df["contains_af"] = contains
    tr = trends(df); df = pd.concat([df, tr], axis=1)
    for lbl, (lead, hz) in LABELS.items(): df[lbl] = ((df.tte_end > lead) & (df.tte_end <= lead + hz)).astype(np.int8)
    keep = ["UID", "tl", "win_start_sec", "win_end_sec", "tte_end", "next_onset", "contains_af"] + \
           (["followup_time_sec"] if "followup_time_sec" in df else []) + list(LABELS) + BASE26 + list(tr.columns)
    df[keep].to_parquet(os.path.join(OUT, "features", f"{name}.parquet"), index=False)
    print(f"{name}: {len(df):,} windows, {df.UID.nunique()} pts, {df.tl.nunique()} timelines | tte ref '{ref}' | "
          f"Detector positives {df.label_af_lead0_within_30s.mean()*100:.3f}% [{time.time()-t0:.0f}s]", flush=True)
