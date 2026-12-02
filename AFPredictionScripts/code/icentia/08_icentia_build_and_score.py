"""Icentia11k: windows built from the raw annotations and scored with the final models.
Cohort: AFPredictionScripts/data_cohorts/icentia_final_cohort_ids.csv.
  * beats = beat annotations N, S, V, Q; RR = consecutive beats
  * AF from the '(AFIB' rhythm marker to the next rhythm marker; AF blocks < 120 s apart merged into one episode
  * windows 120 s, step 10 s; dropped if the window start or midpoint lies in AF
  * time to the next onset from the window end; labels lead < tte <= lead + horizon
Outputs (run_output/icentia/): windows/part-*.parquet, scores/part-*.parquet, patient_stats.csv"""
import os, sys, time
import numpy as np, pandas as pd, joblib, wfdb
from multiprocessing import Pool
from scipy.stats import skew, kurtosis
from numpy.lib.stride_tricks import sliding_window_view as swv
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "main"))
from paths import OUT
sys.stdout.reconfigure(encoding="utf-8")
BASE = "C:/Users/<user>/Downloads/icentia11k_sample"
STG = os.path.abspath(os.path.join(HERE, "..", ".."))
IOUT = os.path.join(OUT, "icentia"); WOUT = os.path.join(IOUT, "windows"); os.makedirs(WOUT, exist_ok=True)
WIN, STEP, MERGE_GAP, QMAX, K = 120.0, 10.0, 120.0, 0.5, 6
LABELS = {"label_af_lead0_within_30s": (0, 30), "label_af_lead0_within_300s": (0, 300), "label_af_lead0_within_600s": (0, 600),
          "label_af_lead0_within_1200s": (0, 1200), "label_af_lead120_within_600s": (120, 600)}
SHORT = {"Detector 30 s": "det", "Short-Term 5 min": "st", "Clinical 10 min": "cl", "Early Warning 2-12 min": "ew", "Monitor 20 min": "mo"}
CORE = ['rr_n', 'rr_mean', 'rr_median', 'rr_sdnn', 'rr_cv', 'rr_iqr', 'rr_skew', 'rr_kurt', 'rr_min', 'rr_max', 'rr_range', 'rr_p5',
        'rr_p95', 'rr_frac_short', 'rr_frac_long', 'rr_rmssd', 'rr_pnn50', 'drr_std', 'drr_max', 'drr_p95', 'rr_jump_rate',
        'rr_mean_diff', 'rr_sd_diff', 'rr_sd1', 'rr_sd2', 'rr_sd1_sd2']
DYN = ["rr_mean", "rr_sdnn", "rr_rmssd", "rr_cv", "rr_jump_rate", "rr_sd1", "rr_sd2", "rr_pnn50", "rr_range", "drr_std", "drr_max", "rr_mean_diff"]
_M = {}


def models():
    if not _M:
        from common import FEATS
        _M["feats"] = FEATS
        _M["hz"] = joblib.load(os.path.join(OUT, "models", "hazard_A.joblib"))["model"]
        _M["s2"] = joblib.load(os.path.join(OUT, "models", "stage2_A_insample_hazard.joblib"))["models"]
    return _M


def compute_hrv(rr):  # identical to the dataset builders
    rr = np.asarray(rr, dtype=float); rr = rr[(rr >= 0.25) & (rr <= 2.0)]; n = len(rr)
    if n < 10: return [np.nan] * len(CORE)
    drr = np.diff(rr)
    sd1 = np.sqrt(0.5) * np.std(drr, ddof=1) if len(drr) > 1 else np.nan
    sd2_sq = max(0, 2 * np.var(rr, ddof=1) - 0.5 * np.var(drr, ddof=1)) if len(drr) > 1 else np.nan
    sd2 = np.sqrt(sd2_sq) if sd2_sq is not None else np.nan
    m = np.mean(rr); sd = np.std(rr, ddof=1)
    return [n, m, np.median(rr), sd, sd / m if m > 0 else np.nan, np.percentile(rr, 75) - np.percentile(rr, 25), float(skew(rr)),
            float(kurtosis(rr)), np.min(rr), np.max(rr), np.max(rr) - np.min(rr), np.percentile(rr, 5), np.percentile(rr, 95),
            np.mean(rr < 0.30), np.mean(rr > 1.50), np.sqrt(np.mean(drr ** 2)) if len(drr) else np.nan,
            np.mean(np.abs(drr) > 0.05) if len(drr) else np.nan, np.std(drr, ddof=1) if len(drr) > 1 else np.nan,
            np.max(np.abs(drr)) if len(drr) else np.nan, np.percentile(np.abs(drr), 95) if len(drr) else np.nan,
            np.mean(np.abs(drr) > 0.30) if len(drr) else np.nan, np.mean(np.abs(drr)) if len(drr) else np.nan,
            np.std(drr, ddof=1) if len(drr) > 1 else np.nan, sd1, sd2, sd1 / sd2 if (sd2 is not None and sd2 > 0) else np.nan]


def trends(df):
    pos = df.groupby("tl", sort=False).cumcount().to_numpy(); out = {}; tt = np.arange(K, dtype=float); tc = tt - tt.mean(); den = (tc ** 2).sum()
    for c in DYN:
        x = df[c].to_numpy(dtype=float)
        if len(x) < K:
            for s in ("rollmean", "rollstd", "rollmin", "rollmax", "slope", "delta"): out[f"{c}_{s}{K}"] = np.full(len(x), np.nan)
            continue
        Wm = swv(x, K); pad = np.full(K - 1, np.nan); ok = pos >= K - 1
        for s, v in {"rollmean": Wm.mean(1), "rollstd": Wm.std(1), "rollmin": Wm.min(1), "rollmax": Wm.max(1), "slope": (Wm - Wm.mean(1, keepdims=True)) @ tc / den}.items():
            v = np.concatenate([pad, v]); v[~ok] = np.nan; out[f"{c}_{s}{K}"] = v
        dd = np.full(len(x), np.nan); dd[K:] = x[K:] - x[:-K]; dd[pos < K] = np.nan; out[f"{c}_delta{K}"] = dd
    return pd.DataFrame(out, index=df.index)


def score(df):
    """trends -> hazard -> no-signal rule -> in-sample Stage 2 -> rollmax-6, all per df.tl; returns compact score table."""
    M = models(); df = df.sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
    df = pd.concat([df, trends(df)], axis=1)
    okb = df[CORE].notna().all(axis=1).values; p = np.full(len(df), np.nan)
    if okb.any(): p[okb] = M["hz"].predict_proba(df.loc[okb, CORE])[:, 1]
    df["haz20_last"] = p
    df["haz20_max_5m"] = pd.Series(p).groupby(df.tl.values).transform(lambda s: s.rolling(30, min_periods=1).max()).values
    df["haz_sdnn_interaction"] = df.haz20_max_5m * df.rr_sdnn; df["haz_stability_interaction"] = df.haz20_max_5m * df.rr_sdnn_rollstd6
    # scoring rule (no imputation): each model scores a window iff every feature it USES is available
    from common import predict_used
    out = df[["UID", "tl", "seg", "win_end_sec", "tte_end", "next_onset", "q_share"] + list(LABELS)].copy(); anyok = np.zeros(len(df), bool)
    for m, s in SHORT.items():
        okm, pm = predict_used(M["s2"][m], df, M["feats"]); q = np.full(len(df), np.nan); q[okm] = pm
        q = pd.Series(q).groupby(df.tl.values).transform(lambda z: z.rolling(6, min_periods=1).max()).to_numpy(copy=True)
        q[~okm] = np.nan; out[f"ins_{s}"] = q.astype(np.float32); anyok |= okm
    out["ok"] = anyok   # scored by at least one model; evaluation uses each model's own scored windows (score not NaN)
    for c in ("tte_end", "next_onset", "q_share"): out[c] = out[c].astype(np.float32)
    return out


def process_patient(u):
    pdir = next((p for p in (os.path.join(BASE, u[:3], u), os.path.join(BASE, u)) if os.path.isdir(p)), None)
    if pdir is None: return None
    rows = []; st = dict(UID=u, segments=0, raw_af_blocks=0, episodes=0, af_s=0.0, s=0.0, q=0, beats=0)
    for seg in sorted(f[:-4] for f in os.listdir(pdir) if f.endswith(".atr")):
        try: a = wfdb.rdann(os.path.join(pdir, seg), "atr"); fs = wfdb.rdheader(os.path.join(pdir, seg)).fs
        except Exception: continue
        sym = np.array(a.symbol); t = np.asarray(a.sample, float) / fs; aux = list(a.aux_note)
        isb = np.isin(sym, ["N", "S", "V", "Q"]); bt, bs = t[isb], sym[isb]
        if len(bt) < 50: continue
        rr = np.diff(bt); rt = bt[1:]
        rm = [(t[i], aux[i]) for i in range(len(aux)) if aux[i] and aux[i] != "None"]
        raw = [(x0, rm[k + 1][0] if k + 1 < len(rm) else bt[-1]) for k, (x0, x) in enumerate(rm) if x.startswith("(AFIB")]
        ep = []
        for s0, e0 in sorted(raw):
            if ep and s0 - ep[-1][1] < MERGE_GAP: ep[-1] = (ep[-1][0], max(ep[-1][1], e0))
            else: ep.append((s0, e0))
        st["segments"] += 1; st["raw_af_blocks"] += len(raw); st["episodes"] += len(ep); st["af_s"] += sum(e - s for s, e in ep)
        st["s"] += bt[-1] - bt[0]; st["q"] += int((bs == "Q").sum()); st["beats"] += len(bs)
        es = np.array([s for s, _ in ep]); ee = np.array([e for _, e in ep])
        def in_af(x):
            if not len(es): return np.zeros(len(x), bool)
            j = np.searchsorted(es, x, side="right") - 1; return (j >= 0) & (x <= ee[np.maximum(j, 0)])
        ws = np.arange(bt[0], bt[-1] - WIN, STEP); ws = ws[~(in_af(ws) | in_af(ws + WIN / 2))]; we = ws + WIN
        if len(es):
            j = np.searchsorted(es, we, side="right"); nx = np.where(j < len(es), es[np.minimum(j, len(es) - 1)], np.nan)
        else: nx = np.full(len(we), np.nan)
        lo = np.searchsorted(rt, ws); hi = np.searchsorted(rt, we); qlo = np.searchsorted(bt, ws); qhi = np.searchsorted(bt, we)
        qc = np.r_[0, np.cumsum(bs == "Q")]
        for k in range(len(ws)):
            rows.append([u, seg, ws[k], we[k], nx[k], nx[k] - we[k], (qc[qhi[k]] - qc[qlo[k]]) / max(qhi[k] - qlo[k], 1)] + compute_hrv(rr[lo[k]:hi[k]]))
    if not rows: return None
    df = pd.DataFrame(rows, columns=["UID", "seg", "win_start_sec", "win_end_sec", "next_onset", "tte_end", "q_share"] + CORE)
    for lbl, (lead, h) in LABELS.items(): df[lbl] = ((df.tte_end > lead) & (df.tte_end <= lead + h)).astype(np.int8)
    df["tl"] = df.UID + "|" + df.seg
    return df, score(df.copy()), st


if __name__ == "__main__":
    t0 = time.time()
    ids = pd.read_csv(os.path.join(STG, "data_cohorts", "icentia_final_cohort_ids.csv"), dtype={"UID": str})
    grp = dict(zip(ids.UID, ids.group)); todo = list(ids.UID)
    if len(sys.argv) > 1: todo = todo[:int(sys.argv[1]) // 2] + todo[-(int(sys.argv[1]) // 2):]   # test mode: first AF + last nonAF
    SOUT = os.path.join(IOUT, "scores"); os.makedirs(SOUT, exist_ok=True)
    sts, part, wbuf, sbuf = [], 0, [], []
    def flush():
        global part
        pd.concat(wbuf).to_parquet(os.path.join(WOUT, f"part-{part:03d}.parquet"), index=False)
        s = pd.concat(sbuf, ignore_index=True); s["group"] = s.UID.map(grp); s.to_parquet(os.path.join(SOUT, f"part-{part:03d}.parquet"), index=False)
        wbuf.clear(); sbuf.clear(); part += 1
    with Pool(6) as pool:
        for i, r in enumerate(pool.imap_unordered(process_patient, todo, chunksize=2)):
            if r is None: continue
            df, sc, st = r; wbuf.append(df); sbuf.append(sc); sts.append(st)
            if len(wbuf) >= 50: flush()
            if (i + 1) % 50 == 0: print(f"{i+1}/{len(todo)} patients  [{time.time()-t0:.0f}s]", flush=True)
    if wbuf: flush()
    st = pd.DataFrame(sts); st["group"] = st.UID.map(grp); st.to_csv(os.path.join(IOUT, "patient_stats.csv"), index=False)
    for g, s in st.groupby("group"):
        print(f"{g}: {len(s)} pts | raw AF blocks {s.raw_af_blocks.sum():,} -> episodes {s.episodes.sum():,} | AF time {s.af_s.sum()/s.s.sum()*100:.1f}% | Q beats {s.q.sum()/s.beats.sum()*100:.1f}%")
    print(f"done  [{time.time()-t0:.0f}s]")
