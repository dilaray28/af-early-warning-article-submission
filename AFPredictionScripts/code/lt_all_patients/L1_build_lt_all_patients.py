"""L1: LT-ECG and LT-PPG window files with all patients.
The stored window files lack eight patients:
  028                 - ECG file in the older MATLAB format (89 AF episodes)
  014, 015, 030, 038  - no AF run of >= 5 beats
  004, 029, 042       - LT-PPG only (ECG windows exist)
Window rules, as in the stored files: AF = runs of >= 5 AF-labeled beats, runs <= 2 s apart merged; 120-s windows
every 10 s; RR 0.25-2.0 s, >= 10 RR; time to the next AF start from the window start; ECG: window skipped if its start
or midpoint lies in AF, RR = stored 'rr' at the beat times; PPG: window skipped if its start lies in AF, pulse
intervals from PPG_GREEN peaks (0.5-8 Hz band-pass, minimum distance 0.3 s, prominence 0.3 SD), PPG sessions placed on
the ECG clock. 7 features under the training definitions (external_features/F3_external_windows.py).
  mode "check": rebuild patients that are in the stored files and compare with run_output/windows/LT-*_windows.parquet
  mode "build": build the eight patients and write stored + new patients to
                run_output/lt_all_patients/windows_all/LT-ECG-ALL_windows.parquet and LT-PPG-ALL_windows.parquet
                (not overwritten)."""
import os, sys, time
import numpy as np, pandas as pd, h5py, scipy.io
from scipy.stats import skew, kurtosis
from scipy.signal import butter, filtfilt, find_peaks
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__)); RUN = os.path.abspath(os.path.join(HERE, "..", "..", "run_output"))
D = r"C:\Users\<user>\Downloads\mimic_perform_af"; MODE = sys.argv[1] if len(sys.argv) > 1 else "build"; assert MODE in ("build", "check")
OUTD = os.path.join(RUN, "lt_all_patients", "windows_all")
WIN, STEP, RR_MIN, RR_MAX, MIN_BEATS = 120, 10, 0.25, 2.00, 10
CORE_FEATS = ["rr_n", "rr_mean", "rr_median", "rr_sdnn", "rr_cv", "rr_iqr", "rr_skew", "rr_kurt", "rr_min", "rr_max", "rr_range", "rr_p5", "rr_p95", "rr_frac_short",
              "rr_frac_long", "rr_rmssd", "rr_pnn50", "drr_std", "drr_max", "drr_p95", "rr_jump_rate", "rr_mean_diff", "rr_sd_diff", "rr_sd1", "rr_sd2", "rr_sd1_sd2"]
exec(open(os.path.join(HERE, "..", "library", "window_hrv.py"), encoding="utf-8").read())
SEVEN = ["rr_skew", "rr_kurt", "rr_frac_short", "rr_frac_long", "rr_jump_rate", "rr_mean_diff", "rr_sd_diff"]
COLS = ["UID", "record_id", "win_start_sec", "win_end_sec", "at_risk", "time_to_next_af_sec"] + CORE_FEATS


def seven_training(rr):   # external_features/F3_external_windows.py, definition S
    x = rr[(rr >= RR_MIN) & (rr <= RR_MAX)]
    if len(x) < 10: return [np.nan] * 7
    d = np.diff(x); md = np.median(x); h = len(x) // 2; a, b = x[:h], x[h:]
    return [float(skew(x, bias=False)), float(kurtosis(x, bias=False)), np.mean(x < 0.8 * md), np.mean(x > 1.2 * md),
            np.mean(np.abs(d) > 0.05), b.mean() - a.mean(), b.std(ddof=1) - a.std(ddof=1)]


def _str(v):
    v = np.asarray(v)
    if v.dtype.kind in "US": return str(v.flatten()[0])
    return "".join(chr(int(c)) for c in v.flatten())


def _tsec(day, t): h, m, s = map(int, t.strip().split(":")); return (int(day.strip()) - 1) * 86400 + h * 3600 + m * 60 + s


def load_ecg(pid):
    p = os.path.join(D, f"{pid}_ECG.mat")
    try:
        with h5py.File(p, "r") as f:
            rr = f["rr"][:, 0].astype(float); q = f["QRSindex"][:, 0].astype(float); af = f["AF_annotation"][:, 0].astype(float)
            day = _str(f["recording_startday"][:]); tm = _str(f["recording_starttime"][:])
    except OSError:   # older MATLAB format: read only the small variables
        m = scipy.io.loadmat(p, variable_names=["rr", "QRSindex", "AF_annotation", "recording_startday", "recording_starttime"])
        rr = m["rr"][0].astype(float); q = m["QRSindex"][0].astype(float); af = m["AF_annotation"][0].astype(float)
        day = _str(m["recording_startday"]); tm = _str(m["recording_starttime"])
    return rr, q / 500, af, _tsec(day, tm)


def af_intervals(bt, af):
    x = af == 1; ch = np.flatnonzero(np.diff(np.r_[0, x.astype(int), 0])); iv = []
    for i, j in zip(ch[::2], ch[1::2]):
        if j - i >= 5:
            if iv and bt[i] <= iv[-1][1] + 2.0: iv[-1] = (iv[-1][0], max(iv[-1][1], bt[j - 1]))
            else: iv.append((bt[i], bt[j - 1]))
    return np.array([x[0] for x in iv], dtype=float), np.array([x[1] for x in iv], dtype=float)


def windows(pid, rr_all, rr_t, S, E, midpoint):
    def in_af(t):
        if not len(S): return np.zeros(len(t), bool)
        k = np.searchsorted(S, t, side="right") - 1; return (k >= 0) & (t <= E[np.maximum(k, 0)])
    ws = np.arange(rr_t[0], rr_t[-1] - WIN, STEP); keep = ~in_af(ws)
    if midpoint: keep &= ~in_af(ws + WIN / 2)
    ws = ws[keep]; tte = np.full(len(ws), np.nan)
    if len(S):
        j = np.searchsorted(S, ws, side="right"); has = j < len(S); tte[has] = S[j[has]] - ws[has]
    lo = np.searchsorted(rr_t, ws, side="left"); hi = np.searchsorted(rr_t, ws + WIN, side="left"); rows = []
    for k in range(len(ws)):
        rr = rr_all[lo[k]:hi[k]]; f = compute_hrv(rr)
        for c, v in zip(SEVEN, seven_training(rr)): f[c] = v
        rows.append({"UID": f"patient_{pid}", "record_id": pid, "win_start_sec": ws[k], "win_end_sec": ws[k] + WIN, "at_risk": 1, "time_to_next_af_sec": tte[k], **f})
    return pd.DataFrame(rows, columns=COLS)


def build_ecg(pid):
    rr, bt, af, _ = load_ecg(pid); n = min(len(bt), len(rr), len(af)); rr, bt, af = rr[:n], bt[:n], af[:n]
    S, E = af_intervals(bt, af); return windows(pid, rr, bt, S, E, midpoint=True), len(S)


def build_ppg(pid):
    rr, bt, af, e0 = load_ecg(pid); n = min(len(bt), len(af)); S, E = af_intervals(bt[:n], af[:n]); T, R = [], []
    with h5py.File(os.path.join(D, f"{pid}_PPG.mat"), "r") as f:
        for i in range(f["PPG_GREEN"].shape[0]):
            off = _tsec(_str(f[f["recording_startday"][i, 0]][()]), _str(f[f["recording_starttime"][i, 0]][()])) - e0
            sig = f[f["PPG_GREEN"][i, 0]][()].flatten().astype(float)
            if len(sig) < 100 * 30: continue
            try:
                b, a = butter(4, [0.5 / 50, 8.0 / 50], btype="band"); fl = filtfilt(b, a, sig)
                pk, _ = find_peaks(fl, distance=int(0.3 * 100), prominence=np.std(fl) * 0.3)
            except Exception: continue
            if len(pk) < 10: continue
            pt = pk / 100 + off; R.append(np.diff(pt)); T.append(pt[1:])
    if not T: return pd.DataFrame(columns=COLS), len(S)
    t = np.concatenate(T); r = np.concatenate(R); o = np.argsort(t, kind="stable"); t, r = t[o], r[o]
    if len(t) < 20: return pd.DataFrame(columns=COLS), len(S)
    return windows(pid, r, t, S, E, midpoint=False), len(S)


def compare(name, new, stored):
    a = stored.assign(k=stored.win_start_sec.round(3)); b = new.assign(k=new.win_start_sec.round(3))
    m = a.merge(b, on=["UID", "k"], how="outer", suffixes=("_s", "_n"), indicator=True); both = m[m._merge == "both"]
    x, y = both.time_to_next_af_sec_s.values.astype(float), both.time_to_next_af_sec_n.values.astype(float)
    tte_ok = bool((np.isnan(x) == np.isnan(y)).all()) and (not np.isfinite(x).any() or float(np.nanmax(np.abs(x - y))) < 1e-6); nbad = 0
    for c in CORE_FEATS:
        x, y = both[c + "_s"].values.astype(float), both[c + "_n"].values.astype(float); ok = ~np.isnan(x) & ~np.isnan(y)
        if (np.isnan(x) != np.isnan(y)).any() or (ok.any() and np.abs(x[ok] - y[ok]).max() > 1e-9): nbad += 1
    print(f"CHECK {name}: stored {len(a):,} rebuilt {len(b):,} windows | only stored {(m._merge == 'left_only').sum()} | only rebuilt {(m._merge == 'right_only').sum()} | "
          f"time to onset identical {tte_ok} | base features identical {len(CORE_FEATS) - nbad} of {len(CORE_FEATS)}", flush=True)


t0 = time.time(); ST = {n: pd.read_parquet(os.path.join(RUN, "windows", f"{n}_windows.parquet"), columns=COLS) for n in ("LT-ECG", "LT-PPG")}
for n in ST: ST[n]["UID"] = ST[n].UID.astype(str); ST[n]["record_id"] = ST[n].record_id.astype(str)
if MODE == "check":
    for pid in ("042", "036"):
        w, k = build_ecg(pid); compare(f"LT-ECG patient {pid}", w, ST["LT-ECG"][ST["LT-ECG"].UID == f"patient_{pid}"]); print(f"   [{time.time()-t0:.0f}s]", flush=True)
    for pid in ("036", "007"):
        w, k = build_ppg(pid); compare(f"LT-PPG patient {pid}", w, ST["LT-PPG"][ST["LT-PPG"].UID == f"patient_{pid}"]); print(f"   [{time.time()-t0:.0f}s]", flush=True)
else:
    os.makedirs(OUTD, exist_ok=True)
    for name, fn, pids in (("LT-ECG-ALL", build_ecg, ["028", "014", "015", "030", "038"]), ("LT-PPG-ALL", build_ppg, ["028", "014", "015", "030", "038", "004", "029", "042"])):
        outf = os.path.join(OUTD, f"{name}_windows.parquet"); assert not os.path.exists(outf), "exists - not overwriting"; new = []
        for pid in pids:
            try: w, k = fn(pid)
            except Exception as e: print(f"{name} patient {pid}: FAILED - {type(e).__name__}: {e}", flush=True); continue
            print(f"{name} patient {pid}: {len(w):,} windows, {k} AF intervals, windows with >= 30 RR {int((w.rr_n >= 30).sum()):,} [{time.time()-t0:.0f}s]", flush=True)
            if len(w): new.append(w)
        old = ST[name.replace("-ALL", "")]; allw = pd.concat([old] + new, ignore_index=True)
        assert not allw.duplicated(["UID", "win_start_sec"]).any(); allw.to_parquet(outf, index=False)
        print(f"written {outf}: {len(allw):,} windows, {allw.UID.nunique()} patients (stored {old.UID.nunique()} + added {len(new)})", flush=True)
