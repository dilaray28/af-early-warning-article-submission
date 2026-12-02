"""External window files (LTAFDB, MIT-BIH, CPSC2021, LT-ECG, LT-PPG) with 7 base RR features recomputed from the raw
beats using the training (SHDB-AF) definitions, so that every dataset uses the same feature definitions:
rr_skew / rr_kurt (unbiased), rr_frac_short (RR < 0.8 x median), rr_frac_long (RR > 1.2 x median), rr_jump_rate
(|dRR| > 0.05 s), rr_mean_diff / rr_sd_diff (second half of the window minus first half).
Check: the dataset's original definitions must reproduce the stored values for every window, otherwise the file is
not written. Output: run_output/windows/<dataset>_windows.parquet. Usage: F3_external_windows.py [dataset ...]"""
import os, sys, time
import numpy as np, pandas as pd, wfdb, h5py, scipy.io
from scipy.stats import skew, kurtosis
from scipy.signal import butter, filtfilt, find_peaks
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "main"))
import paths
sys.stdout.reconfigure(encoding="utf-8"); t0 = time.time()
D = "C:/Users/<user>/Downloads/"; ZEN = D + "mimic_perform_af/"; H = paths.HEART
SEVEN = ["rr_skew", "rr_kurt", "rr_frac_short", "rr_frac_long", "rr_jump_rate", "rr_mean_diff", "rr_sd_diff"]
ORIG = {"LTAFDB": H + r"\ltafdb_windows.parquet", "MIT-BIH": H + r"\mitbih_afdb_windows.parquet",
        "CPSC2021": H + r"\cpsc2021_windows.parquet", "LT-ECG": H + r"\zenodo_ecgppg_windows.parquet",
        "LT-PPG": H + r"\zenodo_ppg_windows.parquet"}


def seven(rr):
    x = rr[(rr >= 0.25) & (rr <= 2.0)]
    if len(x) < 10: return [np.nan] * 7, [np.nan] * 7
    d = np.diff(x); md = np.median(x); h = len(x) // 2; a, b = x[:h], x[h:]
    E = [float(skew(x)), float(kurtosis(x)), np.mean(x < 0.30), np.mean(x > 1.50), np.mean(np.abs(d) > 0.30), np.mean(np.abs(d)),
         np.std(d, ddof=1)]
    S = [float(skew(x, bias=False)), float(kurtosis(x, bias=False)), np.mean(x < 0.8 * md), np.mean(x > 1.2 * md),
         np.mean(np.abs(d) > 0.05), b.mean() - a.mean(), b.std(ddof=1) - a.std(ddof=1)]
    return E, S


# ---- beat loaders: return (rr, time of each rr) exactly as the original builder; windows take rr with time in [ws, we)
def ld_ltafdb(rec):
    for k in range(5):
        try: q = wfdb.rdann(rec, "qrs", pn_dir="ltafdb"); break
        except Exception as e:
            if k == 4: raise
            time.sleep(10)
    bt = q.sample.astype(float) / 128; return np.diff(bt), bt[1:]


def ld_mitbih(rec):
    bt = wfdb.rdann(D + "mit-bih-atrial-fibrillation-database-1.0.0/files/" + rec, "qrs").sample / 250; return np.diff(bt), bt[1:]


def ld_cpsc(rec):
    bt = wfdb.rdann(D + "CPSC2021-1.0.0/data/" + rec, "atr").sample / 200; return np.diff(bt), bt[1:]


def ld_ltecg(pid):  # preprocess_zenodo_ecgppg.py / patch_zenodo_028.py: stored 'rr' array, time = QRSindex / 500
    p = ZEN + f"{pid}_ECG.mat"
    try:
        with h5py.File(p, "r") as f: rr = f["rr"][:, 0].astype(float); qrs = f["QRSindex"][:, 0].astype(float); af = f["AF_annotation"][:, 0]
    except Exception:
        m = scipy.io.loadmat(p); rr = m["rr"][0].astype(float); qrs = m["QRSindex"][0].astype(float); af = m["AF_annotation"][0]
    n = min(len(qrs), len(rr), len(af)); return rr[:n], qrs[:n] / 500


def _hstr(f, ref): return "".join(chr(int(c)) for c in f[ref][()].flatten())
def _tsec(day, t): h, m, s = map(int, t.strip().split(":")); return (int(day.strip()) - 1) * 86400 + h * 3600 + m * 60 + s


def ld_ltppg(pid):  # preprocess_zenodo_ppg.py process_patient(), beat part
    with h5py.File(ZEN + f"{pid}_ECG.mat", "r") as f:
        e0 = _tsec("".join(chr(int(c[0])) for c in f["recording_startday"][:]), "".join(chr(int(c[0])) for c in f["recording_starttime"][:]))
    T, R = [], []
    with h5py.File(ZEN + f"{pid}_PPG.mat", "r") as f:
        for i in range(f["PPG_GREEN"].shape[0]):
            off = _tsec(_hstr(f, f["recording_startday"][i, 0]), _hstr(f, f["recording_starttime"][i, 0])) - e0
            sig = f[f["PPG_GREEN"][i, 0]][()].flatten().astype(float)
            if len(sig) < 100 * 30: continue
            try:
                b, a = butter(4, [0.5 / 50, 8.0 / 50], btype="band"); fl = filtfilt(b, a, sig)
                pk, _ = find_peaks(fl, distance=int(0.3 * 100), prominence=np.std(fl) * 0.3)
            except Exception: continue
            if len(pk) < 10: continue
            pt = pk / 100 + off; R.append(np.diff(pt)); T.append(pt[1:])
    t = np.concatenate(T); r = np.concatenate(R); o = np.argsort(t); return r[o], t[o]


CFG = {"LTAFDB": ("UID", ld_ltafdb, str), "MIT-BIH": ("UID", ld_mitbih, str), "CPSC2021": ("record_id", ld_cpsc, str),
       "LT-ECG": ("UID", ld_ltecg, lambda u: str(u).replace("patient_", "")), "LT-PPG": ("UID", ld_ltppg, lambda u: str(u).replace("patient_", ""))}
todo = sys.argv[1:] or list(CFG)
os.makedirs(os.path.join(paths.OUT, "windows"), exist_ok=True)
rep = os.path.join(paths.OUT, "results", "external_windows_features.md")
L = [f"# F3: external windows, 7 features under the training definitions ({time.strftime('%Y-%m-%d %H:%M')})", "",
     "| Dataset | Windows | Records | E reproduces stored 7 features (non-NaN cells) | NaN pattern equal | max abs(E - stored) | Written |", "|---|---|---|---|---|---|---|"]
bad = []
for name in todo:
    key, load, conv = CFG[name]; st = pd.read_parquet(ORIG[name]); n = len(st)
    E = np.full((n, 7), np.nan); S = np.full((n, 7), np.nan)
    for k, idx in st.groupby(st[key].astype(str)).indices.items():
        rr, rt = load(conv(k))
        if not np.all(np.diff(rt) >= 0): o = np.argsort(rt, kind="stable"); rr, rt = rr[o], rt[o]
        lo = np.searchsorted(rt, st.win_start_sec.values[idx], side="left"); hi = np.searchsorted(rt, st.win_end_sec.values[idx], side="left")
        for j, (l, h) in enumerate(zip(lo, hi)): E[idx[j]], S[idx[j]] = seven(rr[l:h])
    stv = st[SEVEN].to_numpy(float); both = ~np.isnan(stv) & ~np.isnan(E)
    share = np.isclose(E[both], stv[both], rtol=0, atol=1e-9).mean() if both.any() else np.nan
    nanok = bool((np.isnan(stv) == np.isnan(E)).all()); mx = float(np.max(np.abs(E[both] - stv[both]))) if both.any() else np.nan
    ok = nanok and share == 1.0
    if ok:
        out = st.copy()
        for i, c in enumerate(SEVEN): out[c] = S[:, i]
        out.to_parquet(os.path.join(paths.OUT, "windows", f"{name}_windows.parquet"), index=False)
    else: bad.append(name)
    L.append(f"| {name} | {n:,} | {st[key].nunique()} | {share*100:.4f}% | {nanok} | {mx:.1e} | {'yes' if ok else 'NO'} |")
    print(L[-1], f"[{time.time()-t0:.0f}s]", flush=True)
L += ["", f"Failed (not written): {bad or 'none'}"]
open(rep, "a" if os.path.exists(rep) and len(todo) < len(CFG) else "w", encoding="utf-8").write("\n".join(L) + "\n")
sys.exit(1 if bad else 0)
