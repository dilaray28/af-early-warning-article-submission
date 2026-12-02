"""C1: CPSC2021 window file with AF taken from the rhythm annotations.
In CPSC2021, AF and atrial flutter are marked by the rhythm flags '(AFIB' / '(AFL' (start) and '(N' (end) in aux_note, as
read by the dataset's own scoring code (python_entry/score_2021.py); the beat symbol 'A' is an atrial premature beat.
  mode "afonly": AF = '(AFIB' until the next '(N' (or the record end); atrial flutter counts as non-AF rhythm.
                 Output: run_output/cpsc2021_af_only/windows_all/CPSC2021-AF_windows.parquet
  mode "afib"  : AF = '(AFIB' or '(AFL'. Output: run_output/cpsc2021_afib/windows_all/CPSC2021-AFIB_windows.parquet
  mode "check" : AF = runs of >= 5 beats with symbol 'A' (all annotation samples as beats); reproduces the stored file
                 run_output/windows/CPSC2021_windows.parquet (same windows, time to onset, 26 base RR features).
Rules in all modes: intervals <= 2 s apart are merged; beats = beat annotations only (rhythm flags are not beats);
120-s windows every 10 s from the first beat; a window is skipped if its start or midpoint lies in AF; RR 0.25-2.0 s,
>= 10 RR; time to the next AF start measured from the window start; 7 features under the training definitions
(external_features/F3_external_windows.py). Existing outputs are not overwritten."""
import os, sys, glob, time
import numpy as np, pandas as pd, wfdb
from scipy.stats import skew, kurtosis
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__)); RUN = os.path.abspath(os.path.join(HERE, "..", "..", "run_output"))
D = r"C:\Users\<user>\Downloads\CPSC2021-1.0.0\data"; MODE = sys.argv[1] if len(sys.argv) > 1 else "afib"; assert MODE in ("afib", "check", "afonly")
# mode "afonly": as "afib" but only '(AFIB' counts as AF (atrial flutter is non-AF rhythm, as in SHDB-AF, LTAFDB, MIT-BIH
# and Icentia11k); output run_output/cpsc2021_af_only/windows_all/CPSC2021-AF_windows.parquet
FOLDER, NAME, AF_FLAGS = ("cpsc2021_af_only", "CPSC2021-AF", ("(AFIB",)) if MODE == "afonly" else ("cpsc2021_afib", "CPSC2021-AFIB", ("(AFIB", "(AFL"))
OUTD = os.path.join(RUN, FOLDER, "windows_all"); OUTF = os.path.join(OUTD, f"{NAME}_windows.parquet")
if MODE != "check": assert not os.path.exists(OUTF), "exists - not overwriting"
FS, WIN, STEP, RR_MIN, RR_MAX, MIN_BEATS = 200, 120, 10, 0.25, 2.00, 10
exec(open(os.path.join(HERE, "..", "library", "window_hrv.py"), encoding="utf-8").read())
SEVEN = ["rr_skew", "rr_kurt", "rr_frac_short", "rr_frac_long", "rr_jump_rate", "rr_mean_diff", "rr_sd_diff"]


def seven_training(rr):   # external_features/F3_external_windows.py, definition S
    x = rr[(rr >= RR_MIN) & (rr <= RR_MAX)]
    if len(x) < 10: return [np.nan] * 7
    d = np.diff(x); md = np.median(x); h = len(x) // 2; a, b = x[:h], x[h:]
    return [float(skew(x, bias=False)), float(kurtosis(x, bias=False)), np.mean(x < 0.8 * md), np.mean(x > 1.2 * md),
            np.mean(np.abs(d) > 0.05), b.mean() - a.mean(), b.std(ddof=1) - a.std(ddof=1)]


def merge(iv):
    out = []
    for s, e in iv:
        if out and s <= out[-1][1] + 2.0: out[-1] = (out[-1][0], max(out[-1][1], e))
        else: out.append((s, e))
    return out


def intervals_A(bt, sym):
    isA = sym == "A"; ch = np.flatnonzero(np.diff(np.r_[0, isA.astype(int), 0]))
    return merge([(bt[i], bt[j - 1]) for i, j in zip(ch[::2], ch[1::2]) if j - i >= 5])


def intervals_flags(t_all, aux, t_last):
    st = t_all[np.isin(aux, AF_FLAGS)]; en = t_all[aux == "(N"]; iv = []
    for s in st:
        e = en[en > s]; iv.append((s, e[0] if len(e) else t_last))
    return merge(sorted(iv))


rows = []; t0 = time.time(); n_rec = 0; info = []
for h in sorted(glob.glob(os.path.join(D, "Training_set_*", "*.hea"))):
    p = h[:-4]; name = os.path.basename(p); rid = os.path.basename(os.path.dirname(p)) + "/" + name; uid = "patient_" + name.split("_")[1]
    a = wfdb.rdann(p, "atr"); t_all = a.sample.astype(float) / FS; sym = np.array(a.symbol); aux = np.array([x.strip("\x00 ") for x in a.aux_note])
    if MODE == "check": bt = t_all; iv = intervals_A(bt, sym)
    else: bt = t_all[sym != "+"]; iv = intervals_flags(t_all, aux, t_all[-1]) if len(t_all) else []
    if len(bt) < 20: continue
    rr_all = np.diff(bt); rr_t = bt[1:]; S = np.array([x[0] for x in iv], dtype=float); E = np.array([x[1] for x in iv], dtype=float)

    def in_af(t):
        if not len(S): return np.zeros(len(t), bool)
        k = np.searchsorted(S, t, side="right") - 1; return (k >= 0) & (t <= E[np.maximum(k, 0)])

    ws = np.arange(bt[0], bt[-1] - WIN, STEP); keep = ~(in_af(ws) | in_af(ws + WIN / 2)); ws = ws[keep]
    info.append(dict(record_id=rid, UID=uid, cls=(wfdb.rdheader(p).comments or [""])[0], af_intervals=len(iv), af_seconds=float(np.sum(E - S)) if len(S) else 0.0,
                     record_seconds=bt[-1] - bt[0], windows=len(ws)))
    if not len(ws): continue
    n_rec += 1; tte = np.full(len(ws), np.nan)
    if len(S):
        j = np.searchsorted(S, ws, side="right"); has = j < len(S); tte[has] = S[j[has]] - ws[has]
    lo = np.searchsorted(rr_t, ws, side="left"); hi = np.searchsorted(rr_t, ws + WIN, side="left")
    for k in range(len(ws)):
        rr = rr_all[lo[k]:hi[k]]; f = compute_hrv(rr); s7 = seven_training(rr)
        for c, v in zip(SEVEN, s7): f[c] = v
        rows.append({"UID": uid, "record_id": rid, "win_start_sec": ws[k], "win_end_sec": ws[k] + WIN, "at_risk": 1, "time_to_next_af_sec": tte[k], **f, "rr_apen": 0.0})
    if n_rec % 200 == 0: print(f"{n_rec} records, {len(rows):,} windows [{time.time()-t0:.0f}s]", flush=True)
df = pd.DataFrame(rows); I = pd.DataFrame(info)
print(f"mode {MODE}: {len(df):,} windows, {df.UID.nunique()} patients, {df.record_id.nunique()} records [{time.time()-t0:.0f}s]")
if MODE == "check":
    st = pd.read_parquet(os.path.join(RUN, "windows", "CPSC2021_windows.parquet"), columns=["UID", "record_id", "win_start_sec", "time_to_next_af_sec"] + CORE_FEATS)
    st["k"] = st.win_start_sec.round(3); df["k"] = df.win_start_sec.round(3)
    m = st.merge(df, on=["record_id", "k"], how="outer", suffixes=("_s", "_n"), indicator=True)
    print("windows: stored", len(st), "rebuilt", len(df), "| merge:", m._merge.value_counts().to_dict())
    b = m[m._merge == "both"]; x, y = b.time_to_next_af_sec_s.values, b.time_to_next_af_sec_n.values
    print("time to onset: same NaN pattern", bool((np.isnan(x) == np.isnan(y)).all()), "| max abs diff", float(np.nanmax(np.abs(x - y))))
    nbad = 0
    for c in CORE_FEATS:
        x, y = b[c + "_s"].values.astype(float), b[c + "_n"].values.astype(float); ok = ~np.isnan(x) & ~np.isnan(y)
        d = np.abs(x[ok] - y[ok]); bad = int((np.isnan(x) != np.isnan(y)).sum())
        if bad or (len(d) and d.max() > 1e-9): nbad += 1; print(f"  {c}: max abs diff {d.max():.2e}, NaN mismatches {bad}")
    print(f"check finished: {len(CORE_FEATS) - nbad} of {len(CORE_FEATS)} base features identical")
else:
    os.makedirs(OUTD, exist_ok=True); df.to_parquet(OUTF, index=False); I.to_csv(os.path.join(OUTD, f"{NAME}_records.csv"), index=False)
    on = df.dropna(subset=["time_to_next_af_sec"]); o = (on.win_start_sec + on.time_to_next_af_sec).round(2)
    print(f"written {OUTF}")
    print(I.groupby("cls").agg(records=("record_id", "size"), records_with_windows=("windows", lambda x: int((x > 0).sum())), patients=("UID", "nunique"),
                               windows=("windows", "sum"), af_intervals=("af_intervals", "sum")).to_string())
    print(f"AF onsets with at least one earlier window: {pd.Series(list(zip(on.record_id, o))).nunique()} in {on.record_id.nunique()} records, {on.UID.nunique()} patients")
