"""Icentia11k window files with the same 7 base RR features recomputed under the training definitions (as
F3_external_windows.py); beats from the raw annotations (symbols N, S, V, Q).
Input: run_output/icentia/windows/part-*.parquet. Output: run_output/icentia/windows_training_definitions/part-*.parquet"""
import os, sys, glob, time
import numpy as np, pandas as pd, wfdb
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "main")); sys.path.insert(0, HERE)
import paths
BASE = "C:/Users/<user>/Downloads/icentia11k_sample"
IN = os.path.join(paths.OUT, "icentia", "windows"); DST = os.path.join(paths.OUT, "icentia", "windows_training_definitions")


def seven_fn():
    import importlib.util
    spec = importlib.util.spec_from_file_location("f3", os.path.join(HERE, "F3_external_windows.py"))
    src = open(spec.origin, encoding="utf-8").read().split("# ---- beat loaders")[0]   # definitions only, no run
    g = {"__file__": spec.origin, "__name__": "f3defs"}; exec(src, g); return g["seven"], g["SEVEN"]


def one(path):
    seven, SEVEN = seven_fn()
    w = pd.read_parquet(path); w["UID"] = w.UID.astype(str); n = len(w)
    E = np.full((n, 7), np.nan); S = np.full((n, 7), np.nan)
    for (u, seg), idx in w.groupby(["UID", "seg"]).indices.items():
        pdir = next(p for p in (os.path.join(BASE, u[:3], u), os.path.join(BASE, u)) if os.path.isdir(p))
        a = wfdb.rdann(os.path.join(pdir, seg), "atr"); fs = wfdb.rdheader(os.path.join(pdir, seg)).fs
        sym = np.array(a.symbol); t = np.asarray(a.sample, float) / fs; bt = t[np.isin(sym, ["N", "S", "V", "Q"])]
        rr = np.diff(bt); rt = bt[1:]
        lo = np.searchsorted(rt, w.win_start_sec.values[idx]); hi = np.searchsorted(rt, w.win_end_sec.values[idx])
        for j, (l, h) in enumerate(zip(lo, hi)): E[idx[j]], S[idx[j]] = seven(rr[l:h])
    stv = w[SEVEN].to_numpy(float); both = ~np.isnan(stv) & ~np.isnan(E)
    share = float(np.isclose(E[both], stv[both], rtol=0, atol=1e-9).mean()); nanok = bool((np.isnan(stv) == np.isnan(E)).all())
    mx = float(np.max(np.abs(E[both] - stv[both]))); ok = nanok and share == 1.0
    if ok:
        for i, c in enumerate(SEVEN): w[c] = S[:, i]
        w.to_parquet(os.path.join(DST, os.path.basename(path)), index=False)
    return os.path.basename(path), n, w.UID.nunique(), share, nanok, mx, ok


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); t0 = time.time(); os.makedirs(DST, exist_ok=True)
    parts = sorted(glob.glob(os.path.join(IN, "part-*.parquet"))); R = []
    with Pool(6) as pool:
        for i, r in enumerate(pool.imap_unordered(one, parts)):
            R.append(r); print(f"{i+1}/{len(parts)} {r[0]} {r[1]:,} windows, {r[2]} pts | E match {r[3]*100:.4f}% NaN ok {r[4]} max {r[5]:.1e} | written {r[6]}  [{time.time()-t0:.0f}s]", flush=True)
    R.sort(); bad = [r[0] for r in R if not r[6]]
    L = [f"# F4: Icentia11k windows, 7 features under the training definitions ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Parts {len(R)}, windows {sum(r[1] for r in R):,}, patients {sum(r[2] for r in R):,}.",
         f"E reproduces the stored 7 features: min share over parts {min(r[3] for r in R)*100:.4f}%, NaN pattern equal in all parts: "
         f"{all(r[4] for r in R)}, max abs diff {max(r[5] for r in R):.1e}.", f"Failed parts (not written): {bad or 'none'}"]
    open(os.path.join(paths.OUT, "results", "icentia_windows_features.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    sys.exit(1 if bad else 0)
