"""External datasets (LTAFDB, MIT-BIH, CPSC2021, LT-ECG, LT-PPG): drops windows with fewer than 30 RR intervals (the
rule used for SHDB-AF training windows), then scores the remaining windows with the final models (no retraining) by
running experiments/shdb_filters/G2_score_and_compare.py with its output folder set to run_output/experiments/min30.
Output: run_output/experiments/min30/pipeline/ (features, hazard, scores, results)"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(CODE, "main")); import paths
X = os.path.join(paths.OUT, "experiments", "min30"); W = os.path.join(X, "windows")
assert not os.path.exists(X), "exists - not overwriting"; os.makedirs(W)
for n in ("LTAFDB", "MIT-BIH", "CPSC2021", "LT-ECG", "LT-PPG"):
    st = pd.read_parquet(paths.WINDOW_FILES[n][0]); keep = st.rr_n >= 30
    st[keep].reset_index(drop=True).to_parquet(os.path.join(W, f"{n}_windows.parquet"), index=False)
    line = (f"- {n}: windows {len(st):,}; kept (>= 30 RR) {keep.sum():,} ({keep.mean() * 100:.2f}%); dropped {(~keep).sum():,} "
            f"(of them with 10-29 RR, i.e. scorable now: {int(((st.rr_n >= 10) & (st.rr_n < 30)).sum()):,})")
    open(os.path.join(W, f"G1_{n}.md"), "w", encoding="utf-8").write(f"# E1 {n}\n\n- 2.0-s RR limit, windows with < 30 RR dropped\n{line}\n- (no feature recomputation)\n")
    print(line, flush=True)
G2 = os.path.join(CODE, "experiments", "shdb_filters", "G2_score_and_compare.py")
src = open(G2, encoding="utf-8").read(); old = 'X = os.path.join(RUN, "experiments", "shdb_filters")'; assert src.count(old) == 1
src = src.replace(old, 'X = os.path.join(RUN, "experiments", "min30")').replace("SHDB beat filters on the external datasets", "minimum 30 beats per window on the external datasets")
sys.argv = [G2]
exec(compile(src, G2, "exec"), {"__name__": "__main__", "__file__": G2})
