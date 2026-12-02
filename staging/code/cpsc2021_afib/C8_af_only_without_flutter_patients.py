"""C8: CPSC2021 (AF only) without the two patients who have atrial flutter (patients 25 and 79).
Their windows are removed from the scored file of C2 (mode "afonly"); 74 patients remain.
Output: run_output/cpsc2021_af_only/without_flutter_patients/scores/CPSC2021-AF-74.parquet (not overwritten)."""
import os
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); RUN = os.path.abspath(os.path.join(HERE, "..", "..", "run_output"))
X = os.path.join(RUN, "cpsc2021_af_only", "without_flutter_patients", "scores"); OUTF = os.path.join(X, "CPSC2021-AF-74.parquet")
assert not os.path.exists(OUTF), "exists - not overwriting"; os.makedirs(X, exist_ok=True)
f = pd.read_parquet(os.path.join(RUN, "cpsc2021_af_only", "pipeline", "scores", "CPSC2021-AF.parquet")); DROP = ["patient_25", "patient_79"]
g = f[~f.UID.astype(str).isin(DROP)].reset_index(drop=True); g.to_parquet(OUTF, index=False)
print(f"patients {f.UID.nunique()} -> {g.UID.nunique()}; windows {len(f):,} -> {len(g):,}; written {OUTF}")
