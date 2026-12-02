"""R2b: the AF recurrence statistics of final_E2F/af_density_check.py for CPSC2021-AF-74 (C8). af_density_check.py is
loaded as text; only its output folder and dataset list are replaced.
Output: run_output/corrected_datasets/af_density_cpsc74/af_density_cpsc74.csv (not overwritten)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, "..")); SRC = os.path.join(CODE, "final_E2F", "af_density_check.py")
src = open(SRC, encoding="utf-8").read()
a = 'OUTD = os.path.join(RUN, "final_E2F", "supplementary", "af_density")'; assert src.count(a) == 1; src = src.replace(a, 'OUTD = os.path.join(RUN, "corrected_datasets", "af_density_cpsc74")')
src = src[:src.index('\nE = os.path.join(RUN, "experiments", "min30", "pipeline", "scores")')] + '''
OUTF = os.path.join(OUTD, "af_density_cpsc74.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
FILES = {"CPSC2021-AF-74": os.path.join(RUN, "cpsc2021_af_only", "without_flutter_patients", "scores", "CPSC2021-AF-74.parquet")}
for name, p in FILES.items():
    f = pd.read_parquet(p); run(name, f, pd.factorize(f.tl.values)[0])
pd.DataFrame(ROWS).to_csv(OUTF, index=False); print("written", OUTF)
'''
exec(compile(src, SRC, "exec"), {"__name__": "__main__", "__file__": SRC})
