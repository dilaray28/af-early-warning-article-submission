"""R1: the random-shift comparison (with p-values), the patient-level bootstrap confidence intervals and the checks with
fixed training thresholds of final_E2F/F14_robustness_ep85_delay60.py, for
CPSC2021-AFIB, CPSC2021-AF, LT-PPG-ALL (42 patients) and LT-ECG-ALL (45 patients), in this order. F14's code is loaded
as text; only its output folder, its dataset list and the number of shifts are replaced. Random generator: F14's seed.
Output: run_output/corrected_datasets/robustness_delay60/robustness_ep85_delay60_corrected.csv (not overwritten)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, "..")); F14 = os.path.join(CODE, "final_E2F", "F14_robustness_ep85_delay60.py")
src = open(F14, encoding="utf-8").read()
EDITS = [('OUTD = os.path.join(BASE, "robustness_delay60"); OUTF = os.path.join(OUTD, "robustness_ep85_delay60.csv")',
          'OUTD = os.path.join(RUN, "corrected_datasets", "robustness_delay60"); OUTF = os.path.join(OUTD, "robustness_ep85_delay60_corrected.csv")'),
         ('K = {"LT-ECG": 100, "IRIDIA-AF": 100, "Icentia11k": 20}', 'K = {"LT-ECG": 100, "LT-ECG-ALL": 100, "IRIDIA-AF": 100, "Icentia11k": 20}')]
for a, b in EDITS: assert src.count(a) == 1, a; src = src.replace(a, b)
cut = src.index("\nROWS = []; E = "); src = src[:cut] + '''
ROWS = []
FILES = {"CPSC2021-AFIB": os.path.join(RUN, "cpsc2021_afib", "pipeline", "scores", "CPSC2021-AFIB.parquet"),
         "CPSC2021-AF": os.path.join(RUN, "cpsc2021_af_only", "pipeline", "scores", "CPSC2021-AF.parquet"),
         "LT-PPG-ALL": os.path.join(RUN, "lt_all_patients", "pipeline", "scores", "LT-PPG-ALL.parquet"),
         "LT-ECG-ALL": os.path.join(RUN, "lt_all_patients", "pipeline", "scores", "LT-ECG-ALL.parquet")}
for name, p in FILES.items():
    f = pd.read_parquet(p); code = pd.factorize(f.tl.values)[0]; assert (np.diff(code) >= 0).all()
    ROWS += run(name, f, code); pd.DataFrame(ROWS).to_csv(OUTF.replace(".csv", "_partial.csv"), index=False)
    log(f"{name}: all 5 models done")
pd.DataFrame(ROWS).to_csv(OUTF, index=False); os.remove(OUTF.replace(".csv", "_partial.csv")); log("written " + OUTF)
'''
exec(compile(src, F14, "exec"), {"__name__": "__main__", "__file__": F14})
