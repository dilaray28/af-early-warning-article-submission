"""R4b: Figures 2 and 3 and Figure S4 (ECG versus wrist PPG) drawn from the tables of R3b. The drawing code is that of
final_E2F/paper_figures_print.py and final_E2F/paper_fig03_alerts_v3.py, loaded as text; only the input tables and the
output folder are replaced. In Figure 3B, CPSC2021 is left out of the external mean and range of the lead time for the
10-, 2-12- and 20-minute horizons, where its recordings are too short to measure it.
Output: run_output/corrected_datasets/figures_v2/ (not overwritten)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, "..")); FE = os.path.join(CODE, "final_E2F")
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); OUT = os.path.join(RUN, "corrected_datasets", "figures_v2"); assert not os.path.exists(OUT), "exists - not overwriting"
os.makedirs(OUT)


def load(name, edits):
    p = os.path.join(FE, name); s = open(p, encoding="utf-8").read()
    for a, b in edits: assert s.count(a) == 1, (name, a[:70], s.count(a)); s = s.replace(a, b)
    exec(compile(s, p, "exec"), {"__name__": "__main__", "__file__": p})


load("paper_figures_print.py", [('PAP = os.path.join(RUN, "final_E2F", "paper"); OUT = os.path.join(PAP, "print")',
                                 'PAP = os.path.join(RUN, "corrected_datasets", "final_tables_v2"); OUT = os.path.join(RUN, "corrected_datasets", "figures_v2")')])
load("paper_fig03_alerts_v3.py", [
    ('OUTD = os.path.join(RUN, "paper", "print")', 'OUTD = os.path.join(RUN, "..", "corrected_datasets", "figures_v2")'),
    ('E = pd.read_csv(os.path.join(RUN, "results_ep85", "delay60", "evaluation_ep85_delay60.csv")).set_index(["dataset", "model"])',
     'E = pd.read_csv(os.path.join(RUN, "..", "corrected_datasets", "final_tables_v2", "evaluation_ep85_delay60.csv")).set_index(["dataset", "model"]).sort_index()\n'
     'for _m in MOD[2:]: E.loc[("CPSC2021", _m), "median_lead"] = np.nan   # not measurable: recordings too short'),
    ('R = pd.read_csv(os.path.join(RUN, "results_ep85", "robustness_delay60", "robustness_ep85_delay60.csv"))',
     'R = pd.read_csv(os.path.join(RUN, "..", "corrected_datasets", "final_tables_v2", "robustness_ep85_delay60.csv"))'),
    ('def ext(col, m): v = np.array([E.loc[(d, m), col] for d in EXT]); return v.mean(), v.min(), v.max()',
     'def ext(col, m): v = np.array([E.loc[(d, m), col] for d in EXT], dtype=float); return np.nanmean(v), np.nanmin(v), np.nanmax(v)')])
print("figures written to", OUT)
