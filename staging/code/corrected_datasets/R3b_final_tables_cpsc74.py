"""R3b: the result tables of the article. The rows of CPSC2021, LT-ECG and LT-PPG in the tables of final_E2F are replaced
by the results of CPSC2021-AF-74 (AF from the rhythm annotations, 74 patients; C8), LT-ECG-ALL and LT-PPG-ALL (all patients; L2).
1. Episode-level evaluation of the three datasets with the code of final_E2F/F13_evaluate_ep85_delay60.py (all columns).
2. Window-level values of the three datasets: share of pre-AF windows, ROC-AUC, PR-AUC, lift at exactly 80% recall
   (final_E2F/lift_exact80.py), false-positive rate at 80% recall and lift at the holdout's share of pre-AF windows
   (final_E2F/prevalence_matched_lift.py formula), dataset counts (patients, AF patients, onsets, windows).
3. Merged tables: evaluation_ep85_delay60.csv, robustness_ep85_delay60.csv, lift_exact80.csv, paper_numbers.csv, af_density.csv
Output: run_output/corrected_datasets/final_tables_v2/ (not overwritten)."""
import os, sys, time, shutil
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, "..")); FE = os.path.join(CODE, "final_E2F")
sys.path.insert(0, FE); sys.path.insert(0, os.path.join(CODE, "library"))
from rules_E2F import Timeline, first_in, BIG
from metrics import _refractory
sys.stdout.reconfigure(encoding="utf-8")
src = open(os.path.join(FE, "threshold_sweep_option_a.py"), encoding="utf-8").read(); exec(src[src.index("def shifted_patient("):src.index("def run(")])
src2 = open(os.path.join(FE, "ab_points_option_a.py"), encoding="utf-8").read(); exec(src2[src2.index("def episode_peaks("):src2.index("def episode80(")])
src3 = open(os.path.join(FE, "episode_target_90.py"), encoding="utf-8").read(); exec(src3[src3.index("def lopo_q("):src3.index("rows = []")])
f13 = open(os.path.join(FE, "F13_evaluate_ep85_delay60.py"), encoding="utf-8").read()
exec(f13[f13.index("MODELS = {"):f13.index("EV = pd.read_csv")]); exec(f13[f13.index("def runlen("):f13.index("ROWS = []; E =")])
BAND = 0.05; M_OFF = 6; t0 = time.time(); HOLD = {}; REF = None


def log(m): print(f"[{time.time()-t0:.0f}s] {m}", flush=True)


RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); OUTD = os.path.join(RUN, "corrected_datasets", "final_tables_v2"); assert not os.path.exists(OUTD), "exists - not overwriting"; os.makedirs(OUTD)
FILES = {"CPSC2021": os.path.join(RUN, "cpsc2021_af_only", "without_flutter_patients", "scores", "CPSC2021-AF-74.parquet"),
         "LT-ECG": os.path.join(RUN, "lt_all_patients", "pipeline", "scores", "LT-ECG-ALL.parquet"),
         "LT-PPG": os.path.join(RUN, "lt_all_patients", "pipeline", "scores", "LT-PPG-ALL.parquet")}
LBL = {"Detector 30 s": "label_af_lead0_within_30s", "Short-Term 5 min": "label_af_lead0_within_300s", "Clinical 10 min": "label_af_lead0_within_600s",
       "Early Warning 2-12 min": "label_af_lead120_within_600s", "Monitor 20 min": "label_af_lead0_within_1200s"}
PAP = os.path.join(RUN, "final_E2F", "paper"); P0 = pd.read_csv(os.path.join(PAP, "paper_numbers.csv")); L0 = pd.read_csv(os.path.join(PAP, "lift_exact80.csv"))
HS = P0[P0.dataset == "SHDB holdout"].set_index("model").positives_pct.to_dict()      # holdout share of pre-AF windows (%)


def lifts(y, p, r=0.80):   # final_E2F/lift_exact80.py
    prec, rec, th = precision_recall_curve(y, p); prev = y.mean(); o = np.argsort(rec); rr, pp = rec[o], prec[o]; interp = float(np.interp(r, rr, pp))
    i = np.where(rec[:-1] >= r)[0]; t = th[i[np.argmax(th[i])]]; step = y[p >= t].mean(); return interp / prev, step / prev, interp


EV, WL = [], []
for name, path in FILES.items():
    f = pd.read_parquet(path); code = pd.factorize(f.tl.values)[0]; assert (np.diff(code) >= 0).all(); EV += run(name, f, code)
    onsets = f.dropna(subset=["next_onset"]).drop_duplicates(["tl", "next_onset"]); n_on = len(onsets); af_p = onsets.UID.astype(str).nunique()
    for m, (lead, H, s) in MODELS.items():
        ps = f[f"ins_{s}"].values.astype(float); ok = ~np.isnan(ps); y = f[LBL[m]].values[ok].astype(int); q = ps[ok]; li, ls, prec80 = lifts(y, q); pi = y.mean()
        fpr = 0.8 * pi * (1 - prec80) / (prec80 * (1 - pi)); h = HS[m] / 100; lift_h = (0.8 * h / (0.8 * h + fpr * (1 - h))) / h
        WL.append(dict(dataset=name, model=m, patients=f.UID.astype(str).nunique(), af_patients=af_p, onsets=n_on, windows=int(ok.sum()), positives_pct=pi * 100,
                       roc=roc_auc_score(y, q), pr_auc=average_precision_score(y, q), lift_exact80_interp=li, lift_exact80_step=ls, fpr_at_80_recall=fpr,
                       holdout_share_pct=HS[m], lift_at_holdout_share=lift_h))
    log(f"{name} done")
EV = pd.DataFrame(EV); WL = pd.DataFrame(WL); EV.to_csv(os.path.join(OUTD, "new_datasets_evaluation.csv"), index=False); WL.to_csv(os.path.join(OUTD, "new_datasets_window_level.csv"), index=False)
ch = list(FILES)
E0 = pd.read_csv(os.path.join(RUN, "final_E2F", "results_ep85", "delay60", "evaluation_ep85_delay60.csv"))
pd.concat([E0[~E0.dataset.isin(ch)], EV[E0.columns]], ignore_index=True).to_csv(os.path.join(OUTD, "evaluation_ep85_delay60.csv"), index=False)
R0 = pd.read_csv(os.path.join(RUN, "final_E2F", "results_ep85", "robustness_delay60", "robustness_ep85_delay60.csv"))
R1 = pd.read_csv(os.path.join(RUN, "corrected_datasets", "robustness_delay60", "robustness_ep85_delay60_corrected.csv")); MAP = {"CPSC2021-AF-74": "CPSC2021", "LT-ECG-ALL": "LT-ECG", "LT-PPG-ALL": "LT-PPG"}
R1 = pd.concat([R1, pd.read_csv(os.path.join(RUN, "cpsc2021_af_only", "without_flutter_patients", "robustness_delay60", "robustness_ep85_delay60_cpsc74.csv"))], ignore_index=True)
R1 = R1[R1.dataset.isin(MAP)].assign(dataset=lambda d: d.dataset.map(MAP))
pd.concat([R0[~R0.dataset.isin(ch)], R1[R0.columns]], ignore_index=True).to_csv(os.path.join(OUTD, "robustness_ep85_delay60.csv"), index=False)
Ln = WL[["dataset", "model", "lift_exact80_interp", "lift_exact80_step", "roc", "pr_auc"]]
pd.concat([L0[~L0.dataset.isin(ch)], Ln], ignore_index=True).reindex(columns=L0.columns).to_csv(os.path.join(OUTD, "lift_exact80.csv"), index=False)
P1 = P0.copy()
for r in WL.itertuples():
    k = (P1.dataset == r.dataset) & (P1.model == r.model); assert k.sum() == 1
    for c in ("patients", "af_patients", "onsets", "windows", "positives_pct", "roc", "pr_auc"): P1.loc[k, c] = getattr(r, c)
P1.to_csv(os.path.join(OUTD, "paper_numbers.csv"), index=False); shutil.copy(os.path.join(PAP, "coefficients.csv"), os.path.join(OUTD, "coefficients.csv"))
D0 = pd.read_csv(os.path.join(RUN, "final_E2F", "supplementary", "af_density", "af_density.csv")); D1 = pd.concat([pd.read_csv(os.path.join(RUN, "corrected_datasets", "af_density", "af_density_corrected.csv")), pd.read_csv(os.path.join(RUN, "corrected_datasets", "af_density_cpsc74", "af_density_cpsc74.csv"))], ignore_index=True)
D1 = D1[D1.dataset.isin(MAP)].assign(dataset=lambda d: d.dataset.map(MAP)); pd.concat([D0[~D0.dataset.isin(ch)], D1[D0.columns]], ignore_index=True).to_csv(os.path.join(OUTD, "af_density.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(WL.round(3).to_string(index=False)); print(EV[["dataset", "model", "threshold_median", "threshold_min", "threshold_max", "episodes", "episode_sens", "fa_h_reach", "median_lead", "patient_recall", "af_patients"]].round(3).to_string(index=False))
print("written", OUTD)
