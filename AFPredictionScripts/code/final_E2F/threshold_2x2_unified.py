"""Model setting, patient weights and training out-of-fold scoring code used by persistence_ep85.py. Run on its own,
it compares thresholds set on the training patients and on the holdout."""
import os, sys, time
import numpy as np, pandas as pd, joblib
from sklearn.metrics import precision_recall_curve
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(CODE, "library")); sys.path.insert(0, os.path.join(CODE, "main"))
from rules_E2F import Timeline, lopo80, first_in, BIG
from metrics import _refractory
import common
from common import FEATS, BASE26
sys.stdout.reconfigure(encoding="utf-8")
RUN = os.path.abspath(os.path.join(CODE, "..", "run_output")); OUTD = os.path.join(RUN, "final_E2F", "supplementary", "threshold_2x2")
OUTF = os.path.join(OUTD, "threshold_2x2.csv"); assert not os.path.exists(OUTF), "exists - not overwriting"
os.makedirs(OUTD, exist_ok=True); LOG = os.path.join(OUTD, "progress.log"); t0 = time.time()
MODELS = {"Detector 30 s": ("label_af_lead0_within_30s", 0, 30, "det"), "Short-Term 5 min": ("label_af_lead0_within_300s", 0, 300, "st"),
          "Clinical 10 min": ("label_af_lead0_within_600s", 0, 600, "cl"), "Early Warning 2-12 min": ("label_af_lead120_within_600s", 120, 600, "ew"),
          "Monitor 20 min": ("label_af_lead0_within_1200s", 0, 1200, "mo")}
SETTING = dict(learning_rate="adaptive", eta0=0.001, random_state=5)
make_pipe = lambda: common.make_pipe().set_params(**{f"clf__{k}": v for k, v in SETTING.items()})
FIX = joblib.load(os.path.join(RUN, "models", "stage2_A_insample_hazard.joblib"))["thresholds"]
HZ = joblib.load(os.path.join(RUN, "models", "hazard_A.joblib"))["model"]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  [{time.time()-t0:.0f}s]  {msg}"; print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")


def soft_w(u):
    n = pd.Series(u).map(pd.Series(u).value_counts()).values; w = 1 / np.sqrt(n); return w / w.mean()


def thr80(y, p):
    _, rec, th = precision_recall_curve(y, p); i = np.where(rec[:-1] >= 0.80)[0]; return float(th[i[np.argmax(th[i])]])


def episode_peaks(T, ok, ps, lead, H):
    key = T.code.astype(np.float64) * 1e9 + T.we; v = np.where(ok, ps, np.nan)
    lo = np.searchsorted(key, T.c * 1e9 + T.o - lead - H, side="right"); hi = np.searchsorted(key, T.c * 1e9 + T.o - lead, side="right")
    return np.array([np.nanmax(v[a:b]) if b > a and np.isfinite(v[a:b]).any() else np.nan for a, b in zip(lo, hi)])


def wquant80(peaks, w):
    """Highest threshold such that episodes with peak >= threshold carry >= 80% of the total weight."""
    o = np.argsort(peaks); s, ww = peaks[o], w[o]; cw = np.cumsum(ww) / ww.sum()
    i = int(np.searchsorted(cw, 0.2, side="right")); return float(s[min(i, len(s) - 1)])


def episode80_lopo(T, uid, ok, ps, lead, H):
    pk = episode_peaks(T, ok, ps, lead, H); obs = np.isfinite(pk); pts = np.unique(uid)
    U = np.r_[T.ou[obs], pts]; P = np.r_[pk[obs], np.full(len(pts), np.nan)]
    th = lopo80(U, np.r_[np.ones(obs.sum(), bool), np.zeros(len(pts), bool)], P, np.r_[np.ones(obs.sum(), int), np.zeros(len(pts), int)])
    m = pd.Series(th, index=U).groupby(level=0).first(); return pd.Series(uid).map(m).to_numpy(dtype=float)


def state(code, ok, ps, thr, policy):
    with np.errstate(invalid="ignore"):
        on = ok & (ps >= thr); off = ~ok | (ps < (thr - 0.05 if policy == "a" else thr))
    ev = np.full(len(ps), np.nan); ev[on] = 1.0; ev[off & ~on] = 0.0
    return pd.Series(ev).groupby(code).ffill().fillna(0).to_numpy() > 0.5


def shifted_patient(uid, ok, ps):
    out = ps.copy(); ix = np.flatnonzero(ok)
    for _, pos in pd.Series(np.arange(len(ix))).groupby(uid[ix]).indices.items():
        n = len(pos)
        if n > 1: out[ix[pos]] = np.roll(ps[ix[pos]], n // 2)
    return out


def evaluate(T, ok, st, lead, H):
    """All metrics from one alarm state st."""
    lo, hi = T.o - lead - H, T.o - lead
    Sc = pd.DataFrame({"c": T.code[ok], "w": T.we[ok]}).sort_values(["c", "w"]); obs = ~np.isnan(first_in(Sc, T.c, lo, hi))
    A = pd.DataFrame({"c": T.code[st & ok], "w": T.we[st & ok]}).sort_values(["c", "w"]); fa = first_in(A, T.c, lo, hi)
    det = ~np.isnan(fa) & obs; lt = (T.o[det] - fa[det]) / 60
    pp = pd.Series(det[obs]).groupby(T.ou[obs]).mean()
    code, we, wk, keys = T.code, T.we, T.wk, T.keys; W = lead + H
    prev = np.r_[False, st[:-1]]; prev[T.start_row] = False; sw = np.flatnonzero(st & ~prev); ak = wk[sw]
    j = np.searchsorted(keys, ak + lead, side="left"); jj = np.minimum(j, len(keys) - 1)
    hit = (j < len(keys)) & (keys[jj] // BIG == code[sw]) & (keys[jj] - ak <= W)
    j3 = np.searchsorted(keys, wk + lead, side="left"); jj3 = np.minimum(j3, len(keys) - 1)
    in_int = st & ok & (j3 < len(keys)) & (keys[jj3] // BIG == code) & (keys[jj3] - wk < W)
    run_id = np.cumsum(st & ~prev); run_id[~st] = 0
    reach = np.isfinite(pd.Series(we[in_int]).groupby(run_id[in_int]).min().reindex(np.arange(1, len(sw) + 1)).to_numpy())
    keep = _refractory(code[sw], we[sw], W); hours = ok.sum() * 10 / 3600
    out = dict(episodes=int(obs.sum()), episode_sens=det.sum() / obs.sum() * 100, episode_sens_per_patient=pp.mean() * 100,
               patients_ge80=f"{int((pp >= 0.8).sum())}/{len(pp)}", mean_lead=lt.mean() if det.any() else np.nan,
               time_in_warning=st[ok].mean() * 100)
    for tag, corr in (("strict", hit), ("reach", hit | reach)):
        cens = ~corr & (we[sw] + W > T.end_t[code[sw]]); fal = ~corr & ~cens
        c, f_ = int((corr & keep).sum()), int((fal & keep).sum())
        out[f"fa_h_{tag}"] = f_ / hours; out[f"precision_{tag}"] = c / max(c + f_, 1) * 100
    return out


# ---- training out-of-fold scores, exactly as 03 / 03b ----
f = pd.read_parquet(os.path.join(RUN, "features", "SHDB.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
h = pd.read_parquet(os.path.join(RUN, "hazard", "SHDB_A.parquet")); assert (h.tl.values == f.tl.values).all()
f["split"] = h.split.values; f["fold"] = h.fold.values
cpl = f[BASE26].notna().all(axis=1).values; p = np.full(len(f), np.nan); p[cpl] = HZ.predict_proba(f.loc[cpl, BASE26])[:, 1]; f["haz20_last"] = p
f["haz20_max_5m"] = pd.Series(p).groupby(f.tl.values).transform(lambda s: s.rolling(30, min_periods=1).max()).values
f["haz_sdnn_interaction"] = f.haz20_max_5m * f.rr_sdnn; f["haz_stability_interaction"] = f.haz20_max_5m * f.rr_sdnn_rollstd6
f["ok"] = (pd.Series(cpl.astype(float)).groupby(f.tl.values).transform(lambda s: s.rolling(7, min_periods=7).min()) == 1).values
tr = f[f.split == "train"].reset_index(drop=True); del f; okt = tr.ok.values
Xt = tr.loc[okt, FEATS].values; trk = tr[okt].reset_index(drop=True)
ctr = pd.factorize(tr.tl.values)[0]; assert (np.diff(ctr) >= 0).all(); utr = tr.UID.astype(str).values
Ttr = Timeline(ctr, utr, tr.win_end_sec.values.astype(float), tr.tte_end.values.astype(float), tr.next_onset.values.astype(float))
OOF = {}
for m, (lbl, lead, H, s) in MODELS.items():
    oof_k = np.zeros(len(trk))
    for k in range(5):
        a = trk.fold.values != k
        oof_k[~a] = make_pipe().fit(Xt[a], trk.loc[a, lbl].values, clf__sample_weight=soft_w(trk.UID.values[a])).predict_proba(Xt[~a])[:, 1]
    oof = np.full(len(tr), np.nan); oof[okt] = oof_k
    OOF[m] = pd.Series(oof).groupby(tr.tl.values).transform(lambda x: x.rolling(6, min_periods=1).max()).to_numpy()
    w80 = thr80(tr.loc[okt, lbl].values, OOF[m][okt]); assert abs(w80 - FIX[m]) < 1e-9, (m, w80, FIX[m])
    log(f"training out-of-fold scores {m}: window-80 threshold {w80:.4f} reproduces the installed threshold (check OK)")

# ---- holdout ----
g = pd.read_parquet(os.path.join(RUN, "scores", "SHDB_holdout.parquet")); code = pd.factorize(g.tl.values)[0]; assert (np.diff(code) >= 0).all()
uid = g.UID.astype(str).values
T = Timeline(code, uid, g.win_end_sec.values.astype(float), g.tte_end.values.astype(float), g.next_onset.values.astype(float))
ROWS = []
for m, (lbl, lead, H, s) in MODELS.items():
    ps = g[f"ins_{s}"].values.astype(float); y = g[lbl].values.astype(int); ok = ~np.isnan(ps); sh = shifted_patient(uid, ok, ps)
    okr = ~np.isnan(OOF[m]); pk = episode_peaks(Ttr, okr, OOF[m], lead, H); ob = np.isfinite(pk)
    nep = pd.Series(Ttr.ou[ob]).map(pd.Series(Ttr.ou[ob]).value_counts()).to_numpy()
    TH = {"W_train (window 80%, training)": np.full(len(g), FIX[m]),
          "E_train (episode 80%, training, pooled)": np.full(len(g), wquant80(pk[ob], np.ones(ob.sum()))),
          "E_train_pw (episode 80%, training, patient-weighted)": np.full(len(g), wquant80(pk[ob], 1.0 / nep)),
          "W_hold (window 80%, holdout LOPO)": lopo80(uid, ok, ps, y),
          "E_hold (episode 80%, holdout LOPO)": episode80_lopo(T, uid, ok, ps, lead, H)}
    log(f"{m}: training episodes {ob.sum()} from {len(np.unique(Ttr.ou[ob]))} patients; thresholds " +
        ", ".join(f"{k.split()[0]} {np.nanmedian(v):.3f}" for k, v in TH.items()))
    for tname, thr in TH.items():
        for pol in ("a", "b"):
            r = dict(model=m, threshold_rule=tname, policy=pol, thr_median=float(np.nanmedian(thr)))
            r.update(evaluate(T, ok, state(code, ok, ps, thr, pol), lead, H))
            c = evaluate(T, ok, state(code, ok, sh, thr, pol), lead, H)
            r.update(chance_sens=c["episode_sens"], chance_sens_per_patient=c["episode_sens_per_patient"], chance_time_in_warning=c["time_in_warning"],
                     gap=r["episode_sens"] - c["episode_sens"]); ROWS.append(r)
            log(f"{m} | {tname} | policy {pol}: thr {r['thr_median']:.3f}, sens {r['episode_sens']:.1f}% (per-pt {r['episode_sens_per_patient']:.1f}%, "
                f">=80%: {r['patients_ge80']}) vs chance {r['chance_sens']:.1f}%, TiW {r['time_in_warning']:.1f}% (chance {r['chance_time_in_warning']:.1f}%), "
                f"FA/h {r['fa_h_reach']:.2f} (strict {r['fa_h_strict']:.2f}), precision {r['precision_reach']:.1f}%, lead {r['mean_lead']:.1f} min")
    pd.DataFrame(ROWS).to_csv(os.path.join(OUTD, "threshold_2x2_partial.csv"), index=False)
pd.DataFrame(ROWS).to_csv(OUTF, index=False); os.remove(os.path.join(OUTD, "threshold_2x2_partial.csv")); log("written " + OUTF)
