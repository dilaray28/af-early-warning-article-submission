"""Shared evaluation functions: window-level metrics (ROC-AUC, PR-AUC, window recall, lift), the threshold at 80%
window recall, the refractory rule for counting alarms and false alarms per hour."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

GAP = 300


def thr80(y, p):
    _, rec, th = precision_recall_curve(y, p); i = np.where(rec[:-1] >= 0.80)[0]; return float(th[i[np.argmax(th[i])]])


def _refractory(code, t, gap):
    keep = np.zeros(len(t), bool); last_c = None; last_t = -np.inf
    for i in range(len(t)):
        if code[i] != last_c: last_c = code[i]; last_t = -np.inf
        if t[i] - last_t >= gap: keep[i] = True; last_t = t[i]
    return keep


def evaluate(tl, uid, we, d, nx, ok, ps, y, thr, lead, H, with_auc=True):
    n = len(ps); thr = np.broadcast_to(np.asarray(thr, dtype=float), (n,))
    code = pd.factorize(tl)[0]
    out = {}
    yy, pp, tt = y[ok], ps[ok], thr[ok]; prev = yy.mean()
    if with_auc:
        out["roc_auc"] = roc_auc_score(yy, pp) if 0 < yy.sum() < len(yy) else np.nan
        out["pr_auc"] = average_precision_score(yy, pp) if yy.sum() else np.nan
        out["lift_80"] = yy[pp >= thr80(yy, pp)].mean() / prev if yy.sum() else np.nan
    flag = pp >= tt
    out["prevalence"] = prev
    out["window_recall"] = flag[yy == 1].mean() * 100 if yy.sum() else np.nan
    out["lift_thr"] = (yy[flag].mean() / prev) if flag.any() and prev > 0 else np.nan
    # hysteresis (vectorised): last event wins; unscored = off event
    ev = np.full(n, np.nan); ev[ok & (ps >= thr + 0.05)] = 1.0; ev[ok & (ps < thr - 0.05)] = 0.0; ev[~ok] = 0.0
    state = pd.Series(ev).groupby(code).ffill().fillna(0).to_numpy() > 0.5
    prev_state = np.r_[False, state[:-1]]; prev_state[np.r_[True, code[1:] != code[:-1]]] = False
    sw = state & ~prev_state
    out["time_in_warning"] = state[ok].mean() * 100
    hours = ok.sum() * 10 / 3600
    # episodes
    pos = d > 0
    on_tab = pd.DataFrame({"c": code[pos], "o": nx[pos], "d": d[pos]}).groupby(["c", "o"]).d.max()
    starts = on_tab[on_tab >= GAP].index
    hz = (d > lead) & (d <= lead + H) & ok
    e = pd.DataFrame({"c": code[hz], "o": nx[hz], "u": uid[hz], "s": state[hz], "w": we[hz]})
    e = e[pd.MultiIndex.from_arrays([e.c, e.o]).isin(starts)]
    g = e.groupby(["c", "o"])
    det = g.s.any()
    out["episodes"] = int(len(det)); out["episode_recall"] = det.mean() * 100 if len(det) else np.nan
    fo = e[e.s].groupby(["c", "o"]).w.min()
    out["median_lead_min"] = float(np.median((fo.index.get_level_values(1).to_numpy() - fo.to_numpy()) / 60)) if len(fo) else np.nan
    pt = e.groupby("u").s.any()
    out["af_patients"] = int(len(pt)); out["patient_recall"] = pt.mean() * 100 if len(pt) else np.nan
    # false alarms, current rule
    idx = np.flatnonzero(sw)
    near = (d > 0) & (d <= lead + H)
    k1 = _refractory(code[idx], we[idx], 300)
    out["fa_h_current"] = (k1 & ~near[idx]).sum() / hours
    # false alarms, horizon-matched with censoring
    W = lead + H
    k2 = _refractory(code[idx], we[idx], W); a_i = idx[k2]
    BIG = 10 ** 9
    onset_keys = np.unique(code[pos] * BIG + np.round(nx[pos]).astype(np.int64))
    ak = code[a_i] * BIG + np.round(we[a_i]).astype(np.int64)
    j = np.searchsorted(onset_keys, ak, side="right"); jj = np.minimum(j, len(onset_keys) - 1)
    hit = (j < len(onset_keys)) & (onset_keys[jj] // BIG == code[a_i]) & (onset_keys[jj] - ak <= W) if len(onset_keys) else np.zeros(len(a_i), bool)
    end_t = pd.Series(np.fmax(we, np.nan_to_num(nx, nan=-np.inf))).groupby(code).max().to_numpy()
    cen = ~hit & (we[a_i] + W > end_t[code[a_i]])
    fal = ~hit & ~cen
    out["fa_h_horizon"] = fal.sum() / hours
    out["alarm_ppv"] = hit.sum() / max(hit.sum() + fal.sum(), 1) * 100
    out["censored_alarms"] = int(cen.sum())
    out["scored_hours"] = hours
    return out
