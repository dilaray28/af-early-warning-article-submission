"""Alarm state with a switch-off band (alarm_state) and episode-level evaluation of an alarm state (evaluate_state).
Builds on metrics.py."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve
from metrics import _refractory, thr80, GAP


def alarm_state(code, we, ok, ps, thr, h=0.05, persist=1, suppress_s=0):
    n = len(ps); thr = np.broadcast_to(np.asarray(thr, dtype=float), (n,))
    with np.errstate(invalid="ignore"):
        on_c = ok & (ps >= thr + h); off_c = ok & (ps < thr - h)
    start = np.r_[True, code[1:] != code[:-1]]
    if persist > 1:  # switch-on only after `persist` consecutive scored windows above the on-level
        idx = np.arange(n); r = np.where(~on_c, idx, -1); r[start] = np.where(on_c[start], idx[start] - 1, idx[start])
        streak = np.where(on_c, idx - np.maximum.accumulate(r), 0); on_c = streak >= persist
    ev = np.full(n, np.nan); ev[on_c] = 1.0; ev[off_c] = 0.0; ev[~ok] = 0.0
    state = pd.Series(ev).groupby(code).ffill().fillna(0).to_numpy() > 0.5
    if suppress_s > 0:  # device stays silent for suppress_s after an alarm ends: runs starting within it are dropped
        prev = np.r_[False, state[:-1]]; prev[start] = False
        nxt = np.r_[state[1:], False]; nxt[np.r_[start[1:], True]] = False
        rs = np.flatnonzero(state & ~prev); re = np.flatnonzero(state & ~nxt)
        last_c, last_off = -1, -np.inf
        for a, b in zip(rs, re):
            if code[a] != last_c: last_c, last_off = code[a], -np.inf
            if we[a] < last_off + suppress_s: state[a:b + 1] = False
            else: last_off = we[b] + 10
    return state


def evaluate_state(tl, uid, we, d, nx, ok, ps, y, thr, lead, H, state, with_auc=True):
    n = len(ps); thr = np.broadcast_to(np.asarray(thr, dtype=float), (n,)); code = pd.factorize(tl)[0]; out = {}
    yy, pp, tt = y[ok], ps[ok], thr[ok]; prev = yy.mean()
    if with_auc:
        out["roc_auc"] = roc_auc_score(yy, pp) if 0 < yy.sum() < len(yy) else np.nan
        out["lift_80"] = yy[pp >= thr80(yy, pp)].mean() / prev if yy.sum() else np.nan
    flag = pp >= tt
    out["window_recall"] = flag[yy == 1].mean() * 100 if yy.sum() else np.nan
    out["lift_thr"] = (yy[flag].mean() / prev) if flag.any() and prev > 0 else np.nan
    prev_state = np.r_[False, state[:-1]]; prev_state[np.r_[True, code[1:] != code[:-1]]] = False
    sw = state & ~prev_state
    out["time_in_warning"] = state[ok].mean() * 100
    hours = ok.sum() * 10 / 3600
    pos = d > 0
    on_tab = pd.DataFrame({"c": code[pos], "o": nx[pos], "d": d[pos]}).groupby(["c", "o"]).d.max()
    starts = on_tab[on_tab >= GAP].index
    hz = (d > lead) & (d <= lead + H) & ok
    e = pd.DataFrame({"c": code[hz], "o": nx[hz], "u": uid[hz], "s": state[hz], "w": we[hz]})
    e = e[pd.MultiIndex.from_arrays([e.c, e.o]).isin(starts)]
    det = e.groupby(["c", "o"]).s.any()
    out["episodes"] = int(len(det)); out["episode_recall"] = det.mean() * 100 if len(det) else np.nan
    fo = e[e.s].groupby(["c", "o"]).w.min()
    out["median_lead_min"] = float(np.median((fo.index.get_level_values(1).to_numpy() - fo.to_numpy()) / 60)) if len(fo) else np.nan
    pt = e.groupby("u").s.any(); out["patient_recall"] = pt.mean() * 100 if len(pt) else np.nan
    idx = np.flatnonzero(sw); W = lead + H
    k2 = _refractory(code[idx], we[idx], W); a_i = idx[k2]; BIG = 10 ** 9
    onset_keys = np.unique(code[pos] * BIG + np.round(nx[pos]).astype(np.int64))
    ak = code[a_i] * BIG + np.round(we[a_i]).astype(np.int64)
    j = np.searchsorted(onset_keys, ak, side="right"); jj = np.minimum(j, max(len(onset_keys) - 1, 0))
    hit = (j < len(onset_keys)) & (onset_keys[jj] // BIG == code[a_i]) & (onset_keys[jj] - ak <= W) if len(onset_keys) else np.zeros(len(a_i), bool)
    end_t = pd.Series(np.fmax(we, np.nan_to_num(nx, nan=-np.inf))).groupby(code).max().to_numpy()
    cen = ~hit & (we[a_i] + W > end_t[code[a_i]]); fal = ~hit & ~cen
    out["fa_h_horizon"] = fal.sum() / hours
    out["alarm_ppv"] = hit.sum() / max(hit.sum() + fal.sum(), 1) * 100
    out["censored_alarms"] = int(cen.sum()); out["scored_hours"] = hours
    return out
