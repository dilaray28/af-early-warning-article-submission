"""Shared episode-level rules: Timeline (onsets and scored windows per recording), detection of an onset within the
prediction horizon, lead time, false alarms with a refractory period, and the leave-one-patient-out threshold."""
import numpy as np, pandas as pd
from metrics2 import alarm_state
from metrics import _refractory

BIG = 10 ** 9


def first_in(tab, c, lo, hi):   # = main/05
    out = np.full(len(c), np.nan); key = tab.c.values * 1e9 + tab.w.values
    j = np.searchsorted(key, c * 1e9 + lo, side="right"); jj = np.minimum(j, len(key) - 1)
    hit = (j < len(key)) & (key[jj] <= c * 1e9 + hi); out[hit] = tab.w.values[jj[hit]]; return out


def lopo80(uid, ok, ps, y):   # = main/05
    m = ok & (y == 1); pv, pu = ps[m], uid[m]; o = np.argsort(pv); pv, pu = pv[o], pu[o]; N = len(pv); th = {}
    for u in np.unique(uid):
        own = np.flatnonzero(pu == u); k = int(np.floor(0.2 * (N - len(own))))
        if not len(own): th[u] = pv[k]; continue
        lo, hi = k, N - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if mid - np.searchsorted(own, mid, side="right") + 1 >= k + 1: hi = mid
            else: lo = mid + 1
        th[u] = pv[lo]
    return pd.Series(uid).map(th).to_numpy(dtype=float)


class Timeline:
    """Per-dataset arrays shared by all models (code must be sorted by recording, then window end)."""
    def __init__(self, code, uid, we, d, nx):
        self.code, self.uid, self.we, self.d, self.nx = code, uid, we, d, nx
        pos = d > 0
        self.keys = np.unique(code[pos] * BIG + np.round(nx[pos]).astype(np.int64))
        self.wk = code * BIG + np.round(we).astype(np.int64)
        self.end_t = pd.Series(np.fmax(we, np.nan_to_num(nx, nan=-np.inf))).groupby(code).max().to_numpy()
        on = pd.DataFrame({"c": code[pos], "o": nx[pos], "u": uid[pos]}).drop_duplicates(["c", "o"])
        self.c, self.o, self.ou = on.c.values, on.o.values, on.u.values
        self.start_row = np.r_[True, code[1:] != code[:-1]]


def detection(T, ok, ps, thr, lead, H):
    lo, hi = T.o - lead - H, T.o - lead
    Sc = pd.DataFrame({"c": T.code[ok], "w": T.we[ok]}).sort_values(["c", "w"]); obs = ~np.isnan(first_in(Sc, T.c, lo, hi))
    with np.errstate(invalid="ignore"): above = ok & (ps >= thr)
    A = pd.DataFrame({"c": T.code[above], "w": T.we[above]}).sort_values(["c", "w"]); fa = first_in(A, T.c, lo, hi)
    det = ~np.isnan(fa) & obs; lt = (T.o[det] - fa[det]) / 60
    pt = pd.Series(det[obs]).groupby(T.ou[obs]).any()
    return dict(episodes=int(obs.sum()), episode_recall=det.sum() / obs.sum() * 100 if obs.sum() else np.nan,
                patient_recall=pt.mean() * 100 if len(pt) else np.nan, mean_lead=lt.mean() if det.any() else np.nan,
                median_lead=float(np.median(lt)) if det.any() else np.nan, time_in_warning=above[ok].mean() * 100)


def false_alarms(T, ok, ps, thr, lead, H, h=0.05):
    code, we, wk, keys = T.code, T.we, T.wk, T.keys; W = lead + H
    st = alarm_state(code, we, ok, ps, thr, h=h)
    prev = np.r_[False, st[:-1]]; prev[T.start_row] = False; sw = np.flatnonzero(st & ~prev); ak = wk[sw]
    j = np.searchsorted(keys, ak + lead, side="left"); jj = np.minimum(j, len(keys) - 1)          # next onset at or after the alert
    hit = (j < len(keys)) & (keys[jj] // BIG == code[sw]) & (keys[jj] - ak <= W)
    j3 = np.searchsorted(keys, wk + lead, side="left"); jj3 = np.minimum(j3, len(keys) - 1)       # next onset at or after each window
    in_int = st & ok & (j3 < len(keys)) & (keys[jj3] // BIG == code) & (keys[jj3] - wk < W)
    run_id = np.cumsum(st & ~prev); run_id[~st] = 0
    t_first = pd.Series(we[in_int]).groupby(run_id[in_int]).min().reindex(np.arange(1, len(sw) + 1)).to_numpy()
    reach = np.isfinite(t_first)
    cens = ~hit & ~reach & (we[sw] + W > T.end_t[code[sw]])
    correct = hit | reach; fal = ~correct & ~cens
    h_all = ok.sum() * 10 / 3600
    with np.errstate(invalid="ignore"): pre = np.isfinite(T.d) & (T.d <= W)
    h_int = (ok & ~pre & ~(we + W > T.end_t[code])).sum() * 10 / 3600
    out = dict(scored_hours=h_all, interictal_hours=h_int, alarms_per_h=len(sw) / h_all, alarm_on_pct=st[ok].mean() * 100)
    for tag, gap in (("", W), ("_5min", 300), ("_10min", 600)):
        keep = _refractory(code[sw], we[sw], gap)
        n = (fal & keep).sum(); out[f"fa_h{tag}"] = n / h_all; out[f"fa_h{tag}_interictal"] = n / h_int
        if tag == "":
            out["alarm_ppv"] = (correct & keep).sum() / max((correct & keep).sum() + n, 1) * 100
            out["censored_alarms"] = int((cens & keep).sum())
    fal_old = ~hit & ~cens
    moved = fal_old & reach & ~hit
    out["fix2_share_of_fa_pct"] = moved.sum() / max((~hit & ~(we[sw] + W > T.end_t[code[sw]])).sum(), 1) * 100
    out["fix2_median_on_before_interval_min"] = float(np.nanmedian((t_first[reach & ~hit] - we[sw][reach & ~hit]) / 60)) if (reach & ~hit).any() else np.nan
    return out
