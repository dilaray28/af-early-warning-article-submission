"""The 26 base RR features of one window, as computed when the window files of the external datasets were built.
The window-building scripts (cpsc2021_afib/C1, lt_all_patients/L1) run this file inside their own namespace, which
supplies RR_MIN, RR_MAX, MIN_BEATS, numpy (np) and scipy.stats skew / kurtosis."""
CORE_FEATS = [
    'rr_n','rr_mean','rr_median','rr_sdnn','rr_cv','rr_iqr','rr_skew','rr_kurt',
    'rr_min','rr_max','rr_range','rr_p5','rr_p95','rr_frac_short','rr_frac_long',
    'rr_rmssd','rr_pnn50','drr_std','drr_max','drr_p95','rr_jump_rate',
    'rr_mean_diff','rr_sd_diff','rr_sd1','rr_sd2','rr_sd1_sd2'
]


def compute_hrv(rr):
    rr = np.asarray(rr, dtype=float)
    rr = rr[(rr >= RR_MIN) & (rr <= RR_MAX)]
    n = len(rr)
    if n < MIN_BEATS:
        return {f: np.nan for f in CORE_FEATS}
    drr = np.diff(rr)
    sd1 = np.sqrt(0.5) * np.std(drr, ddof=1) if len(drr) > 1 else np.nan
    sd2_sq = max(0, 2*np.var(rr, ddof=1) - 0.5*np.var(drr, ddof=1)) if len(drr) > 1 else np.nan
    sd2 = np.sqrt(sd2_sq) if sd2_sq is not None else np.nan
    return {
        'rr_n':          n,
        'rr_mean':       np.mean(rr),
        'rr_median':     np.median(rr),
        'rr_sdnn':       np.std(rr, ddof=1),
        'rr_cv':         np.std(rr, ddof=1) / np.mean(rr) if np.mean(rr) > 0 else np.nan,
        'rr_iqr':        np.percentile(rr, 75) - np.percentile(rr, 25),
        'rr_skew':       float(skew(rr)),
        'rr_kurt':       float(kurtosis(rr)),
        'rr_min':        np.min(rr),
        'rr_max':        np.max(rr),
        'rr_range':      np.max(rr) - np.min(rr),
        'rr_p5':         np.percentile(rr, 5),
        'rr_p95':        np.percentile(rr, 95),
        'rr_frac_short': np.mean(rr < 0.30),
        'rr_frac_long':  np.mean(rr > 1.50),
        'rr_rmssd':      np.sqrt(np.mean(drr**2)) if len(drr) > 0 else np.nan,
        'rr_pnn50':      np.mean(np.abs(drr) > 0.05) if len(drr) > 0 else np.nan,
        'drr_std':       np.std(drr, ddof=1) if len(drr) > 1 else np.nan,
        'drr_max':       np.max(np.abs(drr)) if len(drr) > 0 else np.nan,
        'drr_p95':       np.percentile(np.abs(drr), 95) if len(drr) > 0 else np.nan,
        'rr_jump_rate':  np.mean(np.abs(drr) > 0.30) if len(drr) > 0 else np.nan,
        'rr_mean_diff':  np.mean(np.abs(drr)) if len(drr) > 0 else np.nan,
        'rr_sd_diff':    np.std(drr, ddof=1) if len(drr) > 1 else np.nan,
        'rr_sd1':        sd1,
        'rr_sd2':        sd2,
        'rr_sd1_sd2':    sd1/sd2 if (sd2 is not None and sd2 > 0) else np.nan,
    }


# ═══════════════════════════════════════════════════════════════════════════
