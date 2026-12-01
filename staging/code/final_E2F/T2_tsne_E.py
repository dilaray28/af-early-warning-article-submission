"""Dataset differences in feature space (Note S2, Table S11). Sinus-rhythm windows from the SHDB-AF training
patients and every external dataset; per dataset 1,000 pre-AF windows (AF onset within 20 min) and 1,000 other windows
(seed 0), standardized with the final Detector model's scaler.
  (1) dataset classifier: multinomial logistic regression, patient-grouped 5-fold cross-validation, balanced accuracy
  (2) pre-AF shift per dataset = mean(pre-AF) - mean(other), in standard deviations; cosine similarity between datasets
      (null: labels permuted within dataset; sampling noise: patient bootstrap)
  (3) the same cosine on the features the Detector model uses
t-SNE (supplementary/05_tsne.py, perplexity 30) for a figure.
Output: run_output/final_E2F/supplementary/T2_tsne_E/ (tsne_checks.md, figS_tsne_final.png)"""
import os, sys, glob, time, importlib
import numpy as np, pandas as pd, joblib
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("main", "library", "icentia"): sys.path.insert(0, os.path.join(HERE, "..", d))
from paths import OUT
from common import FEATS, BASE26, used_features
N1, SEED = 1000, 0
TD = os.path.join(OUT, "final_E2F", "supplementary", "T2_tsne_E")
E_DIR = os.path.join(OUT, "experiments", "min30", "pipeline")
FP = lambda sub, fn: os.path.join(E_DIR, sub, fn) if os.path.exists(os.path.join(E_DIR, sub, fn)) else os.path.join(OUT, sub, fn)
DC = os.path.abspath(os.path.join(HERE, "..", "..", "data_cohorts"))


def icentia_part(args):
    """08 feature path for one window part; returns the N1 smallest random keys per class (uniform sample overall)."""
    i, path, keep_uids = args
    b = importlib.import_module("08_icentia_build_and_score"); M = b.models()
    df = pd.read_parquet(path); df["UID"] = df.UID.astype(str); df = df[df.UID.isin(keep_uids) & (df.rr_n >= 30)]   # windows with < 30 RR dropped
    df = df.sort_values(["tl", "win_end_sec"]).reset_index(drop=True); df = pd.concat([df, b.trends(df)], axis=1)
    okb = df[b.CORE].notna().all(axis=1).values; p = np.full(len(df), np.nan)
    if okb.any(): p[okb] = M["hz"].predict_proba(df.loc[okb, b.CORE])[:, 1]
    df["haz20_last"] = p
    df["haz20_max_5m"] = pd.Series(p).groupby(df.tl.values).transform(lambda s: s.rolling(30, min_periods=1).max()).values
    df["haz_sdnn_interaction"] = df.haz20_max_5m * df.rr_sdnn; df["haz_stability_interaction"] = df.haz20_max_5m * df.rr_sdnn_rollstd6
    # onset inside the window (rule of 01): onsets of a segment = its windows' next_onset values
    on = df[["tl", "next_onset"]].dropna().drop_duplicates(); code = pd.Categorical(df.tl).codes.astype(np.int64)
    oc = pd.Categorical(on.tl, categories=pd.Categorical(df.tl).categories).codes.astype(np.int64); BIG = 1e8
    keys = np.sort(oc * BIG + on.next_onset.values.astype(float)); contains = np.zeros(len(df), bool)
    if len(keys):
        j = np.searchsorted(keys, code * BIG + df.win_start_sec.values, side="right"); jj = np.minimum(j, len(keys) - 1)
        contains = (j < len(keys)) & (np.floor(keys[jj] / BIG + 1e-9).astype(np.int64) == code) & (keys[jj] - code * BIG <= df.win_end_sec.values)
    df["contains_af"] = contains
    df = df[~df.contains_af & df[FEATS].notna().all(axis=1)].reset_index(drop=True)
    df["pre"] = ((df.tte_end > 0) & (df.tte_end <= 1200)).astype(int)
    df["key"] = np.random.default_rng(SEED * 1000 + i).random(len(df))
    return pd.concat([g.nsmallest(N1, "key") for _, g in df.groupby("pre")])[["UID", "pre", "key"] + FEATS]


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import balanced_accuracy_score
    sys.stdout.reconfigure(encoding="utf-8"); t0 = time.time(); os.makedirs(TD, exist_ok=True)
    rep = []
    def P(s=""): print(s, flush=True); rep.append(s)
    src = open(os.path.join(HERE, "..", "supplementary", "05_tsne.py"), encoding="utf-8").read(); ns = {}; exec(src.split("from common import *")[0], ns); tsne_numpy = ns["tsne_numpy"]
    HAZ = ["haz20_last", "haz20_max_5m", "haz_sdnn_interaction", "haz_stability_interaction"]
    parts = []
    for name, base in [("SHDB-AF (training)", "SHDB"), ("LTAFDB", "LTAFDB"), ("MIT-BIH AFDB", "MIT-BIH"), ("CPSC2021", "CPSC2021"),
                       ("LT-ECG", "LT-ECG"), ("LT-PPG", "LT-PPG"), ("IRIDIA-AF", "IRIDIA-AF")]:
        f = pd.read_parquet(FP("features", f"{base}.parquet")).sort_values(["tl", "win_end_sec"]).reset_index(drop=True)
        h = pd.read_parquet(FP("hazard", f"{base}_A.parquet")); assert (h.tl.values == f.tl.values).all()
        for c in HAZ: f[c] = h[c].values
        if base == "SHDB": f = f[h.split.values == "train"].reset_index(drop=True)
        f = f[(~f.contains_af.astype(bool)) & f[FEATS].notna().all(axis=1)]
        pre = (f.tte_end > 0) & (f.tte_end <= 1200)
        a = f[pre].sample(min(N1, int(pre.sum())), random_state=SEED); b = f[~pre].sample(min(N1, int((~pre).sum())), random_state=SEED)
        s = pd.concat([a.assign(pre=1), b.assign(pre=0)]); s["dataset"] = name; s["UID"] = s.UID.astype(str)
        P(f"- {name}: pre-AF {len(a)} of {int(pre.sum()):,}, other {len(b)} of {int((~pre).sum()):,}; {s.UID.nunique()} patients  [{time.time()-t0:.0f}s]")
        parts.append(s[["dataset", "UID", "pre"] + FEATS])
    coh = pd.read_csv(os.path.join(DC, "icentia_final_cohort_ids.csv"), dtype={"UID": str})
    files = sorted(glob.glob(os.path.join(OUT, "icentia", "windows", "part-*.parquet"))); keep = set(coh.UID)
    with Pool(4) as pool: R = pool.map(icentia_part, [(i, p, keep) for i, p in enumerate(files)])
    I = pd.concat(R, ignore_index=True); I = pd.concat([g.nsmallest(N1, "key") for _, g in I.groupby("pre")]).drop(columns="key")
    I["dataset"] = "Icentia11k"; parts.append(I[["dataset", "UID", "pre"] + FEATS])
    P(f"- Icentia11k: pre-AF {(I.pre == 1).sum()}, other {(I.pre == 0).sum()} (uniform over all eligible windows of the final cohort); {I.UID.nunique()} patients  [{time.time()-t0:.0f}s]")
    S = pd.concat(parts, ignore_index=True); S.to_parquet(os.path.join(TD, "sample.parquet"), index=False)
    DET = joblib.load(os.path.join(OUT, "models", "stage2_A_insample_hazard.joblib"))["models"]["Detector 30 s"]
    X = DET.named_steps["scl"].transform(S[FEATS].values); labs = S.dataset.values; pre = S.pre.values; uid = S.UID.values
    names = list(dict.fromkeys(labs)); ref = names[0]; K = len(names)

    # ---- (1) domain shift ----
    pred = np.empty(len(S), dtype=object); grp = (S.dataset + "|" + S.UID).values
    for tr, te in GroupKFold(5).split(X, labs, grp): pred[te] = LogisticRegression(max_iter=3000).fit(X[tr], labs[tr]).predict(X[te])
    ba = balanced_accuracy_score(labs, pred)
    P(""); P(f"## (1) Domain shift: dataset classifier (multinomial LR, patient-grouped 5-fold CV)"); P("")
    P(f"Balanced accuracy {ba:.3f} (chance {1/K:.3f}, {K} datasets). Rows = true dataset, share predicted as each dataset:"); P("")
    ct = pd.crosstab(pd.Series(labs, name="true"), pd.Series(pred, name="pred"), normalize="index").reindex(index=names, columns=names).fillna(0)
    P("| True \\ predicted | " + " | ".join(names) + " |"); P("|---" * (K + 1) + "|")
    for n in names: P(f"| {n} | " + " | ".join(f"{v:.2f}" for v in ct.loc[n].values) + " |")

    # ---- (2) pre-AF direction ----
    def vec(k, p_=None, w=None):
        p_ = pre[k] if p_ is None else p_; Xk = X[k]
        if w is None: return Xk[p_ == 1].mean(0) - Xk[p_ == 0].mean(0)
        return (w[p_ == 1, None] * Xk[p_ == 1]).sum(0) / w[p_ == 1].sum() - (w[p_ == 0, None] * Xk[p_ == 0]).sum(0) / w[p_ == 0].sum()
    cosf = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    V = {n: vec(labs == n) for n in names}
    rng = np.random.default_rng(SEED); null95, boot = {}, {}
    for n in names:
        k = labs == n; pk = pre[k]; uk = uid[k]
        null95[n] = np.quantile([cosf(vec(k, rng.permutation(pk)), V[ref]) for _ in range(200)], 0.95) if n != ref else np.nan
        up = np.unique(uk); bs = []
        for _ in range(200):   # patient bootstrap: weight = number of times the patient is drawn
            cnt = pd.Series(rng.choice(up, len(up))).value_counts(); w = pd.Series(uk).map(cnt).fillna(0).values
            if w[pk == 1].sum() == 0 or w[pk == 0].sum() == 0: continue
            bs.append(cosf(vec(k, w=w), V[ref]))
        boot[n] = np.quantile(bs, [0.025, 0.975])
    cos = pd.DataFrame([[cosf(V[a], V[b]) for b in names] for a in names], index=names, columns=names)
    used = used_features(DET); Vu = {n: V[n][used] for n in names}
    P(""); P("## (2) Pre-AF shift direction (mean pre-AF minus mean other window, 102 standardized features)"); P("")
    P(f"| Dataset | Cosine with SHDB | Patient bootstrap 95% | Null (labels permuted) 95th pct | Cosine, Detector-used features only ({int(used.sum())}) | Shift length (SD units) |")
    P("|---|---|---|---|---|---|")
    for n in names:
        P(f"| {n} | {cos.loc[n, ref]:.2f} | {boot[n][0]:.2f}-{boot[n][1]:.2f} | {'' if n == ref else f'{null95[n]:.2f}'} | {cosf(Vu[n], Vu[ref]):.2f} | {np.linalg.norm(V[n]):.2f} |")
    ext = [n for n in names if n != ref]; c_ext = cos.loc[ext, ref]
    off = cos.values[~np.eye(K, dtype=bool)]
    P(""); P(f"External datasets vs SHDB: mean cosine {c_ext.mean():.2f} (range {c_ext.min():.2f}-{c_ext.max():.2f}); all pairs: mean {off.mean():.2f} (range {off.min():.2f}-{off.max():.2f})")
    P(""); P("All pairs:"); P(""); P("| | " + " | ".join(names) + " |"); P("|---" * (K + 1) + "|")
    for n in names: P(f"| {n} | " + " | ".join(f"{v:.2f}" for v in cos.loc[n].values) + " |")
    top = pd.Series(V[ref], index=FEATS).abs().sort_values(ascending=False).head(10).index
    P(""); P("Top-10 SHDB pre-AF shift features, shift (SD units) per dataset:"); P("")
    P("| Feature | " + " | ".join(names) + " |"); P("|---" * (K + 1) + "|")
    for ft in top: P(f"| {ft} | " + " | ".join(f"{V[n][FEATS.index(ft)]:+.2f}" for n in names) + " |")

    # ---- t-SNE figure ----
    emb = tsne_numpy(X, perplexity=30, seed=SEED)
    pd.DataFrame({"dataset": labs, "pre_af": pre, "tsne1": emb[:, 0], "tsne2": emb[:, 1]}).to_csv(os.path.join(TD, "tsne_embedding.csv"), index=False)
    colors = ["#1f3a5f", "#4c78a8", "#72b7b2", "#54a24b", "#e45756", "#b279a2", "#9d755d", "#f58518"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    for n, c in zip(names, colors):
        k = labs == n; axs[0].scatter(emb[k, 0], emb[k, 1], s=3, alpha=0.55, color=c, label=n, linewidths=0, rasterized=True)
    axs[0].legend(markerscale=4, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0)); axs[0].set_title("(a) By dataset", fontsize=10)
    axs[1].scatter(emb[pre == 0, 0], emb[pre == 0, 1], s=3, alpha=0.35, color="#bbbbbb", label="Other sinus windows", linewidths=0, rasterized=True)
    axs[1].scatter(emb[pre == 1, 0], emb[pre == 1, 1], s=3, alpha=0.55, color="#c0392b", label="Pre-AF (onset within 20 min)", linewidths=0, rasterized=True)
    axs[1].legend(markerscale=4, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0)); axs[1].set_title("(b) Pre-AF vs other sinus windows", fontsize=10)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    fig.suptitle(f"Sinus-rhythm windows, 102 standardized features ({N1:,} pre-AF + {N1:,} other per dataset, perplexity 30)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(TD, "figS_tsne_final.png"), dpi=300, bbox_inches="tight", facecolor="white")
    head = ["# T2: feature-space analysis, final pipeline (8 datasets)", "", "Sample:", ""]
    open(os.path.join(TD, "tsne_checks.md"), "w", encoding="utf-8").write("\n".join(head + rep) + f"\n\nRuntime {time.time()-t0:.0f}s.\n")
    print(f"written {TD}  [{time.time()-t0:.0f}s]")
