"""Exact NumPy t-SNE (tsne_numpy) used by final_E2F/T2_tsne_E.py."""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf-8")


def tsne_numpy(X, perplexity=30, n_iter=1000, seed=0):
    """Exact t-SNE (van der Maaten & Hinton 2008) in NumPy.
    Settings mirror sklearn defaults: PCA-50 input, kNN (3*perplexity) affinities, early exaggeration 12
    for 250 iterations, learning rate N/48, momentum 0.5 -> 0.8, gains."""
    X = X - X.mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Xp = (X @ Vt[:50].T).astype(np.float32)
    n = len(Xp)
    sq = (Xp ** 2).sum(1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * Xp @ Xp.T, 0).astype(np.float32)
    np.fill_diagonal(D, np.inf)
    k = min(n - 1, int(3 * perplexity))
    nn = np.argpartition(D, k, axis=1)[:, :k]
    Dk = np.take_along_axis(D, nn, 1).astype(np.float64)
    del D
    target = np.log(perplexity)
    lo, hi, beta = np.zeros(n), np.full(n, np.inf), np.ones(n)
    for _ in range(100):
        Pk = np.exp(-(Dk - Dk.min(1, keepdims=True)) * beta[:, None])
        s = Pk.sum(1); Pk /= s[:, None]
        H = -(Pk * np.log(np.maximum(Pk, 1e-300))).sum(1)
        big = H > target
        lo = np.where(big, beta, lo); hi = np.where(big, hi, beta)
        beta = np.where(np.isinf(hi), beta * 2, (lo + hi) / 2)
    P = np.zeros((n, n), dtype=np.float32)
    P[np.repeat(np.arange(n), k), nn.ravel()] = Pk.ravel()
    P = P + P.T; P /= P.sum(); np.maximum(P, 1e-12, out=P)
    rng = np.random.default_rng(seed)
    Y = (Xp[:, :2] / Xp[:, 0].std() * 1e-4).astype(np.float32)
    upd = np.zeros_like(Y); gains = np.ones_like(Y)
    lr = max(n / 12 / 4, 50)
    for it in range(n_iter):
        exag, mom = (12.0, 0.5) if it < 250 else (1.0, 0.8)
        sy = (Y ** 2).sum(1)
        num = sy[:, None] + sy[None, :] - 2 * Y @ Y.T
        num += 1; np.reciprocal(num, out=num); np.fill_diagonal(num, 0)
        Q = num / num.sum()
        W = (exag * P - np.maximum(Q, 1e-12)) * num
        del Q
        grad = 4 * (W.sum(1)[:, None] * Y - W @ Y)
        del W, num
        inc = np.sign(grad) != np.sign(upd)
        gains = np.where(inc, gains + 0.2, gains * 0.8).clip(0.01)
        upd = mom * upd - lr * gains * grad
        Y += upd
        if it % 100 == 0: print(f"  t-SNE iter {it}", flush=True)
    return Y
from common import *

N, PERPLEXITY, SEED = 2000, 30, 0
H = HEART + "\\"
DATASETS = [
    ("SHDB-AF (training cohort)", SHDB_PATH, None),
    ("LTAFDB", H + "ltafdb_windows.parquet", None),
    ("MIT-BIH AFDB", H + "mitbih_afdb_windows.parquet", None),
    ("CPSC2021", H + "cpsc2021_windows.parquet", None),
    ("LT-ECG", H + "zenodo_ecgppg_windows.parquet", set()),   # all patients included
    ("LT-PPG", H + "zenodo_ppg_windows.parquet", set()),
    ("Icentia11k", H + "icentia11k_elim_v4.parquet", None),
]
NEED = sorted(set(FEATS) - {"haz_sdnn_interaction", "haz_stability_interaction"}) + ["UID", "at_risk"]


def sample(path, bad, rng):
    pf = pq.ParquetFile(path)
    cols = [c for c in NEED if c in pf.schema.names]
    per_batch = []
    for batch in pf.iter_batches(batch_size=200_000, columns=cols):
        d = batch.to_pandas()
        d = d[d["at_risk"] == 1] if "at_risk" in d else d
        if bad: d = d[~d["UID"].isin(bad)]
        d = d.dropna(subset=[c for c in cols if c not in ("UID", "at_risk")])
        if len(d): per_batch.append(d.sample(min(len(d), N), random_state=int(rng.integers(1e9))))
    d = pd.concat(per_batch)
    d = d.sample(min(N, len(d)), random_state=SEED)
    d["haz_sdnn_interaction"] = d["haz20_max_5m"] * d["rr_sdnn"]
    d["haz_stability_interaction"] = d["haz20_max_5m"] * d["rr_sdnn_rollstd6"]
    return d


rng = np.random.default_rng(SEED)
pipe = REFERENCE_MODEL["Detector_30s"]["pipeline"]
Xs, labs = [], []
for name, path, bad in DATASETS:
    d = sample(path, bad, rng)
    Xs.append(pipe.named_steps["scl"].transform(pipe.named_steps["imp"].transform(d[FEATS].values)))
    labs += [name] * len(d)
    print(f"{name}: {len(d)} windows, {d['UID'].nunique()} patients", flush=True)
X = np.vstack(Xs); labs = np.array(labs)
emb = tsne_numpy(X, perplexity=PERPLEXITY, seed=SEED)
pd.DataFrame({"dataset": labs, "tsne1": emb[:, 0], "tsne2": emb[:, 1]}).to_csv(OUT + r"\tsne_embedding.csv", index=False)

colors = ["#1f3a5f", "#4c78a8", "#72b7b2", "#54a24b", "#e45756", "#b279a2", "#f58518"]
fig, ax = plt.subplots(figsize=(6.5, 5.2))
for (name, _, _), c in zip(DATASETS, colors):
    k = labs == name
    ax.scatter(emb[k, 0], emb[k, 1], s=3, alpha=0.55, color=c, label=name, linewidths=0, rasterized=True)
ax.set_xlabel("t-SNE 1", fontsize=10); ax.set_ylabel("t-SNE 2", fontsize=10)
ax.set_xticks([]); ax.set_yticks([])
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(markerscale=4, fontsize=9, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
ax.set_title(f"Sinus-rhythm windows, 102 standardized features\n({N:,} per dataset, perplexity {PERPLEXITY})", fontsize=10)
fig.tight_layout()
fig.savefig(OUT + r"\figS_tsne_datasets.png", dpi=300, bbox_inches="tight", facecolor="white")
print("Saved figS_tsne_datasets.png")
