"""Final arc, step 5: anomaly hunt in the 300 real SDSS fields (scores, flag rates, contact sheets).

Network: catA, the final classifier (step-3 configuration (a)+(b) with the SDSS catalog star colors,
finalarc_step4_catcolors_train.py), all 10 seeds. It is two-class (galaxy 0, star 1).
Scores (higher = more unknown), as in step5.py:
  msp          1 - max softmax
  energy       -logsumexp(logits)
  mahalanobis  distance to the nearest class mean in the trunk features (PCA to 256 dims, shared
               covariance with step5.py's regularization), fitted on catA's own training sets
Each score is computed per seed and averaged over the 10 seeds.
Calibration: the threshold is the 95th percentile of the score on a random half of the simulated
known test set (test_sim_catfull, permutation seed 0); the other half checks that known objects are
flagged about 5% of the time.
Detections: every 5-sigma source in the 300 fields, as in finalarc_step4_detect.py (CACHE/fields_all.npz).
Ranking: per score, highest first; a detection within 20 px of a higher-ranked one in the same field
is a duplicate of the same object and is dropped from the ranking.
Usage: python finalarc_step5_anomalies.py CACHE -> results/finalarc_step5_scores.npz,
results/finalarc_step5_log.txt, results/finalarc_step5_top_<score>.png (top 50 per score, for
inspection by eye)
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA

import finalarc_attr as fa
import step3 as s3

torch.set_num_threads(2)
cache = Path(sys.argv[1])
OUT = Path(__file__).parent / "results"
SCORES = ["msp", "energy", "mahalanobis"]
TRAIN = ["train_catfull", "train_redshift_fixABcat"]
N_TOP, DUP_PX = 50, 20
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def run(net, m, s, X, batch=500):
    """Trunk features and logits for uint8 images (n, 120, 120, 3)."""
    f, z = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = fa.to_x(np.asarray(X[i:i + batch]), m, s)
            h = net[:-1](x)
            f.append(h.cpu().numpy())
            z.append(net[-1](h).cpu().numpy())
    return np.concatenate(f), np.concatenate(z)


def scores(f, logits, pca, mus, prec):
    zf = pca.transform(f)
    lse = logits.max(1) + np.log(np.exp(logits - logits.max(1, keepdims=True)).sum(1))
    p = np.exp(logits - lse[:, None])
    d = np.stack([np.einsum("ij,jk,ik->i", zf - mu, prec, zf - mu) for mu in mus], 1)
    return {"msp": 1 - p.max(1), "energy": -lse, "mahalanobis": d.min(1), "p_star": p[:, 1]}


sim = np.load(cache / "test_sim_catfull.npz")
X_sim, y_sim = sim["X"], sim["y"]
fa_ = np.load(cache / "fields_all.npz")
W, meta = fa_["W"], fa_["meta"]
fid, yy, xx, typ, rmag, central = meta.T
fid, central = fid.astype(int), central.astype(bool)
X_tr = [np.load(cache / f"{p}_X.npy", mmap_mode="r") for p in TRAIN]
y_tr = np.concatenate([np.load(cache / f"{p}_y.npy") for p in TRAIN])

per_seed = {k: {"sim": [], "field": []} for k in SCORES + ["p_star"]}
for seed in range(10):
    net, m, s = fa.load_net(cache, "catA", seed)
    f_tr = np.concatenate([run(net, m, s, X)[0] for X in X_tr])
    pca = PCA(256, random_state=0).fit(f_tr)
    z_tr = pca.transform(f_tr)
    del f_tr
    mus = np.stack([z_tr[y_tr == c].mean(0) for c in (0, 1)])
    resid = z_tr - mus[y_tr]
    cov = resid.T @ resid / len(resid)
    prec = np.linalg.inv(cov + 1e-3 * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0]))
    for name, X in [("sim", X_sim), ("field", W)]:
        sc = scores(*run(net, m, s, X), pca, mus, prec)
        for k in per_seed:
            per_seed[k][name].append(sc[k])
    say(f"[seed {seed}] PCA(256) keeps {100 * pca.explained_variance_ratio_.sum():.1f}% of the trunk-feature variance")
    del net, z_tr, resid
    torch.cuda.empty_cache()

S = {k: {n: np.mean(v, 0) for n, v in d.items()} for k, d in per_seed.items()}
p_star = S["p_star"]["field"]
perm = np.random.default_rng(0).permutation(len(y_sim))
cal, chk = perm[:len(perm) // 2], perm[len(perm) // 2:]
thr = {k: np.quantile(S[k]["sim"][cal], 0.95) for k in SCORES}
pred_ok = (S["p_star"]["sim"] > 0.5) == (y_sim == 1)
say(f"[known] simulated test set: {len(y_sim)} objects, 10-seed-mean accuracy {100 * pred_ok.mean():.1f}%; "
    f"thresholds from the {len(cal)}-object calibration half, checked on the other {len(chk)}")

groups = {"simulated known (check half)": None,
          "real catalog stars": (typ == 6) & ~central,
          "real catalog galaxies": (typ == 3) & ~central,
          "central Galaxy Zoo galaxies": central,
          "no catalog object within 3 px": (typ == -1) & ~central,
          "all real detections": np.ones(len(W), bool)}
for k in SCORES:
    parts = []
    for g, sel in groups.items():
        fl = (S[k]["sim"][chk] > thr[k]) if sel is None else (S[k]["field"][sel] > thr[k])
        parts.append(f"{g} {100 * fl.mean():.1f}% (n = {fl.size})")
    say(f"[flagged] {k:11s}: " + "; ".join(parts))
for k in SCORES:
    sim_class = [100 * np.mean(S[k]["sim"][chk][y_sim[chk] == c] > thr[k]) for c in (0, 1)]
    say(f"[flagged] {k:11s}: simulated check half by class: galaxies {sim_class[0]:.1f}%, stars {sim_class[1]:.1f}%")


def ranking(score):
    kept = []
    for j in np.argsort(-score):
        if any(fid[i] == fid[j] and np.hypot(yy[i] - yy[j], xx[i] - xx[j]) < DUP_PX for i in kept):
            continue
        kept.append(j)
    return np.array(kept)


rank = {k: ranking(S[k]["field"]) for k in SCORES}
top = {k: rank[k][:N_TOP] for k in SCORES}
for a in range(3):
    for b in range(a + 1, 3):
        say(f"[overlap] top {N_TOP}: {SCORES[a]} and {SCORES[b]} share {len(np.intersect1d(top[SCORES[a]], top[SCORES[b]]))}")
say(f"[overlap] in all three top {N_TOP}s: {len(set(top['msp']) & set(top['energy']) & set(top['mahalanobis']))}; "
    f"distinct objects across the three: {len(set(np.concatenate(list(top.values()))))}")
REF = {6: "SDSS star", 3: "SDSS galaxy", -1: "no SDSS object"}
for k in SCORES:
    t = top[k]
    kinds = [REF.get(int(v), "SDSS other") if not central[j] else "central GZ galaxy" for j, v in zip(t, typ[t])]
    u, c = np.unique(kinds, return_counts=True)
    say(f"[top {N_TOP}] {k:11s}: " + ", ".join(f"{a} {b}" for a, b in zip(u, c)) +
        f"; called star {np.sum(p_star[t] > 0.5)}, galaxy {np.sum(p_star[t] <= 0.5)}")

names = [r["name"] for r in csv.DictReader(open(s3.SD / "fields" / "index.csv"))]
np.savez(OUT / "finalarc_step5_scores.npz", **{f"{k}_field": S[k]["field"] for k in SCORES + ["p_star"]},
         **{f"{k}_sim": S[k]["sim"] for k in SCORES + ["p_star"]}, **{f"rank_{k}": rank[k] for k in SCORES},
         thr=np.array([thr[k] for k in SCORES]), meta=meta, y_sim=y_sim, cal=cal, chk=chk, names=np.array(names))

# ---- contact sheets: the top 50 per score, for inspection by eye ---------------------------------------
for k in SCORES:
    fig, axes = plt.subplots(5, 10, figsize=(20, 11.6), constrained_layout=True)
    for r, (ax, j) in enumerate(zip(axes.flat, top[k])):
        ax.imshow(W[j])
        ax.set_xticks([])
        ax.set_yticks([])
        lab = f"P(star) = {p_star[j]:.2f}" if p_star[j] > 0.5 else f"P(galaxy) = {1 - p_star[j]:.2f}"
        ref = "central GZ" if central[j] else REF.get(int(typ[j]), "other")
        ax.set_title(f"#{r + 1} [{j}] {names[fid[j]][-8:]}\n{lab}, called: {'star' if p_star[j] > 0.5 else 'galaxy'}\n{ref}",
                     fontsize=7)
    fig.suptitle(f"Top {N_TOP} real detections by {k} (catA, 10-seed mean); threshold {thr[k]:.3g} flags 5% of "
                 f"simulated known objects. 120 px = 24\" windows; JPEG pixels are stretched, not linear.", fontsize=11)
    fig.savefig(OUT / f"finalarc_step5_top_{k}.png", dpi=90)
    plt.close(fig)
(OUT / "finalarc_step5_log.txt").write_text("\n".join(log) + "\n")
