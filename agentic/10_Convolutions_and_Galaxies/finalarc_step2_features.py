"""Final arc, step 2a: the feature space. Penultimate features (the flattened trunk output,
32 x 11 x 11 = 3872 numbers) of the stable networks saved by finalarc_step2_train.py.

Secondary, quick check. Each rung's simulated test stars against step 3's real test stars
(600 each), seen by fixed observers, the full model's networks and the real-star-trained
networks (one feature space for every rung; the ladder networks are not used). Distance =
   Frechet distance of the two Gaussians, in all 3872 dimensions (exact, via the nuclear norm
   of the centred data product) and in the top 10 PCs of a PCA fitted once on the full
   model's features of real stars, simulated stars and galaxies.
Usage: python finalarc_step2_features.py CACHE -> results/finalarc_step2_features.npz,
results/finalarc_step2_clouds.png, results/finalarc_step2_frechet.png,
results/finalarc_step2_features_log.txt
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

import forward as fw
import models
import step3 as s3

torch.set_num_threads(4)
cache = Path(sys.argv[1])
OUT = fw.OUT
SEEDS = range(10)
N_PC = 10
BLUE, ORANGE, MUTED, INK = "#2a78d6", "#eb6834", "#52514e", "#0b0b0b"
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def load_net(tag, seed):
    ck = torch.load(cache / "nets" / f"{tag}_seed{seed}.pt", weights_only=False)
    net = models.cnn()
    net.load_state_dict(ck["state"])
    return net.to(models.DEVICE).eval(), ck["mean"], ck["std"]


def run(net, m, s, X, batch=500):
    """(features (n, 3872), P(star) (n,)) for uint8 images X (n, 120, 120, 3)."""
    trunk, head = net[:-1], net[-1]
    F, P = [], []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = (torch.from_numpy(X[i:i + batch]).to(models.DEVICE).permute(0, 3, 1, 2).float() / 255.0 - m) / s
            f = trunk(x)
            F.append(f.cpu().numpy())
            P.append(torch.softmax(head(f), 1)[:, 1].cpu().numpy())
    return np.concatenate(F).astype(np.float64), np.concatenate(P)


def frechet(A, B):
    """Frechet distance of Gaussians fitted to rows of A and B (ML covariances), exactly,
    in any dimension: Tr sqrt(C_A C_B) = nuclear norm of Ac Bc^T / sqrt(n_A n_B)."""
    Ac, Bc = A - A.mean(0), B - B.mean(0)
    cross = np.linalg.svd(Ac @ Bc.T, compute_uv=False).sum() / np.sqrt(len(A) * len(B))
    trA, trB = (Ac ** 2).sum() / len(A), (Bc ** 2).sum() / len(B)
    return ((A.mean(0) - B.mean(0)) ** 2).sum() + trA + trB - 2 * cross, trA + trB


r10 = np.load(OUT / "finalarc_step0_runs10.npz")
kt, Ft = r10["kt"], r10["Ft"]
Xt = np.load(cache / "test_step3.npz")["Xt"]
real = Xt[kt == 2]
sims = {}
for k in range(12):                                                  # host RAM: stars only, galaxies of rung 11
    t = np.load(cache / f"test_sim_rung{k}.npz")
    sims[k] = (t["X"][t["y"] == 1], t["X"][t["y"] == 0] if k == 11 else None)
    del t
st = np.load(OUT / "finalarc_stable_runs.npz")
acc = np.array([100 * (st[f"p{k}_cosine_d4"][:, kt == 2] > 0.5).mean() for k in range(12)])

# ---- 1. the ladder in feature space ------------------------------------------------------------
res = {}
pcs = {}
for obs in ["rung11", "real"]:
    D_full, D_pc = np.zeros((10, 12)), np.zeros((10, 12))
    for seed in SEEDS:
        net, m, s = load_net(obs, seed)
        f_real, _ = run(net, m, s, real)
        f_sim = {k: run(net, m, s, sims[k][0])[0] for k in range(12)}
        f_gal = run(net, m, s, sims[11][1])[0]
        fit = np.concatenate([f_real, f_sim[11], f_gal])              # PCA once, on the full model's sets
        mu = fit.mean(0)
        _, _, Vt = np.linalg.svd(fit - mu, full_matrices=False)
        V = Vt[:N_PC].T
        for k in range(12):
            D_full[seed, k] = frechet(f_real, f_sim[k])[0]
            D_pc[seed, k] = frechet((f_real - mu) @ V, (f_sim[k] - mu) @ V)[0]
        if seed == 0:
            pcs[obs] = {"real": (f_real - mu) @ V[:, :2], "gal": (f_gal - mu) @ V[:, :2],
                        **{k: (f_sim[k] - mu) @ V[:, :2] for k in range(12)}}
    res[f"D_full_{obs}"], res[f"D_pc_{obs}"] = D_full, D_pc

say(f"[ladder] Frechet distance, real test stars (600) vs each rung's simulated test stars (600); "
    f"mean +/- std over 10 seeds of the observing networks. Step-0 accuracy: stable cosine_d4, 10 seeds.")
names = {"D_full_rung11": "full-model observer, 3872-d", "D_pc_rung11": f"full-model observer, top {N_PC} PCs",
         "D_full_real": "real-trained observer, 3872-d", "D_pc_real": f"real-trained observer, top {N_PC} PCs"}
say(f"[ladder] {'rung':30s} {'acc %':>6s} " + " ".join(f"{n[:22]:>24s}" for n in names))
for k in range(12):
    say(f"[ladder] {k:2d} {fw.RUNG_NAMES[k]:27s} {acc[k]:6.1f} " + " ".join(
        f"{res[n][:, k].mean():13.4g} +/- {res[n][:, k].std(ddof=1):8.2g}" for n in names))
for n, label in names.items():
    mean = res[n].mean(0)
    for lo, tag in [(0, "rungs 0-11"), (2, "rungs 2-11"), (6, "rungs 6-11 (DR16 galaxies)")]:
        rho, p = stats.spearmanr(mean[lo:], acc[lo:])
        r, pr = stats.pearsonr(mean[lo:], acc[lo:])
        say(f"[corr] {label:42s} vs accuracy, {tag:27s}: Spearman {rho:+.2f} (p {p:.2g}), Pearson {r:+.2f} (p {pr:.2g})")
    d611 = res[n][:, 11] - res[n][:, 6]
    say(f"[fitted] {label:42s}: rung 11 - rung 6 = {d611.mean():+.4g} +/- {d611.std(ddof=1):.2g} "
        f"(paired over seeds; t = {d611.mean() / (d611.std(ddof=1) / np.sqrt(10)):+.1f})")

# small multiples: the clouds per rung, full-model observer, seed 0
fig, axes = plt.subplots(3, 4, figsize=(15, 11), sharex=True, sharey=True, constrained_layout=True)
P = pcs["rung11"]
for k, ax in enumerate(axes.flat):
    ax.scatter(*P["gal"].T, s=3, color="0.8", label="sim-test galaxies (rung 11)", rasterized=True)
    ax.scatter(*P["real"].T, s=5, color=INK, alpha=0.5, label="real stars", rasterized=True)
    ax.scatter(*P[k].T, s=5, color=BLUE, alpha=0.5, label=f"simulated stars", rasterized=True)
    ax.set_title(f"{k} {fw.RUNG_NAMES[k]}\nFD (top {N_PC} PCs) {res['D_pc_rung11'][:, k].mean():.3g}", fontsize=9)
    if k == 0:
        ax.legend(fontsize=7, markerscale=3, loc="upper right")
lim = np.percentile(np.abs(np.concatenate([P["real"], P[11], P["gal"]])), 99.5) * 1.3
axes[0, 0].set_xlim(-lim, lim)
axes[0, 0].set_ylim(-lim, lim)
for ax in axes[-1]:
    ax.set_xlabel("PC 1")
for ax in axes[:, 0]:
    ax.set_ylabel("PC 2")
fig.suptitle("Real vs simulated stars in the full model's feature space (PCA fitted once on the full model's "
             "features; one network, seed 0).\nEach panel: the simulated test stars of one ladder rung. "
             "Colors are stretched JPEG pixels, not linear flux.", fontsize=10)
fig.savefig(OUT / "finalarc_step2_clouds.png", dpi=130)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
x = np.arange(12)
for n, c, mk in [("D_pc_rung11", BLUE, "o-"), ("D_pc_real", ORANGE, "s-")]:
    axes[0].errorbar(x, res[n].mean(0), res[n].std(0, ddof=1), fmt=mk, color=c, capsize=3, label=names[n])
axes[0].set_yscale("log")
axes[0].set_ylabel("Frechet distance, real vs sim stars")
axes[0].set_xticks(x)
axes[0].set_xticklabels([f"{k} {n}" for k, n in enumerate(fw.RUNG_NAMES)], rotation=60, ha="right", fontsize=8)
axes[0].legend(fontsize=8)
axes[0].grid(axis="y", color="0.9")
for k in range(12):
    axes[1].annotate(str(k), (res["D_pc_rung11"][:, k].mean(), acc[k]), fontsize=8, xytext=(3, 3),
                     textcoords="offset points")
axes[1].errorbar(res["D_pc_rung11"].mean(0), acc, xerr=res["D_pc_rung11"].std(0, ddof=1), fmt="o", color=BLUE, capsize=2)
axes[1].set_xscale("log")
axes[1].set_xlabel(f"Frechet distance (full-model observer, top {N_PC} PCs)")
axes[1].set_ylabel("step-0 real-star accuracy (%)")
axes[1].set_title("labels: rung", fontsize=9)
fig.suptitle("Secondary check: distance between the real-star and simulated-star clouds along the ladder, "
             "seen by fixed networks (10 seeds each)", fontsize=10)
fig.savefig(OUT / "finalarc_step2_frechet.png", dpi=130)
np.savez(OUT / "finalarc_step2_features.npz", **res)
(OUT / "finalarc_step2_features_log.txt").write_text("\n".join(log) + "\n")
