"""Final arc, step 2: why does training on DR16 galaxy cutouts give lower real-star accuracy
than training on the DR7-era Galaxy Zoo JPGs (steps 0-1)? CNN experiments, no embeddings.

E1. The same test galaxies in both cutout versions, faded by f onto the same DR16 sky frame,
    through the DR16-trained (full) and DR7-trained (minus_dr16_galaxies) networks.
E2. Background swaps, all built the same way: each galaxy's pixels inside its own object
    mask (sims.object_mask, 2 sigma, grown 8 px) kept, everything outside replaced by an
    empty sky made from the corner sky of another DR7 cutout or of another DR16 cutout
    (sims.empty_sky), shifted to the galaxy frame's sky level (linear flux). 2 x 2: galaxy
    {DR7, DR16} x background {DR7, DR16}.
E3. A probe CNN trained to tell the DR7 from the DR16 cutout of the same training galaxies
    (stable recipe, 1 seed), tested on the test galaxies, and its occlusion map: where does
    the processing difference live?
E4. Occlusion of the DR7-trained network on both versions of the same galaxies: share of the
    galaxy evidence in the background (> 25 px from the centre).
Usage: python finalarc_step2_dr16.py CACHE -> results/finalarc_step2_dr16_dr7.png,
results/finalarc_step2_dr16_log.txt
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import finalarc_attr as fa
import finalarc_stable as fs
import forward as fw
import models
import sims
import step3 as s3

torch.set_num_threads(4)
cache = Path(sys.argv[1])
OUT = fw.OUT
SEEDS = range(10)
NETS = {"DR16-trained (full)": "rung11", "DR7-trained": "minus_dr16_galaxies"}
BLUE, ORANGE = "#2a78d6", "#eb6834"
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def pstar(tag, X):
    out = []
    for seed in SEEDS:
        net, m, s = fa.load_net(cache, tag, seed)
        out.append(np.concatenate([fa.prob(net, fa.to_x(X[i:i + 500], m, s), 1).cpu().numpy()
                                   for i in range(0, len(X), 500)]))
    return np.array(out)                                       # (seeds, n)


def summary(P):
    per_seed = P.mean(1)
    return f"P(star) {P.mean():.3f} +/- {per_seed.std(ddof=1):.3f}, galaxy acc {100 * (P < 0.5).mean():5.1f}%"


_, d = fw.splits(star_images=False, galaxies="both")
dr7, dr16, gal_te, gal_tr, sky = d["dr7"], d["dr16"], d["gal_te"], d["gal_tr"], d["sky_te"]
del d

# alignment of the two versions (for the record): offset of the cross-correlation peak
off = []
for i in gal_te[:50]:
    a, b = dr7[i].mean(-1) - dr7[i].mean(), dr16[i].mean(-1) - dr16[i].mean()
    cc = np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real
    off.append(np.hypot(*[(o + 60) % 120 - 60 for o in np.unravel_index(cc.argmax(), cc.shape)]))
say(f"[align] DR7 vs DR16 cutout of the same galaxy: cross-correlation peak offset median {np.median(off):.1f} px")

# ---- E1 -----------------------------------------------------------------------------------------
FADES = [1.0, 0.3, 0.1, 0.03]
say(f"[E1] {len(gal_te)} test galaxies, both versions faded by f onto the same DR16 sky frame; mean over 10 seeds")
E1 = {}
for f in FADES:
    X = {v: np.stack([s3.finish(s3.fade(imgs[i], f, sky[j % len(sky)])) for j, i in enumerate(gal_te)])
         for v, imgs in [("DR7", dr7), ("DR16", dr16)]}
    for label, tag in NETS.items():
        for v in ("DR7", "DR16"):
            E1[(label, v, f)] = pstar(tag, X[v])
            say(f"[E1] f = {f:4.2f} {label:20s} on {v:4s} cutouts: {summary(E1[(label, v, f)])}")

# ---- E2 -----------------------------------------------------------------------------------------
def background(imgs, idx, rng):
    """An empty sky from the corners of a random cutout in idx (retry until one is clean)."""
    while True:
        e = sims.empty_sky(imgs[idx[rng.integers(len(idx))]], rng)
        if e is not None:
            return e


def swap(v, bg):
    u, ub = s3.linear(v), s3.linear(bg)
    inside = sims.object_mask(v, nsig=2.0, grow=8)[..., None]
    return s3.finish(np.where(inside, u, ub - s3.sky_level(ub) + s3.sky_level(u)))


rng = np.random.default_rng(0)
E2 = {}
n2 = 400
for gv, gimgs in [("DR7", dr7), ("DR16", dr16)]:
    for bv, bimgs in [("DR7", dr7), ("DR16", dr16)]:
        X = np.stack([swap(gimgs[i], background(bimgs, gal_tr, rng)) for i in gal_te[:n2]])
        for label, tag in NETS.items():
            E2[(label, gv, bv)] = pstar(tag, X)
say(f"[E2] {n2} test galaxies, own pixels inside the object mask, empty sky from another cutout outside "
    f"(f = 1); mean over 10 seeds")
for label in NETS:
    for gv in ("DR7", "DR16"):
        for bv in ("DR7", "DR16"):
            say(f"[E2] {label:20s} galaxy {gv:4s} + background {bv:4s}: {summary(E2[(label, gv, bv)])}")

# ---- E3: probe ----------------------------------------------------------------------------------
Xp = np.concatenate([np.stack([s3.finish(s3.linear(dr7[i])) for i in gal_tr]),
                     np.stack([s3.finish(s3.linear(dr16[i])) for i in gal_tr])])
yp = np.r_[np.zeros(len(gal_tr)), np.ones(len(gal_tr))].astype(int)
xu8 = torch.from_numpy(Xp).to(models.DEVICE).permute(0, 3, 1, 2).contiguous()
del Xp
perm = torch.from_numpy(np.random.default_rng(0).permutation(len(yp)))
n_val = int(0.1 * len(yp))
iv, it = perm[:n_val].to(models.DEVICE), perm[n_val:].to(models.DEVICE)
xf = xu8[it].float() / 255.0
mp, sp = xf.mean().item(), xf.std().item()
del xf
norm = lambda u: (u.float() / 255.0 - mp) / sp
y = torch.from_numpy(yp)
torch.manual_seed(0)
probe = models.cnn()
models.train_stable(probe, norm(xu8[it]), y[it.cpu()], norm(xu8[iv]), y[iv.cpu()], seed=0,
                    **fs.RECIPES["cosine_d4"])
del xu8
probe.eval()
T7 = np.stack([s3.finish(s3.linear(dr7[i])) for i in gal_te])
T16 = np.stack([s3.finish(s3.linear(dr16[i])) for i in gal_te])
pa = lambda X: np.concatenate([fa.prob(probe, fa.to_x(X[i:i + 500], mp, sp), 1).cpu().numpy() for i in range(0, len(X), 500)])
p7, p16 = pa(T7), pa(T16)
say(f"[E3] probe CNN, DR7 vs DR16 cutouts of the same galaxies: test accuracy "
    f"{100 * (np.mean(p7 < 0.5) + np.mean(p16 >= 0.5)) / 2:.1f}% ({len(gal_te)} pairs)")
Xs = np.load(cache / "test_step3.npz")["Xt"]
kt = np.load(OUT / "finalarc_step0_runs10.npz")["kt"]
for name, k in [("real test stars", 2), ("sim test stars", 1)]:
    say(f"[E3] probe on {name}: P(DR16-like) mean {pa(Xs[kt == k]).mean():.3f}")
fr = {"DR7": [], "DR16": []}
for i in range(40):
    for v, X in [("DR7", T7), ("DR16", T16)]:
        occ, _ = fa.occlusion(probe, mp, sp, X[i], 1 if v == "DR16" else 0, stride=4)
        fr[v].append(fa.radial_fractions(np.clip(occ, 0, None) + 1e-12, X[i])[0])
area = fa.radial_fractions(np.ones((120, 120)), T7[0])[1]
say("[E3] probe occlusion (drop in P(true version)), share in core r<4 / 4-15 / 15-25 / >25 px: "
    + "; ".join(f"{v} {np.round(np.mean(fr[v], 0), 3)}" for v in fr) + f"; area {np.round(area, 3)}")

# ---- E4 -----------------------------------------------------------------------------------------
say("[E4] occlusion, galaxy evidence (drop in P(galaxy)), share in core / 4-15 / 15-25 / >25 px; "
    "40 test galaxies, f = 1, seeds 0-2")
E4 = {}
for label, tag in NETS.items():
    for v, X in [("DR7", T7), ("DR16", T16)]:
        fr = []
        for seed in range(3):
            net, m, s = fa.load_net(cache, tag, seed)
            for i in range(40):
                occ, _ = fa.occlusion(net, m, s, X[i], 0, stride=4)
                fr.append(fa.radial_fractions(np.clip(occ, 0, None) + 1e-12, X[i])[0])
        E4[(label, v)] = np.mean(fr, 0)
        say(f"[E4] {label:20s} on {v:4s} cutouts: {np.round(E4[(label, v)], 3)}")

# ---- E5: what differs between the two versions, in plain image statistics ------------------------
say("[E5] the same test galaxies (f = 1, shared stretch/JPEG round trip), medians: second-moment radius "
    "(px, r < 12), flux within r < 20 px, central peak (linear, channel mean), sky rms beyond r > 50 px")
for v, X in [("DR7", T7), ("DR16", T16)]:
    lin = [s3.linear(x) for x in X[:400]]
    say(f"[E5] {v:4s}: r_rms {np.median([s3.second_moment_radius(x) for x in X[:400]]):.2f}, flux "
        f"{np.median([s3.total_flux(u) for u in lin]):.0f}, peak {np.median([u[55:65, 55:65].mean(-1).max() for u in lin]):.1f}, "
        f"sky rms {np.median([u[s3.R > 50].mean(-1).std() for u in lin]):.3f}")
dP = E1[("DR7-trained", "DR16", 0.1)].mean(0) - E1[("DR7-trained", "DR7", 0.1)].mean(0)
dr = np.array([s3.second_moment_radius(a) - s3.second_moment_radius(b) for a, b in zip(T7, T16)])
from scipy import stats
rho, p = stats.spearmanr(dr, dP)
say(f"[E5] DR7-trained net, f = 0.1: per galaxy, rise in P(star) from the DR7 to the DR16 cutout vs the drop in "
    f"r_rms (DR7 - DR16): Spearman {rho:+.2f} (p {p:.1g}, n = {len(dr)})")

# ---- figure -------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
for ax, label in zip(axes[:2], NETS):
    for v, c, mk in [("DR7", ORANGE, "s-"), ("DR16", BLUE, "o-")]:
        val = np.array([E1[(label, v, f)].mean(1) for f in FADES])
        ax.errorbar(FADES, val.mean(1), val.std(1, ddof=1), fmt=mk, color=c, capsize=3, label=f"{v} cutouts")
    ax.set_xscale("log")
    ax.set_xlabel("fade factor f")
    ax.set_ylabel("mean P(star) on test galaxies (want 0)")
    ax.set_title(f"E1: {label}, same galaxies, two cutout versions", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(color="0.92")
ax = axes[2]
labels, vals, errs, cols = [], [], [], []
for label, c in zip(NETS, (BLUE, ORANGE)):
    for gv in ("DR7", "DR16"):
        for bv in ("DR7", "DR16"):
            P = E2[(label, gv, bv)].mean(1)
            labels.append(f"{label.split()[0]}: gal {gv}\n+ bg {bv}")
            vals.append(P.mean())
            errs.append(P.std(ddof=1))
            cols.append(c)
ax.bar(range(len(vals)), vals, yerr=errs, color=cols, capsize=3)
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
ax.set_ylabel("mean P(star) on test galaxies")
ax.set_title("E2: background swaps (blue DR16-trained, orange DR7-trained net)", fontsize=9)
fig.suptitle("DR16 vs DR7 galaxy cutouts: what the two star/galaxy networks call the same galaxies (10 seeds)")
fig.savefig(OUT / "finalarc_step2_dr16_dr7.png", dpi=130)
(OUT / "finalarc_step2_dr16_log.txt").write_text("\n".join(log) + "\n")
