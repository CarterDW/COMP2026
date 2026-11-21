"""Final arc, step 2: what the CNN looks at. Occlusion maps and integrated gradients
(finalarc_attr.py) for the stable full model (cosine_d4) and the DR7-galaxy-trained model.

1. Gallery: real star, simulated star, galaxy (step 3's test set), cosmic ray and satellite
   trail (simulated on real sky, step 5's flux ranges), each bright and faint.
2. Checks over 100 real and 100 simulated test stars, networks seeds 0-2: share of the
   positive occlusion drop and of |IG| in the core (r < 4 px), wings (4-15), outer (15-25)
   and background (> 25), against the area shares.
3. Grayscale stars (step 6): IG of the channel-mean version of 100 real stars; block
   structure measured as the spectral power of the high-passed map at the JPEG grid
   periods (16 px, 8 px) over the median power of the other frequencies (1 = no grid).
4. Real stars the full model gets wrong vs right; and the same real stars under the
   DR16- and DR7-trained networks.
Usage: python finalarc_step2_attrib.py CACHE -> results/finalarc_step2_gallery.png,
results/finalarc_step2_wrong_right.png, results/finalarc_step2_gray.png,
results/finalarc_step2_attrib_log.txt
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

import finalarc_attr as fa
import forward as fw
import sims
import step3 as s3

torch.set_num_threads(4)
cache = Path(sys.argv[1])
OUT = fw.OUT
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def called(p):
    return "star" if p > 0.5 else "galaxy"


r10 = np.load(OUT / "finalarc_step0_runs10.npz")
kt, Ft = r10["kt"], r10["Ft"]
Xt = np.load(cache / "test_step3.npz")["Xt"]
p_full = np.load(OUT / "finalarc_stable_runs.npz")["p11_cosine_d4"].mean(0)          # 10-seed mean
p_dr7 = np.load(OUT / "finalarc_step1_runs.npz")["p_minus_dr16_galaxies_step3"].mean(0)
sky_names = np.load(OUT / "step3_sky_usable.npy")
_, sky = s3.load_dir("sky", sky_names[-10:])
full = [fa.load_net(cache, "rung11", s) for s in range(3)]
dr7 = [fa.load_net(cache, "minus_dr16_galaxies", s) for s in range(3)]


def pick(kind, q):
    idx = np.flatnonzero(kt == kind)
    return idx[np.argsort(Ft[idx])[int(q * (len(idx) - 1))]]


rng = np.random.default_rng(3)
artifacts = {("cosmic ray", "bright"): s3.finish(s3.linear(sky[0]) + sims.cosmic_track(rng, 3000)),
             ("cosmic ray", "faint"): s3.finish(s3.linear(sky[1]) + sims.cosmic_track(rng, 300)),
             ("satellite trail", "bright"): s3.finish(s3.linear(sky[2]) + sims.trail(rng, 3.5, 40)),
             ("satellite trail", "faint"): s3.finish(s3.linear(sky[3]) + sims.trail(rng, 3.5, 5))}
rows = [("real star\n(step 3 test)", 2), ("simulated star\n(full model)", 1), ("galaxy\n(DR16, faded)", 0),
        ("cosmic ray\n(simulated)", "cosmic ray"), ("satellite trail\n(simulated)", "satellite trail")]

# ---- 1. gallery --------------------------------------------------------------------------------
net, m, s = full[0]
fig, axes = plt.subplots(5, 6, figsize=(15, 13.5), constrained_layout=True)
for r, (label, kind) in enumerate(rows):
    for c, (b, q) in enumerate([("bright", 0.9), ("faint", 0.15)]):
        v = Xt[pick(kind, q)] if isinstance(kind, int) else artifacts[(kind, b)]
        occ, p = fa.occlusion(net, m, s, v, 1)
        ig, _, _ = fa.integrated_gradients(net, m, s, v, 1)
        ax = axes[r, 3 * c:3 * c + 3]
        ax[0].imshow(v)
        ax[0].set_title(f"{b}: P(star) = {p:.2f}\ncalled: {called(p)}", fontsize=9)
        lim = max(np.abs(occ).max(), 0.1)                 # floor: P changes below 0.1 stay pale
        ax[1].imshow(occ, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax[1].set_title(f"occlusion: drop in P(star)\n(red: star evidence; scale +-{lim:.2f})", fontsize=8)
        g = ig.sum(0)
        lim = max(np.abs(g).max(), 0.01)
        ax[2].imshow(g, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax[2].set_title("integrated gradients, P(star)\n(red: toward star)", fontsize=8)
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
    axes[r, 0].set_ylabel(label, fontsize=10)
fig.suptitle("What the full model looks at (stable training, seed 0). Maps are for P(star); blue = evidence "
             "for galaxy.\nImages are stretched JPEG pixels (not linear); JPEG chroma subsampling writes color "
             "into shape.", fontsize=10)
fig.savefig(OUT / "finalarc_step2_gallery.png", dpi=110)

# ---- 2. radial checks for stars -------------------------------------------------------------------
say("[radial] share of attribution in rings about the star (core r<4, wings 4-15, outer 15-25, "
    "background >25 px) vs area share; 100 stars x seeds 0-2 of the full model; occlusion uses the "
    "positive drop in P(star), IG uses |attribution| summed over channels")
pick100 = lambda kind: np.flatnonzero(kt == kind)[np.linspace(0, (kt == kind).sum() - 1, 100).astype(int)]
radial = {}
for kind, name in [(2, "real stars"), (1, "simulated stars")]:
    fo, fi = [], []
    for i in pick100(kind):
        for net, m, s in full:
            occ, _ = fa.occlusion(net, m, s, Xt[i], 1, stride=4)
            ig, _, _ = fa.integrated_gradients(net, m, s, Xt[i], 1)
            f1, area = fa.radial_fractions(np.clip(occ, 0, None) + 1e-12, Xt[i])
            f2, _ = fa.radial_fractions(np.abs(ig).sum(0), Xt[i])
            fo.append(f1)
            fi.append(f2)
    radial[name] = (np.mean(fo, 0), np.mean(fi, 0))
    say(f"[radial] {name:16s} occlusion {np.round(np.mean(fo, 0), 3)}  IG {np.round(np.mean(fi, 0), 3)}  "
        f"area {np.round(area, 4)}")

# ---- 3. grayscale stars: the JPEG block grid ---------------------------------------------------------
def grid_power(a, n=112):
    """Power of the high-passed map at the 16 px and 8 px periods (both axes) over the median
    power of the other frequencies 3..40 cycles per 112 px."""
    h = a[:n, :n] - ndimage.gaussian_filter(a[:n, :n], 3)
    P = np.abs(np.fft.fft2(h)) ** 2
    px, py = P.sum(0)[:n // 2], P.sum(1)[:n // 2]
    on = [7, 14]
    off = [k for k in range(3, 41) if k not in on]
    return (px[on].mean() + py[on].mean()) / (np.median(px[off]) + np.median(py[off]))


say("[gray] JPEG grid power (16 and 8 px periods; 1 = none) of the high-passed IG map, and of the image "
    "itself, 100 real stars, full model seed 0")
net, m, s = full[0]
gp = {"color": [], "gray": [], "img color": [], "img gray": []}
examples = []
for i in pick100(2):
    v = Xt[i]
    g = np.repeat(np.round(v.mean(-1, keepdims=True)), 3, -1).astype(np.uint8)
    ig_c, pc, _ = fa.integrated_gradients(net, m, s, v, 1)
    ig_g, pg, _ = fa.integrated_gradients(net, m, s, g, 1)
    gp["color"].append(grid_power(np.abs(ig_c).sum(0)))
    gp["gray"].append(grid_power(np.abs(ig_g).sum(0)))
    gp["img color"].append(grid_power(v.mean(-1)))
    gp["img gray"].append(grid_power(g.mean(-1)))
    if Ft[i] > np.quantile(Ft[kt == 2], 0.8) and len(examples) < 3:
        examples.append((v, g, ig_c, ig_g, pc, pg))
for k, v in gp.items():
    say(f"[gray] {k:9s}: median {np.median(v):.2f} (16-84%: {np.percentile(v, 16):.2f}-{np.percentile(v, 84):.2f})")
fig, axes = plt.subplots(3, 4, figsize=(12, 9.5), constrained_layout=True)
for r, (v, g, ig_c, ig_g, pc, pg) in enumerate(examples):
    for c, (img, ig, p, lab) in enumerate([(v, ig_c, pc, "color"), (g, ig_g, pg, "grayscale")]):
        axes[r, 2 * c].imshow(img[30:90, 30:90])
        axes[r, 2 * c].set_title(f"{lab}: P(star) = {p:.2f}\ncalled: {called(p)}", fontsize=9)
        a = np.abs(ig).sum(0)[30:90, 30:90]
        axes[r, 2 * c + 1].imshow(a, cmap="magma", vmax=np.percentile(a, 99.5))
        axes[r, 2 * c + 1].set_title(f"|IG| ({lab})\n(dotted: JPEG 8 px grid)", fontsize=9)
        for t in range(2, 60, 8):                       # crop starts at 30: grid lines at 32, 40, ...
            axes[r, 2 * c + 1].axvline(t - 0.5, color="w", lw=0.4, ls=":")
            axes[r, 2 * c + 1].axhline(t - 0.5, color="w", lw=0.4, ls=":")
    axes[r, 0].set_ylabel("real star (bright)", fontsize=9)
for a in axes.flat:
    a.set_xticks([])
    a.set_yticks([])
fig.suptitle("Bright real stars in color and as grayscale (channel mean): integrated-gradients magnitude, "
             "central 60 px.\nJPEG pixels are stretched, and chroma subsampling writes color into shape.", fontsize=10)
fig.savefig(OUT / "finalarc_step2_gray.png", dpi=120)

# ---- 4. wrong vs right; DR16- vs DR7-trained ------------------------------------------------------------
reali = np.flatnonzero(kt == 2)
wrong, right = reali[p_full[reali] < 0.5], reali[p_full[reali] >= 0.5]
med = np.median(Ft[reali])
say(f"[wrong/right] full model, 10-seed mean P(star): {len(wrong)} of {len(reali)} real stars called galaxy; "
    f"bright (ln F >= {med:.2f}) share of the wrong ones {100 * np.mean(Ft[wrong] >= med):.0f}%")
r2 = {k: np.array([s3.second_moment_radius(Xt[i]) for i in idx]) for k, idx in
      [("wrong real", wrong), ("right real", right), ("sim", np.flatnonzero(kt == 1)), ("gal", np.flatnonzero(kt == 0))]}
say("[wrong/right] second-moment radius (px; step 3's size statistic, r < 12 px): " + ", ".join(
    f"{k} {np.median(v):.2f}" for k, v in r2.items()))
sim_i = np.flatnonzero(kt == 1)
for lab, idx in [("wrong real", wrong), ("right real", right)]:
    b = idx[Ft[idx] >= med]
    sb = sim_i[Ft[sim_i] >= med]
    say(f"[wrong/right] bright only: {lab} r_rms median {np.median([s3.second_moment_radius(Xt[i]) for i in b]):.2f} "
        f"(n = {len(b)}); bright sim stars {np.median([s3.second_moment_radius(Xt[i]) for i in sb]):.2f}")
flip = reali[(p_full[reali] < 0.5) & (p_dr7[reali] >= 0.5)]
say(f"[dr7 vs dr16] real stars called galaxy by the DR16-trained net and star by the DR7-trained net: "
    f"{len(flip)}; the reverse: {np.sum((p_full[reali] >= 0.5) & (p_dr7[reali] < 0.5))}")
say("[dr7 vs dr16] attribution on the same real stars (the flipped ones), seeds 0-2: share of the "
    "galaxy evidence (occlusion that RAISES P(star)) and of |IG| in core/wings/outer/background")
for label, nets in [("DR16-trained", full), ("DR7-trained", dr7)]:
    for lab, idx in [("flipped", flip[:60]), ("right in both", reali[(p_full[reali] >= 0.5) & (p_dr7[reali] >= 0.5)][:60])]:
        fg, fi = [], []
        for i in idx:
            for net, m, s in nets:
                occ, _ = fa.occlusion(net, m, s, Xt[i], 1, stride=4)
                ig, _, _ = fa.integrated_gradients(net, m, s, Xt[i], 1)
                fg.append(fa.radial_fractions(np.clip(-occ, 0, None) + 1e-12, Xt[i])[0])
                fi.append(fa.radial_fractions(np.abs(ig).sum(0), Xt[i])[0])
        say(f"[dr7 vs dr16] {label:13s} {lab:14s} (n = {len(idx)}): galaxy evidence {np.round(np.mean(fg, 0), 3)}, "
            f"|IG| {np.round(np.mean(fi, 0), 3)}")

ex_w = wrong[np.argsort(-Ft[wrong])][:4]
ex_r = right[np.argsort(-Ft[right])][:4]
fig, axes = plt.subplots(4, 6, figsize=(15, 10.5), constrained_layout=True)
for r in range(4):
    for c0, (i, lab) in enumerate([(ex_w[r], "called galaxy"), (ex_r[r], "called star")]):
        v = Xt[i]
        ax = axes[r, 3 * c0:3 * c0 + 3]
        ax[0].imshow(v)
        ax[0].set_title(f"P(star) = {p_full[i]:.2f} (DR16) / {p_dr7[i]:.2f} (DR7)\ncalled: {called(p_full[i])} / "
                        f"{called(p_dr7[i])}", fontsize=8)
        for a, (nets, nm) in zip(ax[1:], [(full, "DR16-trained"), (dr7, "DR7-trained")]):
            occ = np.mean([fa.occlusion(net, m, s, v, 1)[0] for net, m, s in nets], 0)
            lim = max(np.abs(occ).max(), 0.1)
            a.imshow(occ, cmap="RdBu_r", vmin=-lim, vmax=lim)
            a.set_title(f"occlusion, {nm} (3 seeds)\nred: star evidence, blue: galaxy", fontsize=8)
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
    axes[r, 0].set_ylabel("bright real star,\nfull model wrong", fontsize=9)
    axes[r, 3].set_ylabel("bright real star,\nfull model right", fontsize=9)
fig.suptitle("Bright real stars the full (DR16-trained) model calls galaxy (left) and star (right), with occlusion "
             "maps of the DR16- and DR7-trained networks", fontsize=10)
fig.savefig(OUT / "finalarc_step2_wrong_right.png", dpi=110)
(OUT / "finalarc_step2_attrib_log.txt").write_text("\n".join(log) + "\n")
