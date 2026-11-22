"""Final arc, step 4: is the field-star failure a JPEG block-grid phase effect?
Evaluation only: the step-3 network (fixes (a)+(b), zAB) and the step-1 full model (rung11),
10 seeds each; accuracy = mean over seeds of the per-seed accuracy.

1. Phase sweep on step 3's test set (200 real stars, 200 simulated stars, 200 galaxies,
   evenly spaced through the set), shifting each image by (dy, dx):
   (i)  roll the already-JPEG'd 120 px image (no re-encode; the JPEG blocks move with the
        object relative to the frame and so to the network's pooling grid, like a field
        window cropped at an arbitrary offset); 16 x 16 shifts 0-15 px;
   (ii) roll in linear flux, then stretch + JPEG again (the object moves relative to a
        frame-aligned JPEG grid); dx, dy in 0-7, plus dx = 8-15 at dy = 0. Its (0, 0) entry is
        the re-encoded baseline (a second JPEG generation).
   Roll wraps around; the wrapped strip is sky, far from the object.
2. Fields: the 112 matched catalog stars (finalarc_step1_evalsets.py construction). Window
   start (y - 60, x - 60) mod 8 and mod 16 is the phase relative to the field JPEG's grid.
   Re-centred windows: crop starts snapped to the nearest multiple of 8 (or 16), so the
   field's JPEG grid is aligned with the window frame as in training, with and without the
   stretch + JPEG round trip the step-4 windows get.
Rule, stated before looking: accuracy at the training phase >= ~15 points above the
off-phase average (well past seed scatter) means phase is the cause.
Usage: python finalarc_step4_phase.py CACHE -> results/finalarc_step4_phase.png,
results/finalarc_step4_phase_log.txt
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

import finalarc_attr as fa
import finalarc_step1_evalsets as ev
import forward as fw
import models
import sims
import step3 as s3

torch.set_num_threads(4)
cache = Path(sys.argv[1])
OUT = fw.OUT
TAGS = {"zAB": "step-3 network (a)+(b)", "rung11": "step-1 full model"}
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


NETS = {t: [fa.load_net(cache, t, s) for s in range(10)] for t in TAGS}


def acc_star(tag, X, star):
    """Mean over the 10 seeds of the fraction called star (star=True) or galaxy, and the seed std."""
    a = []
    for net, m, s in NETS[tag]:
        p = np.concatenate([fa.prob(net, fa.to_x(X[i:i + 300], m, s), 1).cpu().numpy() for i in range(0, len(X), 300)])
        a.append(np.mean((p > 0.5) == star))
    return 100 * np.mean(a), 100 * np.std(a, ddof=1)


Xt = np.load(cache / "test_step3.npz")["Xt"]
kt = np.load(OUT / "finalarc_step0_runs10.npz")["kt"]
pick = {name: np.flatnonzero(kt == k)[np.linspace(0, (kt == k).sum() - 1, 200).astype(int)]
        for name, k in [("real stars", 2), ("sim stars", 1), ("galaxies", 0)]}
STAR = {"real stars": True, "sim stars": True, "galaxies": False}

# ---- 1(i): roll the JPEG'd image ------------------------------------------------------------------
maps = {}
for name, idx in pick.items():
    X = Xt[idx]
    for t in TAGS:
        M = np.zeros((16, 16))
        for dy in range(16):
            for dx in range(16):
                M[dy, dx] = acc_star(t, np.roll(X, (dy, dx), axis=(1, 2)), STAR[name])[0]
        maps[(name, t)] = M
say("[roll, no re-encode] accuracy % (mean over 10 seeds), 16 x 16 shifts: at (0, 0) | mean over all shifts | "
    "mean over shifts = 0 mod 8 | mean over the others | min - max")
for (name, t), M in maps.items():
    on = M[::8, ::8].mean()
    off = np.mean([M[a, b] for a in range(16) for b in range(16) if a % 8 or b % 8])
    say(f"[roll, no re-encode] {TAGS[t]:24s} {name:10s}: {M[0, 0]:5.1f} | {M.mean():5.1f} | {on:5.1f} | {off:5.1f} | "
        f"{M.min():5.1f}-{M.max():5.1f}")
sd0 = {name: acc_star("zAB", Xt[idx], STAR[name])[1] for name, idx in pick.items()}
say("[roll, no re-encode] seed std at (0, 0), step-3 network: " + ", ".join(f"{k} {v:.1f}" for k, v in sd0.items()))

# ---- 1(ii): shift in linear flux, re-stretch, re-JPEG -------------------------------------------------
SH2 = [(dy, dx) for dy in range(8) for dx in range(8)] + [(0, dx) for dx in range(8, 16)]
lin = {name: [s3.linear(v) for v in Xt[idx]] for name, idx in pick.items()}
res2 = {}
for name in pick:
    for dy, dx in SH2:
        X = np.stack([s3.finish(np.roll(u, (dy, dx), axis=(0, 1))) for u in lin[name]])
        for t in TAGS:
            res2[(name, t, dy, dx)] = acc_star(t, X, STAR[name])[0]
say("[linear shift, re-JPEG] accuracy %: (0, 0) re-encoded baseline | mean over (dy, dx) in 0-7 except (0, 0) | "
    "min - max; and vs dx at dy = 0, 0-15")
for name in pick:
    for t in TAGS:
        g = np.array([[res2[(name, t, a, b)] for b in range(8)] for a in range(8)])
        line = [res2[(name, t, 0, b)] for b in range(16)]
        say(f"[linear shift, re-JPEG] {TAGS[t]:24s} {name:10s}: {g[0, 0]:5.1f} | {(g.sum() - g[0, 0]) / 63:5.1f} | "
            f"{g.min():5.1f}-{g.max():5.1f}; dx: " + " ".join(f"{v:.0f}" for v in line))

# ---- 2: field stars ------------------------------------------------------------------------------------
rows = list(csv.DictReader(open(s3.SD / "fields" / "index.csv")))
cat = {}
for r in csv.DictReader(open(s3.SD / "fields" / "catalog.csv")):
    cat.setdefault(r["field"], []).append(r)
stars = []                                   # (field image, y, x, r)
for r in rows:
    objs = cat.get(r["name"], [])
    if not objs:
        continue
    v = ev.jpg(s3.SD / "fields" / f"{r['name']}.jpg")
    cy, cx = ev.to_pixels(np.array([float(o["ra"]) for o in objs]), np.array([float(o["dec"]) for o in objs]),
                          float(r["ra"]), float(r["dec"]))
    lab, n = ndimage.label(sims.detected_sources(v))
    g = ndimage.gaussian_filter(v.astype(float).mean(-1), 1.0)
    for y, x in ndimage.maximum_position(g, lab, range(1, n + 1)):
        y, x = int(y), int(x)
        if not (ev.H <= y < ev.N_F - ev.H and ev.H <= x < ev.N_F - ev.H) or np.hypot(y - 179.5, x - 179.5) < 15:
            continue
        dist = np.hypot(cy - y, cx - x)
        j = int(np.argmin(dist))
        if dist[j] < 3 and objs[j]["type"] == "6":
            stars.append((v, y, x, float(objs[j]["modelMag_r"])))
assert len(stars) == 112, "the 112 matched catalog stars of step 1"


def windows(snap, refinish):
    out = []
    for v, y, x, _ in stars:
        y0, x0 = y - 60, x - 60
        if snap:
            y0, x0 = int(np.clip(snap * round(y0 / snap), 0, 240)), int(np.clip(snap * round(x0 / snap), 0, 240))
        w = v[y0:y0 + 120, x0:x0 + 120]
        out.append(ev.window(w) if refinish else w)
    return np.stack(out)


say("[fields] the 112 catalog stars called star, % (mean +/- seed std over 10 seeds), by how the window is cut")
fres = {}
for snap, refin, label in [(0, True, "step-4 windows (centred, re-JPEG'd)"), (0, False, "centred, no re-JPEG"),
                           (8, True, "start snapped to the 8 px grid, re-JPEG'd"), (8, False, "snapped to 8 px, no re-JPEG"),
                           (16, True, "snapped to the 16 px grid, re-JPEG'd"), (16, False, "snapped to 16 px, no re-JPEG")]:
    W = windows(snap, refin)
    fres[label] = {t: acc_star(t, W, True) for t in TAGS}
    say(f"[fields] {label:42s}: " + ", ".join(f"{TAGS[t]} {a:.1f} +/- {e:.1f}" for t, (a, e) in fres[label].items()))
W = windows(0, True)
ph = np.array([((y - 60) % 8, (x - 60) % 8) for _, y, x, _ in stars])
p = np.mean([np.concatenate([fa.prob(net, fa.to_x(W, m, s), 1).cpu().numpy()]) for net, m, s in NETS["zAB"]], 0)
aligned = (ph[:, 0] == 0) & (ph[:, 1] == 0)
say(f"[fields] step-4 windows by phase (window start mod 8 relative to the field JPEG grid), step-3 network, "
    f"10-seed-mean P: aligned in both axes {100 * np.mean(p[aligned] > 0.5):.0f}% (n = {aligned.sum()}), "
    f"aligned in one axis {100 * np.mean(p[(ph == 0).sum(1) == 1] > 0.5):.0f}% (n = {((ph == 0).sum(1) == 1).sum()}), "
    f"neither {100 * np.mean(p[(ph != 0).all(1)] > 0.5):.0f}% (n = {(ph != 0).all(1).sum()})")

# ---- what else correlates with the field-star failures (step-3 network, step-4 windows) ---------------
from scipy import stats
ok = p > 0.5
r2 = np.array([s3.second_moment_radius(w) for w in W])
flux = np.array([s3.total_flux(s3.linear(w)) for w in W])
rmag = np.array([st[3] for st in stars])
col = np.array([np.log(np.clip(s3.linear(w)[55:65, 55:65].sum((0, 1)), 1e-3, None)) @ [1, 0, -1] for w in W])
peak = np.array([w[55:65, 55:65].max() for w in W])
dist_c = np.array([np.hypot(y - 179.5, x - 179.5) for _, y, x, _ in stars])
nsrc = np.array([sims.detected_sources(w).sum() for w in W])
Xr = Xt[kt == 2]
say("[correlates] field stars called star vs not (step-3 network): median of each property | Mann-Whitney p; "
    "and the step-3 real test stars for comparison")
for name, v, ref in [("second-moment radius px", r2, [s3.second_moment_radius(w) for w in Xr]),
                     ("flux r < 20 px (linear)", flux, [s3.total_flux(s3.linear(w)) for w in Xr]),
                     ("catalog r", rmag, None), ("ln(i/g) of the core", col,
                                                 [np.log(np.clip(s3.linear(w)[55:65, 55:65].sum((0, 1)), 1e-3, None)) @ [1, 0, -1] for w in Xr]),
                     ("core peak pixel (0-255)", peak, [w[55:65, 55:65].max() for w in Xr]),
                     ("distance to field centre px", dist_c, None),
                     ("detected-source pixels in window", nsrc, [sims.detected_sources(w).sum() for w in Xr])]:
    pv = stats.mannwhitneyu(v[ok], v[~ok]).pvalue
    say(f"[correlates] {name:32s}: called star {np.median(v[ok]):8.2f}, called galaxy {np.median(v[~ok]):8.2f} | "
        f"p {pv:.2g}" + (f" | real test stars {np.median(ref):8.2f}" if ref is not None else ""))

# ---- figure -------------------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
for c, name in enumerate(["real stars", "sim stars", "galaxies"]):
    M = maps[(name, "zAB")]
    im = axes[0, c].imshow(M, cmap="viridis", vmin=0, vmax=100, origin="lower")
    axes[0, c].set_title(f"{name}: accuracy vs roll (dx, dy)\nno re-encode, step-3 network", fontsize=9)
    axes[0, c].set_xlabel("dx (px)")
    axes[0, c].set_ylabel("dy (px)")
    for t in (7.5,):
        axes[0, c].axvline(t, color="w", lw=0.6, ls=":")
        axes[0, c].axhline(t, color="w", lw=0.6, ls=":")
fig.colorbar(im, ax=axes[0, :3], shrink=0.8, label="accuracy (%)")
ax = axes[0, 3]
for name, c in [("real stars", "#2a78d6"), ("sim stars", "#eb6834"), ("galaxies", "#1baf7a")]:
    ax.plot(range(16), maps[(name, "zAB")][0], "o-", color=c, label=f"{name}, roll (no re-encode)")
    ax.plot(range(16), [res2[(name, "zAB", 0, b)] for b in range(16)], "s--", color=c, label=f"{name}, linear shift + re-JPEG")
ax.set_xlabel("dx (px), dy = 0")
ax.set_ylabel("accuracy (%)")
ax.set_ylim(0, 101)
ax.legend(fontsize=6)
ax.set_title("vs dx, step-3 network", fontsize=9)
ax = axes[1, 0]
labels = list(fres)
for k, (t, c) in enumerate([("zAB", "#2a78d6"), ("rung11", "#52514e")]):
    ax.bar(np.arange(len(labels)) + (k - 0.5) * 0.38, [fres[l][t][0] for l in labels], 0.38,
           yerr=[fres[l][t][1] for l in labels], color=c, capsize=2, label=TAGS[t])
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
ax.set_ylabel("field catalog stars called star (%)")
ax.set_ylim(0, 101)
ax.legend(fontsize=7)
ax.set_title("Field stars, window cut different ways", fontsize=9)
for ax, (name, v, xl) in zip(axes[1, 1:], [("size", r2, "second-moment radius (px)"), ("peak", peak, "core peak pixel"),
                                           ("color", col, "ln(i/g), core")]):
    ax.hist([v[ok], v[~ok]], bins=15, color=["#2a78d6", "#eb6834"], label=["called star", "called galaxy"])
    ax.set_xlabel(xl)
    ax.set_ylabel("field stars")
    ax.legend(fontsize=7)
fig.suptitle("Is the field-star failure a JPEG block-grid phase effect? (JPEG pixels are stretched, not linear)", fontsize=10)
fig.savefig(OUT / "finalarc_step4_phase.png", dpi=120)
(OUT / "finalarc_step4_phase_log.txt").write_text("\n".join(log) + "\n")
