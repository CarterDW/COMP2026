"""Final arc, step 4: do the simulated stars reach the field stars' redness? Analysis only.

Color = ln(i/g) of the core, the measure of finalarc_step4_brightness.py: the linear flux
(unstretched JPEG pixels) summed over the central 10 x 10 px, per channel (i, r, g).
Populations:
  (a) the simulated stars the step-3 (a)+(b) network trained on: the full model's sim-star
      training set (train_rung11, y = 1) and the processed stars added in fix (a)+(b)
      (train_redshift_fixAB, second half), as rendered (cached training images);
  (b) the 112 field catalog stars, observed and faded to the training fluxes (the brightness
      test's construction, same seed);
  (c) the step-3 real (spectroscopic) test stars;
  (d) the step-3 test galaxies' cores, for reference.
Blackbody T -> rendered color: forward.render_star with the full model at T = 2000-12000 K
(the training draws T log-uniformly in 3000-12000 K), at the median training flux and a
bright flux, on one real sky frame.
Usage: python finalarc_step4_color.py CACHE -> results/finalarc_step4_color.png,
results/finalarc_step4_color_log.txt
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

import finalarc_step1_evalsets as ev
import forward as fw
import optics as o
import sims
import step3 as s3

cache = Path(sys.argv[1])
OUT = fw.OUT
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def color(X):
    return np.array([np.log(np.clip(s3.linear(w)[55:65, 55:65].sum((0, 1)), 1e-3, None)) @ [1, 0, -1] for w in X])


# ---- field stars: raw windows --------------------------------------------------------------------
rows = list(csv.DictReader(open(s3.SD / "fields" / "index.csv")))
cat = {}
for r in csv.DictReader(open(s3.SD / "fields" / "catalog.csv")):
    cat.setdefault(r["field"], []).append(r)
raw, rmag = [], []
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
            raw.append(v[y - 60:y + 60, x - 60:x + 60])
            rmag.append(float(objs[j]["modelMag_r"]))
raw, rmag = np.stack(raw), np.array(rmag)
assert len(raw) == 112, "the 112 matched catalog stars of step 1"
F0 = np.array([s3.total_flux(s3.linear(w)) for w in raw])
peak = raw[:, 55:65, 55:65].max(axis=(1, 2, 3))
sat = np.where(peak >= 254, "clipped", np.where(peak >= 230, "near", "unsaturated"))
sky_names = np.load(OUT / "step3_sky_usable.npy")
_, sky = s3.load_dir("sky", sky_names[-200:])
F0 = np.array([s3.total_flux(s3.linear(w)) for w in raw])
sky_names = np.load(OUT / "step3_sky_usable.npy")
_, sky = s3.load_dir("sky", sky_names[-200:])
r10 = np.load(OUT / "finalarc_step0_runs10.npz")
kt, Ft = r10["kt"], r10["Ft"]
Xt = np.load(cache / "test_step3.npz")["Xt"]
Fr = Ft[kt == 2]
rng = np.random.default_rng(4)                                   # the brightness test's fading
f_i = np.minimum(1.0, np.exp(rng.choice(Fr, len(raw))) / F0)
X_faded = np.stack([s3.finish(s3.fade(w, f, sky[rng.integers(len(sky))])) for w, f in zip(raw, f_i)])

pick = np.random.default_rng(0)
y1 = np.flatnonzero(np.load(cache / "train_rung11_y.npy") == 1)
Xa = np.load(cache / "train_rung11_X.npy", mmap_mode="r")
sim_full = color(Xa[np.sort(pick.choice(y1, 1500, replace=False))])
yb = np.flatnonzero(np.load(cache / "train_redshift_fixAB_y.npy") == 1)
Xb = np.load(cache / "train_redshift_fixAB_X.npy", mmap_mode="r")
sim_proc = color(Xb[np.sort(pick.choice(yb, 1500, replace=False))])
pops = {"sim stars (full-model training set)": sim_full, "sim stars (processed, (a)+(b))": sim_proc,
        "field stars, observed": color(np.stack([ev.window(w) for w in raw])), "field stars, faded": color(X_faded),
        "real test stars (spectroscopic)": color(Xt[kt == 2]), "test galaxies": color(Xt[kt == 0])}
lo, hi = np.percentile(pops["field stars, faded"], [25, 75])
say("[color] core ln(i/g) (linear, unstretched JPEG pixels): median | 5-95% | max")
for k, v in pops.items():
    say(f"[color] {k:36s}: {np.median(v):6.2f} | {np.percentile(v, 5):6.2f} to {np.percentile(v, 95):6.2f} | {v.max():6.2f}")
say(f"[range] field stars (faded) 25-75%: ln(i/g) {lo:.2f} to {hi:.2f}; share inside it: " + ", ".join(
    f"{k} {100 * np.mean((v >= lo) & (v <= hi)):.1f}%" for k, v in pops.items()))
sim_all = np.r_[sim_full, sim_proc]
say(f"[range] the (a)+(b) training stars together: {100 * np.mean((sim_all >= lo) & (sim_all <= hi)):.1f}% inside, "
    f"{100 * np.mean(sim_all > hi):.1f}% redder than the field 75th percentile")

# ---- blackbody T -> rendered color ------------------------------------------------------------------------
TS = [2000, 2500, 3000, 3500, 4000, 5000, 6000, 8000, 12000]
fwhm = float(np.median(s3.FWHM_REAL))
say(f"[T] full-model star rendered at T on one real sky frame (FWHM {fwhm:.2f} px); core ln(i/g) at median "
    f"training flux (ln F {np.median(Fr):.2f}) | bright (ln F {np.percentile(Fr, 95):.2f}); fitted color map off: "
    f"blackbody band ratio ln(i/g)")
tmap = {}
for T in TS:
    vals = []
    for lnF in (np.median(Fr), np.percentile(Fr, 95)):
        img = fw.render_star(fw.FULL, np.exp(lnF), fwhm, T, sky[0])[0]
        vals.append(color(img[None])[0])
    bb = o.blackbody_fractions(T)
    tmap[T] = vals
    say(f"[T] {T:5d} K{' (sim range)' if 3000 <= T <= 12000 else ' (outside the sim range)'}: {vals[0]:5.2f} | {vals[1]:5.2f}; "
        f"blackbody ln(i/g) {np.log(bb[0] / bb[2]):5.2f}")
logT = np.random.default_rng(1).uniform(np.log(3000), np.log(12000), 100000)
say(f"[T] the training draw (log-uniform 3000-12000 K): {100 * np.mean(np.exp(logT) < 3500):.1f}% below 3500 K, "
    f"{100 * np.mean(np.exp(logT) < 4000):.1f}% below 4000 K")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), constrained_layout=True)
ax = axes[0]
bins = np.linspace(-1.5, 2.5, 60)
for (k, v), c in zip(pops.items(), ["#2a78d6", "#7aa8e6", "#eb6834", "#d03c1f", "#52514e", "#1baf7a"]):
    ax.hist(v, bins, histtype="step", lw=1.8, color=c, density=True, label=k)
ax.axvspan(lo, hi, color="#eb6834", alpha=0.08, label="field stars (faded), 25-75%")
ax.set_xlabel("core ln(i/g), linear flux of the JPEG channels")
ax.set_ylabel("density")
ax.legend(fontsize=7)
ax.set_title("Core color of each population (colors in the JPG are stretched and compressed)", fontsize=9)
ax = axes[1]
ax.plot(TS, [tmap[T][0] for T in TS], "o-", color="#2a78d6", label="rendered, median training flux")
ax.plot(TS, [tmap[T][1] for T in TS], "s--", color="#52514e", label="rendered, bright")
ax.axhspan(lo, hi, color="#eb6834", alpha=0.15, label="field stars (faded), 25-75%")
ax.axvspan(3000, 12000, color="0.9", zorder=0, label="training T range")
ax.set_xscale("log")
ax.set_xlabel("blackbody T (K)")
ax.set_ylabel("rendered core ln(i/g)")
ax.legend(fontsize=7)
ax.set_title("Simulated star color vs temperature", fontsize=9)
fig.savefig(OUT / "finalarc_step4_color.png", dpi=130)
(OUT / "finalarc_step4_color_log.txt").write_text("\n".join(log) + "\n")
