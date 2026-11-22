"""Final arc, step 4b: composites with per-pixel truth for the segmentation U-Net.

Each composite (120 x 120, linear flux, then stretch + JPEG as every image):
  base      a real DR16 Galaxy Zoo galaxy (step 3's split), faded f ~ logU(0.02, 1) with the
            real sky noise restored (step3.fade), or with probability 0.3 artificially
            redshifted (redshift.py, r_target ~ U(17.5, 21.5)) - the step-3 ingredient;
  stars     0-2 full-model simulated stars at random offsets up to 45 px, flux from the
            faded-galaxy distribution; each, with probability 0.3, given the profile of a
            step-3 fix-(a) processed star (shrink s from the redshifted-galaxy distribution
            plus the Moffat extra PSF, applied to the noise-free star), at the drawn flux;
  neighbor  with probability 0.3, a second, redshifted galaxy (noise-free model) shifted
            to a random offset;
  artifact  with probability 0.3, a cosmic-ray track or a satellite trail (step 5's flux
            ranges).
Truth per pixel: sky (0), galaxy (1), star (2), artifact (3). A component claims a pixel
where its noise-free light exceeds T = 0.5 (linear flux; the sky rms is ~0.25-0.33); the
base galaxy's light is its sky-subtracted frame smoothed by a Gaussian of sigma 1.5 px.
Where several claim a pixel, the brightest wins. Usage:
python finalarc_step4_seg_sets.py CACHE -> CACHE/seg_{X,Y}.npy (train+val), CACHE/blends.npz
(test blends: test galaxies + one star at offsets 0-28 px, with the injected star flux and
the star-only and galaxy-only linear images for the flux bookkeeping)
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

import forward as fw
import redshift as rz
import sims
import step3 as s3

N_SEG, T_LIGHT = 6000, 0.5
R_LO, R_HI = 17.5, 21.5
cache = Path(sys.argv[1])
_, d = fw.splits(star_images=False, galaxies="dr16")
imgs = d["dr16"]
phot = {r["dr7objid"]: r for r in csv.DictReader(open(s3.SD / "galaxy_photometry.csv"))}
z0 = np.array([float(phot[i]["z"]) if i in phot and phot[i]["z"] else np.nan for i in s3.ids])
r0 = np.array([float(phot[i]["modelMag_r"]) if i in phot else np.nan for i in s3.ids])
ok = np.isfinite(z0) & (z0 > 0.005) & np.isfinite(r0) & (r0 < R_HI - 1)
gal_tr, gal_te = d["gal_tr"], d["gal_te"]
ztr = gal_tr[ok[gal_tr]]
gflux = np.array([s3.total_flux(s3.linear(imgs[i])) for i in gal_tr])


def smooth_obj(u):
    return ndimage.gaussian_filter(u - s3.sky_level(u), (1.5, 1.5, 0))


def shifted(a, dy, dx):
    """Shift an image by whole pixels with zero fill (no wrap-around)."""
    out = np.zeros_like(a)
    ys, yd = (slice(dy, None), slice(0, -dy or None)) if dy >= 0 else (slice(0, dy), slice(-dy, None))
    xs, xd = (slice(dx, None), slice(0, -dx or None)) if dx >= 0 else (slice(0, dx), slice(-dx, None))
    out[ys, xs] = a[yd, xd]
    return out


def star_model(rng, F, processed):
    s = fw.star_light(fw.FULL, rng, s3.FWHM_REAL[rng.integers(len(s3.FWHM_REAL))], F, fw.star_color(fw.FULL, rng))
    if processed:
        i = ztr[rng.integers(len(ztr))]
        z = rz.z_for_dm(z0[i], rng.uniform(max(R_LO, r0[i] + 0.05), R_HI) - r0[i])
        sh = rz.d_a(z0[i]) / rz.d_a(z)
        out = rz.shrink(s, sh)
        k = rz.moffat_kernel(rz.FWHM_PSF * np.sqrt(1 - sh**2))
        s = np.stack([rz.signal.fftconvolve(out[..., c], k, mode="same") for c in range(3)], -1)
        s *= F / s.mean(-1).sum()            # the profile of a processed star, at the drawn flux F
    return s


def composite(rng):
    comps = []                                                     # (label, light for truth, light added)
    i = gal_tr[rng.integers(len(gal_tr))]
    sky = d["sky_tr"][rng.integers(len(d["sky_tr"]))]
    if rng.uniform() < 0.3:
        j = ztr[rng.integers(len(ztr))]
        z = rz.z_for_dm(z0[j], rng.uniform(max(R_LO, r0[j] + 0.05), R_HI) - r0[j])
        base, _ = rz.redshift(imgs[j], z0[j], z, sky)
        model, _ = rz.redshift(imgs[j], z0[j], z, None, noise=False)
        comps.append((1, ndimage.gaussian_filter(model - s3.sky_level(model), (1.5, 1.5, 0)), 0))
    else:
        f = np.exp(rng.uniform(np.log(s3.F_MIN), 0))
        base = s3.fade(imgs[i], f, sky)
        comps.append((1, smooth_obj(base), 0))
    u = base.copy()
    for _ in range(rng.integers(0, 3)):
        F = gflux[rng.integers(len(gflux))] * np.exp(rng.uniform(np.log(s3.F_MIN), 0))
        st = shifted(star_model(rng, F, rng.uniform() < 0.3), *rng.integers(-45, 46, 2))
        comps.append((2, st, st))
    if rng.uniform() < 0.3:
        j = ztr[rng.integers(len(ztr))]
        z = rz.z_for_dm(z0[j], rng.uniform(max(R_LO, r0[j] + 0.05), R_HI) - r0[j])
        model, _ = rz.redshift(imgs[j], z0[j], z, None, noise=False)
        nb = shifted(np.clip(model - s3.sky_level(model), 0, None), *rng.integers(-45, 46, 2))
        comps.append((1, ndimage.gaussian_filter(nb, (1.5, 1.5, 0)), nb))
    if rng.uniform() < 0.3:
        a = (sims.cosmic_track(rng, np.exp(rng.uniform(np.log(300), np.log(5000)))) if rng.uniform() < 0.5
             else sims.trail(rng, 3.5, np.exp(rng.uniform(np.log(5), np.log(60)))))
        comps.append((3, a, a))
    for _, _, add in comps:
        u = u + add
    light = np.stack([c[1].mean(-1) for c in comps])
    lab = np.array([c[0] for c in comps])
    y = np.where(light.max(0) > T_LIGHT, lab[light.argmax(0)], 0).astype(np.uint8)
    return s3.finish(u), y


if __name__ == "__main__":
    rng = np.random.default_rng(21)
    X = np.lib.format.open_memmap(cache / "seg_X.tmp.npy", "w+", np.uint8, (N_SEG, 120, 120, 3))
    Y = np.zeros((N_SEG, 120, 120), np.uint8)
    for k in range(N_SEG):
        X[k], Y[k] = composite(rng)
    X.flush()
    del X
    (cache / "seg_X.tmp.npy").rename(cache / "seg_X.npy")
    np.save(cache / "seg_Y.npy", Y)
    print("[seg] class pixel fractions sky/galaxy/star/artifact: " + " ".join(
        f"{np.mean(Y == c):.4f}" for c in range(4)), flush=True)

    # ---- test blends: a test galaxy (faded) + one star at a known offset ----------------------------
    rng = np.random.default_rng(22)
    OFFS = [0, 2, 3, 4, 5, 6, 8, 10, 14, 20, 28]
    Xb, Yb, meta, star_lin, gal_lin = [], [], [], [], []
    for n in range(150):
        i = gal_te[rng.integers(len(gal_te))]
        f = np.exp(rng.uniform(np.log(0.05), np.log(0.5)))
        base = s3.fade(imgs[i], f, d["sky_te"][rng.integers(len(d["sky_te"]))])
        Fg = s3.total_flux(base)
        g = smooth_obj(base)
        cy, cx = np.unravel_index(np.argmax(g.mean(-1)[40:80, 40:80]), (40, 40))
        cy, cx = cy + 40, cx + 40
        F = Fg * np.exp(rng.uniform(np.log(0.1), np.log(1.0)))           # star 0.1-1 x the galaxy's flux
        st0 = star_model(rng, F, False)
        sy, sx = np.unravel_index(np.argmax(st0.mean(-1)), st0.shape[:2])
        th = rng.uniform(0, 2 * np.pi)
        for o in OFFS:
            dy, dx = int(round(cy + o * np.sin(th) - sy)), int(round(cx + o * np.cos(th) - sx))
            st = shifted(st0, dy, dx)
            light = np.stack([g.mean(-1), st.mean(-1)])
            Yb.append(np.where(light.max(0) > T_LIGHT, np.array([1, 2])[light.argmax(0)], 0).astype(np.uint8))
            Xb.append(s3.finish(base + st))
            star_lin.append(st.mean(-1).astype(np.float32))
            gal_lin.append((base - s3.sky_level(base)).mean(-1).astype(np.float32))
            meta.append((n, o, F, st.mean(-1).sum(), Fg))
    np.savez(cache / "blends.npz", X=np.stack(Xb), Y=np.stack(Yb), meta=np.array(meta),
             star_lin=np.stack(star_lin), gal_lin=np.stack(gal_lin), offsets=np.array(OFFS))
    print(f"[blends] {len(Xb)} test blends (150 galaxies x {len(OFFS)} offsets)", flush=True)
