"""Final arc, step 3: build the artificially redshifted galaxies (redshift.py) and run the
procedure's checks. Usage: python finalarc_step3_sets.py CACHE
  CACHE/train_redshift_{X,y}.npy  N_TRAIN redshifted training galaxies (DR16 cutouts of
      step 3's training galaxies that have a Galaxy Zoo z0) and as many simulated stars
      (full model) with the same fluxes, so brightness still tells nothing.
  CACHE/test_redshift.npz  two redshifted versions of each test galaxy with a z0, with
      r, z, s and the intrinsic half-light radius / PSF FWHM.
  CACHE/strip.npz  one grand-design spiral at z = 0.03 ... 0.5.
Target magnitudes: r_target ~ U(17.5, 21.5) (covers step 7a's r = 18-21 catalog galaxies);
z follows from r_target - r0 = 5 log10(D_L(z)/D_L(z0)), no K-correction.
Checks go to results/finalarc_step3_build_log.txt.
"""
import csv
import sys
from pathlib import Path

import numpy as np

import forward as fw
import redshift as rz
import step3 as s3

N_TRAIN, R_LO, R_HI = 2400, 17.5, 21.5
cache = Path(sys.argv[1])
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


rng0, d = fw.splits(star_images=False, galaxies="dr16")
imgs = d["dr16"]
phot = {r["dr7objid"]: r for r in csv.DictReader(open(s3.SD / "galaxy_photometry.csv"))}
z0 = np.array([float(phot[i]["z"]) if i in phot and phot[i]["z"] else np.nan for i in s3.ids])
r0 = np.array([float(phot[i]["modelMag_r"]) if i in phot else np.nan for i in s3.ids])
ok = np.isfinite(z0) & (z0 > 0.005) & np.isfinite(r0) & (r0 < R_HI - 1)          # room to fade by >= 1 mag
tr, te = d["gal_tr"][ok[d["gal_tr"]]], d["gal_te"][ok[d["gal_te"]]]
say(f"[data] galaxies with a Galaxy Zoo z0: train {len(tr)} of {len(d['gal_tr'])}, test {len(te)} of "
    f"{len(d['gal_te'])}; z0 median {np.median(z0[tr]):.3f}, r0 median {np.median(r0[tr]):.2f}")


def draw(i, rng):
    """A target magnitude fainter than r0 and its redshift."""
    rt = rng.uniform(max(R_LO, r0[i] + 0.05), R_HI)
    return rt, rz.z_for_dm(z0[i], rt - r0[i])


# ---- checks: bookkeeping, and a star stays a star --------------------------------------------------
rng = np.random.default_rng(11)
rows = []
for i in te[:60]:
    u0 = s3.linear(imgs[i])
    h0, f0 = rz.half_light_radius(u0)
    for z in (z0[i] * 1.5, z0[i] * 3, z0[i] * 6):
        u, info = rz.redshift(imgs[i], z0[i], z, None, noise=False)
        h, f = rz.half_light_radius(u)
        rows.append((info["s"] * h0 / rz.FWHM_PSF, f / f0 / info["flux_factor"], h / (info["s"] * h0), h / rz.PSF_HLR))
rows = np.array(rows)
say("[bookkeeping] 60 test galaxies at z = 1.5, 3, 6 x z0, no added noise; in bins of the shrunk observed "
    "half-light radius s r_h0 / FWHM_PSF: flux / (expected flux factor), r_h / (s r_h0), r_h / PSF r_h (medians)")
for lo, hi in [(2, 10), (1, 2), (0.5, 1), (0.25, 0.5), (0, 0.25)]:
    sel = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
    if sel.any():
        say(f"[bookkeeping] s r_h0 / FWHM {lo:4.2f}-{hi:4.2f} (n = {sel.sum():3d}): flux {np.median(rows[sel, 1]):.3f}, "
            f"r_h / (s r_h0) {np.median(rows[sel, 2]):.2f}, r_h / PSF r_h {np.median(rows[sel, 3]):.2f}")

srow = [r for r in csv.DictReader(open(s3.SD / "stars" / "index.csv")) if 15.5 < float(r["psfMag_r"]) < 16.5][:20]
_, stars = s3.load_dir("stars", [r["name"] for r in srow])
out = []
for v in stars:
    u0 = s3.linear(v)
    h0, f0 = rz.half_light_radius(u0)
    for s in (0.5, 0.25, 0.1):
        z = rz.optimize.brentq(lambda zz: rz.d_a(0.02) / rz.d_a(zz) - s, 0.02, 1.5)    # z0 = 0.02: any s >= 0.05
        u, info = rz.redshift(v, 0.02, z, None, noise=False)
        h, f = rz.half_light_radius(u)
        out.append((s, h / h0, f / f0 / info["flux_factor"]))
out = np.array(out)
for s in (0.5, 0.25, 0.1):
    sel = out[:, 0] == s
    say(f"[star] 20 real stars (r = 15.5-16.5), shrink s = {s}: half-light radius / original {np.median(out[sel, 1]):.2f} "
        f"(16-84%: {np.percentile(out[sel, 1], 16):.2f}-{np.percentile(out[sel, 1], 84):.2f}), flux / expected "
        f"{np.median(out[sel, 2]):.3f}")

# ---- training set: redshifted galaxies + flux-matched simulated stars ---------------------------------
rng = np.random.default_rng(5)
X = np.lib.format.open_memmap(cache / "train_redshift_X.tmp.npy", "w+", np.uint8, (2 * N_TRAIN, 120, 120, 3))
meta = []
for k in range(N_TRAIN):
    i = tr[rng.integers(len(tr))]
    rt, z = draw(i, rng)
    u, info = rz.redshift(imgs[i], z0[i], z, d["sky_tr"][rng.integers(len(d["sky_tr"]))])
    X[k] = s3.finish(u)
    F = s3.total_flux(s3.linear(imgs[i])) * info["flux_factor"]
    col = fw.star_color(fw.FULL, rng)
    bg = s3.linear(d["sky_tr"][rng.integers(len(d["sky_tr"]))])
    star = fw.star_light(fw.FULL, rng, s3.FWHM_REAL[rng.integers(len(s3.FWHM_REAL))], F, col)
    X[N_TRAIN + k] = fw.finish(bg + star, fw.FULL)
    meta.append((rt, z, info["s"]))
X.flush()
del X
(cache / "train_redshift_X.tmp.npy").rename(cache / "train_redshift_X.npy")
np.save(cache / "train_redshift_y.npy", np.r_[np.zeros(N_TRAIN), np.ones(N_TRAIN)].astype(int))
meta = np.array(meta)
say(f"[train] {N_TRAIN} redshifted galaxies + {N_TRAIN} flux-matched sim stars; r_target {R_LO}-{R_HI}; "
    f"z median {np.median(meta[:, 1]):.2f} (5-95%: {np.percentile(meta[:, 1], 5):.2f}-{np.percentile(meta[:, 1], 95):.2f}), "
    f"shrink s median {np.median(meta[:, 2]):.2f} (5-95%: {np.percentile(meta[:, 2], 5):.2f}-{np.percentile(meta[:, 2], 95):.2f})")

# ---- test set: two redshifted versions of each test galaxy ---------------------------------------------
rng = np.random.default_rng(6)
Xt, mt = [], []
for i in te:
    h0 = rz.half_light_radius(s3.linear(imgs[i]))[0]
    for _ in range(2):
        rt, z = draw(i, rng)
        u, info = rz.redshift(imgs[i], z0[i], z, d["sky_te"][rng.integers(len(d["sky_te"]))])
        Xt.append(s3.finish(u))
        mt.append((rt, z, info["s"], rz.intrinsic_ratio(h0, info["s"])))
mt = np.array(mt)
np.savez(cache / "test_redshift.npz", X=np.stack(Xt), r=mt[:, 0], z=mt[:, 1], s=mt[:, 2], ratio=mt[:, 3])
say(f"[test] {len(Xt)} redshifted test galaxies (2 per test galaxy with z0), z median {np.median(mt[:, 1]):.2f}")

# ---- the redshift strip: a large nearby spiral ---------------------------------------------------------
cand = te[(s3.labels[te] == 0) & (z0[te] < 0.03)]
h = np.array([rz.half_light_radius(s3.linear(imgs[i]))[0] for i in cand])
i = cand[np.argmax(h)]
ZS = [0.03, 0.06, 0.1, 0.2, 0.3, 0.5]
rng = np.random.default_rng(7)
strip = [s3.finish(rz.redshift(imgs[i], z0[i], z, d["sky_te"][0])[0]) if z > z0[i] else s3.finish(s3.linear(imgs[i]))
         for z in ZS]
np.savez(cache / "strip.npz", X=np.stack(strip), z=np.array(ZS), z0=z0[i], r0=r0[i],
         r=np.array([r0[i] + 5 * np.log10(rz.d_l(max(z, z0[i])) / rz.d_l(z0[i])) for z in ZS]))
say(f"[strip] Galaxy Zoo spiral {s3.ids[i]} (z0 = {z0[i]:.4f}, r0 = {r0[i]:.2f}, half-light radius {h.max():.1f} px)")
(fw.OUT / "finalarc_step3_build_log.txt").write_text("\n".join(log) + "\n")
