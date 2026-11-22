"""Final arc, step 3, fix (b): the redshifted galaxies get their missing PSF from the full
model's own PSF bank (the simulated stars' PSF) instead of a Moffat; everything else as the
step-3 "z" set: same galaxies, z and sky frames (the original rng stream is replayed), and
the same flux-matched simulated stars (copied from train_redshift_X.npy).
Usage: python finalarc_step3_fixb_sets.py CACHE -> CACHE/train_redshift_fixB_{X,y}.npy
"""
import csv
import sys
from pathlib import Path

import numpy as np

import forward as fw
import redshift as rz
import step3 as s3

N_TRAIN, R_LO, R_HI = 2400, 17.5, 21.5                   # as finalarc_step3_sets.py
cache = Path(sys.argv[1])
_, d = fw.splits(star_images=False, galaxies="dr16")
imgs = d["dr16"]
phot = {r["dr7objid"]: r for r in csv.DictReader(open(s3.SD / "galaxy_photometry.csv"))}
z0 = np.array([float(phot[i]["z"]) if i in phot and phot[i]["z"] else np.nan for i in s3.ids])
r0 = np.array([float(phot[i]["modelMag_r"]) if i in phot else np.nan for i in s3.ids])
ok = np.isfinite(z0) & (z0 > 0.005) & np.isfinite(r0) & (r0 < R_HI - 1)
tr = d["gal_tr"][ok[d["gal_tr"]]]
old = np.load(cache / "train_redshift_X.npy", mmap_mode="r")
X = np.lib.format.open_memmap(cache / "train_redshift_fixB_X.tmp.npy", "w+", np.uint8, (2 * N_TRAIN, 120, 120, 3))
rng = np.random.default_rng(5)
sky = d["sky_tr"]
for k in range(N_TRAIN):
    # replay of finalarc_step3_sets.py's loop (same calls, same order)
    i = tr[rng.integers(len(tr))]
    rt = rng.uniform(max(R_LO, r0[i] + 0.05), R_HI)
    z = rz.z_for_dm(z0[i], rt - r0[i])
    j = rng.integers(len(sky))
    fw.star_color(fw.FULL, rng)
    rng.integers(len(sky))
    fw.star_light(fw.FULL, rng, s3.FWHM_REAL[rng.integers(len(s3.FWHM_REAL))], 1.0, np.ones(3))
    X[k] = s3.finish(rz.redshift(imgs[i], z0[i], z, sky[j], extra="bank")[0])
    X[N_TRAIN + k] = old[N_TRAIN + k]
    if k < 3:
        same = np.array_equal(s3.finish(rz.redshift(imgs[i], z0[i], z, sky[j])[0]), old[k])
        assert same, "the replay must reproduce the step-3 galaxies exactly (Moffat version)"
X.flush()
del X
(cache / "train_redshift_fixB_X.tmp.npy").rename(cache / "train_redshift_fixB_X.npy")
np.save(cache / "train_redshift_fixB_y.npy", np.load(cache / "train_redshift_y.npy"))
print("built", flush=True)
