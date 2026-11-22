"""Final arc, step 3, fix (a): the brightness-matched stars that accompany the redshifted
galaxies go through the SAME redshifting procedure as the galaxies, so both classes carry
identical processing (shrink s, dimming, Moffat extra PSF, sky-noise restoration, stretch,
JPEG). Usage: python finalarc_step3_fix_sets.py CACHE EXTRA, EXTRA = moffat (fix (a):
CACHE/train_redshift_fixA_{X,y}.npy) or bank (fixes (a) + (b), both classes get the missing
PSF from the simulation's PSF bank: CACHE/train_redshift_fixAB_{X,y}.npy).

The galaxy half is the step-3 "z" set (copied from train_redshift_X.npy for moffat, redone
with the bank kernel for bank; the original rng stream is replayed to recover each galaxy's
index, z and sky). Each star: a
full-model simulated star at the galaxy's ORIGINAL flux (before redshifting), on a real sky
frame, stretched and JPEG'd like a cutout, then redshifted from the galaxy's z0 to its z.
Real stars are not used as inputs (their fluxes are mostly below the unfaded galaxies', so
matching would need amplifying their noise).
"""
import csv
import sys
from pathlib import Path

import numpy as np

import forward as fw
import redshift as rz
import step3 as s3

N_TRAIN, R_LO, R_HI = 2400, 17.5, 21.5                   # as finalarc_step3_sets.py
cache, EXTRA = Path(sys.argv[1]), sys.argv[2]
NAME = {"moffat": "fixA", "bank": "fixAB"}[EXTRA]
_, d = fw.splits(star_images=False, galaxies="dr16")
imgs = d["dr16"]
phot = {r["dr7objid"]: r for r in csv.DictReader(open(s3.SD / "galaxy_photometry.csv"))}
z0 = np.array([float(phot[i]["z"]) if i in phot and phot[i]["z"] else np.nan for i in s3.ids])
r0 = np.array([float(phot[i]["modelMag_r"]) if i in phot else np.nan for i in s3.ids])
ok = np.isfinite(z0) & (z0 > 0.005) & np.isfinite(r0) & (r0 < R_HI - 1)
tr = d["gal_tr"][ok[d["gal_tr"]]]
old = np.load(cache / "train_redshift_X.npy", mmap_mode="r")
X = np.lib.format.open_memmap(cache / f"train_redshift_{NAME}_X.tmp.npy", "w+", np.uint8, (2 * N_TRAIN, 120, 120, 3))
rng, rng_s = np.random.default_rng(5), np.random.default_rng(55)
sky = d["sky_tr"]
for k in range(N_TRAIN):
    # replay of finalarc_step3_sets.py's loop (same calls, same order) to recover i, z
    i = tr[rng.integers(len(tr))]
    rt = rng.uniform(max(R_LO, r0[i] + 0.05), R_HI)
    z = rz.z_for_dm(z0[i], rt - r0[i])
    j = rng.integers(len(sky))
    fw.star_color(fw.FULL, rng)
    rng.integers(len(sky))
    fw.star_light(fw.FULL, rng, s3.FWHM_REAL[rng.integers(len(s3.FWHM_REAL))], 1.0, np.ones(3))
    X[k] = old[k] if EXTRA == "moffat" else s3.finish(rz.redshift(imgs[i], z0[i], z, sky[j], extra="bank")[0])
    # the processed star
    F0 = s3.total_flux(s3.linear(imgs[i]))
    star = fw.star_light(fw.FULL, rng_s, s3.FWHM_REAL[rng_s.integers(len(s3.FWHM_REAL))], F0,
                         fw.star_color(fw.FULL, rng_s))
    pre = fw.finish(s3.linear(sky[rng_s.integers(len(sky))]) + star, fw.FULL)
    X[N_TRAIN + k] = s3.finish(rz.redshift(pre, z0[i], z, sky[rng_s.integers(len(sky))], extra=EXTRA)[0])
X.flush()
del X
(cache / f"train_redshift_{NAME}_X.tmp.npy").rename(cache / f"train_redshift_{NAME}_X.npy")
np.save(cache / f"train_redshift_{NAME}_y.npy", np.load(cache / "train_redshift_y.npy"))
print("built", flush=True)
