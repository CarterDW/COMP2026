"""Final arc, step 4: training sets with the SDSS catalog star colors (star_colors = "catalog";
forward.star_color draws a random row of data/star_colors_dr16.csv and maps its g, r, i by
the fitted JPG colors in place of the blackbody draw; flux sampling unchanged).
  train_catfull_{X,y}.npy       the full model's sim-star training set (same splits and rng
                                state as train_rung11), catalog colors;
  test_sim_catfull.npz          its simulated test set (rng seed 1, as the other test_sim_*);
  train_redshift_fixABcat_{X,y}.npy  the step-3 (a)+(b) addition: the same 2400 redshifted
                                galaxies (copied from train_redshift_fixAB) and 2400
                                processed stars as in finalarc_step3_fix_sets.py (bank
                                kernel, same rng seeds), with catalog colors.
Old set files are not touched. Usage: python finalarc_step4_catcolors_sets.py CACHE
"""
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

import forward as fw
import redshift as rz
import step3 as s3

N_TRAIN, R_LO, R_HI = 2400, 17.5, 21.5
CAT = replace(fw.FULL, star_colors="catalog")
cache = Path(sys.argv[1])
rng0, d = fw.splits(star_images=False, galaxies="dr16")
state0 = rng0.bit_generator.state

if not (cache / "train_catfull_y.npy").exists():
    rng = np.random.default_rng()
    rng.bit_generator.state = state0
    X = np.lib.format.open_memmap(cache / "train_catfull_X.tmp.npy", "w+", np.uint8, (fw.n_sim_train(d), 120, 120, 3))
    _, y, _, _ = fw.sim_train_set(CAT, d, rng, out=X)
    X.flush()
    del X
    (cache / "train_catfull_X.tmp.npy").rename(cache / "train_catfull_X.npy")
    np.save(cache / "train_catfull_y.npy", y)
    Xt, yt, _, _ = fw.build(CAT, d["dr16"], d["gal_te"], d["sky_te"], [], len(d["rs_te"]), np.random.default_rng(1))
    np.savez(cache / "test_sim_catfull.npz", X=Xt, y=yt)
    print("catfull built", flush=True)

imgs = d["dr16"]
phot = {r["dr7objid"]: r for r in csv.DictReader(open(s3.SD / "galaxy_photometry.csv"))}
z0 = np.array([float(phot[i]["z"]) if i in phot and phot[i]["z"] else np.nan for i in s3.ids])
r0 = np.array([float(phot[i]["modelMag_r"]) if i in phot else np.nan for i in s3.ids])
ok = np.isfinite(z0) & (z0 > 0.005) & np.isfinite(r0) & (r0 < R_HI - 1)
tr = d["gal_tr"][ok[d["gal_tr"]]]
old = np.load(cache / "train_redshift_fixAB_X.npy", mmap_mode="r")
X = np.lib.format.open_memmap(cache / "train_redshift_fixABcat_X.tmp.npy", "w+", np.uint8, (2 * N_TRAIN, 120, 120, 3))
rng, rng_s = np.random.default_rng(5), np.random.default_rng(55)
sky = d["sky_tr"]
for k in range(N_TRAIN):
    # replay of finalarc_step3_sets.py's loop (same calls, same order) to recover i, z
    i = tr[rng.integers(len(tr))]
    rt = rng.uniform(max(R_LO, r0[i] + 0.05), R_HI)
    z = rz.z_for_dm(z0[i], rt - r0[i])
    rng.integers(len(sky))
    fw.star_color(fw.FULL, rng)
    rng.integers(len(sky))
    fw.star_light(fw.FULL, rng, s3.FWHM_REAL[rng.integers(len(s3.FWHM_REAL))], 1.0, np.ones(3))
    X[k] = old[k]
    F0 = s3.total_flux(s3.linear(imgs[i]))
    star = fw.star_light(CAT, rng_s, s3.FWHM_REAL[rng_s.integers(len(s3.FWHM_REAL))], F0, fw.star_color(CAT, rng_s))
    pre = fw.finish(s3.linear(sky[rng_s.integers(len(sky))]) + star, CAT)
    X[N_TRAIN + k] = s3.finish(rz.redshift(pre, z0[i], z, sky[rng_s.integers(len(sky))], extra="bank")[0])
X.flush()
del X
(cache / "train_redshift_fixABcat_X.tmp.npy").rename(cache / "train_redshift_fixABcat_X.npy")
np.save(cache / "train_redshift_fixABcat_y.npy", np.load(cache / "train_redshift_y.npy"))
print("fixABcat built", flush=True)
