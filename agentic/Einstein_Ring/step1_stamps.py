"""Step 1: cut the COSMOS (I < 23.5, HST/ACS F814W, 0.03"/px) galaxies into 64x64 training stamps.

Keeps galaxies whose stamp is at least 64 px on a side (centre crop) and whose peak S/N > 15.
Each stamp is divided by its smoothed peak, so values run 0..~1. Shuffled with a fixed seed;
the last 10% is the held-out set. Writes data/stamps.npy, data/stamp_ids.npy and a figure.
"""
import glob
import numpy as np
from astropy.io import fits
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = sorted(glob.glob("data/**/real_galaxy_catalog_23.5.fits", recursive=True))[0].rsplit("/", 1)[0]
cat = fits.getdata(f"{root}/real_galaxy_catalog_23.5.fits")
print(len(cat), "galaxies in the catalog; columns:", cat.columns.names)

stamps, ids, snr, rhalf = [], [], [], []
files = {}
for k, row in enumerate(cat):
    fn = row["GAL_FILENAME"].strip()
    if fn not in files:
        files[fn] = fits.open(f"{root}/{fn}", memmap=True)
    im = files[fn][int(row["GAL_HDU"])].data
    if min(im.shape) < 64:
        continue
    r0, c0 = (im.shape[0] - 64) // 2, (im.shape[1] - 64) // 2
    s = np.asarray(im[r0:r0 + 64, c0:c0 + 64], dtype=np.float32)
    peak = uniform_filter(s, 3).max()
    sn = peak / np.sqrt(row["NOISE_VARIANCE"])
    if sn < 15:
        continue
    s /= peak
    y, x = np.indices(s.shape) - 31.5
    r = np.hypot(x, y).ravel()
    f = np.clip(s, 0, None).ravel()
    order = np.argsort(r)
    rhalf.append(r[order][np.searchsorted(np.cumsum(f[order]), f.sum() / 2)] * 0.03)
    stamps.append(s); ids.append(row["IDENT"]); snr.append(sn)
    if k % 10000 == 0:
        print(k, len(stamps), flush=True)

perm = np.random.default_rng(0).permutation(len(stamps))
stamps = np.stack(stamps)[perm]
np.save("data/stamps.npy", stamps)
np.save("data/stamp_ids.npy", np.array(ids)[perm])
snr, rhalf = np.array(snr)[perm], np.array(rhalf)[perm]
print(f"kept {len(stamps)} stamps; held out the last {len(stamps) - int(0.9 * len(stamps))}")
print(f"pixel std (sigma_data) {stamps.std():.4f}; median half-light radius {np.median(rhalf):.3f}\"; "
      f"median peak S/N {np.median(snr):.0f}")

fig = plt.figure(figsize=(14, 7))
for i in range(32):
    ax = fig.add_axes([0.01 + (i % 8) * 0.07, 0.52 - (i // 8) * 0.17, 0.068, 0.155])
    ax.imshow(np.arcsinh(stamps[i] / 0.05), cmap="magma", origin="lower", vmin=0, vmax=np.arcsinh(20))
    ax.axis("off")
fig.text(0.29, 0.69, "32 COSMOS training stamps (64 x 64, 1.92\" across, asinh stretch)", ha="center")
ax = fig.add_axes([0.62, 0.55, 0.35, 0.35])
ax.hist(rhalf, 50); ax.set_xlabel("half-light radius within the stamp (arcsec)"); ax.set_ylabel("stamps")
ax = fig.add_axes([0.62, 0.08, 0.35, 0.35])
ax.hist(np.log10(snr), 50); ax.set_xlabel("log10 peak S/N"); ax.set_ylabel("stamps")
plt.savefig("results/step1_stamps.png", dpi=110)
print("wrote results/step1_stamps.png")
