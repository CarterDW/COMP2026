"""Final arc: SDSS photometric star colors for a new star ingredient (data pull + analysis;
no training). Query (SkyServer DR16 SQL, the release of the training galaxies): stars
(Star view, type 6) with clean photometry (clean = 1), psfMag_r 17-21, in six 2 x 2 deg
boxes at Galactic latitude |b| > 35 deg, up to 900 per box, at one query per 3 s with the
default urllib user agent. Stars within 3" of any spectroscopic star of step 3
(stars/, stars_matched/) or any step-7a field catalog object are removed.
Writes data/star_colors_dr16.csv (objid, ra, dec, g, r, i) and, as analysis, renders each
star through the full model's star ingredient with its catalog colors mapped by
sims.image_colors (the fitted JPG color mapping) to compare the core ln(i/g) with the field
and spectroscopic test stars (finalarc_step4_color.py's measure).
Usage: python finalarc_star_colors.py CACHE -> data/star_colors_dr16.csv,
results/finalarc_star_colors.png, results/finalarc_star_colors_log.txt
"""
import csv
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy import ndimage

import finalarc_step1_evalsets as ev
import forward as fw
import sims
import step3 as s3

cache = Path(sys.argv[1])
OUT = fw.OUT
CSV = Path(__file__).parent / "data" / "star_colors_dr16.csv"
BASE = "https://skyserver.sdss.org/dr16/SkyServerWS/SearchTools/SqlSearch"
BOXES = [(150, 20), (180, 30), (200, 10), (230, 40), (130, 40), (20, 0)]      # (ra, dec) lower corners, deg
QUERY = ("SELECT TOP 900 objID, ra, dec, psfMag_g, psfMag_r, psfMag_i FROM Star "
         "WHERE ra BETWEEN {ra} AND {ra2} AND dec BETWEEN {dec} AND {dec2} AND clean = 1 "
         "AND psfMag_r BETWEEN 17 AND 21")
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def sql(q):
    url = f"{BASE}?" + urllib.parse.urlencode({"cmd": q, "format": "csv"})
    lines = urllib.request.urlopen(url, timeout=120).read().decode().strip().splitlines()
    head = lines[1].split(",")
    return [dict(zip(head, l.split(","))) for l in lines[2:]]


def color(X):
    return np.array([np.log(np.clip(s3.linear(w)[55:65, 55:65].sum((0, 1)), 1e-3, None)) @ [1, 0, -1] for w in X])


# ---- the pull -----------------------------------------------------------------------------------------
say("[query] " + QUERY.replace("{ra}", "RA").replace("{ra2}", "RA+2").replace("{dec}", "DEC").replace("{dec2}", "DEC+2"))
if not CSV.exists():
    PART = CSV.parent / "star_colors_dr16_boxes"                  # one file per box: a rerun resumes
    PART.mkdir(parents=True, exist_ok=True)
    rows = []
    for ra, dec in BOXES:
        part = PART / f"box_{ra}_{dec}.csv"
        b = SkyCoord(ra=ra + 1, dec=dec + 1, unit="deg").galactic.b.deg
        if not part.exists():
            got = sql(QUERY.format(ra=ra, ra2=ra + 2, dec=dec, dec2=dec + 2))
            with open(part, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["objID", "ra", "dec", "psfMag_g", "psfMag_r", "psfMag_i"])
                w.writeheader()
                w.writerows(got)
            time.sleep(3)
        got = list(csv.DictReader(open(part)))
        say(f"[query] box ra {ra}-{ra + 2}, dec {dec}-{dec + 2} (b = {b:+.0f} deg): {len(got)} stars")
        rows += got
    with open(CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["objid", "ra", "dec", "g", "r", "i"])
        for r in rows:
            w.writerow([r["objID"], r["ra"], r["dec"], r["psfMag_g"], r["psfMag_r"], r["psfMag_i"]])
cat = list(csv.DictReader(open(CSV)))
pos = SkyCoord(ra=[float(r["ra"]) for r in cat], dec=[float(r["dec"]) for r in cat], unit="deg")
excl = []
for folder in ("stars", "stars_matched"):
    excl += [(float(r["ra"]), float(r["dec"])) for r in csv.DictReader(open(s3.SD / folder / "index.csv"))]
excl += [(float(r["ra"]), float(r["dec"])) for r in csv.DictReader(open(s3.SD / "fields" / "catalog.csv"))]
ex = SkyCoord(ra=[e[0] for e in excl], dec=[e[1] for e in excl], unit="deg")
_, sep, _ = pos.match_to_catalog_sky(ex)
keep = sep.arcsec > 3
gmag, rmag_c, imag = (np.array([float(r[b]) for r in cat]) for b in ("g", "r", "i"))
say(f"[pull] {len(cat)} stars pulled; {np.sum(~keep)} within 3\" of a spectroscopic star or a step-7a catalog "
    f"object removed (excluded positions: {len(excl)}); {keep.sum()} kept; r median {np.median(rmag_c[keep]):.2f}")
gi = (gmag - imag)[keep]
say("[g-i] distribution (mag): " + ", ".join(f"{q}%: {np.percentile(gi, q):.2f}" for q in (5, 25, 50, 75, 95))
    + f"; g-i > 2.0 (M dwarfs, roughly M0 and later): {100 * np.mean(gi > 2.0):.1f}%; > 2.5: {100 * np.mean(gi > 2.5):.1f}%")
spec = list(csv.DictReader(open(s3.SD / "stars" / "index.csv")))
gi_spec = np.array([float(r["psfMag_g"]) - float(r["psfMag_i"]) for r in spec])
say(f"[g-i] spectroscopic stars (step 3's star sample, all 3000) for comparison: median {np.median(gi_spec):.2f}, "
    f"> 2.0: {100 * np.mean(gi_spec > 2.0):.1f}%")

# ---- render through the star ingredient --------------------------------------------------------------
sky_names = np.load(OUT / "step3_sky_usable.npy")
_, sky = s3.load_dir("sky", sky_names[-200:])
r10 = np.load(OUT / "finalarc_step0_runs10.npz")
kt, Ft = r10["kt"], r10["Ft"]
Fr = Ft[kt == 2]
rng = np.random.default_rng(8)
idx = rng.choice(np.flatnonzero(keep), 2000, replace=False)
f_irg = np.stack([10 ** (-0.4 * (m[idx] - 22.5)) for m in (imag, rmag_c, gmag)], 1)
cols = sims.image_colors(f_irg, s3.FIX["color_offset"], s3.FIX["color_slope"])
X = np.stack([fw.finish(s3.linear(sky[rng.integers(len(sky))]) + fw.star_light(
    fw.FULL, rng, s3.FWHM_REAL[rng.integers(len(s3.FWHM_REAL))], np.exp(rng.choice(Fr)), c), fw.FULL) for c in cols])
pulled = color(X)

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
rng2 = np.random.default_rng(4)                                  # the brightness test's fading
f_i = np.minimum(1.0, np.exp(rng2.choice(Fr, len(raw))) / F0)
X_faded = np.stack([s3.finish(s3.fade(w, f, sky[rng2.integers(len(sky))])) for w, f in zip(raw, f_i)])
Xt = np.load(cache / "test_step3.npz")["Xt"]
y1 = np.flatnonzero(np.load(cache / "train_rung11_y.npy") == 1)
Xa = np.load(cache / "train_rung11_X.npy", mmap_mode="r")
pops = {"pulled SDSS stars, rendered": pulled, "current sim stars (training set)":
        color(Xa[np.sort(np.random.default_rng(0).choice(y1, 1500, replace=False))]),
        "field stars, faded": color(X_faded), "real test stars (spectroscopic)": color(Xt[kt == 2])}
lo, hi = np.percentile(pops["field stars, faded"], [25, 75])
say(f"[color] rendered core ln(i/g): median | 5-95% | share in the field 25-75% range ({lo:.2f} to {hi:.2f}) | "
    f"share redder than {hi:.2f}")
for k, v in pops.items():
    say(f"[color] {k:34s}: {np.median(v):6.2f} | {np.percentile(v, 5):6.2f} to {np.percentile(v, 95):6.2f} | "
        f"{100 * np.mean((v >= lo) & (v <= hi)):5.1f}% | {100 * np.mean(v > hi):5.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), constrained_layout=True)
ax = axes[0]
bins = np.linspace(-1.5, 2.5, 60)
for (k, v), c in zip(pops.items(), ["#1baf7a", "#2a78d6", "#eb6834", "#52514e"]):
    ax.hist(v, bins, histtype="step", lw=1.8, color=c, density=True, label=k)
ax.axvspan(lo, hi, color="#eb6834", alpha=0.08, label="field stars (faded), 25-75%")
ax.set_xlabel("core ln(i/g), linear flux of the JPEG channels")
ax.set_ylabel("density")
ax.legend(fontsize=7)
ax.set_title("Core color: SDSS photometric stars rendered with the fitted color map", fontsize=9)
ax = axes[1]
ax.hist(gi, np.linspace(-0.5, 3.5, 50), histtype="step", lw=1.8, color="#1baf7a", density=True,
        label=f"pulled photometric stars (n = {keep.sum()})")
ax.hist(gi_spec, np.linspace(-0.5, 3.5, 50), histtype="step", lw=1.8, color="#52514e", density=True,
        label="spectroscopic stars (step 3)")
ax.axvline(2.0, color="0.6", ls=":", label="g-i = 2 (about M0)")
ax.set_xlabel("g - i (catalog psfMag)")
ax.set_ylabel("density")
ax.legend(fontsize=7)
ax.set_title("Catalog colors", fontsize=9)
fig.savefig(OUT / "finalarc_star_colors.png", dpi=130)
(OUT / "finalarc_star_colors_log.txt").write_text("\n".join(log) + "\n")
