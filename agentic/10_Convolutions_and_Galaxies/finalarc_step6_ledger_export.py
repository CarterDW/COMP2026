"""Final arc, step 6: data for the clickable ledger on the classifier's landing page.

    python finalarc_step6_ledger_export.py -> results/ledger/ledger.json, results/ledger/rung_<k>.png, real.png

For each ingredient of the forward model, in ladder order (rungs 0-11 of step 0), then the two the final arc added:
- why it was needed (the ledger in Sky_Classifier_Final_Arc.md);
- the simulated star at that rung: the same star as step 0's strip (finalarc_step0_figs.py: fw.render_star at the
  real star's flux, median FWHM, 5800 K, one sky frame, same phase seed), central 50 px, next to the real SDSS star;
- real-star accuracy at that rung (step 0's stable ladder, mean and spread of 10 seeds);
- its row of the necessity matrix (step 1: accuracy shift when the ingredient is removed from the full model, per test
  set, and whether it passes the 6.7-point bar), and step 1's verdict for it.
"""
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

import forward as fw
import step3 as s3

OUT = fw.OUT / "ledger"
OUT.mkdir(exist_ok=True)

# ---- stamps (as finalarc_step0_figs.py's strip) ------------------------------------------------------------
rows = list(csv.DictReader(open(s3.SD / "stars" / "index.csv")))
mag = np.array([float(r["psfMag_r"]) for r in rows])
j = int(np.argmin(np.abs(mag - 16.0)))
real_v = np.asarray(Image.open(s3.SD / "stars" / f"{rows[j]['name']}.jpg"))
F = s3.total_flux(s3.linear(real_v))
sky_names = np.load(fw.OUT / "step3_sky_usable.npy")
_, sky = s3.load_dir("sky", sky_names[:1])
FWHM, TEMP = float(np.median(s3.FWHM_REAL)), 5800.0
for k in range(12):
    v = fw.render_star(fw.rung(k), F, FWHM, TEMP, sky[0])[0]
    Image.fromarray(np.asarray(v[35:85, 35:85], np.uint8)).resize((200, 200), Image.NEAREST).save(OUT / f"rung_{k}.png")
Image.fromarray(np.asarray(real_v[35:85, 35:85], np.uint8)).resize((200, 200), Image.NEAREST).save(OUT / "real.png")

# ---- accuracies and the necessity rows, from the logs -------------------------------------------------------
acc = {}
for line in open(fw.OUT / "finalarc_step0_stable_log.txt"):
    m = re.match(r"\[ladder\]\s+rung\s+(\d+):\s+([\d. ]+)$", line.strip())
    if m:
        v = np.array(m.group(2).split(), float)
        acc[int(m.group(1))] = [round(float(v.mean()), 1), round(float(v.std(ddof=1)), 1)]
COLS = ["bright stars", "faint stars", "all real stars", "quasars", "field stars", "field galaxies", "sim test (control)"]
shift, verdict = {}, {}
for line in open(fw.OUT / "finalarc_step1_log.txt"):
    if line.startswith("[shift] - "):
        name = re.match(r"\[shift\] - (.+?)\s{2,}[+-]", line).group(1)
        cells = re.findall(r"([+-]\d+\.\d)\s+\(\s*[+-]?\d+\.\d\)(\*?)", line)
        shift[name] = [[float(a), b == "*"] for a, b in cells]
    elif line.startswith("[sim vs real] - "):
        name = re.match(r"\[sim vs real\] - (.+?)\s{2,}real", line).group(1)
        verdict[name] = line.split(":", 1)[1].strip()

ING = [
    (0, None, "Moffat PSF with the measured FWHM distribution", "Stars are the PSF: the starting point, a bare star on Gaussian noise."),
    (1, "brightness matching", "Brightness matching (fading the galaxies)", "Otherwise brightness alone separates the classes."),
    (2, "real sky", "Real sky backgrounds", "Gaussian noise is trivially separable from real sky: without it every real star is called a galaxy."),
    (3, "pupil", "Pupil diffraction (obstruction, four vanes)", "Bright stars have spikes and rings."),
    (4, "kolmogorov", "Kolmogorov seeing, wavelength-dependent PSF", "The PSF core and wings, and their colour dependence."),
    (5, "blackbody", "Blackbody star colours through g, r, i", "The stellar locus."),
    (6, "dr16 galaxies", "DR16 galaxy frames", "The galaxies came from an older SDSS processing (DR7), 98% separable from DR16 on its own: a leak."),
    (7, "stretch recal", "Stretch recalibrated on catalogue fluxes", "Simulated star profiles didn't match real ones."),
    (8, "color saturation", "Colour-preserving saturation", "Bright simulated stars had the wrong core colours."),
    (9, "fitted colors", "Fitted JPEG colour mapping", "Part of the fit that took real-star accuracy from 73.5% to 82.3%."),
    (10, "psf halo", "PSF halo", "Part of the same fit: the far wings of the PSF."),
    (11, "fitted vanes", "Fitted vane width", "Part of the same fit: the diffraction spikes' width."),
]
out = []
for k, rem, name, why in ING:
    out.append(dict(rung=k, name=name, why=why, img=f"rung_{k}.png", acc=acc.get(k),
                    removal=None if rem is None else dict(cols=COLS, shift=shift[rem], verdict=verdict.get(rem))))
out.append(dict(rung=None, name="Faint, distant galaxies (artificial redshifting)", img=None, acc=None, removal=None,
                why="Faint real galaxies were called stars; the training set had none that small. Added in final-arc step 3."))
out.append(dict(rung=None, name="Real star colours from the SDSS catalogue", img=None, acc=[92.6, None], removal=None,
                why="The ingredient that mattered most: real-star accuracy rose from 78% to 93%, against a 98% ceiling (final-arc step 4)."))
json.dump(dict(ingredients=out, real=dict(img="real.png", r=round(float(mag[j]), 1)), bar=6.7), open(OUT / "ledger.json", "w"), indent=1)
print(f"{len(out)} ingredients; accuracies for rungs {sorted(acc)}; removal rows {len(shift)}")
