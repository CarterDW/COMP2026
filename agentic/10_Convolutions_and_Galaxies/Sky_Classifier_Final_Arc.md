# Sky-Object Classifier, Final Arc: What Must a Simulated Sky Contain?

One of the three final seed projects. It continues
[Sky_Object_Classifier_Plan.md](Sky_Object_Classifier_Plan.md), whose steps 1–6 and 7a
are done.

## The Question

The classifier's stars and artifacts are simulated, but the sky it has to work on is
real. Every improvement so far came from making the simulation more like the telescope,
and each one was forced by a specific failure:
- A network could tell DR7-era images from DR16 ones 98% of the time, so the galaxies had
  to be refetched from DR16.
- The stretch had to be recalibrated on catalog fluxes, and saturation had to keep
  colors.
- Fitting the JPEG color mapping, the PSF halo and the support-vane width to real stars
  raised real-star accuracy from 73.5% to 82.3%.

A network trained on *real* stars reaches 95.3% on real stars. So the simulation is
still missing something, and 13 points of accuracy measure how much.

The project's thread is the same as the other two final projects': **what must a
simulation of the sky contain before a network trained on it works on the real sky?**
And, once it works: **what is the network actually looking at?**

Step 7a sharpened this. On real SDSS fields the classifier calls every catalog star a
star, but calls only 42%, 4% and 1% of catalog galaxies "galaxy" at r = 18–19, 19–20 and
20–21. The training galaxies are all large, bright Galaxy Zoo galaxies, so to the
network "small and faint" means "star." The simulation is missing an ingredient, faint
and distant galaxies, and the arc adds it.

**The scorecard** is real-data accuracy on test sets the network never trained on:
- real stars, split by brightness;
- real quasars, which are point sources and should be called "star";
- catalog stars and galaxies in the real fields, by magnitude;
- the real-star-trained ceiling (95.3%) and the size-cut floor (79.5%) for reference.

**Plots are a deliverable.** The objects are the pictures:
- a simulated star built up ingredient by ingredient next to a real one;
- a galaxy marched out in redshift until it becomes a dot;
- real fields with every source labeled;
- a gallery of the strangest things in the real sky.

## Steps at a Glance

| Step | Content | Time (hands-on) | Compute | Signature figure |
|---|---|---|---|---|
| 0 | The ledger: rebuild the sim-to-real ladder with switchable ingredients | ~60 min | ~30 min GPU | One star at each ingredient level next to a real star; real-star accuracy climbing toward the 95.3% ceiling |
| 1 | The removal test | ~45 min | ~1–2 h GPU | Necessity matrix: ingredient removed × real test set |
| 2 | What does the network see? | ~60 min | minutes | Feature-space map of real vs simulated stars converging along the ladder; attribution maps |
| 3 | The missing ingredient: faint galaxies by artificial redshifting | ~75 min | ~30 min GPU | One galaxy marched to z = 0.5; galaxy accuracy vs r before and after |
| 4 | Several objects per image: step 7 finished | ~75 min | ~1 h GPU | Real fields with every source labeled; segmentation of star–galaxy blends |
| 5 | Anomaly hunt in the real fields | ~60 min | minutes | "The strangest things in 300 SDSS fields," ranked by each OOD score |
| 6 | Website and talk | ~3 h | none | Site live: the ledger, the necessity matrix, an interactive field browser |

**First-hour milestone:** step 0's star strip, a simulated star at each ingredient level
from a bare Moffat profile to the fitted model, next to a real SDSS star. The accuracy
ladder follows within the hour, since each training takes about a minute on the GPU.

**Before starting:** step 7a is uncommitted (`step7a.py`, its results, and edits to
`sdss_fetch.py` and `step5.py`). Commit it first. Stop for sign-off after every step.

## Conventions

As in [Sky_Object_Classifier_Plan.md](Sky_Object_Classifier_Plan.md):
- DR16 cutouts at 0.20″/px.
- Composites on real sky, brightness-matched.
- Every image goes through the same stretch and JPEG round trip.
- Seeds fixed for every simulation and training run.
- No `try/except`, no silent defaults.
- Run everything in the `HaloPipeline` env (torch with CUDA is installed).

Additions:
- **One forward-model config.** Every simulation ingredient becomes a named switch in
  one place (`forward.py` or a dataclass in `sims.py`). With every switch on, it
  reproduces the current pipeline bit for bit. Steps 0 and 1 are then loops over configs.
- **Seed scatter sets the bar.** Train every config with 5 seeds. A change counts only if
  it exceeds about 2× the seed scatter of the full model. State the bar before looking
  at the removal runs.
- **Galleries** title each image with two lines, "P(star) = 0.83" and "called: star".
  The row label says what the objects are. No red/black coloring for right or wrong.
- **The color caveat holds everywhere.** JPEG pixels are stretched, not linear, and the
  JPEG chroma subsampling writes color into shape (step 6). Say so wherever color or
  "shape only" appears.

## The Ledger So Far

Rebuilt and measured in step 0. The accuracy column is real-star accuracy for a network
trained on simulated stars.

| Ingredient | Why it was needed | Where |
|---|---|---|
| Moffat PSF with the measured FWHM distribution | Stars are the PSF | step 2a |
| Real sky backgrounds | Gaussian noise is trivially separable from real sky | step 2a |
| Pupil diffraction (obstruction, four vanes) | Bright stars have spikes and rings | step 2b |
| Kolmogorov seeing, wavelength-dependent PSF | The PSF core and wings, and their color dependence | step 2b |
| Blackbody star colors through g, r, i | The stellar locus | step 2b |
| DR16 galaxy frames | A DR7 vs DR16 processing leak was 98% separable | step 3 |
| Brightness matching (fading the galaxies) | Otherwise brightness alone separates the classes | step 3 |
| Stretch recalibrated on catalog fluxes | Simulated star profiles didn't match real ones | step 3 |
| Color-preserving saturation | Bright simulated stars had the wrong core colors | step 3 |
| Fitted JPEG color mapping, PSF halo, vane width | Real-star accuracy 73.5% → 82.3% | step 3 |
| *Faint, distant galaxies* | *Faint real galaxies are called stars (step 7a)* | *step 3 of this arc* |

## Steps

### Step 0: The ledger and the sim-to-real ladder (~60 min)

Refactor the simulation into the forward-model config. Then train the step-3 star/galaxy
network once per ladder rung, adding the ingredients in the order the project added
them, with 5 seeds each.

**Checks:**
- With every switch on, the pipeline reproduces the current training set bit for bit.
- The last rung reproduces step 3's 82.3% within the seed scatter, and the rung before
  the fitted ingredients reproduces the 73.5% recorded in commit 7d8af91. If a number
  doesn't reproduce, find out why before building on it.
- The real-star-trained network (95.3%) and the size cut (79.5%) are drawn as the
  ceiling and the floor.

**Signature figures:**
- **The star strip.** One bright star rendered at each rung, from a bare Moffat profile
  to the fitted model, at the same flux. A real SDSS star of matched magnitude sits at
  the end. Show it in the stretched JPEG view and as a log-scale radial profile beneath.
- **The ladder.** Real-star accuracy by rung, with seed error bars, between the floor
  and the ceiling, split into bright and faint stars.

### Step 1: The removal test (~45 min + 1–2 h GPU)

**Bar, stated 2026-11-21 before any removal run:** an ingredient is necessary only if removing it moves
real-star accuracy by more than **6.7 points** (2× the full model's seed std, 77.8 ± 3.4% over 10 seeds with
the stable training of step 0, `models.train_stable`, recipe cosine_d4). Use that training and 10 seeds per
config.

Start from the full model and switch off one ingredient at a time, with 10 seeds each.
Evaluate every network on:
- the real stars, bright and faint;
- the real quasars from step 6 (point sources, so "star" is correct);
- the catalog stars in the step-7a fields;
- the simulated test set, as a control: it should barely move.

**Checks:**
- The full-model row matches step 0's last rung.
- Removing an ingredient changes simulated-test accuracy much less than real-test
  accuracy. If simulated accuracy also drops a lot, the ingredient is making the task
  easier or harder, not more realistic. Say which.

**Signature figure, the necessity matrix:** rows are the ingredients removed and columns
are the real test sets. Each cell is colored by the accuracy shift in units of the seed
scatter, so "needed," "decoration" and "harmful" can be read off. Ingredients that matter
only for bright stars (diffraction spikes, saturation) should light up only in the
bright column. That is a built-in sanity check.

### Step 2: What does the network see? (~60 min)

**Feature space.** Take the trunk's penultimate features for real and simulated stars and
project them with PCA (notebook 11's tool). Fit the PCA once, on the full model's
features, and project every rung's network into it.
- **Check:** the distance between the real-star and simulated-star clouds (for example,
  the Fréchet distance of the two Gaussians) falls along the ladder and correlates with
  step 0's accuracy.
- **Signature figure:** the two clouds converging rung by rung, as a small-multiples
  panel and an animation for the site.

**Attribution.** For a few objects of each class, compute occlusion maps (slide a gray
patch and record the drop in P(class)) and integrated gradients.
- **Checks:**
  - For stars, the attribution concentrates on the core and the PSF wings, not on the
    background.
  - The step-6 effect: for a grayscale star, the attribution shows the chroma-block
    pattern that JPEG writes into shape.
- **Signature figure:** a grid of objects (real star, simulated star, galaxy, cosmic
  ray, trail), each with its occlusion map, titled per the gallery convention.

### Step 3: The missing ingredient, faint galaxies (~75 min)

Make faint, distant galaxies from the bright Galaxy Zoo ones by **artificial
redshifting**. Move each galaxy from its own redshift z₀ to z > z₀:
- shrink it by the ratio of angular-diameter distances, D_A(z₀)/D_A(z), with the week-6
  cosmology;
- dim the surface brightness by ((1 + z₀)/(1 + z))⁴, so the flux follows the
  luminosity distance;
- convolve with the extra PSF the shrunk image lacks, a Moffat with
  FWHM² = FWHM_PSF² − (FWHM_PSF · shrink)², since the original image already contains a
  PSF;
- add sky noise back to the original level, then stretch and JPEG as for every image.

Ignore the K-correction and say so. It changes colors, not sizes, and a color-blind
version of the test controls for it. The Galaxy Zoo redshifts z₀ are already on disk,
in the `z` column of `notebooks/data/sdss_week10/galaxy_photometry.csv`, so no data pull
is needed.

**Checks:**
- **Bookkeeping.** In linear units, the redshifted image's total flux and half-light
  radius follow the input scaling, until the radius reaches the PSF.
- **A star stays a star.** Running the procedure on a real star (z₀ meaningless; use the
  same shrink factors) leaves its profile equal to the PSF.
- **Real faint galaxies.** Retrain with the redshifted galaxies added. In the step-7a
  fields, the fraction of catalog galaxies called "galaxy" at r = 18–21 rises from 42%,
  4% and 1%, and the catalog stars stay at about 100%.
- **The physical limit.** A galaxy much smaller than the PSF is a point source; no
  classifier can call it. Plot accuracy against half-light radius / PSF FWHM. The drop
  should sit at a ratio of order one and be the same for the CNN and the size cut.
- **The reference is itself a size cut.** SDSS's photometric type is unreliable for
  r ≳ 20. For a firmer faint-galaxy truth, spectroscopic galaxies to r ≈ 19.5 are an
  outside data pull (ask first).

**Signature figures:**
- **The redshift strip.** One grand-design spiral at z = 0.03, 0.06, 0.1, 0.2, 0.3 and
  0.5, shrinking and fading into a dot, with P(galaxy) in each title.
- **Before and after:** catalog galaxies called "galaxy" vs r magnitude, for the old and
  new networks.

**Push harder:** the shelved parametric galaxy simulator (Sérsic bulge plus exponential
disk, inclination, spiral arms, dust) as a second source of faint galaxies. Compare it
with artificial redshifting on the same test.

### Step 4: Several objects per image (~75 min)

Finish step 7 of the original plan with the step-3 network:
- **(a)** Rerun detect-then-classify (step 7a) on the 300 fields.
- **(b)** Train the segmentation U-Net on composites, with the per-pixel truth known by
  construction.
- Keep step 7's checks: known neighbors, blend separation vs offset, and flux
  bookkeeping in blends.

**Signature figures:**
- A few real 360 × 360 fields with every detection boxed in its class color and labeled
  with P(class).
- Segmentation of simulated star–galaxy blends at shrinking offsets, with the offset
  where the star is lost marked against the PSF width.

### Step 5: Anomaly hunt in the real fields (~60 min)

Run the step-5 OOD scores on every detection in the 300 real fields: max-softmax, energy
and Mahalanobis.
- Keep the 5% calibration on the known simulated test set.
- Rank all real detections by each score, and inspect the top 50 per score by eye.

Expected finds:
- **Asteroids.** The g, r and i exposures are taken minutes apart, so a moving object
  appears as three separate colored dots. This is a real physical signature, and there
  is no training class for it.
- Merging or interacting galaxies, and blends.
- Satellite trails with odd profiles, ghosts and reflections near bright stars, and bad
  columns.

**Checks:**
- The known-class flag rate stays near 5%.
- Each score's top 50 is sorted by eye into categories. Report which score finds which
  kind of anomaly, building on step 5's finding that max-softmax catches cosmic rays and
  Mahalanobis catches blends.

**Signature figure:** "The strangest things in 300 SDSS fields": a gallery of the top
anomalies, each titled with its score and "called: <label>", grouped by what they turned
out to be.

### Step 6: Website and talk (~3 h)

- **Landing page:** the ledger as a clickable grid. Each ingredient opens its page with
  why it was needed, the star at that rung, and its row of the necessity matrix.
- A "what the network sees" page with the converging feature clouds and the attribution
  grid.
- The redshift strip and the faint-galaxy fix.
- An interactive field browser: real SDSS fields with clickable sources showing the
  stamp, P(class) for each class, and the OOD scores.
- The anomaly gallery.

*Step 6 result (2026-11-27):*
- **Ledger landing grid** on the classifier page. Each ingredient card shows the same simulated star at its rung and
  that rung's real-star accuracy. Clicking opens why the ingredient was needed, the star next to the real one, its
  necessity-matrix row with the 6.7-point bar, and step 1's verdict (`finalarc_step6_ledger_export.py`).
- **What the network sees:** the attribution grid (already on the page) plus the feature clouds (`finalarc_step2_clouds.png`).
- **The redshift strip, the faint-galaxy fix and the anomaly gallery:** already on the page.
- **Interactive field browser** (`sky-classifier/fields/`, data from `finalarc_step6_browser_export.py`): all 300 real
  fields and 1859 sources. Click a source for its 120 px window, P(star)/P(galaxy), the three OOD scores with
  percentiles and flags, the SDSS match and any by-eye label; the 40 strangest are one click away.
- **Talk:** `Sky_Classifier_Talk_Outline.md` (9 slides on the six beats). This completes the plan.

**Talk:**
1. A classifier must call everything something: a satellite trail is "spiral, 98%."
2. Training on simulations, and the leaks that fake success.
3. The ledger and the necessity matrix.
4. What the network sees.
5. The faint-galaxy failure and its fix.
6. The strangest things in the sky.

## Reading

The original plan's reading list stands (and its DOIs still need checking before they
go on the website). For this arc:
- Artificial redshifting is standard in morphology studies. Find and check one
  methods reference (for example, the procedure used for Hubble deep-field
  comparisons) before step 3, and confirm the PSF-matching kernel against it.
- Occlusion maps: Zeiler & Fergus (2014). Integrated gradients: Sundararajan, Taly & Yan
  (2017). Check both before citing.
