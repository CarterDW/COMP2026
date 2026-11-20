# Loops, Modes and Laws in Pulsating Stars: A First Rung of the Distance Ladder

## The Problem

Cepheids and RR Lyrae stars pulsate with periods of hours to weeks. In 1912 Henrietta
Leavitt found that brighter Cepheids in the Small Magellanic Cloud have longer periods.
That period–luminosity relation (the **Leavitt law**) turned Cepheids into the standard
candles under every Hubble-constant measurement since.

The OGLE survey has followed thousands of Cepheids and tens of thousands of RR Lyrae
stars in the Magellanic Clouds, with hundreds of I-band epochs each. This project runs
all three notebook-11 tools on those light curves:

- **Loops.** A periodic signal traces a **closed loop** in delay-embedding space, and a
  noisy non-periodic one doesn't. So the H₁ persistence of the embedded light curve,
  scanned over trial periods, is a period finder (Perea & Harer 2015). How does it
  compare with Lomb–Scargle, the standard tool, and where does each one fail?
- **PCA.** Light-curve *shapes*, phase-aligned and normalized, should be
  low-dimensional. Does PCA, without labels, separate the pulsation modes (fundamental
  vs first overtone) and the star types? Does it see the **Hertzsprung progression**,
  the resonance that reshapes Cepheid light curves near P = 10 days?
- **Symbolic regression.** Given period, mean magnitudes and color, does PySR find the
  Leavitt law and the reddening-free **Wesenheit** combination, with a color coefficient
  close to the extinction-law value?

Then two payoffs:
- **PCA on 3D positions.** Leavitt-law distances to thousands of Cepheids give the 3D
  shape of the Magellanic Clouds. PCA of the positions gives the LMC's disk tilt and
  the SMC's elongation along the line of sight.
- **An absolute distance to the LMC** from Gaia parallaxes of Milky Way Cepheids,
  compared with the 1% eclipsing-binary distance (Pietrzyński et al. 2019). That is the
  first rung of the H₀ ladder.

**Connections to notebook 11.** Problem 3's ring of points becomes a light curve's loop,
and its "most persistent H₁ class" becomes a periodogram. Problem 1's PCA works on
light-curve shapes and then on star positions. Problem 2's PySR gets a target where a
planted answer (step 0) comes before a real one (step 4). Week 6's Metropolis sampler
returns for the parallax fit (step 6).

## Steps at a Glance

| Step | Content | Time | Plot / result to show |
|---|---|---|---|
| 0 | Environment and synthetic light curves | ~20 min | Gallery: sinusoid, Cepheid sawtooth, eclipsing binary, pure noise, with OGLE-like sampling |
| 1 | The loop as a period finder (synthetic) | ~45 min | Embedding at the right and wrong period with persistence diagrams; TDA "periodogram" vs Lomb–Scargle |
| 2 | Real OGLE light curves *(needs approval for the data pull)* | ~50 min | Recovered vs catalog period with the alias lines, by class; failure gallery |
| 3 | PCA of light-curve shapes | ~50 min | Scree plot; PC1–PC2 colored by OGLE class; PC score vs log P with the 10-day feature |
| 4 | The Leavitt law by symbolic regression | ~50 min | PL and Wesenheit diagrams; hall of fame; overtones collapsing onto the fundamental sequence |
| 5 | The shape of the Magellanic Clouds | ~45 min | Sky map of distance residuals; 3D point clouds; LMC tilt and SMC depth from PCA |
| 6 | An absolute distance from Gaia *(needs approval)* | ~60 min | Posterior on μ_LMC and the parallax offset, against 18.477 |

**First-hour milestone:** steps 0–1. They are synthetic only, so they don't wait on any
data approval, and they give the central picture: a loop at the right period, a blob at
the wrong one, and the TDA periodogram beside Lomb–Scargle.

## Conventions

- **Data:** the OGLE-III Catalog of Variable Stars, LMC and SMC (from memory:
  `ftp.astrouw.edu.pl/ogle/ogle3/OIII-CVS/`; confirm the paths and file sizes before
  downloading).
  - Classical Cepheids, LMC (Soszyński et al. 2008) and SMC (Soszyński et al. 2010):
    the full sample, a few thousand stars each.
  - RR Lyrae (Soszyński et al. 2009): a random subsample of about 3000. The full set is
    about 25,000 stars.
  - Eclipsing binaries: about 500, as a non-pulsating test class for step 1–2.
  - Each star has I-band photometry (hundreds of epochs) and V (tens), plus catalog
    period, mode, and mean magnitudes.

  Raw files go in `data/` (git-ignored). Light curves are (HJD, mag, err).
- **Period searches** run in frequency, over 0.02 to 5 d⁻¹, with a grid step ≤ 0.1/T,
  where T is the time baseline. The 1-day alias of frequency f is |f ± 1| d⁻¹. Plot
  those lines on every recovered-vs-true figure.
- **The embedding.** For a trial period P:
  1. Fold the light curve to phase φ = (t/P) mod 1, and take the median in 50 phase bins.
  2. Embed each bin b as (m_b, m_{b+k}, m_{b+2k}), indices mod 50, with k ≈ 50/3.
  3. Run ripser on the 50 points and score the period by the most persistent H₁ bar,
     divided by the bin-median noise (σ/√n per bin).

  At the right period the bins trace the light curve and the embedding is a loop. At a
  wrong one the bins all sit near the mean plus noise, and the embedding is a blob.
- **Light-curve shape:** fit an order-8 Fourier series at the catalog period, align so
  the first harmonic has phase 0, divide by its amplitude, and evaluate on 100 phase
  points. Also keep the standard Fourier parameters R₂₁ = A₂/A₁, φ₂₁ = φ₂ − 2φ₁ and
  φ₃₁ = φ₃ − 3φ₁ (Simon & Lee 1981).
- **Wesenheit:** W_I = I − R(V − I), with R ≈ 1.55 for the OGLE bands (Udalski et al.
  1999). It cancels reddening if R = A_I/E(V − I).
- **Code:** short modules (`lightcurves.py`, `loops.py`, `shapes.py`, `geometry.py`),
  checks in `checks/`, figures in `results/`. No `try/except`, no silent defaults. Seed
  every synthetic set and every PySR run, and save the halls of fame. Run in
  `HaloPipeline`. Install `ripser`, `pysr` (Julia download on first import) and
  `astroquery` (step 6). astropy 7.2, which has `LombScargle`, is already there.
- **References** are from memory. Check each by DOI before quoting a number from it.

## Natural Steps

Stop for sign-off after each step.

### 0. Environment and synthetic light curves
Install `ripser` and `pysr`, starting the Julia download first. Write a generator for
synthetic light curves:
- Fourier series with Cepheid-like and RR-Lyrae-like coefficients;
- a detached eclipsing binary with two eclipses of unequal depth;
- pure noise.

Sample them with OGLE-like cadence: one point per night or so, seasonal gaps, eight
years. Use 0.01–0.05 mag errors.
*Plot:* a gallery of each kind, raw and folded at the true period.
*Checks:*
- Each synthetic light curve, refit with a Fourier series at the true period, returns
  its input coefficients to within the noise.
- PySR recovers a planted formula, y = 2.5 log₁₀ x + 1, with the operator set used in
  step 4.

*About 20 min.*

### 1. The loop as a period finder (synthetic)
Implement the embedding score and scan it over trial periods. Run Lomb–Scargle, single-
and multi-term, on the same curves.
*Plots:*
1. For one Cepheid-like curve: the folded curve and its 3D embedding at the true period
   and at a wrong one, with both persistence diagrams.
2. The TDA score vs frequency, above the Lomb–Scargle periodogram.
3. Recovery fraction vs noise level for both methods, by light-curve kind.

*Checks:*
- **The analytic loop.** A pure sinusoid of amplitude A embedded with lags of a third
  of a cycle lies on a circle of radius √(3/2) A, in the plane x + y + z = 0. Its Rips
  H₁ class dies when the edges reach the side of the inscribed equilateral triangle,
  √3 × √(3/2) A ≈ 2.12 A. The measured death must match to within the bin noise.
- **Noise gives no loop.** For pure-noise curves the maximum score over all trial
  periods sets a false-alarm threshold. Report it, as Lomb–Scargle's false-alarm
  probability is reported.
- **Where each method should fail.** For the eclipsing binary, Lomb–Scargle tends to
  peak at P/2, because there are two dips per cycle. At P the embedding shows the two
  unequal dips. At P/2 it shows the two folded on top of each other. Does the TDA score
  choose the true P? This is a hypothesis to test, not a known result.

*About 45 min.*

### 2. Real OGLE light curves
Download the catalog (ask first). Run both period finders on about 500 stars per class:
F and 1O Cepheids, RRab and RRc, and eclipsing binaries.
*Plots:* recovered vs catalog period, log–log, with the 1:1, 1:2, 2:1 and 1-day alias
lines drawn; a gallery of the stars where the two methods disagree.
*Checks:*
- **Agreement.** On F-mode Cepheids, which have large amplitudes and many epochs, both
  methods recover the catalog period for nearly all stars (> 98%).
- **Aliases are aliases.** Every failure that isn't a harmonic lies on a 1-day alias line,
  to within the frequency grid.
- **Honest scoring.** Compare against the catalog period, not against each other. Report
  the recovery fraction by class with binomial errors.

*About 50 min.*

### 3. PCA of light-curve shapes
Build the 100-point shape vector for every Cepheid and RR Lyrae star, at the catalog
period. Run PCA as in notebook 11.
*Plots:* the scree plot; the top three modes as curves; PC1 vs PC2 colored by OGLE class
(F and 1O Cepheids, RRab, RRc); PC1 and PC2 vs log P for Cepheids, next to φ₂₁ vs log P.
*Checks:*
- **Modes without labels.** Fundamental and first-overtone stars separate in PC1–PC2,
  for Cepheids and for RR Lyrae. Report the accuracy of a single cut against the OGLE
  labels. (It should be high, but it is not 100%, so look at the overlap stars.)
- **The Hertzsprung progression.** The bump on F-mode Cepheid light curves moves across
  maximum light near P ≈ 10 d. That is the 2:1 resonance between the fundamental and
  the second overtone (Simon & Schmidt 1976). Some PC score must change sharply there,
  and φ₂₁ must too.
- **PCs and Fourier parameters.** The top PCs are smooth functions of (R₂₁, φ₂₁, φ₃₁).
  Check it with a regression from the Fourier parameters to the PC scores.
- **Clusters as topology.** H₀ persistence on the standardized (log P, PC1, PC2)
  points. The number of long-lived H₀ bars should match the number of OGLE classes.
  H₀ persistence is single-linkage clustering, so each bar's death is the linking
  length at which two classes merge.

*About 50 min.*

### 4. The Leavitt law by symbolic regression
F-mode LMC Cepheids, catalog periods, mean I and V. PySR on inputs (log P, V − I) with
target I. The LMC is far enough away that every star is at nearly the same distance, so
the scatter about the law is intrinsic width plus reddening.
*Plots:* the PL diagram in I and in V; the hall of fame; the Wesenheit PL with the
fitted R; the 1O stars before and after fundamentalizing.
*Checks:*
- **The linear law.** PySR's simplest good formula is linear in log P. In I, the slope
  is near −2.9 (Soszyński et al. 2008 give the fitted values).
- **The color term.** With V − I available, the best formula should include it, with a
  coefficient near −R ≈ −1.55, and the scatter should drop from about 0.2 to about
  0.08 mag. The color term is a blend of reddening and the instability strip's
  intrinsic period–luminosity–color relation. Explain why both point the same way.
- **Overtones.** The 1O sequence sits above the F one. Double-mode F/1O Cepheids measure
  the period ratio P₁/P₀ directly, about 0.72. Dividing each 1O period by that ratio must
  put the 1O stars on the F relation.
- **Theory check (optional).** Stefan–Boltzmann, Ritter's period–density relation
  P√ρ = Q, and a mass–luminosity relation together predict the PLC relation's slopes.
  Derive them on paper and compare with PySR's coefficients.

*About 50 min.*

### 5. The shape of the Magellanic Clouds
Convert each Cepheid's Wesenheit residual about the step-4 law into a distance relative to
the mean, and put the stars in 3D with the standard projection of van der Marel & Cioni
(2001). Run PCA on the 3D positions, for the LMC and the SMC separately.
*Plots:* a sky map of the residuals, which should show a gradient across the LMC; 3D
point clouds for both Clouds; the PCA axes drawn on them.
*Checks:*
- **The LMC is a tilted disk.** Its smallest principal axis is the disk normal. The
  angle between that normal and the line of sight is the inclination, roughly 25°, and
  the position angle of the line of nodes is roughly 150° (Jacyszyn-Dobrzeniecka et al.
  2016; check the numbers).
- **The SMC is not.** Its largest axis points nearly along the line of sight, with a
  depth of over 10 kpc.
- **Errors.** The PL scatter of about 0.08 mag is a 4% distance error, about 2 kpc. Show
  that the measured tilt is far above what a flat, face-on mock disk with that error
  produces. Run the mock.
- **A second population.** RR Lyrae are older than Cepheids. Repeat the geometry with
  the RR Lyrae Wesenheit relation: the RR Lyrae distribution should be thicker and
  rounder.

*About 45 min.*

### 6. An absolute distance from Gaia
Ask first: this pulls a Gaia DR3 query. Take Milky Way classical Cepheids from the Gaia
DR3 variability tables, with parallaxes and mean G, BP, RP photometry. Take the LMC
Cepheids from the same tables, so both samples share one photometric system. Use the
Gaia Wesenheit W_G = G − 1.90(BP − RP) (Ripepi et al. 2019). Fit the PL zero point in
**parallax space**, predicting each star's parallax and comparing with the measured
one. Make Gaia's parallax zero-point offset a nuisance parameter. Use week 6's
Metropolis code.
*Plots:* the Milky Way PL relation with the LMC's shifted onto it; the posterior on
(μ_LMC, parallax offset), with Pietrzyński et al.'s 18.477 ± 0.026 marked.
*Checks:*
- **Lutz–Kelker, by mock.** Make a mock Milky Way sample with 20% parallax errors.
  Inverting the parallaxes to distances and fitting in magnitudes gives a biased zero
  point. The parallax-space fit doesn't. Show both.
- **The parallax offset** comes out at a few tens of μas, the size reported after the
  Lindegren et al. (2021) correction (Riess et al. 2021).
- **The answer.** μ_LMC within about 2σ of 18.477. If not, try the metallicity term
  first: the LMC is about 0.4 dex poorer in metals than the Milky Way sample, and the PL
  zero point depends on metallicity (Breuval et al. 2022).

*About 60 min.*

## Push Harder

- **The rest of the ladder.** The SH0ES and Pantheon+ public release gives the
  Cepheid photometry in supernova host galaxies, and the supernova magnitudes, as one
  linear system (Riess et al. 2022). Put the step-6 LMC anchor into it and solve for H₀.
- **Two loops: double-mode pulsators.** A signal with two incommensurate periods lives
  on a **torus**, not a loop. Its embedding has two H₁ classes and one H₂ class. Find
  the double-mode Cepheids and RRd stars by their persistent homology, and compare with
  the OGLE double-mode catalog. Irregular sampling makes this hard: start on synthetic
  curves.
- **The Blazhko effect.** Many RRab stars have slowly modulated amplitudes. Does the
  TDA score at the main period see the modulation as a thickened loop?

## References (from memory, verify by DOI)

- Leavitt & Pickering 1912, Harvard College Observatory Circular 173.
- Perea & Harer 2015, Found. Comput. Math. 15, 799 (sliding windows and persistence).
- Soszyński et al. 2008, Acta Astron. 58, 163 (OGLE-III LMC Cepheids); 2009, 59, 1
  (LMC RR Lyrae); 2010, 60, 17 (SMC Cepheids).
- Simon & Lee 1981, ApJ 248, 291 (Fourier parameters); Simon & Schmidt 1976, ApJ 205,
  162 (Hertzsprung progression resonance).
- Udalski et al. 1999, Acta Astron. 49, 201 (OGLE Wesenheit).
- van der Marel & Cioni 2001, AJ 122, 1807 (Magellanic geometry).
- Jacyszyn-Dobrzeniecka et al. 2016, Acta Astron. 66, 149 (3D Magellanic Cepheids).
- Pietrzyński et al. 2019, Nature 567, 200 (LMC distance, 1%).
- Ripepi et al. 2019, A&A 625, A14 (Gaia Cepheids and W_G).
- Lindegren et al. 2021, A&A 649, A4; Riess et al. 2021, ApJL 908, L6 (parallax
  offset).
- Breuval et al. 2022, ApJ 939, 89 (metallicity dependence).
- Riess et al. 2022, ApJL 934, L7 (SH0ES).
