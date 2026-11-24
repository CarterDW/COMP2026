# How Good a Distance Without Labels? An Error Budget for the LMC from Raw Light Curves

## The Problem

Cepheids are the standard candles under every Cepheid-based Hubble-constant measurement. In
1912 Henrietta Leavitt found that brighter Cepheids have longer periods. With that
period–luminosity relation (the **Leavitt law**), a period gives a luminosity, and
luminosity compared with apparent brightness gives a distance.

Between the telescope and that distance, a person usually makes three decisions:

1. **The period.** Someone picks the right peak out of a periodogram and throws out the
   daily aliases.
2. **The class.** Someone decides a star is a fundamental-mode classical Cepheid, not a
   first overtone, a Type II Cepheid or an anomalous Cepheid. Each class has its own
   Leavitt law, so a star in the wrong class gets the wrong luminosity.
3. **The law.** Someone chooses its form: linear in log P, and a Wesenheit color term
   with a coefficient that cancels dust.

The OGLE catalogs encode all three decisions for thousands of Magellanic Cloud stars.
**This project hands all three to the notebook-11 tools and lets nobody label
anything.**
- The **loop** (persistent homology) finds the period.
- **PCA** on light-curve shapes finds the class.
- **Symbolic regression** finds the law.

Then **PCA** on 3D positions corrects for the LMC's tilt, and **Gaia parallaxes** of Milky
Way Cepheids set the absolute zero point.

**The question:** how close to the LMC's 1% geometric distance, μ = 18.477 ± 0.026 mag
(Pietrzyński et al. 2019), does a fully label-free pipeline get, and **which step limits
it?**

### The error budget

Every step contributes one or more entries to a budget for μ_LMC. Each entry is measured
the same way. Run the pipeline with that step done label-free and every other step done
by the **oracle**, then run it with the oracle everywhere. The difference in μ is the
entry's **bias**. Its scatter over bootstrap resamples of the stars is the entry's
**added uncertainty**. The oracle is the OGLE catalog's periods and classes, plus
literature values for the Wesenheit coefficient and the LMC geometry.

Most entries are *relative* shifts in μ, so they don't need the absolute calibration of
step 6. A shift in the LMC's Leavitt-law intercept, at a fixed slope and pivot period,
*is* a shift in μ. Steps 1–5 can each report their entries as they finish.

| Entry | Step | What goes wrong | Rough size if ignored |
|---|---|---|---|
| Wrong periods | 1–2 | A daily alias moves a 5-day Cepheid to ~1.25 d, about 2 mag off the law | Outliers; small after clipping, if clipping catches them all |
| Misclassification (a) shape only; (b) shape + brightness | 3 | A first overtone treated as fundamental is ~0.5 mag too faint for its period (period ratio 0.72, slope ≈ −3.3). In (b), selecting on magnitude also trims the law's scatter | (a) contamination × 0.5 mag; (b) smaller contamination plus a selection bias |
| The law | 4 | A wrong Wesenheit coefficient or slope, applied to Milky Way and LMC stars with different mean colors and periods | ΔR × Δ(color) + Δslope × Δlog P |
| Geometry | 5 | The LMC is a tilted disk, so the sample's mean distance isn't the center's | a few hundredths of a mag |
| Zero point | 6 | The Gaia parallax offset, the metallicity difference (~0.4 dex), the Lutz–Kelker bias | likely the largest, ~0.05–0.15 mag |
| Statistics | all | A finite number of stars and the intrinsic width of the law | ~0.01 mag |

The prediction to test: the label-free steps (1–4) cost less than the zero point (6). If
so, the answer is that the human decisions aren't what limits a Cepheid distance; the
calibration is. If a label-free step costs more, its entry says which step and why.

The headline figure (step 7) is one bar chart. It shows each entry's bias and uncertainty
in mag and in percent of distance (δd/d = 0.46 δμ), next to the 1% geometric
measurement.

**Connections to notebook 11.** Problem 3's ring of points becomes a light curve's loop,
and its "most persistent H₁ class" becomes a period finder. Problem 1's PCA works on
light-curve shapes, then on star positions. Problem 2's PySR gets a planted answer
(step 0) before the real one (step 4). Week 6's Metropolis sampler returns for the
parallax fit (step 6).

## Steps at a Glance

| Step | Content | Time | Plot / result to show | Budget entry |
|---|---|---|---|---|
| 0 | Environment and synthetic light curves | ~20 min | Gallery: Cepheid, RRab, RRc, eclipsing binary, noise, raw and folded | — |
| 1 | The loop as a period finder (synthetic) | ~45 min | Loop at the true period, blob at a wrong one; periodograms; recovery vs noise | Predicted wrong-period rate, and the Δμ a wrong period causes |
| 2 | Real OGLE light curves *(needs approval for the data pull)* | ~50 min | Recovered vs catalog period with alias lines, by class | **Wrong periods** |
| 3 | PCA of light-curve shapes | ~60 min | PC1–PC2 colored by OGLE class; the 10-day Hertzsprung feature; confusion matrices, shape-only and with brightness | **Misclassification**, two entries |
| 4 | The Leavitt law by symbolic regression | ~50 min | PL and Wesenheit diagrams; hall of fame; overtones fundamentalized | **The law** |
| 5 | The shape of the Magellanic Clouds | ~45 min | Sky map of residuals; 3D clouds; LMC tilt and SMC depth from PCA | **Geometry** |
| 6 | An absolute distance from Gaia *(needs approval)* | ~60 min | Posterior on μ_LMC and the parallax offset | **Zero point** (offset, metallicity, method) |
| 7 | The budget | ~40 min | The bar chart; end-to-end label-free μ against 18.477 | Total, and the interactions |

**First-hour milestone:** steps 0–1. They are synthetic only and don't wait on any data
approval. They give the loop at the right period, the blob at the wrong one, and the
loop periodogram beside Lomb–Scargle.

## Conventions

- **Data:** the OGLE-III Catalog of Variable Stars, LMC and SMC (from memory:
  `ftp.astrouw.edu.pl/ogle/ogle3/OIII-CVS/`; confirm the paths and file sizes before
  downloading).
  - Classical Cepheids, LMC (Soszyński et al. 2008) and SMC (Soszyński et al. 2010):
    the full samples, a few thousand stars each.
  - **Type II and anomalous Cepheids** in the LMC (Soszyński et al. 2008, a separate
    catalog, a few hundred stars). They are what the classifier must keep out of the
    classical sample, so they belong in the unlabeled input.
  - RR Lyrae (Soszyński et al. 2009): a random subsample of about 3000. The full set is
    about 25,000 stars.
  - Eclipsing binaries: about 500, as a non-pulsating class in the input.
  - Each star has I-band photometry (hundreds of epochs) and V (tens), plus the catalog
    period, class, mode and mean magnitudes. The catalog values are the oracle.

  Raw files go in `data/` (git-ignored). Light curves are (HJD, mag, err).
- **The unlabeled input.** The label-free pipeline sees every star from every catalog
  above, mixed together, with no period and no class. The catalog columns are read only
  by the oracle and by the scoring code.
- **Period searches** run in frequency, over 0.02 to 5 d⁻¹, with a grid step of
  0.2/T (5× oversampling), where T is the time baseline. The 1-day alias of frequency f
  is |f ± 1| d⁻¹. Plot those lines on every recovered-vs-true figure.
- **The embedding** (in `loops.py`). For a trial period P:
  1. Fold the light curve to phase and take the mean in 48 phase bins.
  2. Embed bin b as (m_b, m_{b+16}, m_{b+32}), indices mod 48: the curve sampled a third
     of a cycle apart.
  3. Run ripser on the 48 points and score P by the most persistent H₁ bar, divided by
     the bin-mean noise σ_b = median(err)/√(N/48).

  At the right period the bin means trace the light curve and the embedding is a loop.
  At a wrong one they all sit near the mean plus noise, and the embedding is a blob.
  Empty bins, which occur near periods commensurate with a day, are filled by circular
  interpolation, and their count is recorded.
- **Light-curve shape:** fit an order-8 Fourier series at the period, align so the first
  harmonic has phase 0, divide by its amplitude, and evaluate on 100 phase points. Also
  keep R₂₁ = A₂/A₁, φ₂₁ = φ₂ − 2φ₁ and φ₃₁ = φ₃ − 3φ₁ (Simon & Lee 1981).
  **The Rice bias (found in step 0):** a harmonic's fitted amplitude, √(a² + b²), is
  biased high when its S/N is low, by 0.3–0.7σ for S/N < 5. So R₂₁ and R₃₁ are biased
  high for faint, low-amplitude stars. Use the (a_k, b_k) coefficients, which are
  unbiased, where possible.
- **Wesenheit:** W_I = I − R(V − I), with R ≈ 1.55 for the OGLE bands (Udalski et al.
  1999), and W_G = G − 1.90(BP − RP) for Gaia (Ripepi et al. 2019). The budget's μ is
  computed in W_G, because step 6's Milky Way calibrators have Gaia photometry. Steps
  4–5 are done in both systems.
- **Budget bookkeeping:** every entry is written to `results/budget.json` as
  {bias, uncertainty, step, how measured}, with uncertainties from 200 bootstrap
  resamples of the stars. Pivot period for the intercept: log P = 1.0 (P = 10 d).
- **Code:** short modules (`lightcurves.py`, `loops.py`, `shapes.py`, `geometry.py`,
  `budget.py`), checks in `checks/`, figures in `results/`. No `try/except`, no silent
  defaults. Seed every synthetic set and every PySR run, and save the halls of fame. Run
  in `HaloPipeline`. `ripser` and `pysr` are installed (step 0). Install `astroquery`
  in step 6.
- **References** are from memory. Check each by DOI before quoting a number from it.

## Natural Steps

Stop for sign-off after each step.

### 0. Environment and synthetic light curves *(done, 5dbe0d8)*
Install `ripser` and `pysr`. Write a generator for synthetic light curves (Fourier
Cepheid, RRab and RRc templates; a detached eclipsing binary with unequal eclipses; pure
noise) sampled with OGLE-like cadence: one point per clear night or so, seasonal gaps,
eight years, ±2.5 h timing scatter.
*Plots:* a gallery of each kind, raw and folded; the spectral window of the cadence.
*Checks:*
- **Fourier pulls.** Refit at the true period for 300 realizations per kind. Amplitude
  and phase pulls (S/N > 5) have mean ≈ 0 and width ≈ 1; χ²/dof = 1.00.
- **Planted PySR.** y = 2.5 log₁₀ x + 1 comes back as 1.001 + 2.499 log₁₀ x.
- **The window** peaks at 0.59 at 1 d⁻¹, so daily aliases will be strong.

### 1. The loop as a period finder (synthetic)
Scan the loop score over the frequency grid, and run Lomb–Scargle with one and three
harmonics on the same curves. Recovery study: 4 kinds × 5 noise levels × 20 stars, with
periods drawn within ±20% of each template, plus 100 pure-noise stars for false-alarm
thresholds.
*Plots:*
1. For one Cepheid: the folded curve, its 3D embedding and its persistence diagram, at
   the true period and at a wrong one.
2. The loop score and the Lomb–Scargle power vs frequency, for each kind.
3. Recovery fraction vs noise, by kind and method.

*Checks:*
- **The analytic loop.** A sinusoid of amplitude A embeds on a circle of radius
  √(3/2) A, and its Rips H₁ class dies at √3 × √(3/2) A = 2.121 A. Bin-centre sampling
  must match to float precision. With bin averaging, multiply by sinc(1/48).
- **Noise gives no loop.** The 99th-percentile peak over pure-noise stars is each
  method's 1% false-alarm threshold.
- **Where each method should fail.** For the eclipsing binary, one-term Lomb–Scargle
  should peak at P/2, because there are two dips per cycle. Does the loop score pick the
  true P? This is a hypothesis, not a known result.

*Budget:* the wrong-period rate for each method as a function of noise, and the Δμ a
wrong period causes once a star goes through the step-4 law with 3σ clipping. That
predicts the step-2 entry before any real data arrives.

*About 45 min.*

### 2. Real OGLE light curves
Download the catalogs (ask first). Run both period finders on every classical Cepheid,
and on about 500 stars from each other class.
*Plots:* recovered vs catalog period, log–log, with the 1:1, 1:2, 2:1 and 1-day alias
lines; a gallery of the stars where the two methods disagree.
*Checks:*
- **Agreement.** On fundamental-mode Cepheids both methods recover the catalog period
  for nearly all stars (> 98%).
- **Aliases are aliases.** Every failure that isn't a harmonic lies on a 1-day alias
  line, to within the frequency grid.
- **The prediction.** The real wrong-period rate is within the range step 1 predicted
  at the stars' measured noise levels. If it's worse, find the light-curve feature that
  the synthetic stars lacked.

*Budget — wrong periods:* Δμ from fitting the LMC Leavitt law with label-free periods
in place of catalog periods (classes still from the oracle), with the same clipping.

*About 50 min.*

### 3. PCA of light-curve shapes
Build the shape vector for every star in the unlabeled input, at its label-free period.
Run PCA as in notebook 11, then cluster. Classify **two ways**:
- **(a) Shape only:** log P, the top PCs, the I amplitude, and the V/I amplitude ratio.
  The ratio is ≈ 1.5–1.7 for pulsators, which are hottest near maximum, and ≈ 1 for most
  eclipsing binaries. No magnitudes, so no circularity with step 4, but expect some
  BL Her stars among the short-period fundamental-mode Cepheids, and some anomalous
  Cepheids among the RRab stars.
- **(b) Shape plus brightness:** add the mean Wesenheit magnitude. Each class has its
  own PL sequence, so the classes come out cleaner. But stars are then selected on the
  same magnitude step 4 fits, which trims the scatter and can bias the intercept.

Both versions go through steps 4–7, and each carries its own budget entries.
*Plots:* the scree plot; the top three modes as curves; PC1 vs PC2 colored by OGLE
class; PC scores and φ₂₁ vs log P for fundamental-mode Cepheids; the confusion matrix of
label-free classes against OGLE's.
*Checks:*
- **Modes without labels.** Fundamental and first-overtone stars separate in PC1–PC2,
  for Cepheids and for RR Lyrae. Look at the stars in the overlap.
- **The Hertzsprung progression.** The bump on fundamental-mode Cepheid light curves
  crosses maximum light near P ≈ 10 d, the 2:1 resonance between the fundamental and the
  second overtone (Simon & Schmidt 1976). A PC score must change sharply there, and φ₂₁
  must too.
- **Clusters as topology.** H₀ persistence on the standardized (log P, PC1, PC2)
  points. The number of long-lived H₀ bars should match the number of OGLE classes.
  H₀ persistence is single-linkage clustering, so each bar's death is the linking length
  at which two classes merge.

*Eclipsing-binary periods:* stars classified as eclipsing binaries get their period
doubled. Lomb–Scargle finds half the orbit (two eclipses per cycle), and step 2 showed
that a χ²-based doubling test breaks real pulsators. Report how many doubled periods
match the catalog.

*Budget — misclassification, two entries:* for (a) and (b) separately, Δμ from
selecting "fundamental-mode classical Cepheids" with the label-free classes instead of
OGLE's (periods from the oracle). For each, report how many first overtones, Type II
and anomalous Cepheids got in, and each one's share of the bias. For (b), also split
the bias into its two sources:
- **contamination:** recompute with (b)'s wrong-class stars removed;
- **selection:** recompute with OGLE's classes, but drop the true fundamental-mode
  stars that (b) rejected.

The two parts must add up to (b)'s total, within the bootstrap error.

*About 50 min.*

### 4. The Leavitt law by symbolic regression
The stars step 3 called fundamental-mode classical Cepheids in the LMC. PySR on
(log P, V − I) with target I, then on (log P, BP − RP) with target G. The LMC is far
enough away that every star is at nearly the same distance, so the scatter about the law
is its intrinsic width, plus reddening, plus the LMC's depth.
*Plots:* the PL diagram in I and in V; the hall of fame; the Wesenheit PL with the fitted
coefficient; first-overtone stars before and after fundamentalizing.
*Checks:*
- **The linear law.** PySR's simplest good formula is linear in log P. In I, the slope
  is near −2.9 (Soszyński et al. 2008).
- **The color term.** With color available, the best formula should include it, with a
  coefficient near −R ≈ −1.55 in OGLE bands and −1.90 in Gaia bands, and the scatter
  should drop from about 0.2 to about 0.08 mag. The color term blends reddening with the
  instability strip's intrinsic period–luminosity–color relation. Explain why both
  point the same way.
- **Overtones.** Double-mode F/1O Cepheids give the period ratio P₁/P₀ ≈ 0.72
  directly. Dividing each first-overtone period by it must put those stars on the
  fundamental-mode law.

*Budget — the law:* Δμ from using PySR's law (its form, slope and color coefficient)
in place of the literature linear Wesenheit law, propagated to the Milky Way calibrators'
mean color and period. A slope or color error matters only through the difference
between the two samples, so report that difference too.

*About 50 min.*

### 5. The shape of the Magellanic Clouds
Convert each Cepheid's Wesenheit residual about the step-4 law to a distance relative to
the mean, and place the stars in 3D with the projection of van der Marel & Cioni (2001).
Run PCA on the 3D positions, for the LMC and the SMC separately.
*Plots:* a sky map of the residuals, which should show a gradient across the LMC; 3D
point clouds of both Clouds; the PCA axes drawn on them.
*Checks:*
- **The LMC is a tilted disk.** Its smallest principal axis is the disk normal. The
  angle between that normal and the line of sight is the inclination, roughly 25°, and
  the line of nodes has a position angle of roughly 150° (Jacyszyn-Dobrzeniecka et al.
  2016; check the numbers).
- **The SMC is not.** Its largest axis points nearly along the line of sight, with a
  depth of over 10 kpc.
- **Errors.** The PL scatter of about 0.08 mag is a 4% distance error per star, about
  2 kpc. A flat, face-on mock disk with that error must give a tilt consistent with 0°.
- **A second population.** RR Lyrae are older than Cepheids. Repeat with the RR Lyrae
  Wesenheit relation: the RR Lyrae distribution should be thicker and rounder.

*Budget — geometry:* Δμ between the LMC center and the sample's mean, using the
PCA-fitted plane, compared with the same correction from the literature geometry. Their
difference is the label-free cost. The correction itself is reported too.

*About 45 min.*

### 6. An absolute distance from Gaia
Ask first: this pulls a Gaia DR3 query. Take Milky Way classical Cepheids from the Gaia
DR3 variability tables, with parallaxes and mean G, BP and RP. Cross-match the LMC sample
from steps 3–5 to Gaia, so both samples share one photometric system. Fit the Leavitt-law
zero point in **parallax space**: predict each star's parallax and compare it with the
measured one. Make the Gaia parallax offset a nuisance parameter. Use week 6's
Metropolis code.
*Plots:* the Milky Way PL with the LMC shifted onto it; the posterior on
(μ_LMC, parallax offset), with 18.477 ± 0.026 marked.
*Checks:*
- **Lutz–Kelker, by mock.** A mock Milky Way sample with 20% parallax errors. Inverting
  the parallaxes and fitting in magnitudes gives a biased zero point; the parallax-space
  fit doesn't. Show both.
- **The parallax offset** comes out at a few tens of μas, the size reported after the
  Lindegren et al. (2021) correction (Riess et al. 2021).

*Budget — zero point, three entries:*
- the parallax offset: μ with the offset free, minus μ with it fixed at the Lindegren
  value;
- metallicity: μ with and without a metallicity term γ Δ[Fe/H], with γ from Breuval et
  al. (2022) and Δ[Fe/H] ≈ −0.4 dex;
- method: μ from the magnitude-space fit minus μ from the parallax-space fit.

*About 60 min.*

### 7. The budget
Collect `budget.json`. Then run the pipeline **end to end** with every step label-free,
including periods, classes and the law, and compare its μ with the oracle μ and with
18.477. Do it twice, once with step 3's shape-only classes and once with shape plus
brightness, and show both budgets side by side.
*Plots:*
1. **The headline:** a horizontal bar chart, one bar per entry, bias with its
   uncertainty, in mag and in percent of distance, with the 1% geometric uncertainty as
   a band.
2. The end-to-end μ posterior over the oracle one and the geometric value.

*Checks:*
- **Additivity.** The end-to-end bias equals the sum of the one-at-a-time biases, to
  within their uncertainties. If not, two steps interact (for example, a wrong period
  that also causes a wrong class), and that interaction is its own entry.
- **The verdict.** Rank the entries. Is the largest one a label-free step or a
  calibration step? That answers the project's question.

*About 40 min.*

## Push Harder

- **The rest of the ladder.** The SH0ES and Pantheon+ release gives the Cepheid
  photometry in supernova host galaxies and the supernova magnitudes as one linear system
  (Riess et al. 2022). Put the step-6 LMC anchor into it, solve for H₀, and carry the
  budget through. How much of the H₀ error is the first rung?
- **Two loops: double-mode pulsators.** A signal with two incommensurate periods lives
  on a **torus**. Its embedding has two H₁ classes and one H₂ class. Find the double-mode
  Cepheids and RRd stars by their persistent homology, and compare with the OGLE
  double-mode catalog. Irregular sampling makes this hard, so start on synthetic curves.
- **The Blazhko effect.** Many RRab stars have slowly modulated amplitudes. Does the
  loop score at the main period see the modulation as a thickened loop?

## References (from memory, verify by DOI)

- Leavitt & Pickering 1912, Harvard College Observatory Circular 173.
- Perea & Harer 2015, Found. Comput. Math. 15, 799 (sliding windows and persistence).
- Soszyński et al. 2008, Acta Astron. 58, 163 (OGLE-III LMC classical Cepheids); 2008,
  58, 293 (LMC Type II and anomalous Cepheids); 2009, 59, 1 (LMC RR Lyrae); 2010, 60, 17
  (SMC Cepheids).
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
