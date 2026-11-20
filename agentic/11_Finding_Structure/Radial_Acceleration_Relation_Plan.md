# Is There a Law Behind Dark Matter? Symbolic Regression on Rotation Curves

## The Problem

Stars and gas in the outer parts of disk galaxies orbit too fast for the visible mass to
hold them. ΛCDM explains this with a dark-matter halo around every galaxy. MOND explains
it by changing the law of gravity below an acceleration of about 10⁻¹⁰ m/s².

McGaugh, Lelli & Schombert (2016) took 153 galaxies from the SPARC catalog and plotted the
observed acceleration, g_obs = V²/r, against the acceleration the visible matter alone
would produce, g_bar. Every point from every galaxy fell on one curve, the **radial
acceleration relation (RAR)**:

$$g_{\rm obs} = \frac{g_{\rm bar}}{1 - e^{-\sqrt{g_{\rm bar}/g_\dagger}}},
\qquad g_\dagger \approx 1.2\times10^{-10}\ {\rm m/s^2},$$

with a scatter of about 0.13 dex, which is mostly measurement error. At high accelerations
it is Newtonian, g_obs = g_bar. At low accelerations g_obs → √(g_bar g†), which is MOND's
deep regime and implies a baryonic Tully–Fisher relation M_b ∝ V⁴.

That formula is the strongest empirical argument behind MOND. In ΛCDM, the halo and the
disk are separate components, and nothing obvious forces the dark matter to know what the
baryons are doing at every radius. Whether ΛCDM reproduces the RAR, with the right g† and
the right small scatter, is argued about in the literature (Di Cintio & Lelli 2016;
Keller & Wadsley 2017; Ludlow et al. 2017; Navarro et al. 2017).

**The questions:**
- Given only (g_bar, g_obs) and their errors, does symbolic regression find McGaugh's
  formula, or a different one that fits equally well? (PySR)
- Is g† the same in every galaxy, or does each galaxy want its own? (Bayesian fits,
  reusing week 6's Metropolis sampler. Rodrigues et al. 2018 said there is no universal
  scale; Li et al. 2018 said there is.)
- How many numbers does it take to describe a rotation curve? (PCA)
- Do mock ΛCDM galaxies, built from standard scaling relations, obey the same law, and
  which ingredient sets the tightness? (Mocks + PySR)

**Connections to notebook 11.** PySR (Problem 2) gets a famous target on real data, with
a Pareto front that should show how many formulas the data can't tell apart. PCA
(Problem 1) runs on a table of galaxy properties and on rotation-curve shapes. Persistent
homology has no natural place here. It appears only as an optional extra (Push Harder).

**Connections to earlier weeks.** Week 6's Metropolis sampler and Fisher code are reused
for the per-galaxy fits (step 4). Week 4's gravity code gives an independent check on the
mock rotation curves (step 5).

## Steps at a Glance

| Step | Content | Time | Plot / result to show |
|---|---|---|---|
| 0 | Environment and SPARC download *(needs approval)* | ~20 min | Gallery of 12 rotation curves with gas, disk and bulge components |
| 1 | Build the RAR | ~40 min | g_obs vs g_bar for all points, with McGaugh's curve; residual histogram |
| 2 | PCA: how simple are galaxies? | ~45 min | Scree plots for the property table and for curve shapes; PC1 vs luminosity |
| 3 | Symbolic regression on the real RAR | ~50 min | Hall of fame; the formulas over the data; their asymptotes |
| 4 | Is g† universal? | ~60 min | Per-galaxy g† posteriors; their spread compared with the errors |
| 5 | ΛCDM mock galaxies | ~60 min | Mock rotation-curve gallery; the mock RAR over the real one |
| 6 | What makes the law? | ~50 min | Mock RAR scatter and g† as each ingredient is switched off; PySR on the mocks |

**First-hour milestone:** steps 0–1. That gives the real RAR from your own code, with
McGaugh's curve over it and the scatter measured. It's the central figure of the
project.

## Conventions

- **Data:** SPARC (Lelli, McGaugh & Schombert 2016, AJ 152, 157), from
  astroweb.cwru.edu/SPARC. Two files, names from memory, so confirm on download:
  - the galaxy table (`SPARC_Lelli2016c.mrt`): distance, inclination, 3.6 μm
    luminosity, disk scale length, HI mass, quality flag;
  - the mass models (`Rotmod_LTG.zip`): for each radius, V_obs, its error, and V_gas,
    V_disk and V_bul. The disk and bulge velocities are for Υ = 1 M☉/L☉.

  Keep the raw files in `data/` (git-ignored) and parse them in `sparc.py`. Parse with
  explicit column widths, and fail loudly on a malformed line.
- **Units:** r in kpc, V in km/s. g = V²/r converts to m/s² with
  (10³)²/(3.0857×10¹⁹). Do every acceleration in log₁₀ m/s².
- **Baryons:** g_bar = (V_gas|V_gas| + Υ_d V_disk² + Υ_b V_bul²)/r. V_gas can be
  negative in the center, where the gas distribution pulls outward, so keep the sign.
  Fiducial Υ_d = 0.5 and Υ_b = 0.7 at 3.6 μm, as in McGaugh et al. Gas includes
  helium already (factor 1.33).
- **Quality cuts,** as in McGaugh et al. (2016): drop quality flag 3, drop inclination
  < 30°, drop points with δV/V > 0.1 (check the paper for the exact cut). They report
  2693 points in 153 galaxies, which is step 1's first check.
- **Errors:** propagate δV_obs, distance and inclination into δ log g_obs. The 0.13 dex
  scatter is meaningful only against these errors.
- **Code:** short modules (`sparc.py`, `mocks.py`, `sr.py`), checks in `checks/`,
  figures in `results/`. No `try/except`, no silent defaults. Seed every mock and every
  PySR run, and save each hall of fame to disk, since a PySR run takes minutes. Run in
  `HaloPipeline`. Install `pysr` (first import downloads Julia).
- **References** are from memory. Check each by DOI before quoting a number from it.

## Natural Steps

Stop for sign-off after each step.

### 0. Environment and data
Install `pysr`, and start the Julia download first. Download SPARC (ask first).
*Plot:* 12 rotation curves across the luminosity range: V_obs with error bars, and V_gas,
√Υ_d V_disk, √Υ_b V_bul and their quadrature sum, V_bar.
*Checks:*
- Galaxy count matches the paper's 175.
- For each galaxy, the table's luminosity and scale length reproduce the shape of V_disk
  to first order. An exponential disk peaks at 2.2 R_d (Freeman 1970). Report the
  fraction of galaxies whose V_disk peak lies within 20% of 2.2 R_d.

*About 20 min.*

### 1. Build the RAR
Compute g_bar and g_obs for every point, apply the cuts, and plot.
*Plots:* a 2D histogram of log g_obs vs log g_bar, the 1:1 line, and McGaugh's formula;
the residuals about the formula, histogram and residuals vs g_bar.
*Checks:*
- **Reproduction.** 2693 points in 153 galaxies, a fitted g† near 1.2×10⁻¹⁰, scatter
  near 0.13 dex. If the counts differ, find which cut is responsible before going on.
- **The Newtonian limit.** Above g_bar ≈ 10⁻⁹ m/s², g_obs/g_bar → 1 within the errors.
- **Tully–Fisher, independently.** Using only the flat outer velocity V_f and the total
  baryonic mass M_b = Υ_d L + 1.33 M_HI (not the RAR), fit log M_b vs log V_f. The
  low-acceleration limit predicts slope 4 and normalization M_b = V_f⁴/(G g†).
- **Υ sensitivity.** Redo the fit at Υ_d = 0.3 and 0.7. The shift in g† shows how much
  of its error budget is the stellar mass-to-light ratio.

*About 40 min.*

### 2. PCA: how simple are galaxies?
Two PCAs, notebook 11 style (center, standardize, `eigh`):
- **(a) The property table:** log L, log R_d, log M_HI, log V_f, log surface brightness.
  Disney et al. (2008) found a sample like this to be dominated by one component.
- **(b) Rotation-curve shapes:** each curve as V/V_f on a fixed grid in r/R_d,
  interpolated, keeping only the range every curve covers.

*Plots:* both scree plots; the top three modes of (b) as curves; PC1 scores against
luminosity and surface brightness.
*Checks:*
- (a) The leading component carries most of the variance, and its loadings are close to
  the scaling relations (Tully–Fisher, size–luminosity).
- (b) PC1 separates rising curves (dwarfs, low surface brightness) from flat or declining
  ones (bright spirals). Its score correlates with surface brightness. This is the
  "universal rotation curve" (Persic, Salucci & Stel 1996).
- **The RAR in disguise.** If the RAR holds, g_bar(r) predicts each curve, so the PCA of
  the *residuals* V_obs − V_RAR should have no dominant component above the noise floor.

*About 45 min.*

### 3. Symbolic regression on the real RAR
PySR on x = log g_bar, y = log g_obs, weighted by the step-1 errors. Operators: the
notebook's set plus `sqrt` and `-`. Also run it in linear units, y = g_obs/g_bar against
x = g_bar/(10⁻¹⁰ m/s²), where McGaugh's form is simplest.
*Plots:* the hall of fame (loss vs complexity); the top three formulas over the data,
extended past the data range to show their asymptotes.
*Checks:*
- **Injection test first.** Generate fake data from McGaugh's formula at the real g_bar
  values, with the real errors, and confirm PySR finds it. If it can't find a planted
  formula, its answer on real data means nothing.
- **Asymptotes.** Every top formula must go to g_obs = g_bar at high g_bar. Check
  whether it goes to √(g_bar g†) at low g_bar. A formula that fits the data range but has
  the wrong limit is a fit, not a law.
- **Degeneracy.** MOND's standard and simple interpolating functions differ by a few
  hundredths of a dex in the transition. Are they both on the Pareto front at nearly the
  same loss? If so, the data fix the two limits and the transition scale, and not the
  shape in between. That would be a result.

*About 50 min.*

### 4. Is g† universal?
For each galaxy, fit g† with Υ_d, distance and inclination as nuisance parameters, with
Gaussian priors from the table (Υ_d: 0.5 ± 25%). Use week 6's Metropolis code.
*Plots:* per-galaxy g† posteriors as a forest plot, sorted by luminosity; the
distribution of best-fit g† against what the errors alone would produce.
*Checks:*
- **Mock first.** Fit 50 fake galaxies made with one universal g† and the real errors.
  The recovered spread must be consistent with no intrinsic scatter, χ²/dof ≈ 1.
- **The real spread.** Is χ²/dof of the 153 g† values about a common mean ≈ 1, or ≫ 1?
  Rodrigues et al. (2018) found ≫ 1; Li et al. (2018), with the nuisance parameters
  marginalized, found about 1. Find out which choice makes the difference: fixed Υ,
  fixed distance, or a fixed inclination.
- **Convergence:** Gelman–Rubin < 1.01 for every galaxy, as in week 6.

*About 60 min.*

### 5. ΛCDM mock galaxies
Build about 1000 mock galaxies from standard scaling relations:
- halo mass M₂₀₀ from a power-law mass function;
- stellar mass from a stellar-to-halo mass relation (Moster, Naab & White 2013), with
  0.15 dex scatter;
- gas mass from an observed M_HI–M* relation;
- disk scale length R_d ≈ 0.015 R₂₀₀ / 1.68 (Kravtsov 2013), with scatter;
- an NFW halo with concentration from Dutton & Macciò (2014), with scatter.

Rotation curves: a Freeman exponential disk (Bessel functions), a thick gas disk
approximated the same way, and NFW, sampled at SPARC-like radii (out to about 5 R_d)
with SPARC-like errors.
*Plots:* a gallery of mock curves next to real ones at matched luminosity; the mock RAR
over the real one; mock Tully–Fisher over real.
*Checks:*
- **Components.** The disk curve peaks at 2.2 R_d; NFW peaks at r = 2.163 r_s; the
  enclosed mass from V²r/G at R₂₀₀ equals M₂₀₀.
- **Against N-body.** Draw particles from one mock NFW halo plus disk, run week 4's
  gravity code for a few orbits, and check that circular velocities measured from the
  particles match the analytic curve.
- **Scaling relations are honest.** The mock stellar mass function and size–mass
  relation agree with the inputs. The mocks must reproduce the *inputs*, not the RAR,
  which must not have been put in.

*About 60 min.*

### 6. What makes the law?
Fit the mock RAR (g†, scatter), then switch off one ingredient at a time:
- scatter in concentration;
- scatter in disk size;
- scatter in the stellar-to-halo mass relation;
- the correlation between disk size and halo, replacing it with random sizes at fixed
  mass.

Then run PySR on the mocks.
*Plots:* a bar chart of mock RAR scatter for each variant against the real 0.13 dex; the
mock g† for each; PySR's mock formula next to the real one.
*Checks:*
- **Does the RAR emerge?** If the mocks give a tight relation with g† near 1.2×10⁻¹⁰,
  find which ingredient sets g†. Navarro et al. (2017) argue it comes from the
  characteristic acceleration of halos at the radii where disks live.
- **Does it emerge too easily?** If even random sizes give a tight relation, the RAR
  carries less information than it looks. If only one fine-tuned combination works,
  that supports the MOND argument.
- **PySR on mocks** must reach the same complexity–loss front as on the real data for
  the comparison to mean anything. Report the same asymptote check as in step 3.

*About 50 min.*

## Push Harder

- **Feedback cores.** Replace NFW with a feedback-modified profile (Di Cintio et al.
  2014, whose inner slope depends on M*/M_halo) and repeat step 6. This is the model Di
  Cintio & Lelli (2016) used.
- **The diversity problem.** At fixed V_max, real galaxies show a large spread in
  V(2 kpc), while ΛCDM mocks don't (Oman et al. 2015). Measure both from your data and
  mocks.
- **A topology aside.** Persistent homology (H₀) on the (log g_bar, log g_obs, log Σ)
  point cloud: does the population form one connected sequence, or do low surface
  brightness galaxies split off at some scale?

## References (from memory, verify by DOI)

- McGaugh, Lelli & Schombert 2016, PRL 117, 201101 (the RAR).
- Lelli, McGaugh & Schombert 2016, AJ 152, 157 (SPARC).
- Li, Lelli, McGaugh & Schombert 2018, A&A 615, A3 (per-galaxy fits).
- Rodrigues, Marra, del Popolo & Davari 2018, Nature Astronomy 2, 668 (no universal
  scale).
- Di Cintio & Lelli 2016, MNRAS 456, L127; Di Cintio et al. 2014, MNRAS 441, 2986.
- Keller & Wadsley 2017, ApJL 835, L17; Ludlow et al. 2017, PRL 118, 161103.
- Navarro et al. 2017, MNRAS 471, 1841.
- Disney et al. 2008, Nature 455, 1082.
- Persic, Salucci & Stel 1996, MNRAS 281, 27.
- Moster, Naab & White 2013, MNRAS 428, 3121; Dutton & Macciò 2014, MNRAS 441, 3359;
  Kravtsov 2013, ApJL 764, L31.
- Oman et al. 2015, MNRAS 452, 3650.
- Freeman 1970, ApJ 160, 811.
