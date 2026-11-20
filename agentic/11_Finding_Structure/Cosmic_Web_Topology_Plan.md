# Can the Shape of the Cosmic Web Weigh the Universe?

## The Problem

Week 6 measured the matter field with its power spectrum. For a Gaussian field that is
the whole story. Gravity makes the late-time field non-Gaussian, though, and the cosmic
web of clusters, filaments, walls and voids has structure that P(k) does not capture.
Topology is the most direct way to describe that structure:

- **β₀** counts the connected pieces of the region above a density threshold: clusters,
  or filaments once they join up.
- **β₁** counts its loops: rings of filaments around an underdense hole.
- **χ = β₀ − β₁**, the Euler characteristic (in 2D). Up to a sign this is the **genus**,
  the classic topology statistic of large-scale structure.

Persistent homology follows every piece and every loop as the threshold sweeps from
high to low, recording when each one is born and when it dies. That is notebook 11's
Problem 3, applied to a density field instead of a point cloud.

There is a clean theoretical result to build on. For a Gaussian field, the mean χ at
normalized threshold ν = δ/σ₀ is known exactly (Adler 1981; Bardeen et al. 1986):

$$\frac{\langle\chi\rangle}{A} = \frac{\lambda}{(2\pi)^{3/2}}\,\nu\,e^{-\nu^2/2},
\qquad \lambda = \frac{\sigma_1^2}{2\sigma_0^2}\ \text{(2D)},$$

where σ_j² = ∫ k^{2j} P(k) d²k/(2π)² are the spectral moments of the smoothed field.
This formula depends on the *shape* of P(k) through λ, but **not on its amplitude**. A
Gaussian universe's topology cannot tell σ₈ = 0.5 from σ₈ = 1. Any σ₈ information in
topology has to come from gravity's non-Gaussianity, and at leading order in
perturbation theory that correction grows linearly in σ₀ (Matsubara 1994, 2003).

**The questions:**
- How many independent numbers does topology really contain? (PCA)
- Can symbolic regression *rediscover* the Gaussian law above from simulated fields, and
  then *find* the gravitational correction that perturbation theory predicts? (PySR)
- Does topology add information on (Ω_m, σ₈) beyond the power spectrum? It should not
  for Gaussian fields, and it should for gravitationally evolved ones. (Fisher, reusing
  week 6)

**Connections to notebook 11.** Problem 1's PCA compresses whole Betti curves the way it
compressed `message.npy`. Problem 2's PySR, with the same `exp`/`inv` operator set,
gets a target with a known answer (step 4) and then one without (step 5). Problem 3's
Rips filtration comes back twice: on a density field (cubical complex), and on a point
cloud, where its H₀ turns out to be the friends-of-friends halo finder (step 6).

**Connections to week 6.** `cosmo.py` (Eisenstein–Hu P(k), σ_R), `growth.py` (D(z)),
`field.py`'s Gaussian and lognormal generation, and `inference.py`'s Fisher and Hartlap
machinery are reused. The Zel'dovich field, week 6's unfinished stretch goal, gets built
here (step 2).

## Steps at a Glance

| Step | Content | Time | Plot / result to show |
|---|---|---|---|
| 0 | Environment: gudhi, ripser, PySR (Julia download) | ~15 min | PySR recovers y = x² |
| 1 | Gaussian slices and their topology | ~45 min | Slice with excursion sets at ν = −1, 0, 1; persistence diagram; β₀, β₁, χ vs ν against the analytic χ |
| 2 | Gravity: lognormal and Zel'dovich fields | ~50 min | Same seed three ways; χ(ν_A) for each; skewness S₃ vs σ₀ |
| 3 | PCA of topology | ~45 min | Scree plots, Gaussian vs Zel'dovich; principal modes as curves; PC scores vs λ and σ₀ |
| 4 | Symbolic regression I: rediscover the Gaussian law | ~50 min | PySR hall of fame for χ(ν); λ(Ω_m, R) formula vs the integral |
| 5 | Symbolic regression II: the gravitational correction | ~50 min | Δχ/σ₀ collapsing onto one curve; PySR formula vs perturbation theory |
| 6 | Loops in the point cloud: H₀ is friends-of-friends | ~45 min | H₀ bar count = FoF group count; H₁ diagrams, clustered vs Poisson |
| 7 | Can topology weigh the universe? | ~60 min | (Ω_m, σ₈) Fisher ellipses from P(k), topology, and both; Gaussian vs Zel'dovich |

**First-hour milestone:** steps 0–1. That gives a picture of the excursion sets, a
persistence diagram, and measured Betti curves lying on (or off) the analytic Gaussian
curve, which is the first real check on the whole pipeline.

## Conventions

- **Box:** periodic, L = 500 Mpc/h, N_g = 256 per side, so the cell is 1.95 Mpc/h.
  `field.py` hard-codes L = 1000 and N_g = 128 as module globals, so write a small
  `fields.py` here that takes L and N_g as arguments and imports `cosmo.P_model` and
  `growth.growth` from week 6. Fiducial (Ω_m, σ₈) = (0.31, 0.81), and h, Ω_b, n_s fixed
  as in week 6.
- **Smoothing:** Gaussian, R from 5 to 20 Mpc/h, so at least 2.5 cells. Below that the
  grid itself changes the topology, and step 1 measures where.
- **Slices:** the 2D statistics come from slices of 3D boxes, spaced ≥ 4R apart so they
  are nearly independent. A slice of an isotropic 3D field is an isotropic 2D field
  with spectral moments σ₁²(slice) = (2/3)σ₁²(3D) and σ₂²(slice) = (8/15)σ₂²(3D), from
  averaging (1−μ²) and (1−μ²)² over directions. Compute λ from P(k) this way, not by
  differentiating the measured field.
- **Thresholds:** two parametrizations, stated on every plot.
  - ν = δ/σ₀, the "natural" threshold.
  - ν_A, the **area-fraction threshold**: the ν at which a Gaussian field would cover
    the same area fraction, f_A = ½ erfc(ν_A/√2). This is the standard choice in genus
    work (Gott et al. 1987) because it removes the one-point PDF.
- **Persistence:**
  - Fields use gudhi's `PeriodicCubicalComplex` on −δ, so the filtration adds the
    densest cells first: superlevel sets.
  - Point clouds use ripser, with a periodic distance matrix.
  - On a torus a large connected region can wrap around the box. Its wrapping loops
    are counted in β₁ but are not contractible holes. Track them separately; their
    appearance is **percolation**.
- **Code:** short modules (`fields.py`, `topo.py`, `sr.py`), checks in `checks/`,
  figures in `results/`. No `try/except`, no silent defaults. Seed every field. Run in
  the `HaloPipeline` env.
- **References** below are from memory. Check each one by DOI before quoting a formula
  from it, and especially before step 5's comparison.

## Natural Steps

Stop for sign-off after each step.

### 0. Environment
`pip install gudhi ripser persim pysr` into HaloPipeline. The first `import pysr`
downloads Julia, so start it first and let it run.
*Check:* a periodic cubical complex on a 2D field with a single bump gives one
infinite H₀ bar and two infinite H₁ bars (the torus). PySR returns x² for y = x² with
the notebook's settings.

*About 15 min.*

### 1. Gaussian slices and their topology
Generate a few 3D Gaussian boxes at the fiducial cosmology and z = 0, smooth at
R = 10 Mpc/h, and cut slices. For each slice compute the superlevel persistence
diagram, then β₀(ν), β₁(ν) and χ(ν) on a grid of 60 thresholds with |ν| < 3.
*Plots:*
1. A slice with its excursion-set contours at ν = −1, 0, +1. Above +1 you see
   isolated clusters, at 0 a connected network, and below −1 isolated holes.
2. Its persistence diagram, H₀ and H₁ on the same axes.
3. β₀, β₁ and χ vs ν, averaged over slices with error bars, with the analytic χ
   overlaid.

*Checks:*
- **The analytic χ.** The measured mean χ(ν) matches λν e^{−ν²/2}/(2π)^{3/2} times the
  slice area to within the slice-to-slice error, with λ from P(k) and no free
  parameter. Repeat at R = 2.5, 5 and 10 cells and report where the grid starts to
  bias it.
- **Peaks.** Every local maximum in the field gives birth to an H₀ class, so the total
  number of H₀ bars, short ones included, equals the number of local maxima. For a 2D
  Gaussian field the mean density of maxima is σ₂²/(8√3 π σ₁²) (Longuet-Higgins 1957;
  Bardeen et al. 1986, appendix). Check both the equality (exactly, slice by slice)
  and the formula (within the error).
- **Symmetry.** For a Gaussian field the excursion set above +ν and the complement of
  the one above −ν are statistically identical, so β₀(ν) = β₁(−ν) on average and χ is
  odd. The wrapping loops appear at ν ≈ 0, the 2D percolation threshold of a symmetric
  field.

*About 45 min.*

### 2. Gravity: lognormal and Zel'dovich fields
Make two non-Gaussian versions of each Gaussian box, from the **same seed**:
- **Lognormal**, as in week 6: ρ ∝ e^{δ_G}. Smooth δ_G first, then exponentiate. In
  that order the transform is local and monotonic.
- **Zel'dovich:** move particles from a uniform grid by the linear displacement,
  ψ_k = i**k** δ_k/k² times D(z), then deposit them by cloud-in-cell (numba for the
  deposit) and smooth. Scan D from 0.2 to 1 at fixed seed. That changes σ₀ from the
  near-Gaussian regime to the nonlinear one while holding the phases fixed.

*Plots:* the same slice as Gaussian, lognormal and Zel'dovich at z = 0; χ(ν) and
χ(ν_A) for all three; S₃ vs σ₀.
*Checks:*
- **Lognormal topology is Gaussian topology.** A strictly monotonic local transform
  maps excursion sets onto excursion sets. In ν_A, the lognormal Betti curves must
  equal the Gaussian ones **exactly, slice by slice**, not just on average. In ν they
  must differ visibly. This tests the ν_A bookkeeping, and it makes the main point of
  the step: one-point non-Gaussianity is invisible to topology.
- **Zel'dovich is not local,** so its χ(ν_A) must differ from the Gaussian one, by an
  amount that goes to zero as D → 0.
- **Zel'dovich P(k)** matches linear theory at k < 0.05 h/Mpc.
- **Skewness.** For top-hat smoothing, the Zel'dovich approximation predicts
  S₃ = ⟨δ³⟩/⟨δ²⟩² → 4 + γ at small σ₀, where γ = d ln σ²/d ln R (exact perturbation
  theory gives 34/7 + γ; Bernardeau 1994). Measure it with a top-hat filter at
  R = 15 Mpc/h and check the limit.

*About 50 min.*

### 3. PCA of topology
Build an ensemble. Take a Latin hypercube of 40 (Ω_m, σ₈) points, 4 boxes each,
Gaussian and Zel'dovich at z = 0, with Betti curves (β₀ and β₁ on 30 ν_A values each,
concatenated into a 60-vector) per box. Run PCA, notebook 11 style: center, then
`eigh` on the covariance. Do it once on the per-box curves and once on the
cosmology-averaged curves.
*Plots:* scree plots, Gaussian vs Zel'dovich; the top three principal modes as curves
vs ν_A; PC1 and PC2 scores against λ, σ₈ and σ₀.
*Checks:*
- **One number for Gaussian fields.** In ν_A, the Gaussian mean curves depend on
  cosmology only through λ, so the averaged-curve PCA has one dominant component
  (> 95% of the variance). Its score tracks λ monotonically and is uncorrelated with
  σ₈ at fixed Ω_m.
- **Gravity adds components.** The Zel'dovich PCA needs a second component, and its
  score correlates with σ₀. Count how many components beat the noise floor set by the
  per-box scatter. That count is the "number of topological numbers" in the field.
- **Sanity:** sklearn's PCA matches yours up to sign.

*About 45 min.*

### 4. Symbolic regression I: rediscover the Gaussian law
Two targets with known answers.
- **(a) The curve shape.** Fit the step-1 mean χ(ν)/(A λ) with PySR, using
  `binary_operators=["+", "*", "-"]` and `unary_operators=["exp", "square", "inv"]`.
  The right answer is ν e^{−ν²/2}/(2π)^{3/2} ≈ 0.0635 ν e^{−ν²/2}.
- **(b) The amplitude law.** Over a grid of (Ω_m, σ₈, R), fit λ. It is an integral
  with no closed form, so PySR has to find an approximation. A correct search must
  **leave σ₈ out**.
- **(c) A law with no textbook answer.** Fit β₁(ν)/(Aλ) for Gaussian fields alone.

*Plots:* the hall of fame (loss vs complexity) for (a) and (b), with the chosen formula
overlaid on the data.
*Checks:*
- (a) returns the ν e^{−ν²/2} form, with the prefactor within its error of 1/(2π)^{3/2}.
  Rerun with 20% of the slices to see where noise starts to choose a wrong formula
  (notebook 11 Problem 2's lesson, now on real measurements).
- (b) never uses σ₈ in the top formulas, and the best one matches the numerical λ to
  1% over the grid.
- (c) Combined with (a), β₀ = χ + β₁ must also fit the measured β₀. That is an
  independent test of the discovered β₁.

*About 50 min.*

### 5. Symbolic regression II: the gravitational correction
Using step 2's D scan, form Δχ(ν_A, σ₀) = χ_Zel − χ_Gauss for the same seeds. The
matched seeds cancel most of the cosmic variance. Give PySR both ν_A and σ₀ as inputs.
*Plots:* Δχ vs ν_A at several σ₀; the same curves divided by σ₀, which should collapse
at small σ₀; the PySR formula over the data.
*Checks:*
- **Scaling.** At small σ₀, Δχ is linear in σ₀. Fit the exponent first, without
  PySR, and it should be 1.
- **Form.** Perturbation theory gives the leading correction as e^{−ν²/2} times a
  low-order polynomial in ν whose coefficients are set by the skewness parameters
  (Matsubara 1994, 2003; look up the 2D, ν_A version before running this). Does PySR
  find that structure, and do its coefficients agree with the S-parameters measured
  directly in step 2?
- **Where it breaks.** Report the σ₀ at which the linear-in-σ₀ formula stops fitting.
  That is the edge of perturbation theory for topology.

*About 50 min.*

### 6. Loops in the point cloud: H₀ is friends-of-friends
Back to notebook 11's Rips complex, on points. Take a thin slab of the z = 0 Zel'dovich
particles and subsample to a few thousand, or use the step-1 field peaks above ν = 1.
Run ripser with periodic distances.
*Plots:* H₀ and H₁ persistence diagrams for the clustered points and for Poisson points
at the same density; the points with the five most persistent H₁ loops drawn on them.
*Checks:*
- **H₀ = FoF.** The number of H₀ bars still alive at scale ε equals the number of
  friends-of-friends groups with linking length ε, the standard halo finder (Davis et
  al. 1985). Compute FoF independently, with `cKDTree.query_pairs` plus
  connected components, and require **exact** agreement at every ε. H₀ persistence is
  single-linkage clustering, so this should hold to the integer.
- **Clustered vs Poisson.** The Poisson H₁ lifetimes form a narrow band near the
  diagonal. The Zel'dovich points have long-lived loops around voids, and their sizes
  match the voids visible in the slice.
- **A loop you planted** (notebook 11's ring, embedded in the slab with Poisson
  background) is the most persistent H₁ class.

*About 45 min.*

### 7. Can topology weigh the universe?
Use the PCA-compressed Betti curves (step 3's top components) as a data vector,
alongside the 3D P(k) from week 6's estimator. Take the covariance from 300 fiducial
boxes with the Hartlap factor, and derivatives from matched-seed boxes at
Ω_m ± δ and σ₈ ± δ.
*Plots:* (Ω_m, σ₈) Fisher ellipses for P(k) alone, topology alone, and combined; in two
panels, Gaussian and Zel'dovich.
*Checks:*
- **Gaussian control.** P(k) is a sufficient statistic for a Gaussian field. The
  topology-only ellipse is a degenerate band, because ∂/∂σ₈ is consistent with zero
  (step 3), and combining adds nothing beyond P(k) within the derivative noise.
- **Zel'dovich.** Topology now gets a σ₈ derivative, and the combined ellipse shrinks.
  Report by how much, and whether the gain comes from PC1 (λ) or from the
  gravity-driven PC2.
- **Derivative convergence.** The derivatives are stable when δ is halved and when
  the number of matched seeds is doubled.

*About 60 min.*

## Push Harder

- **Primordial non-Gaussianity.** Add local f_NL to the initial potential, as in the
  bispectrum plan, and repeat step 5 with f_NL as a third input. The genus asymmetry is
  how Planck's Minkowski-functional f_NL limits were made.
- **3D and voids.** Run the cubical persistence on full 256³ boxes for β₂, which counts
  voids. Check that β₀ − β₁ + β₂ matches the 3D Gaussian formula ∝ (1 − ν²)e^{−ν²/2}.
- **Real data** *(needs approval for a data pull).* An SDSS or BOSS galaxy slab through
  ripser, compared with the Zel'dovich mocks at matched density.

## References (from memory, verify by DOI before relying on them)

- Adler 1981, *The Geometry of Random Fields* (Wiley).
- Bardeen, Bond, Kaiser & Szalay 1986, ApJ 304, 15 (BBKS).
- Longuet-Higgins 1957, Phil. Trans. R. Soc. A 249, 321.
- Gott, Weinberg & Melott 1987, ApJ 319, 1 (the ν_A convention).
- Matsubara 1994, ApJ 434, L43; Matsubara 2003, ApJ 584, 1 (perturbative genus).
- Bernardeau 1994, A&A 291, 697 (S₃ with smoothing).
- Davis, Efstathiou, Frenk & White 1985, ApJ 292, 371 (friends-of-friends).
- Pranav et al. 2017, MNRAS 465, 4281 (persistent Betti numbers of the cosmic web).
