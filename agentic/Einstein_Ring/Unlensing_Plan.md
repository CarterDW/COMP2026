# What Does the Galaxy Behind an Einstein Ring Look Like?

## The Problem

A massive elliptical galaxy bends the light of a galaxy far behind it. If the two line
up, the background galaxy is smeared into arcs, or into a full **Einstein ring**. The
lens magnifies it, often 10–30×, so a strong lens is a natural telescope. To use it,
though, you have to undo it: recover the **source**, the background galaxy as it would
look with no lens in front.

That is an inverse problem, and it is ill-posed. Ray tracing gives a *linear* map from
source pixels to image pixels, y = A s + n, where A does the lensing and the PSF blur.
But many sources fit the same noisy ring, and the reconstruction depends on the prior
you assume. The standard method, the semilinear inversion (Warren & Dye 2003; Suyu et
al. 2006), uses a Gaussian smoothness prior. That gives one blurry best-fit source, and
real galaxies are not smooth Gaussian fields. They have spiral arms, clumps and dust
lanes.

Notebook 13's idea fixes this. Train a generative model on thousands of real galaxy
images, and it *is* a prior: it knows what galaxies look like. A score-based diffusion
model gives ∇ log p(s) at every noise level. Add the likelihood's gradient, run the
reverse diffusion, and out come **samples from the posterior**: many different sharp
sources, each of which re-lenses into the observed ring. Adam et al. (2022,
arXiv:2211.03812) did this. The spread across samples is the uncertainty.

There's a convenient match. The prior can be trained on **COSMOS** galaxies, which were
imaged by HST/ACS in F814W. The **SLACS** lenses (Bolton et al. 2008, arXiv:0805.1931)
were imaged with the same camera in the same filter, and Bolton et al. publish an SIE
lens model for each of them.

**The questions:**
1. On mock lenses where the true source is known, does the diffusion prior recover the
   source better than the standard Gaussian (Wiener / semilinear) inversion? And are
   its error bars honest?
2. What does the galaxy behind a real SLACS Einstein ring look like?

**Prediction:** the diffusion prior wins by a lot on structured sources at high S/N,
where a Gaussian prior blurs out real detail. At low S/N, where the data constrain
little, the win is small. On sources unlike its training set, for example SDSS Galaxy
Zoo galaxies instead of COSMOS ones, coverage gets worse. That is the price of a strong
prior.

**The known answer that keeps the method honest:** with a *Gaussian* prior the
posterior is exact linear algebra. Step 4 runs the diffusion sampler with the exact
Gaussian score in place of the learned one, and it must reproduce the exact posterior.
Any mismatch is the sampler's own error, separated from the prior's.

## Steps at a Glance

| Step | Content | Time | Plot / result to show |
|---|---|---|---|
| 0 | SIE ray tracer; lens real galaxies | ~40 min | A Galaxy Zoo galaxy and its lensed ring for 3 source positions; SIS magnification check |
| 1 | COSMOS training set (download starts in step 0) | ~30 min | Grid of 64 COSMOS stamps; histograms of size and flux |
| 2 | Linear operator A and the exact Gaussian posterior | ~40 min | Mock ring → Wiener source, posterior std map, residuals |
| 3 | Train the score-based prior (GPU) | ~60 min | Loss curve; generated galaxies next to real ones; P(k) and size distribution, generated vs real |
| 4 | Posterior sampler, checked against the exact Gaussian case | ~60 min | Sampler mean/std vs exact, pixel by pixel; then 8 diffusion posterior samples of a mock source |
| 5 | Mock benchmark: diffusion vs Wiener | ~45 min | MSE vs S/N for both; coverage (TARP); an out-of-distribution test on Galaxy Zoo sources |
| 6 | A real SLACS lens | ~90 min | HST image, lens-light-subtracted ring, 16 posterior sources, re-lensed residuals |
| 7 | Beauty renders | ~45 min | Hero still, and an MP4 of the reverse diffusion turning noise into the source while its re-lensed ring converges to the data |

**First-hour milestone:** step 0. A real galaxy bent into an Einstein ring, about 40
minutes in. The COSMOS download (~4 GB) runs in the background during it.

**Stop for sign-off after every step.**

## Setup

- New folder `agentic/Einstein_Ring/`. Short scripts, one per step (`step0.py`, …),
  shared code in `lens.py` (ray tracing, A), `prior.py` (score network), and
  `sample.py` (posterior sampler).
- `HaloPipeline` env. torch 2.14 with CUDA works there, on the RTX 4090. Install
  `galsim` for the COSMOS download and stamp access, and `astroquery` for MAST. You may
  install `lenstronomy` too, but only to cross-check the hand-written SIE (step 0). The
  method code does not depend on it.
- Units: angles in arcsec. Source plane is 64×64 at 0.03″/px (COSMOS's native scale),
  1.9″ across. Image plane is 100×100 at 0.05″/px (SLACS drizzle scale), 5″ across.
- RAM is tight while solar sims run (~3 GB free). Keep stamps as float32 64×64
  (56k stamps ≈ 0.9 GB) and memory-map them.

## Step 0: The SIE ray tracer

Write the singular isothermal ellipsoid deflection in closed form (Kormann, Schneider &
Bartelmann 1994; Keeton 2001), with Einstein radius θ_E, axis ratio q, position angle,
and an optional external shear. Ray-trace: β = θ − α(θ). Lensing an image means
evaluating the source at β for every image pixel (bilinear interpolation).

**Checks:**
- **q → 1 limit:** the SIE deflection equals the SIS one, α = θ_E θ̂.
- **Ring radius:** a small source on the optical axis lands on a ring at |θ| = θ_E.
- **Magnification:** for an SIS and a small source at offset β < θ_E, the total
  magnification is 2θ_E/β. Measure it as (lensed flux) / (source flux) on a fine grid.
- **Surface brightness is conserved:** the peak pixel value of the lensed image equals
  the source's peak (to interpolation error).
- Optional: agree with `lenstronomy`'s SIE deflection to 10⁻⁶ on a grid.

**Plot:** a Galaxy Zoo spiral from `notebooks/GalaxyZoo/`, and its image behind an SIE
with θ_E = 1.2″, q = 0.8, at three source offsets: arc, near-ring, full ring.

## Step 1: The COSMOS training set

Run `galsim_download_cosmos` (I < 23.5 sample, ~56,000 HST/ACS F814W galaxies) in the
background from the start of step 0. Cut each galaxy to a 64×64 stamp at 0.03″/px.
Keep galaxies whose half-light radius fits the stamp. Normalize each stamp's flux.
Hold out 10% for the benchmark in step 5.

**Check:** the stamps' half-light radius and flux distributions look like the catalog's
own columns. **Plot:** a grid of 64 stamps, plus those histograms.

## Step 2: The linear operator and the exact Gaussian posterior

Build A as a sparse matrix (10⁴ image pixels × 4096 source pixels): bilinear
interpolation weights from the ray tracing, then PSF convolution. Noise is Gaussian
with per-pixel σ_n.

Gaussian prior: s ~ N(0, C), with C stationary and its power spectrum measured from the
COSMOS stamps. Then the posterior is exact:

  Σ_post = (C⁻¹ + Aᵀ N⁻¹ A)⁻¹,  mean = Σ_post Aᵀ N⁻¹ y.

This is the Wiener filter, essentially the semilinear inversion with a power-spectrum
regularization. 4096×4096 is a small dense solve.

**Checks:** A applied to a source matches step 0's ray-traced image to machine
precision. With σ_n → 0 and a ring that covers the source well, the Wiener mean
approaches the true source. Re-lensed residuals have χ²/N ≈ 1.
**Plot:** mock ring, true source, Wiener mean, posterior std, residuals.

## Step 3: The score-based prior

Train a small U-Net score model on the COSMOS stamps with denoising score matching, in
the variance-exploding form of Song et al. (2021): learn ∇ log p_σ(s) for noise levels
σ from about 10⁻³ to the data scale. On the 4090 it should take 20–40 minutes.

**Checks:**
- **Generated vs real galaxies:** the image power spectrum, half-light radius,
  concentration and ellipticity distributions agree with held-out stamps.
- **Not memorizing:** each generated galaxy's nearest training stamp is visibly
  different from it.

**Plot:** loss curve; 32 generated next to 32 real; the statistics overlaid.

## Step 4: Posterior sampling, checked against the exact case

Run the reverse diffusion with the posterior score: the prior score plus the
likelihood's gradient. For noisy s_t, use the *convolved likelihood* of Adam et al.
(2022):

  ∇ log p(y | s_t) ≈ Aᵀ (N + σ_t² A Aᵀ)⁻¹ (y − A s_t),

which becomes exact as σ_t → 0. The matrix to invert is 10⁴×10⁴, so solve it with
conjugate gradients, or work in the source space.

**The known-answer check:** swap the learned score for the exact Gaussian one,
−(C + σ_t² I)⁻¹ s, and draw 500 samples. Their mean and per-pixel std must match step
2's exact posterior. Report the worst-pixel error in units of the posterior std. If
it's off, the approximation or the step size is to blame, not the prior.

**Plot:** sampler vs exact, mean and std; then the learned prior: 8 posterior samples
of a mock COSMOS source next to the truth.

## Step 5: Mock benchmark

Lens 200 held-out COSMOS galaxies at 4 S/N levels, with a realistic PSF and noise.
Reconstruct each with the Wiener filter and with the diffusion posterior (16 samples).

- **Accuracy:** MSE of the mean source vs the truth, for both methods, against S/N.
- **Honesty:** TARP coverage (Lemos et al. 2023, arXiv:2302.03026) for the diffusion
  posterior. The Wiener posterior is exactly calibrated only if the prior is right,
  and it isn't, so check it too.
- **Out of distribution:** repeat with Galaxy Zoo (SDSS) sources, which are lower
  resolution and a different population. How much does coverage degrade?

**Plot:** MSE vs S/N, two curves; the TARP curves; a gallery of truth / Wiener /
diffusion for 6 mocks.

## Step 6: A real Einstein ring

Pick one SLACS lens with bright, extended arcs. Candidates: SDSS J1627−0053, J1430+4105,
J0946+1006 (the "Jackpot", which has two rings at two redshifts; use the outer ring only
as a stretch).

1. Fetch the HST/ACS F814W drizzled image from MAST (`astroquery`).
2. Subtract the lens galaxy's light: fit an elliptical Sérsic profile with the arcs
   masked.
3. PSF: build it from stars in the field. Noise: from the weight map.
4. Lens model: fix the SIE (θ_E, q, PA) to Bolton et al. (2008). Then refine the
   center and θ_E by maximizing the Gaussian-prior evidence (Suyu et al. 2006), with
   the code from step 2.
5. Draw 64 posterior source samples.

**Checks:** each sample, re-lensed, leaves residuals with χ²/N ≈ 1 and no structure
along the arcs. The Wiener source and the diffusion mean agree on large scales.
**Plot:** HST cutout, lens-subtracted ring, 16 posterior sources, posterior mean and
std, re-lensed model, residuals.

## Step 7: Beauty renders

In `beauty/`, following the solar-system beauty renders:
- **Hero still:** the HST ring on the left, a grid of posterior sources on the right.
- **MP4:** the reverse diffusion. The source starts as noise and sharpens into a galaxy,
  while its re-lensed image converges to the observed ring beside it.
- **Mock gallery:** truth / Wiener / diffusion, for the site.

## Risks

- **Prior mismatch.** COSMOS galaxies at I < 23.5 sit at lower redshift than typical
  SLACS sources (z ≈ 0.5–1), and they are brighter. Expect the posterior to look
  "COSMOS-like". Step 5's out-of-distribution test measures how much that matters.
- **Lens model is fixed.** Errors in the SIE leak into the source. The full answer
  samples the lens parameters jointly. That's an extension, not a step of this plan.
- **Real-data plumbing** (lens light, PSF, masks) is the slowest part. Steps 0–5 stand
  on their own if step 6 stalls.

## References

- Adam, Coogan, Malkin, Legin, Perreault-Levasseur, Hezaveh & Bengio 2022,
  arXiv:2211.03812: score-based priors for lensed sources.
- Bolton et al. 2008, arXiv:0805.1931: SLACS V, the full ACS sample and SIE models.
- Kormann, Schneider & Bartelmann 1994; Keeton 2001: SIE deflection.
- Warren & Dye 2003; Suyu et al. 2006: semilinear inversion, Bayesian evidence.
- Song et al. 2021: score-based generative modeling with SDEs.
- Lemos et al. 2023, arXiv:2302.03026: TARP coverage test.
- GalSim COSMOS real-galaxy catalog (I < 23.5).
