# How the Un-Lensing Works, Step by Step

The goal: we see an Einstein ring and we want the galaxy behind the lens as it would look
with no lens in the way. We don't produce one best guess. We produce **many plausible
galaxies**, each of which, pushed back through the lens, reproduces the ring we observed.

There are three ingredients. Only one of them is learned.

| Ingredient | What it is | Learned or written down? | Code |
|---|---|---|---|
| Physics (likelihood) | How a source turns into a ring: lensing, blur, pixels, noise | **Written down**, exact | `lens.py` |
| Prior | What real galaxies look like | **Learned** from 29k HST galaxies | `prior.py` |
| Sampler | Combines the two with Bayes' theorem | Algorithm (reverse diffusion) | `sample.py` |

---

## 1. The physics: from source to ring (`lens.py`)

**Lens equation.** A light ray we see at sky position θ came from source position

    β = θ − α(θ),

where α is the deflection by the lens galaxy. For an SIE (singular isothermal ellipsoid)
α has a closed form (`alpha()`). Step 0 checked it eight ways, including ∇·α = 2κ.

**Surface brightness is conserved.** The ring's brightness at θ equals the source's
brightness at β(θ): I(θ) = S(β(θ)). Lensing moves and stretches light, but it never
makes a patch brighter. It makes it bigger, and that's where magnification comes from.

**Pixels make it a matrix.** Write the source as a vector s of 64×64 = 4096 pixel
values, and the observed image as a vector y of 100×100 = 10⁴ pixels. Each image pixel
traces back to a spot in the source and takes a weighted average (bilinear
interpolation) of the four nearest source pixels. Then the telescope blurs it (the PSF).
All of that is linear in s, so it's one fixed matrix A (`lens_matrix()`):

    y = A s + n,     n ~ Gaussian noise with standard deviation σ_n.

So the **likelihood** is p(y | s) ∝ exp(−|y − A s|² / 2σ_n²), and its gradient is exact:

    ∇_s log p(y | s) = Aᵀ (y − A s) / σ_n².

In words: lens the current guess, subtract it from the data, and map the mismatch back
onto the source pixels with Aᵀ. That says which source pixels to brighten or dim to
fit the ring better.

**Why physics alone isn't enough.** Inverting A is ill-posed. Noise is amplified, some
source pixels barely touch the image, and many different sources fit the ring equally
well. We need to say which sources are *plausible galaxies*. That's the prior.

---

## 2. The prior: learning what galaxies look like (`prior.py`, `step3_train.py`)

**Training data.** 32,581 HST/ACS galaxies from COSMOS, cut to 64×64 stamps (1.92″
across). 90% are used to train; 10% are held out and never seen.

**Training task: denoising.** Take a real galaxy x₀, add Gaussian noise of a random
strength σ, x_σ = x₀ + σ·noise, and train a network D(x_σ; σ) to predict the clean x₀.
The loss is |D(x_σ; σ) − x₀|², averaged over galaxies and noise levels from tiny
(0.002) to huge (20, pure static). The network is a small U-Net (3.2M parameters),
trained for 15 minutes on the GPU (`edm_loss()`).

**Why denoising teaches the distribution: Tweedie's formula.** The best possible
denoiser outputs the average clean galaxy consistent with the noisy image. That turns
out to be exactly

    ∇_x log p_σ(x) = (D(x; σ) − x) / σ²,

the **score**: the direction, in the 4096-dimensional image space, that makes an image
more galaxy-like at noise level σ. Learning to denoise at every σ is learning the
gradient of log p(galaxy) at every blur scale.

**Generating new galaxies (the generative part).** Start from pure noise at σ = 20 and
walk downhill in σ, nudging the image along the score at each step (`sample_prior()`,
40 steps). Large σ fixes the coarse layout: blob, size, orientation. Small σ adds the
fine detail: arms, clumps, noise texture. The result is a galaxy that is in no
training set. `step3_prior_check.png` shows these next to their nearest training stamp
(different), and compares power spectra and sizes with the real ones.

This is the same role the VAE decoder played in notebook 13 ("draw z ~ N(0, I),
decode"). It's a different machine for the same job: sampling from p(galaxy).

---

## 3. Bayes: combining prior and physics

We want the posterior p(s | y): sources that are galaxy-like **and** fit the ring.
Bayes' theorem in log-gradient form is just a sum:

    ∇ log p(s | y)  =  ∇ log p(s)      +  ∇ log p(y | s)
       posterior       prior (learned)     likelihood (physics)

(The normalization p(y) doesn't depend on s, so it drops out of the gradient.)

One subtlety. During sampling the image is noisy, x_σ = s + σ·noise, not a clean s.
Comparing a noisy guess to the data as if it were clean would overfit noise early on.
So we use the **convolved likelihood** (Adam et al. 2022), which accounts for the
extra σ:

    ∇ log p(y | x_σ) ≈ Aᵀ (σ_n² I + σ² A Aᵀ)⁻¹ (y − A x_σ).

At large σ the σ² term dominates and the data pull is weak: "you're still mostly
static, don't trust the fit yet." As σ → 0 it becomes the exact Aᵀ(y − A s)/σ_n².
We compute it exactly with one eigendecomposition of AᵀA (`Likelihood` class).

---

## 4. The sampler: reverse diffusion with both forces (`sample.py`)

Explicitly, for one posterior sample:

```
x  ← 20 × (random noise image)                    # pure static
for σ_i in 800 noise levels, geometric from 20 down to 0.003:
    d      = D(x; σ_i)                             # network: best clean guess
    score  = (d − x) / σ_i²                        # prior: "look more like a galaxy"
           + Aᵀ(σ_n² + σ_i² AAᵀ)⁻¹ (y − A x)       # physics: "lens into the observed ring"
    Δ      = σ_i² − σ_{i+1}²
    x      ← x + Δ · score + √Δ · (fresh noise)    # step down, with a little randomness
return D(x; σ_min)                                 # final clean-up
```

Picture a tug of war that changes as σ shrinks. Early on the prior decides the coarse
shape and the data pull is gentle. Late, the data pin down every feature the ring
constrains, and the prior fills in only what the ring can't see.

**Run it 16 times with different random seeds and you get 16 different galaxies.**
That set of samples *is* the posterior:
- **Where the samples agree,** the ring determines the galaxy.
- **Where they differ,** the data are silent and the prior is guessing.
- **Posterior mean** = average of samples. **Posterior std** = their pixel-by-pixel
  spread, which is the error bar.

It takes about 5 seconds for 8 samples on the GPU.

---

## 5. The mock test: hiding a galaxy we know (`step4_mock.py`)

1. Take a **held-out** COSMOS galaxy. The prior never saw it.
2. Lens it with an SIE (θ_E = 1.2″, q = 0.8), blur it (PSF FWHM 0.1″), pixelize it
   (0.05″), and add noise (σ_n = 0.03, with a source peak of 1). That's the
   "observed ring".
3. Hide the true galaxy. Give the sampler only the ring, A and σ_n.
4. Draw 16 posterior samples, then compare to the truth.

**The checks:**
- **Do the samples fit the data?** Re-lens each sample and compute χ²/N =
  |y − A s|² / (σ_n² N). It should be 1 ± 0.014 if the fit is down to the noise. The
  true galaxy itself gives 0.997.
- **Are the error bars honest?** If the posterior is calibrated, the truth lies within
  1 std in 68% of pixels and within 2 std in 95%.

## 6. Results so far (2026-12-04)

| Hidden galaxy | χ²/N of samples | Truth within 1σ / 2σ | RMS error, bright pixels |
|---|---|---|---|
| 1130 (disk with arm) | 1.010–1.036 | 41% / 70% | 0.053 |
| 2541 (clumpy) | 1.022–1.043 | 40% / 69% | 0.050 |

**What worked:** The samples fit the ring to the noise, so the residual maps are
featureless static. The clumps and the arm of the hidden galaxies come back in every
sample, at the right places.

**What didn't:** The error bars are too small. The posterior is **overconfident**.

**Tracking down the overconfidence** (`step2_gauss_check.py`, `step4_coverage.py`;
logs in `results/`). With 16 samples, a perfect posterior gives 0.67 / 0.93 within
1 / 2 std (Student-t, 15 degrees of freedom).

| Test | Truth within 1σ / 2σ | What it rules in or out |
|---|---|---|
| Sampler with an **exact Gaussian prior**, against the closed-form posterior | std 8% too small, mean off 0.3σ | The sampling algorithm itself is only slightly off when the score is exact |
| 800 → 3200 sampler steps (diffusion prior) | 0.40/0.69 → 0.38/0.68 | Not time-step discretization |
| Binning truth and samples to 0.24″ | 0.40 → 0.52 at 1σ | Pixel noise in the "true" stamp is a minor part |
| **20 random** held-out galaxies (not hand-picked) | 0.38 / 0.65 | Not my choice of unusual galaxies |
| **Truths drawn from the prior itself** (prior right by construction) | **0.40 / 0.67** | **The overconfidence is in the posterior sampling with the learned prior**, not a mismatch between the prior and real galaxies |

In Gaussian terms, 0.40 / 0.67 means the posterior std is about 2× too small. The
sampler is nearly exact with the exact Gaussian score, but not with the learned score.
So the suspects are the learned denoiser's errors at small σ (a bias shared by all
samples doesn't widen their spread) and the convolved-likelihood approximation, which
is exact only for a Gaussian prior. Possible fixes, not tried: a longer-trained prior,
Langevin corrector steps, or a sampler with an exact likelihood treatment. A
calibration test like TARP (Lemos et al. 2023) on many galaxies would track it.

---

**Does the learned prior beat the best Gaussian prior?** (`step5_prior_value.py`:
6 random held-out galaxies; rms error of the posterior mean on bright pixels)

| Noise σ_n | Peak S/N | Gaussian prior (exact) | Diffusion prior | Ratio |
|---|---|---|---|---|
| 0.03 | 33 | 0.025 | 0.024 | 0.95 |
| 0.10 | 10 | 0.036 | 0.034 | 0.95 |
| 0.30 | 3 | 0.050 | 0.048 | 0.96 |

For the *average* answer, the 15-minute learned prior is only about 5% better than a
Gaussian prior with the right covariance, at every noise level. That held even at
S/N 3, where I predicted a large gain. At S/N 33 both errors sit near 0.024, which is
the HST pixel noise in the "true" stamps themselves (median peak S/N 42), so neither
method can do better there. The learned prior's real difference is in the
*individual samples*: they look like galaxies, with clumps and arms, where Gaussian
samples would be the mean plus Gaussian static. Mean-squared error of the mean
doesn't measure that. A longer-trained prior (Adam et al. trained for far longer) and
a harder setup (a source half off the caustic) are the obvious next tests.

**Harder mock: incomplete data** (`step5_hard_mock.py`, `results/step5_hard_mock.png`).
The source is off-centre at (0.45″, 0.25″), data are used only in an annulus 0.7–1.9″,
and S/N is 10. The data then see only 17% of the source pixels. Over 6 random galaxies,
rms error of the posterior mean on bright pixels:

| | Gaussian prior | Diffusion prior | Ratio |
|---|---|---|---|
| Pixels the data see | 0.039 | 0.036 | 0.93 |
| Pixels the data don't see | 0.048 | 0.048 | 0.99 |

Even where the data are silent, the learned prior's *average* is no better. Both priors
fall back to "a typical galaxy profile" there. The figure shows the real difference.
Gaussian-prior samples are the mean plus mottled static, with ringing around the
constrained region. Diffusion-prior samples are each a smooth, plausible galaxy,
differing mainly in how far the unseen outskirts extend. So the learned prior buys
**realistic samples, not a more accurate mean**. It might buy more with a
longer-trained prior or with metrics that reward realism (morphology statistics,
clump counts), but this test doesn't show that.

## Where it sits among methods

- **Not simulation-based inference.** In SBI the likelihood is unknown and a network
  learns it, or the posterior, from simulations. Here the likelihood is exact and only
  the **prior** is learned. The standard name is *diffusion posterior sampling with a
  learned prior* (Adam et al. 2022, arXiv:2211.03812).
- **The SBI version** would train a conditional diffusion model on simulated
  (ring, source) pairs to learn p(source | ring) directly. It's faster per lens, but
  the physics is learned implicitly, and nothing forces its outputs to re-lens into
  the data.
- **Differentiable?** The source enters linearly, so its gradient is exact matrix
  algebra. The lens parameters (θ_E, q, PA) enter nonlinearly. Fitting them too would
  need gradients through the ray tracer, i.e. a torch version of `lens.py`. That's the
  natural next extension.
