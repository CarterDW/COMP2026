# How Good a Distance Without Labels? Results

Plan: [Variable_Stars_Plan.md](Variable_Stars_Plan.md). Every number below is printed
to a log in [results/](results/) by the step script named in its section. Everything
runs in the `HaloPipeline` conda env (Python 3.14.3, NumPy 2.4.3, astropy 7.2.0,
ripser 0.6.15, PySR 2.7.2).

*Status: in progress. Steps 0–1 are done; steps 2–7 have not started.*

## The question, and the answer

**How close to the LMC's 1% geometric distance, μ = 18.477 ± 0.026 mag (Pietrzyński et
al. 2019), does a Cepheid distance get when nobody labels anything, and which step
limits it?**

Three decisions normally made by hand are given to the notebook-11 tools: the period
(persistent homology), the class (PCA), and the form of the Leavitt law (symbolic
regression). Each step's cost is one entry in the budget below. An entry's bias is the
shift in μ when that step alone is done label-free and every other step uses the OGLE
catalog (the oracle). Its uncertainty is the bootstrap scatter of that shift.

**The answer:** *pending (step 7).* The prediction to test: the label-free steps cost
less than the zero-point calibration.

| Entry | Step | Bias (mag) | Uncertainty (mag) | % of distance |
|---|---|---|---|---|
| Wrong periods | 2 | — | — | — |
| Misclassification (a): shape only | 3 | — | — | — |
| Misclassification (b): shape + brightness | 3 | — | — | — |
| The law | 4 | — | — | — |
| Geometry | 5 | — | — | — |
| Zero point: parallax offset | 6 | — | — | — |
| Zero point: metallicity | 6 | — | — | — |
| Zero point: fitting method | 6 | — | — | — |
| Statistics | all | — | — | — |
| **End to end, (a) / (b)** | 7 | — | — | — |

Percent of distance is δd/d = 0.461 δμ. The geometric distance's ±0.026 mag is 1.2%.

## Setup

- **Data:** the OGLE-III Catalog of Variable Stars, downloaded 2026-11-20 from
  `www.astrouw.edu.pl/ogle/ogle3/OIII-CVS/` into `data/ogle/` (git-ignored, 1.1 GB
  unpacked). I-band light curves are (HJD − 2450000, I, σ_I):

  | Catalog | Stars | With I light curve | Classes |
  |---|---|---|---|
  | LMC classical Cepheids | 3375 | 3344 | 1849 F, 1238 1O, 61 F/1O, others multi-mode |
  | LMC Type II Cepheids | 203 | 203 | |
  | LMC anomalous Cepheids | 83 | 83 | 62 F, 21 1O |
  | SMC classical Cepheids | 4630 | 4630 | 2626 F, 1644 1O |
  | LMC RR Lyrae | 24906 | 24906 | 17693 ab, 4958 c, 986 d |
  | LMC eclipsing binaries | 26121 | 26121 | |

- **Synthetic stars** (steps 0–1, [lightcurves.py](lightcurves.py)):
  - Fourier templates with A_k = A₁ r^(k−1)/k and every φ_k = π/2, which give a fast
    rise and a slow decline:

    | Kind | P | A₁ | r | Harmonics |
    |---|---|---|---|---|
    | Cepheid | 5.37 d | 0.30 mag | 0.5 | 6 |
    | RRab | 0.573 d | 0.28 mag | 0.6 | 8 |
    | RRc | 0.318 d | 0.22 mag | 0.12 | 3 |
    | Sinusoid | 1.913 d | 0.20 mag | | 1 |

  - A detached eclipsing binary, P = 2.734 d, with Gaussian dips of 0.60 and 0.25 mag
    and width 0.035 in phase.
  - Pure noise.
  - **Cadence:** 270 observable nights a year for 8 years, a 25% chance of a point each
    night, and ±2.5 h timing scatter. That gives about 555 epochs over 7.7 years,
    roughly what OGLE-III has in I.
- **Period finder** ([loops.py](loops.py)): fold, take the mean in 48 phase bins, embed
  each bin as (m_b, m_{b+16}, m_{b+32}), and score by the most persistent H₁ bar in units
  of the bin noise. The frequency grid runs from 0.02 to 5 d⁻¹ with 5× oversampling
  (about 70,000 trial periods).

## Step by step

### 0. Synthetic light curves ([gallery](results/step0_gallery.png), [window](results/step0_window.png))
Script: [step0.py](step0.py), log `results/step0_log.txt`.
- **Fourier pulls.** Refit at the true period for 300 realizations per kind at
  σ = 0.02 mag. For harmonics with S/N > 5, amplitude and phase pulls have mean ≈ 0
  (largest |mean| 0.078, the Cepheid's amplitudes) and width 0.99–1.07. χ²/dof =
  1.002–1.003 for every kind.
- **The Rice bias.** A harmonic's amplitude √(a² + b²) is biased high when its S/N is low.
  Harmonics with S/N < 5 come out +0.30σ (Cepheid), +0.39σ (RRab) and +0.67σ (RRc) too
  large. This affects R₂₁ and R₃₁ of faint, low-amplitude stars in step 3.
- **Planted PySR.** y = 2.5 log₁₀ x + 1 with 0.01 noise came back as
  1.0010 + 2.4993 log₁₀ x, with a maximum error of 0.001 over the range. The planted
  form sits at complexity 6, where the loss drops by a factor of 2300 and then stops
  improving.
- **The spectral window** of the cadence peaks at 0.59 at 1 d⁻¹, 0.12 at 2 d⁻¹ and 0.10
  at 1 yr⁻¹, and stays ≤ 0.013 between 0.3 and 0.7 d⁻¹. The daily aliases will be strong.
  The timing scatter is what keeps the 1-day peak below 1.

### 1. The loop as a period finder ([loop](results/step1_loop.png), [periodograms](results/step1_periodograms.png), [recovery](results/step1_recovery.png), [budget preview](results/step1_budget.png))
Script: [step1.py](step1.py) (`compute`, then `plot`), log `results/step1_log.txt`. The
synthetic set is 4 kinds × 5 noise levels × 20 stars, with periods within ±20% of each
template and random epochs, plus 100 pure-noise stars. Each is scanned over about 70,000
trial frequencies by the loop score and by one- and three-term Lomb–Scargle.
[fold_explainer.png](results/fold_explainer.png) shows what folding does.

**The analytic loop holds.**
- A sinusoid sampled at the 48 bin centres has a single H₁ class that dies at
  0.4242641, against the predicted (3/√2) A = 0.4242641.
- With noise, the loop dies early by a nearly constant 3.3–3.5 σ_b at σ = 0.01–0.04
  (4.1 σ_b at σ = 0.005). A few of the 48 points get pushed inward and fill the hole
  sooner, so the shortfall scales with the bin noise, as it should.

**The loop can't tell P from 2P, 4P, 5P, ...** This is the main finding of the step.
Folding at kP traces the same loop k times: the embedding (m(φ), m(φ + k/3), m(φ + 2k/3))
is the same curve with its axes permuted. When k is a multiple of 3, all three
coordinates are equal and the loop collapses onto a line. The loop periodogram is a
forest of equal-height spikes at f₀/k (see the periodograms figure). At σ = 0.05, every
wrong loop answer for a pulsator was an exact subharmonic: f/f₀ = 1/2, 1/5, 1/7, 1/10,
never 1/3.

**The harmonic check.** Among f/k and kf (k ≤ 10), take the frequency whose folded curve
has the lowest χ² about its own 48 bin means:
- At kP each bin spans k/48 of the true cycle, so the bins smear the curve.
- At P/2, an eclipsing binary's unequal eclipses land on top of each other.

The first version always moved to the lowest χ². That broke correct Lomb–Scargle answers
by noise alone, with χ² improvements of only 1–24. The check now moves only when χ²
improves by more than 18.5, the 99th percentile of the improvement on pure-noise stars.
It's applied to all three methods.

**Recovery** (correct period, above the 1% false-alarm threshold, after the check; 20
stars per entry):

| σ (mag) | Cepheid: loop / LS1 / LS3 | RRab | RRc | Eclipsing binary |
|---|---|---|---|---|
| 0.05 | 1.00 / 1.00 / 1.00 | 0.95 / 1.00 / 1.00 | 0.95 / 1.00 / 0.95 | 0.25 / 1.00 / 1.00 |
| 0.2 | 0.55 / 1.00 / 1.00 | 0.55 / 1.00 / 1.00 | 0.50 / 1.00 / 0.60 | 0.00 / 0.80 / 0.85 |
| 0.5 | 0.00 / 0.95 / 0.90 | 0.00 / 1.00 / 0.90 | 0.00 / 0.95 / 0.50 | 0.00 / 0.00 / 0.10 |
| 1.0 | 0.00 / 0.35 / 0.05 | 0.00 / 0.30 / 0.05 | 0.00 / 0.10 / 0.00 | 0.00 / 0.00 / 0.00 |

The false-alarm thresholds (99th-percentile peak over noise stars) are 1.83 σ_b for the
loop, 0.052 for one-term Lomb–Scargle and 0.076 for three-term. Fewer than 0.1% of trial
periods had an empty phase bin.

- **Lomb–Scargle wins everywhere.** The loop works at low noise, once the harmonic
  check removes its subharmonics. It fails about 4× sooner in noise: at σ = 0.5 it finds
  nothing, while one-term Lomb–Scargle still finds 95–100% of the pulsators. The loop
  score uses 48 bin means and the single most persistent bar; Lomb–Scargle uses every
  point in a linear fit.
- **The eclipsing-binary hypothesis is rejected.** The plan asked whether the loop would
  find an eclipsing binary's true period where Lomb–Scargle finds half of it. Without the
  check, Lomb–Scargle did find P/2 for 42 of 47 detected binaries (one term). But the
  loop found the true period for only 5 of 100. Narrow eclipses make a lollipop, not a
  loop: most bins sit at the out-of-eclipse level, and the loop is two thin excursions.
  The harmonic check, not topology, is what fixes Lomb–Scargle's half periods (0 → 36
  of 100).

**Budget preview: wrong periods.** Real OGLE W_I = I − 1.55(V − I) for the 1806 LMC
fundamental-mode Cepheids with I and V give, with catalog periods,
W_I = 12.579 − 3.314 (log P − 1), with 0.077 mag scatter (1727 kept after 3σ clipping).
A fraction of the catalog periods was then replaced by wrong ones, either the raw loop's
failures (mostly subharmonics) or daily aliases f → f + 1/day, with 200 trials per
fraction:
- Up to 16% wrong (subharmonics) or 10% (aliases), the intercept moves by less than
  0.001 mag. A wrong period puts a star about 1–2 mag off the law, and clipping removes
  it.
- Beyond that, **clipping breaks down abruptly**: 18% subharmonics shift μ by
  0.06 ± 0.17 mag, and 25% by 0.87 mag. The outliers inflate the first-pass scatter so
  much that the clip never catches them.

So the wrong-period entry is either negligible or catastrophic, with nothing in between.
At the noise of real OGLE Cepheids, Lomb–Scargle with the harmonic check got 100 of 100
synthetic Cepheids right at σ ≤ 0.2. Step 2 measures the real rate.

### 2–7
*Not started.*

## Caveats and corrections

Things that went wrong, or came out differently than predicted. Each one is also noted
in the code where it applies.

1. **Step 0's pull check failed on its first run.** Amplitude pulls were +0.15 to +0.22
   for every multi-harmonic kind. The cause is the Rice bias on weak harmonics, not a
   fitting error. The check now tests harmonics with S/N > 5, and reports the weak ones
   separately.
2. **The synthetic templates are idealized.** Every harmonic has the same phase, so
   there is no Hertzsprung bump, no RRab hump before minimum, and no period dependence
   of the shape. They're fine for testing period finders. Step 3's shape results come
   from real stars only.
3. **The synthetic noise is ideal:** Gaussian, with known errors, no outliers and no
   blending. Real OGLE photometry has all three. Step 2 checks whether step 1's
   predicted wrong-period rate survives that.
4. **31 LMC classical Cepheids have no I-band light curve** (3375 in the catalog, 3344
   files). Step 2 checks whether they're all of one class.
5. **The step-1 runtime was underestimated.** One star takes 56 s on an idle machine.
   The 504-star scan took 42 min on 30 workers, with another session sharing the CPU.
6. **The harmonic check's first version did harm.** It always moved to the lowest folded
   χ², which changed correct Lomb–Scargle answers by noise alone, and Cepheid recoveries
   dropped from 69 to 44. It now moves only past a threshold set on pure-noise stars.
   The threshold comes from the Lomb–Scargle answers on those stars, because the loop
   scans kept only each noise star's peak height, not its frequency.
7. **The budget preview's cliff depends on the clipping algorithm.** An iterated 3σ clip
   starting from an unclipped least-squares fit breaks at 12–18% contamination. A robust
   starting point, such as a median-based fit, would move the cliff. Step 4 should use
   whichever fit the budget then adopts, and say so.
8. **The step-1 recovery study is small:** 20 stars per entry, so each fraction has a
   binomial error of up to ±0.11.

## Reproducing

```bash
conda activate HaloPipeline
cd 11_Finding_Structure
python step0.py                   # ~15 s
python step1.py compute           # ~45 min on 30 cores; cached to results/step1_scans.npz
python step1.py plot              # ~3 min (harmonic checks and the budget preview)
python fold_explainer.py
```

The OGLE data comes from the HTTPS mirror above. Each catalog directory needs `README`,
`ident.dat`, the class files (`cepF.dat`, `RRab.dat`, …) and `phot.tar.gz`, unpacked in
place.

## References

From memory, except where a DOI is given. Check each before quoting a number from it.

- Pietrzyński et al. 2019, Nature 567, 200: LMC distance from eclipsing binaries.
- Soszyński et al. 2008, Acta Astron. 58, 163: OGLE-III LMC classical Cepheids.
- Soszyński et al. 2008, Acta Astron. 58, 293: LMC Type II and anomalous Cepheids.
- Soszyński et al. 2009, Acta Astron. 59, 1: LMC RR Lyrae.
- Soszyński et al. 2010, Acta Astron. 60, 17: SMC Cepheids.
- Perea & Harer 2015, Found. Comput. Math. 15, 799: sliding windows and persistence.
- Simon & Lee 1981, ApJ 248, 291: Fourier decomposition of light curves.
