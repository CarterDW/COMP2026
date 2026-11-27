# Defects from Cosmological Phase Transitions, Final Arc: What Does a Phase Transition Leave Behind?

One of the three final seed projects. It builds on [Semester_Overview.md](Semester_Overview.md),
the finished [KT_Equilibrium_Plan.md](KT_Equilibrium_Plan.md) (phase 0) and
[Kibble_Zurek_Plan.md](Kibble_Zurek_Plan.md), whose steps 1–6 are reused here unchanged.
This file adds the frame, the signature figures, a conserved-dynamics step, and the
missing phases 4 (XY dynamics) and 5 (strings).

## The Question

When the early universe cooled through a symmetry-breaking transition, it left
topological defects behind. Whether those defects are harmless, observable or fatal
depends on what the transition left and what happened to it afterwards. Four things set
the outcome:

| Knob | Settings in this project | What it controls |
|---|---|---|
| **Symmetry** | Z₂ (Ising, real φ) vs U(1) (XY, complex φ) | The kind of defect: domain walls vs vortices, which are cosmic strings in 3D |
| **Cooling rate** | Quench time τ_Q from ~30 to 10⁴ sweeps | How many defects form (Kibble–Zurek) |
| **Dynamics afterwards** | Dissipative (Metropolis), conserved (Kawasaki), relativistic | How the network evolves: the growth law ℓ ∝ t^n |
| **Background** | Flat vs expanding (radiation, matter) | Whether the network scales with the horizon |

The project turns these knobs one at a time on one engine and records a **defect card**
for every model:
- the freeze-out exponent, ξ̂ ∝ τ_Q^a;
- the growth law, ℓ(t) ∝ t^n with its log corrections;
- the late-time defect density per horizon (or per ℓ²);
- the cosmological verdict.

The verdicts are concrete:
- Walls dominate the universe (the Zel'dovich problem).
- Global strings scale with a slowly growing log, which is the axion-string question.
- Ising walls under conserved dynamics coarsen more slowly still.

The punchline is a **defect atlas**: one panel per (symmetry, dynamics) pair at matched
coarsening length, and every model's ℓ(t) on one rescaled plot. It shows which knob sets
which part of the outcome. Symmetry picks the defect, dynamics picks the growth law, and
the cooling rate only sets the starting point.

**Plots are a deliverable.** The defects themselves are the pictures:
- domain walls in Ising quench movies;
- vortices on a phase field colored by hue, so each vortex is a point where all colors
  meet;
- string networks in 3D.

Each step names a signature figure, and every snapshot uses the same color conventions.

## Steps at a Glance

| Step | Content | Source | Time (hands-on) | Signature figure |
|---|---|---|---|---|
| 0 | Close the phase-0 error-bar question | new | ~30 min | Υ(T = 1.4, L = 16) with blocked vs replica errors |
| 1 | Ising checkerboard engine, plus the first quench movie | KZ step 1 | ~45–60 min | Onsager check; quench movie with domain walls drawn |
| 2 | Critical slowing down: z | KZ step 2 | ~45–60 min | τ_int vs L with the z fit; Binder-crossing collapse |
| 3 | Kibble–Zurek at the crossing | KZ step 3 | ~60 min | ξ(t)/ξ̂ vs t/t̂ collapsed for all τ_Q; snapshots at freeze-out for 4 τ_Q |
| 4 | Coarsening: non-conserved vs conserved | KZ step 4 + new | ~75 min | ℓ(t) with slopes 1/2 and 1/3; S(k) collapse; side-by-side movies |
| 5 | Slow quench into the ordered phase | KZ step 5 | ~45 min | ℓ_final vs τ_Q with the two-regime model |
| 6 | Relativistic walls in an expanding universe | KZ step 6 | ~60–75 min | Walls per horizon vs η; Ising t^(1/2) vs φ⁴ η on one plot; Zel'dovich table |
| 7 | XY Kibble–Zurek through T_KT | new (phase 4a) | ~60–75 min | n_v vs τ_Q: power-law fit vs log form; vortex snapshots at freeze-out |
| 8 | XY coarsening: vortex annihilation | new (phase 4b) | ~60 min | Hue-colored phase movie; n_v(t) ∝ ln t / t; pair-annihilation test |
| 9 | Relativistic global vortices in 2D | new (phase 5a) | ~45 min | Vortices per horizon vs η, next to the XY Metropolis result |
| 10 | Global strings in 3D (GPU) | new (phase 5b) | ~90 min | 3D render of the string network; scaling parameter ξ vs ln(m_r t) |
| 11 | Defect atlas, website and talk | new | ~3 h | Atlas grid; all growth laws on one plot; defect cards |

**First-hour milestone:** step 1 ends with an Ising quench movie. Random spins at
T = ∞ quench to 0.5 T_c with the domain walls drawn. It comes from the same engine the
Onsager checks validate, so the first thing shown is already a defect network.

**Total:** about 13–15 h hands-on, plus overnight compute for steps 3, 7 and 10. Steps
1–6 are a complete Z₂ project, and steps 7–10 extend it to U(1). Stop for sign-off after
every step.

## Conventions

The conventions of [Kibble_Zurek_Plan.md](Kibble_Zurek_Plan.md) hold: J = k_B = 1,
periodic L × L, time in sweeps, and one update rule for every dynamical measurement.
Additions:
- **One engine, swappable spin type.** `lattice.py` already has the XY checkerboard.
  Ising, Kawasaki and XY share the sweep structure and the replica batching (R, L, L).
- **GPU for the field codes only.** Steps 9–10 use torch on the RTX 4090. The Monte
  Carlo stays in numba. Check every torch kernel against a numpy version on a small grid
  first.
- **Figures:**
  - Ising snapshots use two flat colors with walls drawn in black.
  - XY snapshots color θ with a cyclic colormap (twilight or HSV), with vortices as white
    dots and antivortices as black.
  - 3D strings are rendered as tubes through plaquettes with nonzero winding.
  - Every movie is saved as MP4 and GIF for the site.
- **References:** check every DOI before it goes in a plan, as before.
- Run everything in the `HaloPipeline` env.

## Steps

### Step 0: The phase-0 loose end (~30 min)

At T = 1.4 and L = 16 the stiffness came out 3.8σ from zero, and two runs disagreed by
2.6σ. The replica-scatter error bars may be too small, which would happen if each
replica's time series is autocorrelated more than assumed or if the replicas share a
seed.

**Checks:**
- Blocking analysis of Υ in each replica: the error should plateau with block size. If
  it doesn't, the runs are too short.
- Distinct seeds: confirm that no two replicas give identical streams.
- Υ at T = 1.4 should fall towards zero as L grows (L = 16, 32, 64). A nonzero value at
  L = 16 is allowed; it is a finite-size effect.

**Result:** corrected error bars, and the phase-0 stiffness figure redone if they change.

### Steps 1–6: The Z₂ story

Follow [Kibble_Zurek_Plan.md](Kibble_Zurek_Plan.md), steps 1–6, with its checks
unchanged. This plan adds the signature figures and one new piece of physics in step 4.

**Step 1:** add the quench movie (the first-hour milestone) after the checks pass:
L = 512, random spins to 0.5 T_c, about 2000 sweeps, frames on a log time axis.

*Step 1 result (2026-11-27), `checks/kz_step1_engine.py`, 6/6 checks:*
- **The engine uses Glauber (heat-bath) acceptance, not Metropolis.** Checkerboard Metropolis
  passed every equilibrium check but had the wrong dynamics. It accepts every zero-cost flip, so
  all such spins on a sublattice flip together, deterministically, and wall kinks run ballistically.
  After a quench to 0.5 T_c its wall density fell as t^-0.8 instead of t^-1/2. Glauber on the
  checkerboard matches random-site Metropolis (slopes -0.44 to -0.51). Every dynamical step
  (2–6) uses Glauber; `check_coarsening_rule` guards it.
- **Exact references.** The 4 × 4 state histogram matches Boltzmann (65536 states, both rules). At L = 64,
  u matches Kaufman's exact finite-lattice energy within 2.4σ and |M| matches Yang. Onsager's
  infinite-lattice u is 4.5σ off at 1.05 T_c, where ξ ≈ L/6: a real finite-size shift of 5e-4.
- **Benchmark:** 100 M spin updates/s on 4 threads (L = 512, 30 replicas), so step 3 takes ~30 min.
- **Movie:** `checks/plots/kz_quench.{mp4,gif,png}`. Excess wall density falls with slope -0.52
  for t ≥ 50 (Allen–Cahn -1/2, measured properly in step 4).

*Step 2 result (2026-11-27), `checks/kz_step2_z.py`, 4/4 checks:*
- **z = 2.121 ± 0.031** for checkerboard Glauber (L = 16–128, χ² = 0.5 for 2 dof), within 2.1% of
  2.167. With L = 8 included it is 2.064 ± 0.015 (χ² = 5.2 for 3 dof): the small-L correction.
- **τ_int(M²) at T_c:** 13, 52, 223, 968 and 4514 sweeps for L = 8–128, every run at least 111 τ long.
  At 1.3 T_c it stays at 10–11 sweeps for every L.
- **Binder crossings** at T/T_c = 0.9993, 0.9987, 1.0003 with U = 0.613, 0.614, 0.610 (U* = 0.611).
  The collapse with ν = 1 has χ²/dof = 1.9 for L ≥ 16.
- **For step 3:** a = ν/(1 + zν) = 0.320 ± 0.003 from this z, against 0.316 from z = 2.167.

*Step 3 result (2026-11-27), `checks/kz_step3_kz.py`, 5/5 checks (L = 512, 30 replicas per ramp):*
- **a = 0.316 ± 0.019** from ξ₂ at the crossing for τ_Q = 100–3000 (ξ̂ = 4–14). Kibble–Zurek with
  z = 2.167 gives 0.316; step 2's z gives 0.320.
- **Collapse:** ξ₂/τ_Q^0.316 against t/τ_Q^0.684 cuts the spread between τ_Q = 100–10⁴ from 0.385 to
  0.051 (rms of log ξ). The excess energy Δu·τ_Q^0.316 collapses too, up to t ≈ t̂.
- **Where it fails:** τ_Q = 3 and 10 sit above the power law (+8.2σ, +3.5σ); τ_Q = 30 is already on
  it. τ_Q = 10⁴ at L = 128 (ξ̂ ≈ L/7.5) reads 41.9 ± 12.2, against 17.2 ± 2.0 at L = 512. That is
  upward and only +2.0σ (240 replicas): a marginal pass.
- **Hubble cooling** (T ∝ t^-1/2, t_c = 500) matches the τ_Q = 1000 ramp at T_c: 7.0 ± 0.5 vs 7.9 ± 0.6.
- **ξ₂ estimator change:** the plan's two-point formula sqrt(S(0)/S(k_min) − 1)/(2 sin(k_min/2)) is pure
  noise at L = 512 ≫ ξ: S(0) and S(k_min) differ by ~0.4% and each mode fluctuates by 100%. ξ₂ comes from an
  Ornstein–Zernike fit to 1/S(k) over 0 < k ≤ 1/ξ instead, the same second-moment length. Checked: 6.05 at
  1.1 T_c, L = 256, against ~6.2 exact.
- **Signature figure:** `checks/plots/kz_step3_kz.png`. Snapshots at t̂ for τ_Q = 30–30000, windows 16 ξ̂
  wide, block-averaged to one 43 × 43 grid; they look alike. Without the block average, thermal noise
  near T_c (the slow ramps are still at 0.96 T_c at t̂) hides the likeness.

*Step 4 result (2026-11-27). Coarsening, `checks/kz_step4_coarsening.py` (4/4), and conserved dynamics,
`checks/kz_step4_kawasaki.py` (4/4):*
- **Mechanism:** single droplets (R₀ = 20, 40, 80) at 0.5 T_c shrink with a linear area loss and vanish at
  t ∝ R₀^2.10.
- **Growth (Glauber, 0.5 T_c, L = 512):** ℓ = 2π/⟨k⟩ and 1/Δu give t^0.457 and t^0.465 from t = 10 until
  ℓ = L/8 (t ≈ 100). That is within 0.05 of 1/2, but low. Neither an offset fit (ℓ₀ ≈ 0) nor subtracting the
  thermal S(k) background changes it. This ℓ is 2–3 domain widths, so it reaches L/3 by t = 1000, and the
  first fit window (30–1000) gave 0.43.
- **Scaling:** S/ℓ² vs kℓ collapses for t = 100–1000 (rms 0.043). Porod tail slope −3.17.
- **T = 0 (zero-temperature Glauber, ΔE = 0 flips with probability 1/2, L = 64, 1000 runs):** 62.9% reach
  the ground state and 37.1 ± 1.5% freeze into stripes (348 with two walls, 23 with four). Spirin et al. ~1/3.
- **Kawasaki engine:** `lattice.kawasaki_sweep`, 16 classes of non-touching bonds, Glauber acceptance,
  68 M bond attempts/s. M conserved exactly. The 4 × 4 histogram over the 12870 M = 0 states matches
  Boltzmann (p = 0.10, 0.07); it needs ~300 sweeps to mix at T = 2, and 100 failed. Fixed-M vs canonical u
  at 1.5 T_c differs by +0.0057 (L = 32) and +0.0018 (L = 64), shrinking like 1/N.
- **Lifshitz–Slyozov (Kawasaki, 0.7 T_c, L = 256, 10⁵ sweeps):** the local exponent reaches 0.27 at
  ℓ = 28 and is linear in 1/ℓ. Huse's extrapolation gives **0.318** at 1/ℓ → 0 (1/3). At 0.5 T_c the
  approach is slower still.
- **Signature:** `checks/plots/kz_step4_sidebyside.{mp4,gif,png}` (same start, same sweeps, 0.7 T_c) and
  `checks/plots/kz_step4_kawasaki.png` (both growth laws, and the Huse plot).

*Step 5 result (2026-11-27), `checks/kz_step5_slow.py`, 5/5 checks (ramp 1.5 → 0.5 T_c, L = 1024):*
- **What survives:** the wall density at the end of the ramp falls as τ_Q^-0.453 over τ_Q = 10–300, and as
  τ_Q^-0.472 for τ_Q ≥ 300 (0.482 for τ_Q ≥ 1000). That is between KZ's 0.316 and the 1/2 of coarsening,
  and approaching 1/2 as Biroli, Cugliandolo & Sicilia (2010) predict (defect number ∝ τ_Q^-d/z_d at
  t ~ τ_Q; scaling form R = ξ_eq(T(t)) f(t/τ_eq(T(t))), checked from arXiv:1001.0693v1).
- **Two-regime model, no new parameters:** KZ density at t̂ (B = 1.22 from step 3), then Allen–Cahn at
  0.5 T_c (C = 0.87 from step 4). It predicts the surviving density to 0.79–1.11 of the measured value
  for τ_Q = 10–10⁴, best for slow ramps.
- **Finite size:** Δu_end agrees between L = 512 and 1024 (0.0562 vs 0.0565), although ℓ_end > L/8 there.
- **The cosmology lesson:** naive KZ overcounts the surviving walls by 1.3× at τ_Q = 10, rising to 3.6× at
  τ_Q = 10⁴, and the error grows with slower cooling.
- **Estimator note:** ℓ = 2π/⟨k⟩ doesn't show the KZ collapse near T_c, because the critical S(k) tail
  dominates ⟨k⟩. The wall spacing 1/Δu does (figure, left).

*Step 6 result (2026-11-27), `checks/kz_step6_walls.py`, 3/4 checks:*
- **α for 2D:** β = 0 with α = N = 2. Oliveira, Martins & Avelino (2005, hep-ph/0410356) use α = 3 in 3D for
  wall momentum conservation and report α = 2 and 4 make no significant difference. Here α = 1, 2 and 3 give
  A·η = 1.29, 1.27 and 1.33 at η = 300 (radiation era). The PRS paper itself couldn't be fetched.
- **Static kink:** doesn't move, and its energy per length is σ − 0.5%.
- **Flat space:** energy is second order (ratio 3.89). A kink boosted to u = 0.6 moves at 0.577 with γ = 1.273
  at the production width (2.5 dx, contracted to 2 dx), and 0.599 with γ = 1.251 at 10 dx: lattice
  dispersion, so production walls run about 4% slow.
- **Scaling: FAIL.** A ∝ η^-0.872 (radiation) and η^-0.895 (matter) over η = 300–1000 at 8192², against
  0.996 and 0.992 for Garagounis & Hindmarsh (2D, white-noise starts).
  - Earlier windows: 0.76 (2048², η = 64–512, inside the transient) and 0.85 / 0.88 (4096², box-limited).
  - With ξ̂-correlated starts (step 3's ξ̂ = 7.9 Ising spacings, taken as 7.9 wall widths), A·η rises until
    η ~ 300 and then sits at 1.2–1.35.
  - A free-offset fit gives b ≈ 0.88 with no offset, but a straight line with an offset fits equally well
    (1% residuals). Local slopes wander between 0.83 and 0.98.
  - Not settled with one realization and a factor 3 in η. Possible next step, not done: several seeds and a
    longer range.
- **Zel'dovich** (A = 0.64 from the 2D radiation run; order of magnitude): σ^1/3 = 1 TeV walls dominate at
  t ~ 5e3 s (T ~ 17 keV, just after nucleosynthesis); 1 GeV at ~5e12 s (around recombination); 1 MeV at ~5e21 s,
  after the present age. The last two are past matter–radiation equality, so the radiation-era formula is
  only indicative there.
- **Signature figure:** `checks/plots/kz_step6_walls.png`. Frames with the horizon circle, the spacing growing
  ∝ η against Ising's t^1/2, and the table.

*Step 7 result (2026-11-27), `checks/kz_step7_xy.py`, 3/4 checks:*
- **Form confirmed against Jelić & Cugliandolo (arXiv:1012.0417).** The paper counts the remnant vortex
  density at the end of the ramp, not at the crossing. It predicts n_v ≈ τ_Q⁻¹ + [λτ_Q / ln(τ_Q/t₀)]⁻¹, so
  ln(τ_Q)/τ_Q for long ramps, "easily confused with an effective power law" (τ_Q^-0.72 in their data).
  The freeze-out length itself goes as ξ̂² ∝ τ_Q/(ln τ_Q)³. Ramp T = T_KT(1 − t/τ_Q) from 1.5 to 0.3, with
  uniform-proposal Metropolis as in the paper, L = 256, 16 replicas, τ_Q = 30–10⁴ in half decades.
- **Remnant density:** 1.1e-2 (τ_Q = 30) down to 1.6e-4 (10⁴). Free and total counts agree at T = 0.3.
- **Power law vs log form: FAIL as written.**
  - The power-law exponent drifts across one-decade windows, 0.70 → 0.79 (3.3σ), toward the log form's
    steeper effective slope. One power law over everything fits τ_Q^-0.71 (χ²/dof = 2.8, residuals curved).
  - But the plain log form A ln(τ_Q/τ₀)/τ_Q does not fit the whole range (χ²/dof = 14): short ramps need the
    paper's extra τ_Q⁻¹ term.
  - For τ_Q ≥ 178 the log form fits (χ²/dof 0.54) and beats a power law (2.50), as the paper finds for long
    ramps.
- **z = 2.02:** τ_int(M²) at T = 0.6 is 61, 231 and 999 sweeps for L = 16, 32, 64.
- **Finite size:** τ_Q = 10⁴ at L = 128 agrees with L = 256 (+0.8σ).

*Step 8 result (2026-11-27), `checks/kz_step8_xy_coarsening.py`, 4/4 checks (XY Metropolis, step size tuned
at T = 0.3 then frozen):*
- **One pair:** two oppositely oriented pairs (zero dipole, so no seam vortices) annihilate in 381, 1668, 8185 and
  49908 sweeps for R₀ = 10, 20, 40, 80. R₀² ln(R₀/a) fits with χ²/dof = 2.0 (a = 0.89), against 5.6 for pure R₀².
  A free power law gives R₀^2.34.
- **After a quench to T = 0.3 (L = 256, 16 replicas):** n_v follows A ln(t/t₀)/t from t = 100 to 10⁴
  (χ²/dof = 0.4). Pure 1/t gives 61, its residuals trend with log t (r = +0.81), and a free power law gives t^-0.84.
- **Total charge:** zero in all 864 frames × replicas.
- **Structure factor:** S/ℓ² vs kℓ collapses for t = 100–3000 (rms 0.083). Note: ℓ = 2π/⟨k⟩ grows as
  (t/ln t)^0.43, short of the predicted 1/2 (t^0.36 as a pure power law); not pursued.
- **Movie:** `checks/plots/kz_step8_movie.{mp4,gif}`.

*Step 9 result (2026-11-27), `checks/kz_step9_vortices.py`, 4/4 checks:*
- **Setup:** complex φ⁴ in 2D on the GPU (float64), β = 0 with α = 1 (point defects; also the physical value),
  λ = 0.25, 4096² to η = 2048.
- **Checks:** the torch kernel matches numpy to 2e-15. A static vortex (radial profile from solve_bvp) stays put,
  and its energy within R grows as π v² ln R (−0.3%). Flat-space energy is second order (ratio 3.94). A first
  version sampled energies at different times for the two dt and read 7.2.
- **Vortices per horizon area** n_v η² climb slowly: about 1 → 2.5 over η = 100–1000 in the radiation era, a
  slope of 0.58 per ln η, and faster in flat space. The XY Metropolis vortices of step 8 have n_v·t rising only
  as ln t. Same symmetry, different dynamics, different late-time counts.
- **Figure:** `checks/plots/kz_step9_vortices.png`.

*Step 10 result (2026-11-27), `checks/kz_step10_strings.py`, 4/4 checks (run before step 9's figure was final):*
- **Setup:** global strings, complex φ⁴ in 3D on the GPU (torch, float32 for production), radiation era, β = 0 with
  α = 2. That is the PRS rule for strings, also the physical value, and exactly Gorghetto, Hardy & Villadoro's
  "fat string" system (arXiv:1806.04677, Sec. 2). λ = 0.5, so the comoving m_r = 1 per grid spacing; 512³ to η = 256.
- **Checks:** the torch kernel matches numpy to 1.6e-15 on 32³. A straight static string stays put, and its energy
  per length grows as π v² ln R (−0.7%). A planted ring pierces exactly (4/π)·2πR plaquettes (R = 20, 40), and
  network length = (2/3) × pierced count (isotropic average), calibrated once.
- **ξ = string length per Hubble volume = ℓ_c η²/(4V_c)** with log = ln(m_r η) = ln(m_r/H): it climbs 0.31 → 0.73
  over log = 3–5.55. Fit over log ≥ 4: ξ = 0.18 log − 0.26. Gorghetto et al. find a slope of 0.22 for fat strings
  (0.20–0.24 in the 2020 update), with scaling from log ≈ 4–4.5. So the slope is close, over a short window.
  Our ξ is lower than theirs (they start near the attractor), and by η = 256 the box holds only ~8 Hubble volumes.
- **Figure:** `checks/plots/kz_step10_strings.png` (the network at η = 64, 128, 256 with the horizon sphere; ξ vs log).

*Step 11 result (2026-11-27), `checks/kz_step11_atlas.py`. The project is complete.*
- **Atlas** (`checks/plots/kz_step11_atlas.png`, cells in `checks/plots/atlas_cells/`): 2 symmetries × 4 dynamics.
  - Each cell is a window 8 of its own typical spacings wide (walls: area per wall length; vortices: 1/√n_v),
    resampled to one grid, so the cells are compared at matched coarsening length.
  - Lattice Z₂ snapshots are fresh (512² at 0.7 T_c, majority-filtered); the others are saved frames from steps 6, 8, 9.
  - Each cell carries its defect card. U(1) Kawasaki is marked not applicable.
- **Growth laws** (`checks/plots/kz_step11_growth.png`): every model's spacing against time, rescaled to meet where
  it first triples, with t^½, t^⅓, (t/ln t)^½ and η drawn through the same point.
- **Website:** the defects page is now the clickable atlas plus three story pages, each cell linking to its model:
  - `kibble-zurek.html`: KT warm-up, z, the collapse, slow cooling, vortex KZ;
  - `dynamics.html`: Ising quench, flips vs swaps, vortex annihilation;
  - `cosmology.html`: walls, relativistic vortices, strings.
- **Talk:** `Defects_Talk_Outline.md` (10 slides on the five beats, with figures and caveats).

**Step 3, signature figure:** a row of four snapshots at the freeze-out time t̂ for
τ_Q = 30, 300, 3000 and 30000, each rescaled by ξ̂. They should look statistically
identical; that is the Kibble–Zurek collapse in a picture. Below the row, the ξ(t)/ξ̂ vs
t/t̂ collapse from the KZ plan.

**Step 4, new: conserved dynamics.** Metropolis lets the magnetization change. Kawasaki
dynamics swaps neighbouring opposite spins, so the magnetization is conserved. That is
the analog of a conserved order parameter, like a binary alloy separating. Walls can
then only move by transporting material, and coarsening slows from t^(1/2)
(Allen–Cahn) to t^(1/3) (Lifshitz–Slyozov).
- **Engine:** Kawasaki moves on a checkerboard of bonds, so that no two moves in one
  sub-sweep share a site.
- **Checks:**
  - Magnetization is conserved exactly in every sweep.
  - Equilibrium ⟨u⟩ at fixed M = 0 matches a long Metropolis run in the canonical
    ensemble at L = 32, within the expected finite-size difference.
  - ℓ(t) ∝ t^(1/3) at late times, with the slow approach to the asymptote seen by
    Huse (1986). Fit the effective exponent against 1/ℓ, as he does.
- **Signature figure:** Metropolis and Kawasaki quench movies side by side at the same
  sweep counts, and both ℓ(t) curves on one log-log plot with slopes 1/2 and 1/3.

**Step 6, signature figure:** the walls of the expanding φ⁴ field, with the horizon size
drawn as a circle in each frame. The circle grows with the walls, which is scaling in a
picture. Then the Zel'dovich table: domination time and temperature for wall tensions
σ^(1/3) = 1 MeV, 1 GeV and 1 TeV.

### Step 7: XY Kibble–Zurek through T_KT (~60–75 min)

The XY transition is different in kind. Above T_KT the correlation length diverges
exponentially, ξ ~ exp(b/√ε), not as a power. Below T_KT the whole phase is critical:
correlations decay as a power law at every T < T_KT. Two consequences follow:
- the freeze-out estimate picks up logarithms;
- there is no clean "adiabatic again" regime after the crossing, because coarsening goes
  on throughout the critical phase.

The expected result is ξ̂² ∝ τ_Q / ln(τ_Q/τ₀), up to further log corrections, giving
n_v ∝ 1/ξ̂² (Jelić & Cugliandolo 2011). Confirm the form against the paper before fitting.

**Protocol:** the phase-0 XY engine with the same Metropolis update. Ramp linearly
through T_KT = 0.893 from T_i = 1.5 to T_f = 0.3, for τ_Q from 30 to 10⁴ sweeps, at
L = 256 with ~20 replicas. Count vortices along the ramp.

**Checks:**
- A pure power law fit to n_v(τ_Q) at the crossing gives an exponent that drifts with the
  τ_Q window, while the log form fits the whole range with a fixed exponent. Show both.
  This is the main result of the step.
- The dynamic exponent is z = 2 for XY Metropolis below T_KT. Measure the
  autocorrelation time of the magnetization at T = 0.6 for L = 16–64, as in step 2.
- Finite size: rerun the slowest ramp at L = 128 and show where it departs.

**Signature figure:** n_v vs τ_Q on log-log axes, with the power-law and log-form fits
and residuals. Beside it, hue-colored phase snapshots at the crossing for three τ_Q, with
vortices marked.

### Step 8: XY coarsening, vortex annihilation (~60 min)

Quench instantly from random angles to T = 0.3. Vortex–antivortex pairs find each other
and annihilate. The attraction is logarithmic and the drag carries a ln R factor, so the
growth law is not a clean power: ℓ ∝ (t / ln t)^(1/2), and n_v ∝ ln(t/t₀)/t (Yurke et al.
1993; Bray 1994).

**Checks:**
- **Mechanism test, the pair analog of the shrinking droplet.** Plant one pair at
  separation R₀ = 10, 20, 40, 80 at T = 0.3 and record the annihilation time. The
  logarithmic force with a log-enhanced drag predicts t_ann ∝ R₀² ln(R₀/a). Show that it
  beats a pure R₀² fit.
- n_v(t) follows ln(t/t₀)/t at late times. A pure 1/t fit leaves a systematic residual.
- The structure factor of the spin field collapses with ℓ, as Ising did in step 4.
- Total vortex charge is zero at every frame.

**Signature figure:** the coarsening movie. A hue-colored phase field with vortices as
dots, on a log time axis, so pairs visibly find each other and vanish. Below it, n_v(t)
with the log form and the pure power law.

### Step 9: Relativistic global vortices in 2D (~45 min)

Step 6's field code with a complex φ and V = (λ/4)(|φ|² − v²)². This is the same U(1)
symmetry as XY, with relativistic dynamics, in the same expanding background as step 6.
- **Checks:**
  - **Static vortex profile.** Solve the radial ODE for |φ| = v f(r) with winding 1
    (shooting or relaxation). Placed on the grid, the vortex stays put, and its energy
    within radius R grows as πv² ln(R/δ).
  - In flat space, energy is conserved to second order in dt.
  - Vortices are counted with the same plaquette winding code as XY, so both models use
    identical definitions.
- **Signature figure:** vortices per horizon area vs η, compared with XY Metropolis's
  n_v(t) from step 8. Same symmetry, different dynamics, different growth: the U(1)
  version of step 6's walls comparison.

### Step 10: Global strings in 3D (~90 min + GPU hours)

The same field in 3D, on the GPU with torch, at N³ = 256³ (512³ if memory allows). In 3D
the vortices become strings. Global strings, such as axion strings, are expected to reach
scaling: about one string per horizon. But the measured number per horizon,
ξ = ρ_string t² / μ, keeps growing slowly as ln(m_r t) (Gorghetto, Hardy & Villadoro
2018). That log growth decides how many axions the network radiates.

Use the fixed-comoving-width trick from step 6 so the core stays resolved. State the
choice; Gorghetto et al. discuss what it does to the log.

**Checks:**
- The torch kernels match a numpy reference on a 32³ grid to round-off.
- A straight static string, from step 9's profile extruded along z, stays put. Its energy
  per length matches πv² ln(R/δ).
- String length from plaquette windings: a planted ring of radius R measures 2πR within
  the lattice-direction factor. Calibrate it once and state it.

**Signature figure:**
- a 3D render of the string network at three times (a matplotlib 3D tube plot, or a
  plotly HTML export for the website), with the horizon size marked;
- the scaling parameter ξ vs ln(m_r t), showing its slow climb, against the published
  trend.

### Step 11: Defect atlas, website and talk (~3 h)

**The atlas** (the project's main figure):
- **Grid:** rows are symmetry (Z₂, U(1)) and columns are dynamics (Metropolis, Kawasaki,
  relativistic flat, relativistic expanding). Each cell holds a snapshot at matched ℓ and
  the cell's defect card. Cells that make no sense (Kawasaki XY) are marked as such, not
  left blank.
- **Growth laws:** every model's ℓ(t) on one log-log plot, normalized to cross at ℓ = 1,
  with the predicted laws as dashed lines: t^(1/2), t^(1/3), (t / ln t)^(1/2) and η.

**Website:**
- **Landing page:** the atlas as a clickable grid, each cell opening its step page with
  the movie, the checks and the defect card.
- A Kibble–Zurek page with the freeze-out snapshot row and the collapse.
- A cosmology page with the Zel'dovich table, the string scaling plot and the 3D render.

**Talk:**
1. The universe cools and picks vacua: Kibble's argument.
2. How many defects form: the Kibble–Zurek collapse.
3. What happens next depends on the dynamics: the growth-law plot.
4. Symmetry picks the defect: walls vs strings.
5. The cosmological verdicts: walls are fatal, and strings scale up to a log.

## Push Harder

Kept from the Kibble–Zurek plan:
- biased walls (a field h or a potential tilt) as the escape from the Zel'dovich
  problem;
- 3D Ising (ξ̂ ∝ τ_Q^0.277);
- an inhomogeneous cooling front;
- gravitational waves from the wall network.

New:
- **Axion strings with walls.** Add a small tilt that breaks U(1) to Z_N. Each string
  then bounds N walls; the network of strings plus walls collapses for N = 1 and is
  stable for N > 1. This is the axion domain-wall problem, built from steps 6 and 10.
- **Measure the axions.** The power spectrum of the phase field's radiation from the 3D
  network in step 10.

## Reading

The background reviews and the per-step reading for steps 1–6 are in
[Semester_Overview.md](Semester_Overview.md) and [Kibble_Zurek_Plan.md](Kibble_Zurek_Plan.md).
For the new steps:
- **Step 4 (conserved dynamics):** Huse, "Corrections to late-stage behavior in spinodal
  decomposition: Lifshitz–Slyozov scaling and Monte Carlo simulations," PRB **34**, 7845
  (1986). [doi:10.1103/PhysRevB.34.7845](https://doi.org/10.1103/PhysRevB.34.7845)
- **Step 7:** Jelić & Cugliandolo, J. Stat. Mech. (2011) P02032. See the overview.
- **Step 8:** Yurke, Pargellis, Kovacs & Huse, PRE **47**, 1525 (1993); Bray (1994).
  See the overview.
- **Step 10:** Gorghetto, Hardy & Villadoro, JHEP **07** (2018) 151. See the overview.
