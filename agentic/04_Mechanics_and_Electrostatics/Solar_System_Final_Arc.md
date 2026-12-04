# Solar System Formation, Final Arc: What Physics Does a Solar System Need?

Continues [Solar_System_Formation.md](Solar_System_Formation.md) (rungs 0 to 6b). This
is one of the three final seed projects and the presentation candidate.

## The Question

Every rung so far added physics because the simpler model failed in a specific,
diagnosable way. Without softening, energy conservation fails. Without gas dissipation, a
collapsing cloud bounces and loses a fifth of its mass. Without pebbles, no giant planet
forms. Without a swarm of small bodies, the planets' orbits stay far too eccentric. The
project's thread is that ledger: **which physics must go into a simulation before the
solar systems it makes look physically reasonable, and what does each ingredient
visibly change?**

The final arc adds the ingredients still missing:
- an accretion-heated inner disk;
- rock sublimation at the silicate line;
- collisional fragmentation in place of perfect mergers;
- general relativity for the long-term orbits.

It then asks what the finished systems do over 100 Myr and how long they stay
predictable.

"Physically reasonable" is measured by a **scorecard**, computed the same way for every
run and for the Solar System:
- the number of planets;
- the largest planet's mass and location;
- the Mars-to-Earth-analogue mass ratio;
- the mass inside 1.5 AU;
- the angular momentum deficit (AMD) and the concentration S_c;
- the giant's location;
- the Lyapunov time.

No single row has to match. The point is to see which ingredient moves which row.

**Necessary or just added?** Adding ingredients one at a time shows what each one
changes. It doesn't show what the finished model actually depends on. So the arc ends with
a **removal test** (ablation): start from the full model, switch off one ingredient at a
time, and record which scorecard rows break. The answer takes the form "a reasonable
system needs A, B and C; D barely matters; E only sets the eccentricities."

The test is cheap only for the late ingredients, which live in the Rung 5–6 runs: the
planetesimal swarm, fragmentation, the giant planet, and the hot-disk solids. Rung 5 has
already done this for its own ingredients (pebbles, migration, the two-alpha disk, shared
gas). The collapse-stage ingredients (softening, SPH dissipation, sinks) can't be
switched off without redoing everything, so they stay "what failed without it" entries.

**The open problem.** So far no ingredient puts enough mass inside 1.5 AU: every run's
largest planets sit at 1.7–2.8 AU. That scorecard row is the arc's open question. The hot
disk (steps 1–3) is the physics attempt, and the mass-matched control (step 5, arm B) asks
whether the disk is the only thing wrong. Either way it is the climax of the talk: here is
everything a solar system needs, and here is the one thing we still can't get.

**Plots are a deliverable.** Each step names a signature figure, designed to be read
without the text. The figures make up the website, and the best of them make up the talk.

## Steps at a Glance

| Step | Ingredient | Time (hands-on) | Compute | Signature figure |
|---|---|---|---|---|
| 0 | The ledger so far, and the genealogy of the Rung 6 planets | ~60 min | none (existing data) | Accretion family trees; feeding-zone map of every planet |
| 1 | Accretion-heated disk | ~45 min | seconds | Temperature map in (r, log t) with the snow and silicate lines as contours |
| 2 | Rock sublimation at the silicate line | ~75 min | minutes | Space-time diagram of pebbles and rock vapor, with planetesimal births as points |
| 3 | Hot-phase runs | ~45 min | ~2–4 h | Σ_planetesimals(r) for every run against Morbidelli et al. (2022) |
| 4 | Collisional fragmentation | ~75 min | minutes | Collision outcome map: impact speed vs angle, colored by regime |
| 5 | Rung 6c: the ladder up (add ingredients) and the removal test (take them out) | ~60 min | ~3–5 days (24 + 16 runs) | The "physics ladder", plus a necessity matrix: ingredient removed × scorecard row |
| 6 | Rung 7a: the real Solar System with GR | ~60 min | ~1 h | Mercury's perihelion with and without GR (43″/century) |
| 7 | Rung 7b: the Lyapunov time | ~45 min | overnight | A fan of diverging trajectories; predictability horizon vs log δ |
| 8 | Rung 7c: our planets over 100–200 Myr | ~45 min | 1–2 days | AMD vs time; Lyapunov time vs planet count, Solar System marked |
| 9 | Website and talk | ~3 h | none | Site live: the ledger, one page per ingredient, a 3D orbit viewer |

**First-hour milestone:** step 0. It needs no new simulations. The Rung 6 merger logs
(time, survivor, absorbed body, masses) and the 2001 saved snapshots per run are enough
to draw every planet's family tree and feeding zone.

**Scheduling.** Steps 5, 7 and 8 are long background runs. Steps 6–7 don't depend on
steps 1–5, so run them while step 5 computes. Stop for sign-off after every step.

## The Ledger So Far

This is the backbone of the website and the talk. Step 0 makes one before/after panel
per row, mostly from existing plots and data.

| Rung | Ingredient | What failed without it | Evidence we have |
|---|---|---|---|
| 2 | Gravitational softening | Energy error doesn't fall with dt: random close pairs | `softening_energy.png` |
| 2–3 | Gas pressure and dissipation (SPH) | Cold collapse bounces and ejects ~5–20% of the mass | `keeping_the_cloud_bound.png`, `evrard_shock.gif` |
| 4 | Jittered lattice, ρ ∝ 1/r, small spin | A uniform rotating cloud fragments into ~4 companions | `collapse_to_disk.gif` |
| 4 | Sink particles | The protostar can't be resolved | `accretion_history.png` |
| 4b | One-zone protostar | No stellar luminosity or ignition | `stellar_ignition.gif`, `hr_track.png` |
| 5 | Pebble accretion | Planetesimal growth stalls below 10 Mearth: no giants | `rung5_planet_formation/plots/formation*` |
| 5 | Two-alpha disk (α_acc ≠ α_turb) | Migration drags every giant into the inner disk | same, `_aturb1e-4` |
| 6 | Planetesimal swarm (dynamical friction) | Median AMD 4× higher, too many planets | `terrestrial_systems*.png` |
| 6 | Pericenter substeps, encounter groups | *Numerical:* eccentric bodies' orbits random-walk | Rung 6 checks |
| 6b | Pebble drift and streaming instability | *Not enough:* no planetesimals inside 2.7 AU | `inner_disk.png` |

The final arc adds four rows: accretion heating, silicate sublimation, fragmentation and GR.

## Conventions

As in the main plan and `solar_system/CLAUDE.md`:
- AU, Msun, yr, G = 4π²; conversions only in `nbody/units.py`.
- All code our own, using numpy, numba and matplotlib. No external N-body or disk codes.
- No `try/except` fallbacks or silent defaults. Every step has a check against an
  analytic result or a conservation law, with a tolerance that has a stated reason.
- Never run two numba-parallel scripts at once. Single-threaded production runs (one per
  seed) can share the 32 cores.
- New code goes in `nbody/` (library) and `rung6c_*/`, `rung7_*/` (scripts, tests, plots).
- **Figures:** one shared style (`nbody/plotstyle.py`), and every figure saved as PNG and
  SVG or MP4 for the site. Use a colorblind-safe palette and color each ingredient the
  same way in every figure.

## Steps

### Step 0: The ledger and the genealogy (~60 min, no compute)

**Genealogy.** From each Rung 6 run's `log` (t, survivor, absorbed, m_survivor,
m_absorbed) and its first snapshot (every body's initial semi-major axis and mass):
- **Family trees.** For each final planet, a tree of every merger that built it, with
  time on a log axis and node size proportional to mass.
- **Feeding zones.** For each final planet, the mass-weighted histogram of where its
  material started. Line all planets of all 8 seeds up by final a, with the snow line
  marked. It shows directly how far material moved and how mixed each planet is.

**Check:** each planet's tree adds up to its final mass exactly, and mass absorbed by the
star or ejected is accounted for separately.

**Ledger.** Assemble the before/after panels in the table above into one figure. This is
mostly layout; regenerate a panel only where the old plot doesn't show the contrast.

**Scorecard code:** `nbody/scorecard.py`, applied to the Solar System and to all 16 Rung 6
runs. The table from Rung 6 becomes its first output.

### Step 1: Accretion-heated disk (~45 min)

Rung 6b used the passive law T = 280 K (r/AU)^(-1/2), which puts 1000 K at 0.08 AU. The
ring models need about 1000 K at 1 AU early on (Izidoro et al. 2022; Morbidelli et al.
2022). The extra heat comes from accretion: gas spiralling through the disk releases
gravitational energy.

**Model** (`nbody/disk_thermal.py`):
- Effective temperature of a steady viscous disk: σT_eff⁴ = (3 G M Ṁ / 8π r³)(1 − √(R★/r)).
- Midplane temperature: T_mid⁴ = (3/4)(τ/2) T_eff⁴ with τ = κΣ/2, plus the passive term,
  T⁴ = T_mid⁴ + T_irr⁴.
- Ṁ(t): the sink's accretion history from `rung4b_ignition/star_history.npz` at early
  times, and the viscous disk's `accretion_rate(t)` later. **Decision point:** how to
  join them, and which opacity κ (a constant dust value, or a piecewise law with the
  dust destroyed above about 1500 K). Choose one, state it, and show how much it moves
  the silicate line.

**Checks:**
- With Ṁ = 0 the model returns the passive law exactly.
- At large r, T_eff falls as r^(-3/4) (the textbook slope), and the midplane law follows
  from τ.
- The two Ṁ pieces join without a jump, or the jump is shown and explained.

**Signature figure:** T(r, t) as a color map over 0.05–10 AU and 1 kyr–3 Myr. The 1000 K
and 170 K contours are drawn on it, with the passive-disk contours dashed, and the pebble
flux through 4 AU is a strip along the top.

**Expectation:** our accretion tail is short (τ = 12 kyr after the Rung 4 peak), while the
Morbidelli et al. hot phase lasts about 0.4 Myr and is fed by infall. The silicate line
may reach 1 AU only briefly. That is itself a ledger entry: whether the hot phase matters
depends on how the collapse ends.

### Step 2: Rock sublimation at the silicate line (~75 min)

Extend `nbody/pebble_disk.py`, which already sublimates ice at the snow line, to treat
rock the same way at the silicate line (about 1000 K):
- rock pebbles inside the line become vapor that moves with the gas;
- vapor that diffuses outward across the line recondenses as small grains;
- size cap for dry silicate pebbles (Morbidelli et al. 2022 use 5 mm);
- T(r, t) from step 1 replaces the fixed law, so both lines move with time.

**Checks:**
- With the passive T the new code reproduces Rung 6b's results bit for bit (the silicate
  line is then inside the inner edge).
- The mass budget, inflow = left + star + ice vapor + rock vapor + planetesimals,
  closes to 1e-12.
- A steady dilute flux through a fixed silicate line gives the analytic vapor
  enhancement inside it (the snow-line analogue already passes in Rung 6b).
- The Rung 6b lesson: no averaged velocities across the jump. Check that no numerical
  dam forms in the last cell outside the line.

**Signature figure:** a space-time diagram, r on the x-axis and log t on the y-axis. Rock
pebble density is drawn in one colormap and rock vapor in another, the moving silicate
and snow lines are curves, and planetesimal births are points sized by mass.

### Step 3: Hot-phase runs (~45 min + 2–4 h compute)

Rerun the Rung 6b grid on the heated disk: v_frag,dry = 1 or 10 m/s, ζ = 1e-4, 1e-3,
1e-2, and both streaming-instability thresholds (LIM24, LY21). That is 12 runs, plus a
resolution check (100, 200, 400 cells) on the most productive one.

**Signature figure:** Σ_planetesimals(r) at 1 Myr for every run. The passive-disk runs
are in gray, the minimum-mass solar nebula is a reference line, and the Morbidelli et al.
ring (4.5 Mearth at 0.75–0.9 AU, formed at 0.33–0.38 Myr) is marked.

**Result to state:** the mass of rock planetesimals at 0.5–1.5 AU, when they formed, and
whether the amount is resolution-converged. The snow-line amount in Rung 6b was not.

**Handoff:** the solids profile Σ_s(r) inside 4 AU, saved for step 5.

### Step 4: Collisional fragmentation (~75 min)

Rungs 5 and 6 merge every pair that touches. Real collisions also bounce off (hit and
run), erode, or shatter, and perfect mergers overestimate growth. Implement the
Leinhardt & Stewart (2012) outcome regimes the way Chambers (2013) does in an N-body code:
- from the impact speed, impact angle and mass ratio, decide merger, partial accretion,
  hit-and-run, or erosion;
- debris goes into equal-mass fragments above a minimum mass (which caps the particle
  count; state the choice);
- fragments leave along the collision's escape cone, with mass and momentum conserved.

**Checks:**
- Mass and momentum are conserved to round-off in every outcome.
- The regime boundaries reproduce the published ones: a head-on collision at v_esc
  merges; the catastrophic-disruption threshold Q*_RD has the LS12 scaling.
- With fragmentation off, the code reproduces perfect mergers bit for bit.

**Signature figure:** the outcome map. Impact speed / v_esc against impact angle for the
mass ratios that actually occurred in Rung 6, colored by regime, with every Rung 6
collision drawn on it as a point. It shows how many of our "mergers" should not have
been mergers.

### Step 5: Rung 6c, the physics ladder and the removal test (~60 min + ~3–5 days)

Same setup as Rung 6: the 2.5 MJ giant at 6.1 AU, 47 embryos plus 200 planetesimals,
20 Myr, 8 seeds, on the fixed code (ce46091 or later). Three new arms, each changing one
thing:
- **Arm A (hot-disk solids):** the step-3 solids added to the Rung 6 disk. Skip it if
  step 3 formed less than about 0.1 Mearth inside 1.5 AU, and say so on the ladder.
- **Arm B (mass-matched control):** the Rung 6 disk rescaled inside 1.5 AU to hold the
  Solar System's 1.98 Mearth. It separates "the disk is wrong" from "the dynamics are
  wrong."
- **Arm C (fragmentation):** arm B with step-4 collisions. Fragments raise the particle
  count, so time a smoke run first; it may need fewer seeds.

**Checks:**
- A 0.1 Myr smoke run of each arm with the energy budget logged.
- Embryo spacing and isolation masses follow from the new Σ_s, recomputed and not copied.

**Signature figure, the physics ladder:** one row per model. The rows are embryos only,
then plus planetesimals (Rung 6), then arm A, arm B and arm C, with the Solar System on
top. Each row shows a representative system drawn as a vs mass with eccentricity bars,
and the scorecard is a small table beside it. Also make the step-0 family trees and
feeding zones for the new arms.

**The removal test.** The full model is the most complete arm that ran: arm C, plus the
arm-A solids if step 3 produced any. Remove one ingredient at a time, with 4 seeds each
(16 runs, launched after the ladder runs finish; 4 seeds is enough to tell "breaks a row"
from "within the seed scatter"):
- **No planetesimal swarm:** the same solid mass, all in embryos.
- **No fragmentation:** perfect mergers. This is arm B if the full model is arm C, so no
  new runs are needed.
- **No giant planet:** remove the 2.5 MJ giant at 6.1 AU. This is new, and it tests how
  much the giant shapes the inner system: excitation, the ejected third of the solids,
  and the resonances.
- **No hot-disk solids:** this is arm B again, if arm A was folded into the full model.
- **Stronger and weaker gas-era damping:** initial embryo eccentricities and inclinations
  ×3 and ×1/3, as a proxy for how much damping the gas phase did before 1 Myr.

**Check:** the seed-to-seed scatter of each scorecard row in the full model sets the bar.
An ingredient is "necessary for row X" only if removing it moves row X by more than about
2× that scatter. State the bar before looking at the removal runs.

**Signature figure, the necessity matrix:** rows are the ingredients removed and columns
are the scorecard entries. Each cell is colored by the shift in units of the seed
scatter, with the sign shown, so "needed" and "decoration" can be read off at a glance.
Rung 5's existing runs fill in the gas-era rows (pebbles, migration, two-alpha disk).

**Write-up caveat:** the Rung 6 baseline runs switched code twice (7–9.6 Myr and
10.3–14.7 Myr), and seeds 4 and 6 carry energy jumps from single plunging planetesimals.
State this wherever the baseline appears; the new arms do not have it.

**Result (2026-12-03, `final_arc/ladder.py`, from finished runs only; compute frozen).**
Arm A skipped (steps 2–3 not run). Arms B and C: 8 seeds each to 20 Myr. Removals: no
swarm (4 seeds, on `step_nested`), no giant (4), no fragmentation = arm B (8).
- Checks: the recomputed Rung 6 scorecards match `scorecard_rung6.txt`; split-half null
  test of arm C (seeds 1–4 vs 5–8) gives |z| ≤ 0.76, so the |z| > 2 bar is not loose.
- Ladder: the swarm cuts AMD 0.064 → 0.016 but leaves 0.07 Mearth inside 1.5 AU; the
  mass-matched disk restores 1.37 (arm B), and fragmentation changes little (arm C 1.14).
  The full model still has AMD 0.021 (Solar 0.0016) and 1.1 Mearth at 1.3–2 AU (Solar 0.11).
- Necessity: swarm needed (planets +2.8, largest mass +4.1, AMD +2.1); giant needed
  (largest −2.5, its location +2.6, AMD −2.5, S_c −2.1); fragmentation moves no row
  (|z| < 1). e, i ×1/3 compared at 13.27 Myr: no row. e, i ×3: not finished (2.0–2.3 Myr).
- Not done: water (fragment genealogies aren't tracked), family trees for the new arms,
  and Rung 5's gas-era rows in the matrix.

### Step 6: Rung 7a, the real Solar System with GR (~60 min)

Integrate the Sun and eight planets with our Wisdom–Holman step. The initial conditions
come either from JPL (an outside data pull, so ask first) or from hard-coded J2000
elements from a textbook table.

Add the leading general-relativistic correction as an extra potential term on each
planet (Saha & Tremaine 1994 give a form that fits a Wisdom–Holman splitting; confirm it
against the paper before coding).

**Checks:**
- Mercury's perihelion advances about 532″/century from the other planets alone, and
  43″/century more with GR. Measure both, with and without the GR term.
- Energy error bounded over 1e8 steps, with no secular drift.
- Time a 1 Myr run here; it sets the budgets for steps 7 and 8.

**Signature figure:** Mercury's longitude of perihelion vs time, with and without GR. An
inset rosette shows the precessing orbit with the precession exaggerated.

### Step 7: Rung 7b, the Lyapunov time (~45 min + overnight)

Two copies of the step-6 system, one with Earth (or Mercury) shifted by δ. Track the
phase-space separation d(t) on a log axis, as for Lorenz.

**Checks:**
- d(t) grows linearly (regular phase) before turning exponential. The exponential slope
  does not depend on δ, and the time it takes to saturate shifts by ln(10)/λ per decade
  of δ.
- Lyapunov time near 5 Myr (Laskar 1989; Sussman & Wisdom 1992 report about 4 Myr for
  the inner planets).
- The same pair with dt halved gives the same λ, because it is a property of the system
  and not of the integrator.

**Signature figure:** a fan of log d(t) curves for δ from 1e-14 to 1e-6 AU, which all
reach the same slope. Next to it, the predictability horizon vs log δ, a straight line.
This is the week-3 "fixed extra time per decade" plot, made for the Solar System.
Optionally, an animation of Earth's position in two copies drifting apart over 50 Myr.

**Result (2026-12-03, `final_arc/lyapunov_figs.py`, finished runs only; compute frozen).**
Ref and δ = 1e-14…1e-10 reached 50 Myr; δ = 1e-9…1e-6 stopped at ~41 Myr; the dt/2 pair at
~20.6 Myr.
- Earth's position: for δ ≥ 1e-9 AU the copies separate linearly along track (shear); the
  0.001 AU horizon shrinks ~10× per decade of δ. For δ ≤ 1e-10 AU every run follows one
  curve: floating-point round-off, not δ, sets the separation (spread ≤ 9× at 1–50 Myr
  across a 1e4 range of δ).
- Inner planets' eccentricity vectors over 10–50 Myr: a power law t^1.4–2.1 fits better
  than an exponential in all five small-δ runs; forced exponential 1/λ = 13–20 Myr (mean
  15). Over 5–20 Myr, 1/λ = 8.3 Myr (dt) vs 8.0 Myr (dt/2): ratio 1.04, check passes.
- **Check "1/λ near 5 Myr": not reproduced within 50 Myr.** Candidates, untested: the
  window is too short for the exponential to dominate; the model has no Moon (Earth alone)
  and uses Standish mean elements as osculating ICs; shadow separation instead of a
  tangent vector with renormalization.
- Talk line: with Earth's position known to 15 m (1e-10 AU), Earth is lost to 150,000 km
  within ~3 Myr.

**Push harder:** Laskar & Gastineau (2009) found about a 1% chance that Mercury's orbit
destabilizes within 5 Gyr, and showed GR matters for this. A small ensemble with and
without GR over 100 Myr shows the GR effect on λ, not the instability itself.

### Step 8: Rung 7c, our planets' long-term fate (~45 min + 1–2 days)

Take the final systems from step 5. Keep the planets and the giant and drop the leftover
planetesimals; state this as an approximation. Run them to 100–200 Myr.

**Questions:**
- Are they stable?
- Do they reach Solar-System-like AMD as encounters stop?
- What is their Lyapunov time, compared with step 7?

**Signature figure:** AMD vs time for every system, colored by arm, with the Solar
System's AMD as a line. Next to it, Lyapunov time vs planet count.

**Result (2026-12-03, `final_arc/longterm_figs.py`, finished runs only; compute frozen).**
18 systems (arms B and C × 8, no-swarm × 2), cut to embryos + giant at 20 Myr. 7 reached
120 Myr; the rest stopped at 23–118 Myr (their snapshot history is used to there).
- Checks: each hand-off reproduces the step-5 planet count and AMD exactly; energy
  budget median 1e-4, max 8e-4.
- **Stable? No.** 17 of 18 change their planet count after 20 Myr (59 mergers; 94 small
  bodies hit the star or were ejected). First merger at a median age of 24 Myr. Counts
  settle from 5–9 planets to 2–4 by ~40–100 Myr.
- **Solar-like AMD? Mostly not.** Final/initial AMD: median 0.76 (0.22–4.9); 1 of 18 ends
  within 2× of the Solar System's 0.0016.
- **Lyapunov time vs planet count: not made.** The shadow copies were never run (the queue
  ran the main systems first, then compute froze).

### Step 9: Website and talk (~3 h)

- **Landing page:** the ledger as a clickable grid. Each ingredient opens its page with
  what failed without it, the check, and the before/after figure.
- A log-time timeline from the cloud (Rung 2) to the planets' fate (Rung 7), with the
  movies at their times: collapse, disk, stellar ignition, assembly.
- A 3D orbit viewer for one Rung 6c system next to the Solar System.
- The physics ladder and the scorecard as the results page.

The talk follows the ledger:
1. the scale problem (1e9 in length, mass and time) and the staged handoffs;
2. the ingredients, in the order the failures forced them;
3. the ladder, then the necessity matrix: what a solar system actually needs;
4. the open problem: the mass inside 1.5 AU, what we tried (the hot disk), and what the
   mass-matched control says;
5. the Lyapunov horizon as the closing point: even a perfect model can predict the
   planets only for a few Myr.

The website gets the necessity matrix on the results page next to the ladder.

## References

New in this arc (DOIs checked):
- Laskar, "A numerical experiment on the chaotic behaviour of the Solar System,"
  Nature 338, 237 (1989). [doi:10.1038/338237a0](https://doi.org/10.1038/338237a0)
- Sussman & Wisdom, "Chaotic evolution of the Solar System," Science 257, 56 (1992).
  [doi:10.1126/science.257.5066.56](https://doi.org/10.1126/science.257.5066.56)
- Saha & Tremaine, "Long-term planetary integration with individual time steps,"
  AJ 108, 1962 (1994). [doi:10.1086/117210](https://doi.org/10.1086/117210)
- Laskar & Gastineau, "Existence of collisional trajectories of Mercury, Mars and Venus
  with the Earth," Nature 459, 817 (2009).
  [doi:10.1038/nature08096](https://doi.org/10.1038/nature08096)
- Leinhardt & Stewart, "Collisions between gravity-dominated bodies. I. Outcome regimes
  and scaling laws," ApJ 745, 79 (2012).
  [doi:10.1088/0004-637X/745/1/79](https://doi.org/10.1088/0004-637X/745/1/79)
- Chambers, "Late-stage planetary accretion including hit-and-run collisions and
  fragmentation," Icarus 224, 43 (2013).
  [doi:10.1016/j.icarus.2013.02.015](https://doi.org/10.1016/j.icarus.2013.02.015)
- Morbidelli et al., "Contemporary formation of early Solar System planetesimals at two
  distinct radial locations," Nature Astronomy 6, 72 (2022).
  [doi:10.1038/s41550-021-01517-7](https://doi.org/10.1038/s41550-021-01517-7)

The inner-disk literature, including Izidoro et al. (2022) and the streaming-instability
thresholds, is reviewed in
`solar_system/rung6_terrestrial/literature_review_inner_disk.md`.
