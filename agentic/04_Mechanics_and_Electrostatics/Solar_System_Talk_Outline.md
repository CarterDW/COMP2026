# Solar system talk: outline (5–7 minutes + questions, 7 slides)

Tuesday 2026-12-08. The slot is 10 minutes at most: aim for about 6 minutes of talk and leave the rest for
questions. This is the final arc's step-9 talk, cut from five beats to three:
**what we had to add, what the system actually needs, and what still fails.**

Figures are in `solar_system/final_arc/plots/` and the movies in `solar_system/beauty/out/`. The same figures are on
the portfolio's solar-system page, so the page can be the backup if the slides fail.

## The slides

| # | Time | Slide | Figure | What to say (the one sentence, then the numbers) |
|---|---|---|---|---|
| 1 | 0:00–0:40 | **The question** | `beauty/out/collapse.mp4` then `beauty/out/orrery.mp4` (play ~15 s of each, muted) | "What physics must we add to a simulation before a collapsing cloud gives a physically reasonable solar system?" Not "can we make an Earth at 1 AU". |
| 2 | 0:40–1:30 | **The scale problem** | `ledger.png` (the overview sheet) | A cloud is 10⁹ times bigger, heavier and longer-lived than the things we care about, so no single simulation does it. Each rung hands off to the next: cloud → star and disk → giant planet → rocky planets → billions of years. |
| 3 | 1:30–2:30 | **The ledger: every ingredient was forced by a failure** | `ledger.png` (point at 3 panels) | Three examples. A uniform cloud splits into ~4 stars until we add sinks and a centrally concentrated cloud. Cores stall below 10 Earth masses until pebble accretion; then migration drags every giant inward until the disk has two different alphas, and one 2.5 MJ giant survives at 6.1 AU, having migrated in from 26 AU. Without a swarm of planetesimals the rocky planets' orbits are 4× too excited. |
| 4 | 2:30–3:45 | **The physics ladder** | `physics_ladder.png` | Add one ingredient per row and watch the systems approach the Solar System. The swarm calms the orbits (AMD 0.064 → 0.016) but leaves only 0.07 Earth masses inside 1.5 AU. That was the open problem. Giving the inner disk the Solar System's mass fixes it: the dynamics keep 1.1–1.4 of 1.87. So the disk was wrong, not the dynamics. |
| 5 | 3:45–4:45 | **What a solar system needs** | `necessity_matrix.png` | Take one ingredient out at a time; a box means the shift beats 2× the seed-to-seed scatter (bar set before looking). **Needed:** the planetesimal swarm (otherwise more, bigger, hotter planets) and the giant (without it the orbits are 7× calmer and the biggest planet is smaller and farther out). **Decoration:** fragmentation moves nothing. |
| 6 | 4:45–5:45 | **After formation** | `longterm_fate.png` | Run the finished systems on to 120 Myr: they aren't stable. 17 of 18 lose planets and settle to 2–4, closer to the Solar System's four, but their orbits stay ~10× too excited. Only one ends within 2× of the Solar System's AMD. |
| 7 | 5:45–6:30 | **How far ahead can we predict?** | `lyapunov_fan.png` (and `gr_mercury.png` as the credibility check, a sentence only) | On the real Solar System with GR (Mercury's perihelion: 42.94″ per century against GR's 42.98″), move Earth by 15 m and you've lost it by 150,000 km within ~3 Myr. Honest part: we don't reproduce Laskar's 5 Myr Lyapunov time; our separations grow more slowly over 50 Myr. |
| — | 6:30–6:50 | **Close** (stay on slide 7 or 5) | — | "A solar system needs a giant, a swarm of small bodies and enough mass in the inner disk. What we still can't get is a small Mars and orbits as calm as ours." |

**If running long (aim for 5 minutes):** drop slide 6, and say its one line ("and they keep losing planets for
100 Myr") at the end of slide 5. Slide 2 can shrink to one sentence over the movie.

**If running short:** let the movie on slide 1 play out, or show `beauty/out/formation.mp4` (the disk, the giant's
gap and its migration) between slides 3 and 4.

## Likely questions, with answers

- **Why not just make an Earth at 1 AU?** That's tuning the answer. The question is which physics is necessary, so
  every ingredient had to be forced by a specific failure (the ledger), and every claim has a removal test.
- **Why is Mars too big?** The classic "small Mars" problem. Our Mars zone (1.3–2 AU) ends with ~1.1 Earth masses
  against 0.11. The usual fixes are a depleted disk beyond ~1 AU or the Grand Tack (Jupiter migrating in and back
  out). We didn't try either.
- **Why doesn't fragmentation matter?** Measured: no scorecard column moves beyond the seed-to-seed scatter. A
  likely reason (not tested): the fragments are small and get swept back up by the planets within the 20 Myr.
- **Why don't you get Laskar's 5 Myr?** Untested guesses: 50 Myr may be too short for the exponential to dominate;
  our model has no Moon and starts from mean orbital elements; and two full copies are cruder than the standard
  tangent-vector method. The time-step check passes (dt and dt/2 agree to 4%), so it's the model, not the step.
- **How do you know the integrator is right?** Energy errors are ~10⁻³ (at most 2×10⁻³ in the full model) over
  20 Myr of close encounters and collisions, and ~4×10⁻⁸ over 1 Myr for the real Solar System; Mercury's GR precession comes out at 42.94″/century (analytic 42.98″).
- **How long did it take?** About 3–4 days of wall time per 20 Myr run, 32 runs side by side on one laptop.
- **What about the hot-disk idea?** An accretion-heated disk pushes the rock line past 1 AU only from ~10 to
  ~80 kyr, so the follow-up steps (rock vapor, hot-phase runs) and the hot-disk arm were not run.

## Caveats to keep in mind for questions

- The Rung 6 baseline runs (the first two ladder rows) switched code partway (7–9.6 and 10.3–14.7 Myr), and seeds
  4 and 6 carry energy jumps from single plunging planetesimals.
- Unfinished when compute was frozen: the weaker-damping removal (e, i × 3, only ~2 of 20 Myr); the stronger-damping
  removal is compared at 13.3 Myr. 11 of 18 long-term systems stopped before 120 Myr.
- Step 8 drops the leftover planetesimals at the hand-off (an approximation) and has no Lyapunov times: the shadow
  copies were never run.
- Water isn't in the necessity matrix: fragment genealogies aren't tracked.
