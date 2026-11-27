# Can an Agent Learn to Slingshot? Gravity Golf with Reinforcement Learning

## The Problem

**The game.** A ball sits on a tee on one side of a 2D course and a hole sits on the
other. Between them are a few fixed planets. You choose one launch, an angle θ and a
speed v₀, and gravity does the rest. The ball **sinks** if it enters the hole. It
**crashes** if it hits a planet. It is **out** if it leaves the course or runs out of
time. Most courses can't be solved with a straight shot. The ball has to curve around
one planet, or swing past another and come back.

**Why this isn't just optimization.** On one fixed course the game has two knobs, and a
grid search solves it. RL starts to matter in two places:

1. **New courses every episode.** A policy network sees the course (planet positions,
   masses, the hole) and picks a shot in one forward pass, on courses it has never
   seen. To do that it has to learn something like intuition for gravity, and
   memorizing won't work.
2. **Steering in flight.** With a small fuel budget the agent fires thrusters during the
   flight. Now it makes a sequence of decisions, and the dynamics are chaotic.

**The question:** how much per-course search can a learned policy replace? A careful
optimizer (CMA-ES) might need ~1000 simulated shots per course to find a hole-in-one.
The policy gets one. Where does it land on the curve of success rate against
simulations per course, and how much does a small fuel budget for steering in flight
add?

**A second, physics question.** With long enough flights, the set of launches that sink
is bounded by a **fractal**, because slow balls scatter chaotically between planets
(chaotic scattering; Bleher, Grebogi & Ott 1990). Step 1b measured this: at T_max = 20
the boundary has dimension ≈ 1.6 and flights decay exponentially, while at T_max = 4
the timer cuts the chaos off and the boundary is smooth. A stochastic policy is
penalized for aiming at a thin sliver, because its own noise knocks it off.
**Prediction:** the trained policy prefers wide, robust basins over the thin slivers an
optimizer is happy with. Step 3 tests this by plotting the policy's shots on the
landscape.

The headline figure (step 6) has success rate on the y-axis and simulations per course
on the x-axis (log scale). It shows random shots, CMA-ES at several budgets, the
one-shot policy (one simulation), the policy plus a short CMA-ES refinement, and the
in-flight controller.

## Steps at a Glance

| Step | Content | Time | Plot / result to show |
|---|---|---|---|
| 0 | Environment, course generator, batched integrator | ~30 min | Energy error vs time; flyby deflection angle vs b against the analytic formula |
| 1 | The reward landscape | ~40 min | (θ, v₀) maps for 1-, 2- and 4-planet courses with sink and crash regions, a ×100 zoom on a boundary, the uncertainty exponent |
| 2 | Baselines on held-out courses | ~40 min | Success vs number of planets for each baseline; CMA-ES success vs its budget |
| 3 | One-shot policy (REINFORCE), sink bonus 1 vs 5 | ~60 min | Learning curves for both bonuses with baseline lines; trajectories on 4 fixed courses at 4 checkpoints; the policy's shots plotted on the landscapes |
| 3b | Backprop through the physics (analytic gradients) | ~50 min | Learning curve vs REINFORCE, tier 1 and tier 2; gradient norm vs flight time |
| 4 | Deep Sets and a curriculum | ~50 min | Success vs number of planets, beyond the training range; MLP vs Deep Sets; permutation check |
| 4b | Triple-star challenge: sink it *and* touch three stars | ~60 min | Rendered best paths; success vs number of stars touched for CMA-ES and the policy |
| ~~5~~ | ~~Steering in flight (PPO)~~ **Dropped 2026-11-27:** thrust in flight defeats the point of a one-shot game | ~75 min | Success vs fuel budget; trajectories with thrust arrows; histogram of when the agent fires |
| 6 | Headline figures | ~45 min | Success vs simulations per course for every method; a GIF of the agent's shot on a 4-planet course |

**First-hour milestone:** steps 0–1. The (θ, v₀) landscape image arrives about 45 min
in and shows the whole problem in one picture: wide easy basins, thin fractal
slivers, and crash zones.

Every run here takes minutes, so nothing needs an overnight slot. The longest is the
step-5 PPO run, about 30 min.

## Changes after steps 0–1 (2026-11-24)

- **The game's flight limit is T_max = 20.** Step 1b showed that T_max = 4 hides the
  chaos (smooth boundaries, α = 1), while T_max = 20 gives a fractal boundary
  (α ≈ 0.36) with exponential survival. Steps 0–1 were run at T_max = 4, and their
  scripts pin it.
- **Two tiers.** Every step from 2 on runs a **tier 1** first: T_max = 4, a smooth
  landscape and 5× cheaper simulations, for quick results. Then it runs **tier 2**: T_max = 20,
  the full chaotic game, where the physics questions are answered. Tier-1 policies
  start tier-2 training.
- **Speed.** `integrate_graph` captures 200 leapfrog steps as one CUDA graph and
  replays it. Its output is bitwise identical to the eager integrator, and it is 7× faster
  for batches up to 65k shots (`speed_check.py`). Throughput peaks at ~65k shots per
  call (`golf.BATCH`): ~140k shots/s in float32 and ~95k in float64 at T_max = 20,
  measured with another job on the GPU. Everything stays on the GPU: course
  generation, simulation, policy and optimizer, with no CPU round trips.
- **Training is stoppable and resumable, with milestone checkpoints.** Every training
  script (steps 3, 3b, 4, 5):
  - saves **milestone checkpoints** at 0 (initialization), ⅓, ½, ¾ and 100% of the
    planned updates: `results/stepN_ckpt/<run>_{000,033,050,075,100}.pt`. The
    trajectory strips and the learning-curve markers use these;
  - saves a rolling **resume checkpoint** (policy, optimizer, RNG states, update
    counter) every ~2 minutes, and appends the learning curve to a CSV as it goes;
  - **stops cleanly** on Ctrl-C, on SIGTERM, or when a file named `STOP` appears in
    the folder: it finishes the current update, saves, and exits. `--resume`
    continues exactly where it stopped;
  - has plotting that works on a stopped run: the figures use whatever milestones
    exist so far;
  - redraws a **live scores plot** `results/stepN_live.png` every ~30 s while training.
    It shows the average score per update with a rolling mean, the training sink rate,
    the test-set success of the deterministic policy (evaluated every ~50 updates),
    milestone markers, and the step-2 baselines as reference lines. It's drawn from the
    run's CSV, so it survives a stop and resume.
- **The game should look good.** Every picture of a course (trajectory strips, GIFs,
  any playable version) uses `render.py`. It draws a starfield, shaded planets with
  atmospheres, faint potential contours, a glowing hole and comet-trail balls. Science
  plots (landscapes, learning curves) stay plain and readable.

## Conventions

- **Units:** G = 1. Course box [−1.2, 1.2]². Tee at (−0.8, 0). The hole is at x = 0.8
  with y drawn uniformly from [−0.4, 0.4], radius r_h = 0.04. Seen from the tee the
  hole is about 1.4° wide.
- **Planets:** fixed in place (moving moons are under Push Harder). Masses
  M ∈ [0.02, 0.15], radius R = 0.06 (M/0.1)^{1/3}, so every planet has the same density
  and the same surface dynamical time √(R³/GM) ≈ 0.046. For scale: a ball at v = 1
  passing M = 0.1 at impact parameter b = 0.2 is deflected by 2 arctan(GM/bv²) ≈ 53°.
- **Integrator:** kick–drift–kick leapfrog with a fixed step dt = 2×10⁻³ (about 23 steps
  per surface dynamical time). T_max = 20 (10,000 steps) for the game, or 4 (2000
  steps) for tier 1. The ball is a test
  particle in a static potential, so the leapfrog is symplectic and the energy
  E = v²/2 − Σ GM_i/|x − X_i| is conserved up to O(dt²). There is no softening: the
  crash radius R keeps the ball away from the singularity. The Wisdom–Holman code from
  the final arc is the wrong tool here, because it assumes well-separated orbits and
  this game is all close encounters.
- **Outcomes:** sunk, crashed, out (left the box), or timed out. Each step moves the
  ball ~0.004 at v = 2, much less than r_h, so the ball can't jump over the hole
  between steps. Check this anyway in step 0 by comparing sink calls at dt and dt/2.
- **Precision:** batched simulation in torch on the GPU (RTX 4090 laptop). At batches of
  ≲65k shots, float64 costs only ~1.5× float32 (the work is launch-bound, not
  arithmetic-bound), so use float64 for measurements and float32 for training. At
  T_max = 20, float32 and float64 will disagree on chaotic shots. That's a real
  property of the game, so report the disagreement rate.
- **Course generator** (`golf.make_courses`). Every planet is kept at least 0.25 from
  the tee and the hole, and planets don't overlap. **Hard** courses put planet 0 within
  0.15 of the straight tee–hole line, so the straight shot is blocked. Two layouts:
  - `uniform`: the other planets go anywhere in the box (steps 0–1, and the first
    step-2 run).
  - `relay` (the game from 2026-11-24 on): the blocker plus a detour chain on one
    side. A **kicker** sits near the tee, a **relay** far out to the side, and a
    **returner** near the hole (N = 2: blocker + relay; N = 3: + kicker; N = 4: all
    three). Good paths can chain slingshots: fling north off the kicker, swing round
    the relay, come back to the hole.
  - **Why** (`layout_check.py`, 200 courses per N): by ablation, every planet already
    mattered (removing one changes ~8% of shot outcomes). But in the uniform layout,
    sinking shots rarely *used* more than one. With N = 4, the share of courses where some
    sinking shot passes within 3 radii of ≥ 3 planets rises from 6% to 30% (tier 1)
    and from 17% to 58% (tier 2). No relay planet has < 2% influence.
  - Training courses use fresh seeds. The **test set** is fixed: 500 hard relay courses
    for each N = 0…6, seed 2026·100 + N (`golf.test_courses`).
- **One-shot actions:** θ ∈ (−π, π] (shooting backwards can be useful) and
  v₀ ∈ [0.3, 3]. The minimum speed to reach the hole within T_max is about 0.39 with no
  planets.
- **One-shot reward:** +1 if sunk, otherwise −d_min / D, where d_min is the closest
  approach to the hole over the flight and D = 1.6 is the tee–hole distance. A crash
  gets an extra −0.25. Using the closest approach rewards near misses without teaching
  the agent to park in orbit next to the hole, which is what "final distance" would
  reward.
- **Code:** `agentic/Gravity_Golf/` (this folder). `golf.py` holds the course
  generator, the batched integrator, outcomes and rewards. There is one `stepN.py` per
  step, and outputs go in `results/`.
- **Environment:** the HaloPipeline env. Torch 2.14 with CUDA is already installed. Step
  0 adds `gymnasium`, `stable-baselines3` and `cma`.
- **Python 3.14 note:** multiprocessing defaults to forkserver. Don't use SB3's
  `SubprocVecEnv`. Write the step-5 environment as one batched `VecEnv` that steps every
  copy of the course at once.

## Natural Steps

Stop for sign-off after each step.

### 0. Environment, course generator, batched integrator
Install `pip install gymnasium stable-baselines3 cma`. Write `golf.py`:
`make_courses(n, N, hard, seed)` and `simulate(courses, theta, v0)`, which takes a batch
and returns outcomes, d_min, the time of each event and (optionally) trajectories.

*Plots:*
1. Relative energy error vs time for a grazing flyby (b = 1.05 R), a circular orbit and
   a 4-planet shot.
2. Deflection angle vs impact parameter for one planet, measured against
   tan(δ/2) = GM / (b v∞²).

*Checks:*
- **Energy.** |ΔE/E| < 10⁻⁴ over T_max on the grazing flyby. It should scale as dt², so
  halving dt cuts it by 4.
- **Kepler.** A circular orbit at r = 0.3 returns to its start after one period
  2π√(r³/GM) to within 10⁻⁴.
- **Flyby.** The measured δ(b) matches the formula to < 0.5° for b from 1.5R to 10R.
  Run this in an unbounded test with the ball starting far away, and use v∞ from the
  energy.
- **Batch vs single.** The batched GPU float32 outcomes match a float64 NumPy loop on
  1000 random shots. Report the disagreement rate. Expect < 1%, on near-boundary shots.
- **Timestep.** Sink, crash and out calls agree between dt and dt/2 on 10⁴ shots,
  apart from boundary cases.

*About 30 min.*

### 1. The reward landscape
Hand-build three courses: one planet blocking the straight shot, two planets, and four
planets. For each, simulate a 512 × 512 grid in (θ, v₀). That's 262k shots, a few
seconds on the GPU.
*Plots:*
1. For each course, an image of log d_min over (θ, v₀). Sunk shots are drawn in one
   color and crashes in gray, with the trajectories of three sinking shots from
   different basins drawn on the course beside it.
2. A ×100 zoom on a sink/miss boundary of the 4-planet course, re-simulated at full
   resolution, next to the same zoom on the 1-planet course. The 1-planet boundary
   should be smooth and the 4-planet one should keep its structure at every zoom.

*Checks:*
- **The straight-shot limit.** On a course with no planets the sunk set is the band
  |θ − θ_hole| < arcsin(r_h/D) for v₀ above the minimum speed. On the 1-planet course at
  high v₀ the band shifts by the small-angle deflection.
- **The uncertainty exponent** (Grebogi et al. 1983). Draw random shot pairs a distance
  ε apart in (θ, v₀). The fraction f(ε) whose outcomes differ scales as ε^α, and the
  boundary has dimension 2 − α. Expect α = 1 for one planet (a smooth boundary) and
  α < 1 for four planets (a fractal boundary). Fit ε from 10⁻⁶ to 10⁻², and check the
  bottom of that range against float32 rounding (θ ~ 1 has a float32 spacing of
  ~10⁻⁷).
- **Difficulty.** The fraction of the (θ, v₀) grid that sinks, per course. This number
  sets what the step-2 random baseline should score.

*About 40 min.*

### 2. Baselines on held-out courses
Run every baseline on the test set (N = 0…4 here), first for tier 1 (T_max = 4), then
for tier 2 (T_max = 20). Tier 1's plots come in a few minutes.
- **Straight shot:** θ aimed at the hole, v₀ = 1.5.
- **Random:** a uniform (θ, v₀).
- **CMA-ES** (`cma`) from a random start, with budgets of 30, 100, 300, 1000 and 3000
  simulations per course.
- **Exhaustive:** a 128² grid plus a Nelder–Mead polish of the 10 best points, about
  16k shots per course (41M shots for tier 2, ~6 min). This is the ceiling: the fraction
  of courses that can be solved at all. In tier 2 it's a lower bound, because a 128²
  grid can step over fractal slivers.

*Plots:*
1. Success rate vs N for each baseline.
2. CMA-ES success vs budget (log x) for each N, with the exhaustive ceiling as a dashed
   line. This curve becomes the backbone of the headline figure.

*Checks:*
- At N = 0 the straight shot, CMA-ES and the exhaustive search are all ~100%.
- The random baseline's success averages the step-1 "difficulty" fraction over
  courses, within the error.
- Report any courses the exhaustive search can't solve. Keep them in the test set, so
  every method is measured against the same ceiling.

*About 40 min.*

### 3. One-shot policy (REINFORCE)
Here the agent sees the course and picks one shot. That makes it a single-step RL
problem (a contextual bandit), and plain REINFORCE (Williams 1992) is enough to train
it, about 50 lines.
- **Observation:** the hole position relative to the tee, then up to 4 planets
  (Δx, Δy, M, R), sorted by distance to the tee–hole line, zero-padded with a mask bit.
- **Policy:** an MLP (2 × 256) that outputs the mean and log σ of a Gaussian over
  (θ, log v₀), with θ wrapped.
- **Training:** each update draws 4096 fresh courses (N from {0, 1, 2}, half of them
  hard), simulates one sampled shot per course in a single batch, and steps on the
  REINFORCE gradient with a learned value baseline. About 2000 updates, 10–20 min.
- **Sink bonus 1 vs 5.** Train twice: once with the standard reward (+1 for a sink) and
  once with +5. A miss still scores −d_min/D, so a rim-grazing miss is about −0.025
  either way. A bigger bonus should push the policy harder toward sinking rather than
  near misses, at the cost of noisier gradients. Run both in tier 1 first, then
  carry the better one to tier 2.
- **Tiers:** tier 1 (T_max = 4) trains in a few minutes; tier 2 (T_max = 20) starts from
  the tier-1 policy.

*Plots:*
1. Learning curves: test-set success vs update, for the mean action and for a sampled
   action, with bonus 1 and bonus 5 on the same axes. The step-2 baselines are
   horizontal lines.
2. A strip of trajectories on 4 fixed test courses at the milestone checkpoints (0, ⅓,
   ½, ¾ and 100% of training),
   showing random flailing, then roughly aimed shots, then curved shots and slingshots.
3. **Robust or sliver?** The policy's mean shot and its 1σ ellipse drawn on the step-1
   landscape images, next to the CMA-ES optimum.

*Checks:*
- At N = 0 the mean θ matches the direction to the hole to within the hole's angular
  half-width.
- The mean action does at least as well as a sampled one.
- **The prediction.** Measure the width of the sunk basin around each method's shot
  (the largest ε for which f(ε) < 10%). The policy's shots should sit in wider basins
  than the CMA-ES shots. If they don't, say so and look at σ: a policy that has
  collapsed σ to ~0 no longer pays a cost for slivers.

- **Bonus.** Report the sink rate and the mean d_min of misses for both bonuses. If +5
  sinks more often, it was worth the noise. If it doesn't, the d_min shaping already
  separates sinks from near misses well enough.

**Findings so far (2026-11-24, tier 1, 0–2 planets in training):**
- Plain REINFORCE at learning rate 3e-4 collapses about every 200 updates. So does PPO-clip at 3e-4. In each
  collapse the deterministic shot fails on every course at once: Adam's steps (≈ lr per
  weight) move the aim by more than the hole's ±1.4°. PPO-clip at 1e-4 is smooth; 3e-5
  stalls (`results/step3_runs/old/diag_*.csv`).
- With PPO at 1e-4 the aiming spread σ_θ shrank to 0.1° by the end. **Bonus 1** plateaued
  by update ~400 at ~50% of training shots sunk and 34% of the 2500 test courses
  (~48% with 0–2 planets, ~9% with the unseen 3–4). **Bonus 5** tracked it until update
  ~840, then dropped to ~10% in one update and only recovered to 28% on the test set.
  The bigger bonus bought nothing and made training more fragile. **Use bonus 1.**
- Fix for the next run: a floor on the spread, σ ≥ 0.01 rad in θ and 0.01 in log v₀
  (`--sig_min`), so the policy keeps exploring and can recover from a bad update. Not
  yet trained with.
- The "50%" training sink rate is inflated by empty courses (always sunk). On courses
  with planets, `ppo_b1` sinks only ~27%. Its milestone strip shows why: from ⅓ of the way
  on, every shot is fast and nearly straight, at most grazing the blocker. It's a local
  optimum it never leaves.
- **Plateau test (spread floor on):** small 2×256 networks, seeds 0 and 1, stay at ~28% on
  1–2-planet courses. Seed 2 escaped to 64% by update 750 (paused). The **wide 3×512
  network** (seed 0) reaches **85%** on unseen 1–2-planet courses (1 planet 95%, 2 planets
  74%) with one shot, edging past CMA-ES at 100 shots (83%), and was still rising at 2000
  updates. Its strip shows precise bends around the blocker into the hole, but no long
  relay loops yet. So the plateau is a trap that some runs escape, not a limit of the
  task. Tier 1 has no chaos (step 1), so chaos isn't the cause.
- **Seeds (2026-11-26).** Width makes escaping the plateau reliable. On 1–2-planet test courses
  the three wide (3 × 512) runs reach 85% (floor_wide), 94% (wide_s1) and 93% (wide_s2). Small
  networks: seeds 0 and 1 stay at 29%, seed 2 escapes to 78%. 3–4-planet courses stay at 3–11%
  for every run: the fixed-slot network never used slots 3–4, which step 4's Deep Sets fixes.
- **The prediction holds (tier 1).** Policy basins are wider than CMA-ES's for all three wide runs:
  median width 0.0082–0.0104 vs 0.0065 (1.3–1.6×), policy wider on 55–68% of courses, Wilcoxon
  p ≤ 1.4e-8 (`step3_basins.py`, `results/step3_basins_tier1.png`). The spread floor keeps σ at
  0.011, so the policy still pays for slivers. Most of the gain is centering: the CMA-ES first sink
  often sits near a basin edge, while the policy aims mid-band.
- **Tier 2 (T_max = 20), `t2_wide_s1`.** It starts from wide_s1 and needed its Adam moments plus a
  100-update LR warm-up (`--init`, `--warmup`). A fresh Adam destroyed the policy in one update,
  90% → 1%. One transient collapse at update 300 recovered by 350. After 2000 updates it sinks 99.6%
  (1 planet) and 96.2% (2 planets) of unseen courses with one shot. CMA-ES needs ~300 simulations
  for that (85.8% at 100). 3–4 planets: 13% and 4%. Basins: median 0.0104 vs 0.0065, wider on
  72%, p = 6e-75.
- **The policy never enters the chaotic regime.** Every sink of the tier-2 policy lands within 1.4
  time units (median 0.95), far below even tier 1's T_max = 4. The tier-1 policy already scores
  the same under T_max = 20 as under 4. Tier-2 training made the shots faster (median 1.2 → 0.95)
  and better aimed, not longer: the strip (`results/step3_strip_t2_wide_s1.png`) shows the same
  quick bends, no slingshots. CMA-ES's first sinks include 6–12% long flights (> 4). Step 1b's
  fractal boundary only appears for long flights, so a policy with a choice simply avoids it.
- Step 3 is done.

*About 60 min.*

### 3b. Backprop through the physics (analytic gradients)
REINFORCE treats the simulator as a black box. Here the same network is trained by
differentiating straight through Newton's laws: the torch integrator is ordinary tensor
code, so autograd gives ∂(d_min)/∂(network weights) through every leapfrog step. JAX
is not needed for this. A JAX port is an optional extra, only worth it to learn JAX.
- **The differentiable reward.** The sink bonus is a step function with zero gradient,
  so train on −d_min/D plus a smoothed sink score, σ((r_h − d_min)/τ) with τ = r_h/4.
  The closest approach d_min is a minimum over time, which is differentiable almost
  everywhere. It jumps where a shot switches outcome (crash, out, sunk).
- **Memory.** Autograd stores every step: about 5 GB for 4096 shots × 2000 steps in
  tier 1. Tier 2's 10,000 steps need gradient checkpointing (`torch.utils.checkpoint`
  every ~500 steps) or a smaller batch. Use the eager integrator, since the CUDA-graph
  path has no autograd.
- **Prediction.** It works well in tier 1, where the landscape is smooth and the gradients
  are informative, and fails in tier 2, where chaos makes ∂(d_min)/∂θ grow like e^{λt}
  with flight time. That's the "Gradients are not all you need" result (Metz et al.
  2021) on a problem whose chaos step 1b measured directly.

*Plots:*
1. Test-set success vs update for analytic-gradient training and REINFORCE (step 3),
   tier 1 and tier 2 side by side.
2. |∂d_min/∂θ| vs flight time for random shots, tier 2, on a log scale. A straight
   line means exponential growth, and its slope estimates the Lyapunov exponent λ.

*Checks:*
- **Autograd vs finite differences.** On 100 shots, ∂d_min/∂θ from autograd matches
  [d_min(θ + h) − d_min(θ − h)]/2h in float64 for short, non-chaotic flights.
- In tier 1, analytic gradients reach REINFORCE's success rate in fewer updates. If
  they don't, check the gradient variance first.
- The λ from the gradient-growth plot is consistent with the separation growth of
  neighboring trajectories (the same λ that step 5 uses).

**Findings (2026-11-27), `step3b.py`, network 3 × 512, Adam 1e-4, 2000 updates per tier:**
- **How the gradient is taken.** Forward mode, not backprop. Each shot depends only on its own
  (θ, log v₀), so two tangents per shot give the exact per-shot gradient, and one backward pass through
  the network finishes it. The tangent equations are written out by hand and run as a CUDA graph:
  0.6 s per update, versus 7 s with eager forward-mode autodiff. No memory per step, so tier 2 needs no
  gradient checkpointing. They match finite differences to 4e-10 and autodiff to 2e-13 (float64).
- **The prediction fails, both halves.**
  - Tier 1: analytic gradients plateau at **35%** of unseen 1–2-planet courses. REINFORCE (PPO) gets
    85–94% in the same 2000 updates and the same ~22 min.
  - Tier 2 (from the tier-1 policy): it does *not* break. It climbs to **40%**, because its shots stay
    short, like the REINFORCE policy's (step 3).
  - It does slightly better on unseen 3–4-planet courses (12–14% vs 3–11%).
  - `results/step3b_learning.png`.
- **Not gradient variance.** That was the plan's first suspect (`--variance`). Independent batches give
  almost the same gradient: mean pairwise cosine 0.99–1.00, signal-to-noise 6–30, and the top 1% of
  shots carry 3% of the gradient.
- **Partly local minima.** Gradient descent on each missed shot alone, starting from the final
  policy's shot, sinks 54% of the misses (median d_min 0.66 → 0.04); the other 46% stall. CMA-ES
  sinks all of them. So d_min has real local minima (bending round the wrong side of a planet), and a
  deterministic gradient can't hop out of them; REINFORCE's sampled shots can. The other half of the
  gap is the shared network not following gradients that do work per course. Not pursued.
- **Gradient growth (plot 2, `results/step3b_gradients.png`).** For random tier-2 shots, the median
  |∂d_min/∂θ| does *not* grow with flight time; only the tail does (90th percentile ~ e^{0.24 t}). The
  separation of shots still flying grows until t ≈ 10, then falls: the chaotic ones crash or escape
  (step 1b's escape rate is 0.30), which leaves regular orbits behind. The λ check fails: 0.24 from
  gradients vs 0.16 from separation, outside 25%. The chaos here is transient chaos, seen in the tail,
  not a clean Lyapunov exponent for a typical shot.
- Step 3b is done.

*About 50 min.*

### 4. Deep Sets and a curriculum
The step-3 MLP sees a fixed number of planet slots in a fixed order. Replace its
encoder with a **Deep Sets** encoder (Zaheer et al. 2017): ρ(Σ_i φ(planet_i), hole).
It works for any number of planets and ignores their order by construction. Train with
a curriculum (Bengio et al. 2009): start at N ≤ 1 and add a planet each time test
success at the current maximum N passes 60%, up to N = 4.

*Plots:*
1. Success vs N = 0…6 for the MLP (step 3) and the Deep Sets policy, with N ≤ 4 shaded
   as the training range and the exhaustive ceiling for comparison.
2. Success over training, with the curriculum's level changes marked.

*Checks:*
- **Permutation.** Shuffling the planet order changes the Deep Sets shot by 0 (to
  float precision). Measure how far the same shuffle moves the MLP's shot.
- **Ghost planets.** Adding a planet with M → 0 far from the course leaves the shot
  unchanged.
- **Policy + refine.** Start CMA-ES at the policy's shot with a budget of 30 and 100
  simulations. This adds two points to the headline figure. The question is whether a
  good starting guess beats 1000 simulations from a cold start.

**Findings (2026-11-27), `step4.py`.** PPO loop and settings of step 3's wide_s1; Deep Sets with φ of 2 × 256,
ρ of 3 × 512, and a mass gate M/(M + 0.02):
- **Curriculum.** ds_s0 (2000 updates) stuck at level 2: it sank 93% of N = 1 but only 21% of N = 2. With 6000
  updates, ds_s1 reached N ≤ 2 at update 750 and N ≤ 3 at 3100. Tier 2 (t2_ds_s1, 2000 more updates from ds_s1)
  reached N ≤ 4 at its update 850.
- **Success on held-out courses, one shot, N = 0..6** (`results/step4_success_vs_N.png`):
  - Deep Sets, tier 1: 100, 99.8, 76.8, 46.6, 27.6, 5.8, 5.2%. MLP wide_s1: 100, 98, 90, 8, 2.4, 6.6, 6.8.
  - Tier 2: Deep Sets 100, 98.2, 88.0, **81.2, 80.6**, 5.8, 1.8. MLP t2_wide_s1: 100, 99.6, 96.2, 13, 4, 7.4, 7.6.
  - Deep Sets gives up a few points at N = 2 and gains ~70 at N = 3–4.
  - Neither generalizes to N = 5–6. Caveat: the relay layout only goes to N = 4, so those test courses
    use the uniform layout and the test mixes planet count with layout shift.
- **Checks (both tiers): PASS.**
  - Permutation: the Deep Sets shot moves by ≤ 2e-7; the MLP's by a median of 0.31 and up to 1.0.
  - Ghost planet: M = 0 outside the course moves the shot by exactly 0. The mass gate makes it so.
- **Policy + refine**, CMA-ES started at the Deep Sets shot, σ₀ = 0.02:
  - Tier 2 sinks 99.4–99.8% of N = 1–4 within 30 simulations, and 99.8–100% within 100.
  - A cold-start CMA-ES gets 99.2–100% only with 1000. So a good guess beats a cold start with 1000
    simulations, using 30.
  - Tier 1: 81–100% at 30 and 97–100% at 100.
- Step 4 is done.

*About 50 min.*

### 4b. Triple-star challenge
A new course type with three **stars** (massive, M ∈ [0.15, 0.3], bigger and brighter
than planets), plus the usual blocker. Sinking still scores, and the shot earns extra
for **touching** each star on the way. A touch means passing within 2.5 radii of it
without crashing, using `rmin`, the per-planet closest approach the integrators now
record.
- **Reward:** sink bonus + 0.5 per star touched (counted only if the shot sinks) + 1.0
  extra if all three are touched. A miss scores −d_min/D as before, so the sparse
  bonuses sit on top of the usual shaping.
- **Course design:** place the stars so that paths that sink and touch all three exist
  and are interesting. Accept a course only if CMA-ES (budget 3000, star objective)
  finds a sinking shot that touches ≥ 2 stars, and report how many have a
  three-star path. Stars start **static**. Orbiting stars (a real triple system, where
  timing matters) are under Push Harder.
- **Training:** the step-4 Deep Sets policy with a "kind of body" input (planet or star),
  on the star reward, tier 1 then tier 2, with milestone checkpoints.

*Plots:*
1. A rendered gallery of the best paths: stars glowing, touched stars flashing.
2. Distribution of stars touched by sinking shots: CMA-ES at several budgets vs the
   policy.

*Checks:*
- **Touch detection.** On hand-built shots, `rmin` matches the closest approach
  measured from a recorded trajectory, to within one step's travel.
- **Reward accounting.** The total reward equals the sum of its parts on a table of
  sample shots: sink only, sink + 1 star, sink + 3 stars, a miss that touches stars
  (no bonus).
- The policy's star count never exceeds CMA-ES@3000's on the same course by more than
  noise. If it does, recheck the touch rule.

**Findings (2026-11-27), `step4b.py`:**
- **Courses.** Of 900 candidate courses, CMA-ES@3000 (star objective) finds a sink touching ≥ 2 stars on 39.7%
  (tier 1) and 73.4% (tier 2), and all three on 5.1% and 26.0%. Each test set is the first 300 accepted.
  Long flights make the star tour possible.
- **Policy.** Deep Sets with a kind input, started from step 4's ds_s1 (new weights zero), PPO with a 200-update
  warm-up, 3000 updates in tier 1, then 2000 in tier 2. It sinks **77.7% (tier 1) and 84.7% (tier 2)** of test
  courses with one shot, but **always with no stars touched**. CMA-ES@3000 sinks 100% of the same courses and
  touches all three on 11.7% / 36.3% (2.7% at 100 shots in tier 2).
  The policy found the safe sink and never the star bonus. Star paths are thin loops (gallery), and a policy
  whose spread is floored at 0.01 rarely samples one; the bonus only pays if the shot also sinks. Not pursued
  (possible next step: bigger sampled spread, or a curriculum on the star reward).
- **Checks (both tiers): PASS.** rmin equals the closest approach along the recorded path exactly. Reward = sum
  of parts in all five categories. The policy never touches more stars than CMA-ES@3000 (0.0%).
- **Plots:** `results/step4b_gallery_tier{1,2}.png` (CMA-ES's three-star loops vs the policy's straight sinks) and
  `results/step4b_stars_tier{1,2}.png`.
- Step 4b is done.

*About 60 min.*

### 5. Steering in flight (PPO)
**Dropped (2026-11-27, Carter's call):** steering in flight defeats the purpose of the game, which is one shot.
The headline figures (step 6) leave this method out.

Now the launch is imperfect and the agent steers. Each episode launches the step-4
policy's shot with a "mishit" (θ off by 1–3°, v₀ off by 2%). Then the agent fires
thrust every 10 integrator steps (Δt = 0.02, so 200 decisions per flight) with
|a| ≤ a_max, from a total Δv budget B.
- **Observation (in the ball's frame):** the ball's velocity, the hole's relative
  position, the 4 nearest planets (Δx, Δy, M, R), the fuel left, and the time left.
- **Reward:** +1 for sinking plus 0.5 × (fuel left / B), and −0.5 for a crash. Add a
  potential-based shaping term γΦ(s′) − Φ(s) with Φ = −(distance to hole)/D. Ng, Harada
  & Russell (1999) showed that shaping of this form leaves the best policy unchanged.
- **Training:** SB3 PPO on a batched `VecEnv` of 256 courses, about 10⁷ decisions,
  about 30 min. Train once per B ∈ {0.05, 0.1, 0.2, 0.5}, or once with B as an
  observation drawn at random each episode.

*Plots:*
1. Success vs B. At B = 0 it equals the mishit one-shot success, and a greedy "thrust
   toward the hole" controller is drawn as a comparison line.
2. Two or three trajectories with thrust arrows, showing the mishit path (dashed) and
   the corrected one.
3. **When does it fire?** A histogram of thrust against time in flight, with the times
   of close approaches to planets marked.

*Checks:*
- At B = 0 the agent can't do anything, so its success matches the mishit baseline
  exactly.
- At large B it at least matches the greedy controller.
- **The physics prediction.** In a chaotic flight a small push grows as e^{λt}, so a
  correction is cheapest early and just before a close approach. Expect the thrust
  histogram to be front-loaded and to peak ahead of close approaches. Measure λ from
  the separation of neighboring trajectories and compare.

*About 75 min.*

### 6. Headline figures
1. **Success vs simulations per course** (log x) on the hard test courses with
   N = 2–4. Plot random, CMA-ES at each budget, the exhaustive ceiling, the one-shot
   Deep Sets policy (1 simulation), policy + refine (31 and 101), and the in-flight
   controller (1 simulation plus fuel, labeled with its B).
2. **A GIF** of the agent's shot on a 4-planet course, with the CMA-ES shot alongside
   it.
3. One paragraph that answers the question: how many simulations of per-course search
   the trained policy is worth, and whether it learned robust basins.

**Findings (2026-11-27), `step6.py`. The answer:**
- On held-out 2–4-planet courses in the full game, the one-shot Deep Sets policy sinks **83.3%**. CMA-ES
  searching each course from scratch reaches that at **~100 simulations** (83.3% at 100; 29.6% at 30), and
  ideal random shots at ~250.
  - So one forward pass of the network is worth about a hundred simulated shots of search.
  - Used as a starting guess it gets better still: policy + CMA-ES reaches 99.7% within 30 simulations,
    where CMA-ES alone needs ~300.
  - The slot MLP is worth far less here (37.7%), because it never learned 3–4 planets.
- **Robust basins: yes, modestly.** Its shots sit in basins 1.3–1.6× wider than CMA-ES's first sinks (step 3,
  both tiers, Wilcoxon p < 1e-8), mostly by aiming mid-band. It also never flies into the chaotic long-flight
  regime (every sink lands within 1.4 time units), so it avoids the fractal slivers entirely.
- **Figures:** `results/step6_headline.png`, and the movie `results/step6_shot.mp4` (a 4-planet course; the
  policy's one shot next to CMA-ES's shot found after 319 tries). The GIF is 9 MB and kept local; the MP4 is
  72 kB. The in-flight controller is absent: step 5 was dropped.
- Step 6 is done, and with it the plan (step 5 dropped).

*About 45 min.*

## Push Harder

- **Orbiting triple star.** Put the three stars of step 4b on a real (hierarchical or
  Lagrange) triple orbit, so the potential changes with time and the launch moment
  becomes part of the action.
- **Hard mode: black holes** (after step 4). Add black holes of varying mass using the
  Paczyński–Wiita potential Φ = −GM/(r − r_s), r_s = 2GM/c², with c ≈ 5 in game units
  so r_s is visible on the course. A ball that gets inside about 2 r_s is captured.
  That's a soft, speed-dependent hazard much larger than the horizon, and close
  passes swing the ball round by much larger angles than a planet does. Check first:
  rerun the step-0 energy and dt vs dt/2 checks with black holes present (the dynamical
  time at 2 r_s is ~8GM/c³ ≈ 0.06 for M = 1, so dt = 2e-3 gives ~30 steps per pass).
  Rendering: lens the starfield behind each black hole by 4GM/(c²b) (arcs and an
  Einstein ring around a dark shadow) and add a tilted accretion disk. RL questions:
  does a planets-only policy generalize to black holes, and with them in training
  (a "kind of object" input to the Deep Sets encoder), does it learn to use the
  big swings or to avoid them?

- **A JAX port.** Rewrite the integrator in JAX (`lax.scan` + `jax.checkpoint`) and redo
  step 3b, to compare speed and memory with torch autograd.
- **Why not backpropagate through the physics?** (Now step 3b.) The torch integrator is
  differentiable, so ∂(d_min)/∂θ exists. Show that its norm grows like e^{λ T} with
  flight time, which makes gradient training unstable in exactly the chaotic courses
  (Metz et al. 2021, "Gradients are not all you need"). Then compare gradient training
  against REINFORCE on N = 1 courses, where gradients are fine, and N = 4, where they
  aren't.
- **Moving moons.** Put planets on circular orbits, so timing matters and the
  observation includes their phases.
- **A soft landing.** Require the ball to arrive below a speed cap. With thrust this
  becomes a rendezvous problem.
- **Human vs agent in the browser.** Export the Deep Sets weights to JSON, run the
  integrator and the policy in JavaScript, and let a person play the same course
  against the agent. This could become a portfolio piece.
- **Real mission design.** Use the restricted three-body problem for low-energy
  Earth–Moon transfers (ballistic capture), or launch-date selection for a grand tour
  using the final-arc ephemeris.

## References (from memory, verify by DOI before relying on them)

- Williams 1992, Machine Learning 8, 229 (REINFORCE).
- Schulman et al. 2017, arXiv:1707.06347 (PPO).
- Raffin et al. 2021, JMLR 22, 268 (Stable-Baselines3).
- Ng, Harada & Russell 1999, ICML (potential-based reward shaping).
- Zaheer et al. 2017, NeurIPS (Deep Sets).
- Bengio, Louradour, Collobert & Weston 2009, ICML (curriculum learning).
- Hansen & Ostermeier 2001, Evolutionary Computation 9, 159 (CMA-ES).
- Grebogi, McDonald, Ott & Yorke 1983, Phys. Lett. A 99, 415 (final-state sensitivity,
  the uncertainty exponent).
- Bleher, Grebogi & Ott 1990, Physica D 46, 87 (chaotic scattering).
- Metz, Freeman, Schoenholz & Kachman 2021, arXiv:2111.05803.
