# Overnight 2026-11-27: what ran, what's committed

Nothing is pushed. To publish, push both repos from VS Code:
- **COMP2026:** 16 commits ahead of origin. That's 13 from tonight (f3aeb96 … 015f476) and 3 from before.
- **Portfolio:** 12 commits ahead. That's 11 from tonight (21e7712 … 3b9e489) and dab9181 from before.

## Solar (still running)

- 26 runs active under the monitor; ecc×3 stays paused.
- 6 Rung 6c runs are finished: the no-swarm runs (seeds 1–4) and the nested no-swarm runs (seeds 2, 3).
  - The nested no-swarm runs, seeds 1 and 4, are at 15.6 and 17.6 Myr.
  - The other arms were at 3–19 Myr at the last check.
- **Bug fixed before resuming:** `resume_all_rung6c.sh` would have restarted the two finished nested runs from
  scratch (a finished run has no checkpoint), and ~13 h later overwritten their results.
  - `run_rung6c.py --resume` now exits if the result exists and the checkpoint doesn't.
  - ecc×3 is launched only with `WITH_ECC3=1`.
- Solar results stay off the site until the runs finish.

## Defects: steps 0–6 done (the complete Z₂ / domain-wall story)

| Step | Result | Checks |
|---|---|---|
| 0 | T = 1.4 stiffness error bars are honest; the L = 16 value is finite size | 6/6 |
| 1 | Ising checkerboard engine + L = 512 quench movie. **Checkerboard Metropolis has wrong dynamics** (walls shrink as t^-0.8); switched to Glauber (t^-1/2) | 6/6 |
| 2 | z = 2.121 ± 0.031 (ref 2.167); Binder crossings at T_c, U* = 0.61 | 4/4 |
| 3 | Kibble–Zurek: a = **0.316 ± 0.019** (theory 0.316); collapse; Hubble cooling matches | 5/5 |
| 4 | Droplets ∝ R²; Porod; T = 0 stripes 37% (≈1/3); Kawasaki engine, Huse extrapolation 0.318 → 1/3 | 8/8 |
| 5 | Slow quench: surviving walls ∝ τ_Q^-0.47; naive KZ overcounts by up to 3.6×; a model from steps 3–4 predicts within 20% | 5/5 |
| 6 | Relativistic walls in an expanding universe; Zel'dovich table (1 TeV walls dominate at ~1.4 h) | 3/4 |

**Step 6's scaling check fails.** The wall density falls as η^-0.87 to η^-0.90, against 0.99 in the
literature. It is not box size (8192² was used), and one run over a factor of 3 in η can't separate slow
convergence from a real difference. Possible next step, not done: several seeds and a longer range.

Other places where the plan text needed changes, each written up in Defects_Final_Arc.md:
- **3×3 → 4×4 detailed-balance test:** a checkerboard needs even L.
- **ξ₂ estimator:** the plan's two-point ξ₂ formula is noise at L = 512, so ξ₂ is an Ornstein–Zernike fit instead.
- **Fit windows:** some were moved to avoid finite size.

**Stopped at step 6 on purpose:** the plan calls steps 1–6 a complete Z₂ project, and step 7 (XY / U(1)) starts
the second half. It needs your sign-off.

## Gravity golf: steps 3, 3b, 4, 4b done

- **Step 3, tier 2 (long flights):** one shot sinks 99.6% / 96.2% of unseen 1- / 2-planet courses. The policy never
  flies longer than 1.4 time units, so it avoids the chaotic regime altogether.
- **Step 3b, backprop through the physics:** the plan's prediction fails both ways.
  - Analytic gradients plateau at 35% (tier 1) and 40% (tier 2); REINFORCE gets 85–98%.
  - Gradient variance is not the cause (batch cosine ~1). Partly local minima.
  - The Lyapunov consistency check fails: the chaos here is transient, and shows only in the gradient tail.
- **Step 4, Deep Sets + curriculum:** **81% of unseen 3- and 4-planet courses** in one shot (the slot MLP gets 4–13%).
  - Permutation and ghost-planet checks pass.
  - Starting CMA-ES at the policy's shot sinks 99.5% within 30 tries; a cold start needs 1000.
  - N = 5–6 still fails. Caveat: those test courses use a different layout.
- **Step 4b, triple-star:** the policy sinks 85% but never touches a star. CMA-ES@3000 finds three-star loops on
  36% (tier 2). The gallery is the prettiest picture in the project.

**Stopped before step 5** (in-flight steering, PPO, ~75 min of building).

## Sky classifier

No new runs. The remaining plan step is 6 (website, talk and interactive field browser).

## Things that went wrong overnight

- **Yesterday's stuck waiters:** they used `pgrep -f` with a pattern that matched their own command line.
  That left ~5.5 h of idle compute before you checked in last night.
- **Tonight:** I killed my own shell once with a similar `ps | grep`. It was caught and redone, with no effect on any run.
