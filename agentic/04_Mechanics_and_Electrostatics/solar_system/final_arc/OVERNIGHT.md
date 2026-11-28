# Overnight log, 2026-11-20 (final arc step 5 launch, steps 1–2 build)

## Summary (written 09:05 after the machine rebooted for a Windows update at 03:47)
- **Done and committed:** step 4b (c381037); step 5 run setup + hybrid speed fix (4660282); step 1, hot disk
  (6bf73b7); step 6, GR + Mercury figure (4768cec, c707a2b).
- **Runs:** arm C (8 seeds) and arm B (seeds 1–4) reached 0.2 Myr of 20; checkpoints at 0.2 Myr are intact, so
  only ~0–40 min of compute per run was lost. Resume with the same launch commands plus `--resume`.
- **Open:** energy budget −5e-5 to −1e-4 at 0.2 Myr in both arms, vs −5e-6 for Rung 6 at the same time. The
  check run (Rung 6 seed 1 ICs with the new code) died before reaching 0.1 Myr; rerun it.
- **Deferred:** step 2 (needs vapor transport that doesn't exist yet; step 1 puts the silicate line at 0.2–0.3 AU).


Running notes; the morning summary goes at the top when the loop stops (~08:45).

## Decisions
- Arm B control: **1.87 Mearth** of solids inside 1.5 AU (Mercury–Earth), user's call. The Rung 6 disk is
  multiplied by 3.62 inside 1.5 AU (a step at 1.5 AU; Rung 6's disk outside). Embryos are recomputed from the new
  Σ_s: 34 embryos instead of 47, planetesimals 0.0152 instead of 0.0119 Mearth. Bodies inside 1.5 AU at t = 0 total
  2.00 Mearth, not 1.87: embryos just inside 1.5 AU are sized from feeding zones that reach past it (Rung 6: 0.61
  in bodies vs 0.52 in the disk).
- Fragment mass = the run's planetesimal mass.

## Log
- 01:19 Committed step 4b (c381037).
- 01:20 `final_arc/run_rung6c.py` (Rung 6 ICs, bit-identical per seed; options --fragment, --no-giant,
  --inner-mass, --ecc-scale) and `launch_rung6c.sh`. NumPy 2 fix: np.trapz → np.trapezoid.
- 01:28 10 kyr smoke run (seed 1, Rung 6 disk, fragmenting): clean, ICs match Rung 6 seed 1 exactly, but 2.4× slower
  than without spare slots (2.06 vs 0.87 ms/step): the 1000 dead slots sat in the pair loops.
- 01:40 Fix in `nbody/hybrid.py`: far_accelerations and the encounter search loop over live bodies only (same order,
  so bit-identical: checked against the pre-fix code over 3000 steps with and without spares). Spares now cost 3%.
- 01:45 Launched arm C (seeds 1–8, `--planetesimals 200 --inner-mass 1.87 --fragment`).
- Pre-existing: `rung5_planet_formation/test_disk.py` fails under NumPy 2 (np.trapz), unrelated to tonight.
- 01:52 Memory is the binding constraint, not cores: 0.55 GB per run (numba/LLVM), ~4 GB free with VS Code
  holding ~6 GB. Launched arm B seeds 1–4 (`--planetesimals 200 --inner-mass 1.87`). Seeds 5–8 and the removal runs
  wait for memory. Bodies inside 1.5 AU at t = 0 vary by seed (1.70–2.09 Mearth): planetesimal sampling noise.
- 01:55 **Step 1 done (uncommitted)**: `nbody/disk_thermal.py`, `test_disk_thermal.py` (9 pass), `disk_thermal_map.py`
  → `plots/disk_thermal.png`. Choices: steady-disk Σ = Ṁ/3πν solved with T (ν ∝ T), capped at Toomre Q = 1
  (without the cap the infall-era steady Σ put tens of Msun inside 10 AU and the silicate line at >10 AU);
  κ_dust = 3 cm²/g, dust destroyed above 1500 K (thermostat); Ṁ = Rung 4b infall (tail continued analytically) + Rung 5
  disk rate, continuous. Bug caught by a test: I first used M★ = 1; our star is 0.816 Msun.
  **Result:** silicate line beyond 1 AU only from 10 to ~80 kyr (κ = 1–10: 73–87 kyr), peak 6–10 AU at 15 kyr (an
  upper bound: Q = 1 is the densest allowed disk); at 1 Myr 0.19–0.32 AU (passive law: 0.08 AU). Snow line at 1 Myr:
  2.9 AU (passive 2.7). The hot phase is ~5× shorter than Morbidelli et al.'s 0.4 Myr, as the plan expected.
- 01:58 **Step 2 deferred to the user.** The plan assumed `pebble_disk.py` already transports ice vapor ("the
  snow-line analogue already passes"); it does not (ice inside the snow line is deleted and tallied). Rock vapor needs
  a new vapor-transport scheme (design decisions), and step 1 says the silicate line sits at 0.2–0.3 AU during the
  whole pebble era, so steps 2–3 could at most make a rock ring inside Mercury's orbit. Worth deciding together
  whether to do 2–3 at all (arm A would then be skipped per the plan's own rule, with the ledger entry "our collapse
  ends too fast for a hot phase").
- 02:00 **Step 6 started instead** (independent of 1–5; talk-ready): `nbody/solar_system.py` (Standish J2000
  elements, DH Wisdom–Holman, GR potential −3(GM)²/(c²r²) of Nobili & Roxburgh 1986 — NOT yet checked against
  Saha & Tremaine 1994 as the plan asks; the precession test is the physical check), `C_LIGHT` in units.py,
  `test_gr.py` (5 pass). Bug caught by the energy check: the second DH jump reused the pre-drift momentum (2% energy
  error → 3e-8 after the fix).
  **Results:** isolated Mercury + GR: 42.981″/cy (analytic 42.98). Full Solar System, 1800–2050 window: 529.1″/cy
  Newtonian (Clemence: 531.6; 0.5% low, likely because Standish's mean elements are used as osculating ICs),
  572.1″/cy with GR (Standish's fitted rate: 577.7). GR's share over 1000 yr: 42.94″/cy.
  1 Myr / 1e8-step energy run (`gr_long.py`) running; figure script `gr_mercury.py` waits for it.
- 02:35 Slowdown found: the background pytest (a numba-parallel Rung 5 test) took 21 cores, load 45 on 32 cores, so
  the 12 runs got ~60% of a core each for the first 55 min. Killed it; rerunning only the hybrid-relevant tests
  (rung5 test_integrator/test_gas, rung6, final_arc) with NUMBA_NUM_THREADS=2.
- 03:09 Tests: hybrid-relevant suites pass (91; plus Rung 5 test_gas/test_disk 23 after np.trapz → np.trapezoid in 6
  files). Committed 4660282 (run setup + hybrid loop fix + NumPy 2), 6bf73b7 (step 1), 4768cec (step 6 code).
- 03:15 **Step 6 figure** `plots/gr_mercury.png`: 1 Myr / 1e8 steps with GR in 47 min (under load), |dE/E| ≤ 4e-8,
  first/last-10% means −9.65e-9 / −9.58e-9 (no secular drift). Step 7 (Lyapunov, ~100 runs of this) costs ~1 h per
  Myr per core: feasible. Rosette inset: Mercury alone with GR × 3e5.
- 03:09 First run progress (0.1 Myr, after ~65 min incl. the contention): all 12 healthy. Collisions so far mostly
  mergers; arm C has 2 partial-accretion and 3 hit-and-run outcomes, debris all below one fragment mass (0 slots
  used). **Energy budget −2e-5 to −6e-5 at 0.1 Myr in both arms**, vs −3e-6 for Rung 6 seed 1 at 0.1 Myr. Check
  running: Rung 6 seed 1 ICs with tonight's code for 0.1 Myr (`_check_run.py` → `data/check/`), to separate a code
  change from the denser disk.

## Night of 2026-11-21
- 02:00 Resumed all runs from 0.2 Myr; launched arm B seeds 5–8. 02:20 New checkpointing (every 10 min of wall time
  + on SIGTERM; `pause_rung6c.sh`, commit 23ca8d1), tested on a throwaway run (stop at 0.01 Myr, resume OK). All 16
  runs handed over to it right after their next checkpoint (02:46–03:20), no work lost.
- 03:39 **Energy check verdict: the code is fine.** Rung 6 seed 1 ICs with tonight's code: budget −4.7e-6 at 0.1 Myr,
  vs −3.2e-6 in the original Rung 6 run (not bit-comparable: early Rung 6 ran an older integrator, see memory note).
  Same order, so the 10–20× larger budget in arms B/C (−1.1e-4 to −1.4e-4 at 0.3–0.4 Myr, growing ~4e-4/Myr so
  far) comes from the 3.6× denser inner disk, i.e. more and harder embryo encounters. Watch whether the growth
  slows as the encounter rate falls; if it stays linear it reaches ~1e-3 by a few Myr.
- 03:40 Queued removal runs, batch 1: no giant (seeds 1–4, `--no-giant`, arm C settings).
- 04:25 All 20 runs healthy, no swapping (4.7 GB available before batch 2). Budget growth in B/C slowing
  (seed 1 B: −1.4e-4 at 0.3 Myr → −1.7e-4 at 0.4). Queued removal batch 2: no planetesimal swarm (`--planetesimals 0`,
  seeds 1–4) → 24 runs.
- **Timing correction:** Rung 6 seed 1 took 14,406 s to 1 Myr and 50,660 s to 5 Myr (the "22,000 s" I quoted earlier
  was only the last segment after a restart; the log's clock resets on resume). 20 Myr ≈ 3–4 days of wall time per
  run; arms B/C are at 0.4–0.5 Myr after ~3 h. Running only overnight (~10 h/night), arms B/C need ~7–8 nights,
  past the 12/8 talk. Options for the user: run during the day too when the laptop can stay put, cut the runs to
  10 Myr (most growth is done by then in Rung 6), or fewer seeds.
- 05:16 24 runs healthy, 2.9 GB available: queue on hold (next: ecc ×3). **Energy clue:** the no-giant runs (arm C
  disk) have budgets −1e-6 to −4e-6 at 0.1 Myr, vs ~−5e-5 for the same disk with the giant, and Rung 6's disk with
  the giant had −3e-6. So the larger error needs the denser disk *and* the giant. Candidates to check in daytime:
  (a) the rescaled disk shifts embryo positions beyond 1.5 AU too (the spacing walk starts at 0.7 AU), possibly
  near a giant resonance; (b) planetesimals the giant flings onto plunging orbits (the Rung 6 seed-4/6 jumps).
  A per-chunk energy trace from a checkpoint would locate it.
- 06:16 24 runs healthy (2.9 GB available, queue still held). **Energy clue 2:** the no-swarm runs (embryos only,
  arm C disk, with giant) have −1.5e-4 to −3.5e-4 at 1.2–1.6 Myr, so planetesimals are not the cause: it is
  embryos + giant in the rescaled disk. Points to candidate (a), the embryo layout beyond 1.5 AU relative to the giant.
- 12:00 **Summary of the night.** 24 runs healthy all night (no crashes, no swapping; memory kept the queue at two
  removal batches). Progress: arm B 1.0–1.5 Myr, arm C 1.2–1.6 Myr, no-giant 0.8–0.9 Myr, no-swarm 6.2–7.8 Myr (of 20).
  Energy budgets: B/C −2e-4 to −4e-4 and still growing ~1e-4/Myr; no-giant ~−2e-5; no-swarm −5e-4 to −8e-4.
  Runs left running at the user's request; `./pause_rung6c.sh` pauses them losslessly.

## 2026-11-21, day
- Runs continue in the daytime (user). Bug fixed (9a80f60): `--planetesimals 0 --fragment` had m_frag = 0, i.e.
  perfect mergers, so the 04:25 "no-swarm" batch (`rung6c_seed*_inner1.87_frag`, despite the name) is **no swarm,
  perfect mergers**: a removal from arm B, not C. Kept; paused at 6.5–8.3 Myr to free memory for the classifier,
  to be resumed. Correct no-swarm-with-fragmentation runs (m_frag = 0.01515 Mearth, arm C's) are queued.
- **Energy trace** (`energy_trace.py`, arm B seed 1 from 1.5 Myr, every 20 steps): over 20 kyr the budget drifts
  −9.8e-6 (−4.5e-4/Myr), smooth: no discrete events (largest sample-to-sample jumps ±1e-7, both signs), drift
  uncorrelated with embryo encounters (r = 0.09) or approaches to the giant (r = 0.05). Pericenter substepping was
  active in 100% of samples. **Same 5 kyr with the plain step (no substeps): −7e-8, vs −4.4e-6 with substeps.**
  So the secular drift is `step_resolving_pericenters`' substepped drift, which interpolates the star's reflex
  momentum linearly across the step and is not symplectic. Disk + giant matter only because they keep more bodies
  on high-e orbits with fast pericenters. Rung 6 carried the same term after its 7–9.6 Myr code switch. Projected
  to 20 Myr: ~1e-3 at most. Fix options for the user (not changed mid-run).
- **Fix: `hybrid.step_nested`** (user chose "fix for the queued runs"). When any body needs k pericenter substeps,
  the whole Kepler + jump part of the step runs at dt/k for every body (Kepler for free bodies, the RK integrator
  for encounter groups), with the exact current total momentum in each jump: plain Wisdom–Holman at a finer inner
  step, symplectic. k = 1 is bit-for-bit the standard step. Tests (`test_nested_step.py`, 5 pass): Rung 6's
  fine-timestep and plunging-planetesimal bars; 3-body drift −9.9e-8/kyr vs −2.5e-7 old. **Real checkpoint (arm B
  seed 1, 5 kyr): −2.3e-8 vs −4.4e-6 old, −7e-8 plain.** Cost about the same as the old step. `run_rung6c.py
  --nested`; runs tagged `_nested`. Caveat for the removal test: the running arms B/C use the old step, so
  removal runs launched with `--nested` differ from their reference by the integrator too (energy drift ~1e-3 vs
  ~1e-5 by 20 Myr).
- Note to self: diagnostics run outside the production scripts must set NUMBA_NUM_THREADS=1 while runs go (a
  probe without it ran ~100× slow and stalled 45 min).
- 15:10 Queued removal batch 3 launched: eccentricities ×3 (`--ecc-scale 3 --nested`, seeds 1–4), on the new step.
- 20:55 Swap watchdog paused the ecc ×3 batch losslessly (swap free 1 GB, during classifier step-4 work); 21:20
  resumed (9.3 GB RAM available, no swap traffic: the swap holds stale pages), watchdog re-armed at 0.5 GB.
- 2026-11-22 Removal batch 2 (no swarm, perfect mergers) reached 20 Myr. Queued batch 4: eccentricities x1/3 (`--ecc-scale 0.333 --nested`, seeds 1-4).
- 2026-11-22 03:35 Queued batch 5: no swarm WITH fragmentation (m_frag = 0.01515 Me) on the new step (`--planetesimals 0 --fragment --nested`, seeds 1-4). 32 runs now on 32 cores, 7.2 GB available before launch.
- 2026-11-22 04:33 All 32 running, 5.2 GB available. Finding: the nested step does NOT fix the no-swarm drift. Batch 5 (nested) tracks the old no-swarm runs: seed 3/4 at 0.5 Myr -1.3e-4/-1.5e-4 vs old -1.4e-4/-1.7e-4 (only the first 0.1 Myr is ~2x better). Pl200 nested runs stay ~1e-7-1e-6. So the no-swarm error is a second source, not pericenter substeps (consistent with the earlier guess: big embryos beyond 1.5 AU vs the giant). Not chased overnight (cores full; needs approval for a diagnostic).

## 2026-11-22 noon summary
- 32 runs going all night; no crashes, no swap pressure (~5 GB available). Nothing new queued after 03:35 (all planned batches running).
- Progress (of 20 Myr): arm B 4.5-6.3 Myr, arm C 4.3-6.2, no-giant 3.7-4.1, no-swarm frag nested 4.2-4.8, ecc x3 nested 1.4-1.6, ecc x1/3 nested 0.6-0.7. Old no-swarm (perfect mergers) finished at 20 Myr.
- Energy: arm B/C (old step) -5e-4 to -1e-3 and still growing; nested pl200 runs (ecc x3, x1/3) 1e-8 to 5e-6; no-giant 7e-6 to 1.3e-4.
- No-swarm frag nested: seed 1 -2e-6, seeds 2-4 -1.1 to -1.4e-4, flat since ~0.5 Myr: a one-off early event, not drift, and not the pericenter substeps. Proposed diagnostic (needs approval): fine energy trace of seed 3 over 0-0.5 Myr.
- Classifier: catalog-color point-source rerun done (uncommitted, awaiting approval).
- 2026-11-22 afternoon: no-swarm energy diagnostic (seed 3, 0-350 kyr fine trace from t = 0, ic_checkpoint.py): reproduces production exactly; loss is NOT collisions (3e-9), giant approaches, embryo pairs or pericenters; it accrues gradually in windows (0-50, 160-170, 205-215, 230-316 kyr) and is ~0 at 50-160 kyr. Pending: dt/2 rerun of 0-50 kyr (TRACE_DT_DIV=2) to split truncation error (expect 4x drop) from a budget bug; killed by the pause, rerun on resume. All runs paused losslessly (./pause_rung6c.sh).

## Night of 2026-11-28: steps 7 and 8 started (user: "start step 7 and fill cores overnight")
- 02:40 **Step 7** (`lyapunov.py`, tests `test_lyapunov.py` pass: bitwise determinism, exact chunking, shift): 12 runs
  of the step-6 system (GR, dt 0.01 yr): reference + Earth shifted by 1e-14..1e-6 AU (one per decade) to 50 Myr, and
  a dt/2 pair (reference + 1e-10) to 25 Myr. One shared reference works because the integrator is deterministic.
  Measured 32 min per Myr per core: ~27 h per run. Note: Earth's orbital shear spreads a finite delta along-track
  by ~1e7 delta per Myr before chaos, so large deltas saturate within ~1 Myr; the small ones show the exponential.
- 03:25 **Step 8** (`longterm.py`): final step-5 systems cut to surviving embryos + giant (planetesimals and fragments
  dropped, perfect mergers: stated approximations), Rung 6c's integrator and 0.0432 yr step, to 100 Myr, plus a
  shadow copy (1e-10 AU) per system. Trial: 0.2 Myr, dE/E 5e-8, ~20 min per Myr (~33 h per copy).
  `night_queue.sh` fills free slots (<= 31 processes, >= 3 GB RAM) as solar runs finish; full model first.
- Everything pauses at 08:30 (STOP_AT; checkpoints) so the PC is free in the daytime; `launch_lyapunov.sh` and
  `night_queue.sh` resume from checkpoints the next night.
