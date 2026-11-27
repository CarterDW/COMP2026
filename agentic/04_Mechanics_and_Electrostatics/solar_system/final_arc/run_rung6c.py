"""Final arc, step 5 (Rung 6c): the Rung 6 runs with collision outcomes (Leinhardt & Stewart 2012) instead of perfect
mergers, and the removal variants.

The initial conditions are built exactly as in rung6_terrestrial/run_terrestrial.py (same random draws per seed), so
each seed is paired with its Rung 6 run. Changes:
  --fragment          collisions through hybrid.step_fragmenting, fragments of the planetesimal mass (0.0119 Mearth)
                      in N_SPARE preallocated slots, placed after the planetesimals and before the giant (the giant
                      stays last, as nbody.genealogy expects); the log has hybrid.LOG_COLS_FRAG columns
  --no-giant          the giant's slot is kept but dead and massless from t = 0 (removal test)
Everything else (20 Myr, 0.0432 yr step, 10 kyr snapshots, star/ejection radii, energy budget) is Rung 6's.

    python path/to/run_rung6c.py --seed N --planetesimals 200 --fragment [--no-giant] [--myr T] [--resume]
"""
import os
import signal
os.environ["NUMBA_NUM_THREADS"] = "1"                 # one core per run: many seeds side by side
import sys
import time
from pathlib import Path
import numpy as np
from numba import njit
import nbody.hybrid as hy
from nbody.viscous_disk import solid_surface_density, isolation_mass
from nbody.units import G, M_EARTH

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "rung5_planet_formation"))
from initial_disk import planet_forming_disk, T_START          # noqa: E402  (Rung 5's disk handoff)


def option(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


SEED = int(option("--seed", 1))
T_RUN = float(option("--myr", 20)) * 1e6
N_PL = int(option("--planetesimals", 0))
M_INNER = float(option("--inner-mass", 0))       # Mearth of solids inside R_MATCH; 0 keeps the Rung 6 disk
ECC_SCALE = float(option("--ecc-scale", 1))      # embryo e and i scale (gas-era damping proxy)
TAG = f"rung6c_seed{SEED}" + (f"_pl{N_PL}" if N_PL else "") + (f"_inner{M_INNER:g}" if M_INNER else "") \
    + ("_frag" if "--fragment" in sys.argv else "") + ("_nogiant" if "--no-giant" in sys.argv else "") \
    + (f"_ecc{ECC_SCALE:g}" if ECC_SCALE != 1 else "") + ("_nested" if "--nested" in sys.argv else "")
NESTED = "--nested" in sys.argv                  # hybrid.step_nested instead of the interpolated pericenter substeps
OUT, CHECKPOINT = HERE / "data" / f"{TAG}.npz", HERE / "data" / f"{TAG}_checkpoint.npz"
PARTIAL = HERE / "data" / f"{TAG}_checkpoint_partial.npz"
(HERE / "data").mkdir(exist_ok=True)
R_IN, R_OUT, R_STAR_HIT, R_EJECT = 0.7, 4.0, 0.2, 100.0
RHO_ROCK = 3.0 / 5.94e-7                                         # 3 g/cm^3 in Msun/AU^3
rng = np.random.default_rng(SEED)

giant = np.load(HERE.parent / "rung5_planet_formation" / "handoff.npz")
FRAGMENT, NO_GIANT = "--fragment" in sys.argv, "--no-giant" in sys.argv
N_SPARE = 1000 if FRAGMENT else 0
M_star = float(giant["M_star"])
mu = G * M_star
disk = planet_forming_disk()
grid = np.linspace(R_IN, R_OUT, 4000)
sigma_s = solid_surface_density(grid, disk.sigma(grid, T_START))
R_MATCH = 1.5                                    # arm B: the Solar System's 1.87 Mearth (Mercury-Earth) inside 1.5 AU
inner = grid < R_MATCH
M_inner_rung6 = np.trapezoid(2 * np.pi * grid[inner] * sigma_s[inner], grid[inner])
if M_INNER:
    sigma_s[inner] *= M_INNER * M_EARTH / M_inner_rung6           # a step at R_MATCH; outside it, Rung 6's disk
EMBRYO_SHARE = 0.5 if N_PL else 1.0                              # fraction of the local solids in embryos
N_PL_REF = 200                                                   # the swarm of the full model (arms B/C)


def embryo_walk(share):
    """Embryos at `share` of the local isolation mass, 10 mutual Hill radii apart, from R_IN to R_OUT."""
    a_list, m_list = [], []
    a = R_IN
    while a < R_OUT:
        mi = share * isolation_mass(a, np.interp(a, grid, sigma_s), M_star)
        a_list.append(a)
        m_list.append(mi)
        a *= 1 + 10 * (2 * mi / (3 * M_star)) ** (1 / 3)
    return np.array(a_list), np.array(m_list)


a_emb, m_emb = embryo_walk(EMBRYO_SHARE)
n_emb = len(a_emb)

# Nearly circular, nearly coplanar embryos at random phases (the seed changes only these); then the giant.
e, inc = rng.rayleigh(0.01 * ECC_SCALE, n_emb), rng.rayleigh(0.005 * ECC_SCALE, n_emb)
phase = rng.uniform(0, 2 * np.pi, n_emb)
r = a_emb * (1 - e)
vp = np.sqrt(mu * (1 + e) / r)
x = np.stack([r * np.cos(phase), r * np.sin(phase), np.zeros(n_emb)], 1)
u = np.stack([-vp * np.sin(phase), vp * np.cos(phase) * np.cos(inc), vp * np.cos(phase) * np.sin(inc)], 1)
# Planetesimals: the rest of the solid mass between R_IN and R_OUT, placed following Sigma_s, slightly stirred.
M_solid = np.trapezoid(2 * np.pi * grid * sigma_s, grid)
m_pl = (M_solid - m_emb.sum()) / N_PL if N_PL else 0.0
cdf = np.cumsum(2 * np.pi * grid * sigma_s)
a_pl = np.interp(rng.uniform(0, cdf[-1], N_PL), cdf, grid)
e_pl, i_pl, ph_pl = rng.rayleigh(0.01, N_PL), rng.rayleigh(0.005, N_PL), rng.uniform(0, 2 * np.pi, N_PL)
r_pl = a_pl * (1 - e_pl)
vp_pl = np.sqrt(mu * (1 + e_pl) / r_pl)
x_pl = np.stack([r_pl * np.cos(ph_pl), r_pl * np.sin(ph_pl), np.zeros(N_PL)], 1)
u_pl = np.stack([-vp_pl * np.sin(ph_pl), vp_pl * np.cos(ph_pl) * np.cos(i_pl), vp_pl * np.cos(ph_pl) * np.sin(i_pl)], 1)

# Order: embryos, planetesimals, giant (the giant is always last).
x, u = np.vstack([x, x_pl, np.zeros((N_SPARE, 3)), giant["x"]]), np.vstack([u, u_pl, np.zeros((N_SPARE, 3)), giant["u"]])
m = np.concatenate([m_emb, np.full(N_PL, m_pl), np.zeros(N_SPARE), giant["m"]])
R = np.concatenate([(3 * m_emb / (4 * np.pi * RHO_ROCK)) ** (1 / 3), np.full(N_PL, (3 * m_pl / (4 * np.pi * RHO_ROCK)) ** (1 / 3)),
                    np.zeros(N_SPARE), giant["R"]])
n = len(m)
big = np.concatenate([np.ones(n_emb, bool), np.zeros(N_PL + N_SPARE, bool), [True]])
alive = np.ones(n, bool)
alive[n_emb + N_PL:n - 1] = False                              # spare slots: empty until a collision fills them
if NO_GIANT:
    alive[-1], m[-1] = False, 0.0                              # R stays > 0, so the slot is never reused
comp = np.column_stack([m, np.zeros((n, 3))])
Q, v = hy.from_heliocentric(x, u, m, M_star)
dt = R_IN**1.5 / np.sqrt(M_star) / 15
rc = hy.critical_radii(Q, v, m, alive, mu, dt)


@njit
def run_steps(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, n_steps, t0, log, n_log, m_frag, nested):
    acc = hy.far_accelerations(Q, m, alive, big, rc)            # the step's force cache (see step_resolving_pericenters)
    for k in range(n_steps):
        n_before = n_log
        if nested:                                              # symplectic pericenter treatment (hybrid.step_nested)
            n_log = hy.step_nested(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t0 + k * dt, acc,
                                   m_frag)
        elif m_frag > 0.0:
            n_log = hy.step_fragmenting(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t0 + k * dt, acc,
                                        m_frag)
        else:
            n_log = hy.step_resolving_pericenters(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log,
                                                  t0 + k * dt, acc)
        if n_log > n_before:
            rc[:] = hy.critical_radii(Q, v, m, alive, mu, dt)
            acc[:] = hy.far_accelerations(Q, m, alive, big, rc)
    return n_log


log, n_log = np.zeros((20000, hy.LOG_COLS_FRAG if FRAGMENT else 6)), 0
# Fragments have the full model's planetesimal mass, also when the swarm is removed (--planetesimals 0): before this
# fix (2026-11-21) such runs got m_frag = 0, i.e. perfect mergers (the *_inner1.87_frag runs of 2026-11-21 04:25).
# --m-frag MEARTH sets it explicitly; --m-frag 0 continues those 04:25 runs as they started (perfect mergers).
if "--m-frag" in sys.argv:
    M_FRAG = float(option("--m-frag", None)) * M_EARTH
else:
    M_FRAG = ((M_solid - embryo_walk(0.5)[1].sum()) / N_PL_REF if N_PL == 0 else m_pl) if FRAGMENT else 0.0
    assert M_FRAG > 0 or not FRAGMENT
E0 = hy.total_energy(Q, v, m, alive, big, mu, M_star)
E_removed, M_star_hit, M_ejected = 0.0, 0.0, 0.0
steps = int(round(1e4 / dt))                                   # one snapshot per 10 kyr
snap = dict(t=[], x=[], u=[], m=[], alive=[])
t = 0.0


def record():
    xh, uh = hy.to_heliocentric(Q, v, m, M_star)
    for key, value in zip(snap, (t, xh, uh, m, alive)):
        snap[key].append(np.copy(value))


if "--resume" in sys.argv and OUT.exists() and not CHECKPOINT.exists():
    print(f"{TAG} already finished ({OUT.name}); nothing to resume", flush=True)   # never rerun over a result
    sys.exit(0)
if "--resume" in sys.argv and CHECKPOINT.exists():
    c = np.load(CHECKPOINT)
    Q, v, m, R, alive, comp, rc = (np.array(c[k]) for k in ("Q", "v", "m", "R", "alive", "comp", "rc"))
    t, n_log, E_removed = float(c["t"]), int(c["n_log"]), float(c["E_removed"])
    M_star_hit, M_ejected = float(c["M_star_hit"]), float(c["M_ejected"])
    log[:n_log] = c["log"]
    snap = {k: list(c["snap_" + k]) for k in snap}
    print(f"resumed {TAG} at {t / 1e6:.2f} Myr", flush=True)
else:
    print(f"{TAG}: {N_PL} planetesimals of {m_pl / M_EARTH:.4f} Mearth; " if N_PL else f"{TAG}: ", end="")
    print(f"{n_emb} embryos, {m_emb.min() / M_EARTH:.3f}-{m_emb.max() / M_EARTH:.3f} Mearth "
          f"(total {m_emb.sum() / M_EARTH:.2f}), 0.7-{a_emb.max():.2f} AU; giant {giant['m'][0] / M_EARTH:.0f} Mearth "
          f"at {giant['a'][0]:.2f} AU; dt = {dt:.4f} yr", flush=True)
    m_in = m_emb[a_emb < R_MATCH].sum() + m_pl * (a_pl < R_MATCH).sum()
    print(f"solids inside {R_MATCH} AU: disk {np.trapezoid(2 * np.pi * grid[inner] * sigma_s[inner], grid[inner]) / M_EARTH:.3f}"
          f" Mearth (Rung 6 disk {M_inner_rung6 / M_EARTH:.3f}), bodies {m_in / M_EARTH:.3f} Mearth; "
          f"fragment={FRAGMENT}, no_giant={NO_GIANT}, ecc_scale={ECC_SCALE:g}, nested={NESTED}", flush=True)
    record()



def regimes():
    if not FRAGMENT:
        return ""
    return " [" + " ".join(str(int((log[:n_log, 6] == k).sum())) for k in range(5)) + "]"


t_wall = time.time()
# Checkpoints: every 100 kyr, every SAVE_EVERY_S of wall time, and on SIGTERM (pkill), which is acted on at the end of
# the current 10 kyr chunk (numba code runs to completion first), so a requested stop loses nothing. A resume starts
# a chunk exactly as an uninterrupted run would (run_steps recomputes the force cache), so results don't depend on it.
SAVE_EVERY_S = 600
last_save = time.time()
STOP = False


def request_stop(signum, frame):
    global STOP
    STOP = True


signal.signal(signal.SIGTERM, request_stop)
while t < T_RUN - 1e-6:
    n_log = run_steps(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, steps, t, log, n_log, M_FRAG, NESTED)
    assert n_log < len(log), "collision log full"
    t += steps * dt
    r_now = np.linalg.norm(Q, axis=1)
    gone = alive & ((r_now < R_STAR_HIT) | (r_now > R_EJECT))
    if gone.any():
        E_before = hy.total_energy(Q, v, m, alive, big, mu, M_star)
        for i in np.flatnonzero(gone):
            if r_now[i] < R_STAR_HIT:
                M_star_hit += m[i]
            else:
                M_ejected += m[i]
            alive[i], m[i], comp[i] = False, 0.0, 0.0
        E_removed += E_before - hy.total_energy(Q, v, m, alive, big, mu, M_star)
        rc = hy.critical_radii(Q, v, m, alive, mu, dt)
    record()
    report = len(snap["t"]) % 10 == 1                           # every 100 kyr
    if report or STOP or time.time() - last_save > SAVE_EVERY_S:
        np.savez(PARTIAL, Q=Q, v=v, m=m, R=R, alive=alive, comp=comp, rc=rc, t=t, n_log=n_log, log=log[:n_log],
                 E_removed=E_removed, M_star_hit=M_star_hit, M_ejected=M_ejected,
                 **{"snap_" + k: np.array(vals) for k, vals in snap.items()})
        os.replace(PARTIAL, CHECKPOINT)                         # atomic: a kill mid-write never corrupts the checkpoint
        last_save = time.time()
    if report:
        dE = (hy.total_energy(Q, v, m, alive, big, mu, M_star) + log[:n_log, 5].sum() + E_removed) / E0 - 1
        top = np.sort(m[:n_emb][alive[:n_emb]])[::-1][:4] / M_EARTH
        print(f"t = {t / 1e6:6.2f} Myr ({time.time() - t_wall:6.0f} s): {int(alive[:n_emb].sum())} embryos, "
              f"{int(alive[n_emb:n_emb + N_PL].sum())} planetesimals, "
              f"{int(alive[n_emb + N_PL:n - 1].sum())} fragments ({int((R[n_emb + N_PL:n - 1] > 0).sum())} slots used), "
              f"{n_log} collisions{regimes()}, largest {np.round(top, 2)} Me, budget dE/E {dE:.1e}", flush=True)
    if STOP:
        print(f"stopped on request at {t / 1e6:.2f} Myr; checkpoint saved (continue with --resume)", flush=True)
        sys.exit(0)

np.savez(OUT, **{k: np.array(vals) for k, vals in snap.items()}, log=log[:n_log], comp=comp, n_emb=n_emb, n_pl=N_PL,
         M_star=M_star, E0=E0, E_removed=E_removed, M_star_hit=M_star_hit, M_ejected=M_ejected, a_emb0=a_emb,
         m_emb0=m_emb, seed=SEED, n_spare=N_SPARE, fragment=FRAGMENT, no_giant=NO_GIANT,
         m_frag=M_FRAG, inner_mass=M_INNER, ecc_scale=ECC_SCALE,
         nested=NESTED)
CHECKPOINT.unlink(missing_ok=True)
print(f"done in {time.time() - t_wall:.0f} s; saved {OUT}", flush=True)
