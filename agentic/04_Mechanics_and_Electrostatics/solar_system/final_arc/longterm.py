"""Final arc, step 8 (Rung 7c): the long-term fate of the step-5 systems.

    python longterm.py TAG [--shadow]       run (or resume) one system to T_END_MYR (default 100), then exit

TAG names a finished Rung 6c run (data/TAG.npz). Its final state is cut down to the surviving embryos and the giant:
the leftover planetesimals and collision fragments are dropped (an approximation, stated with every result: they
would keep damping the planets' eccentricities a little longer). The cut system then runs with Rung 6c's own
integrator (hybrid.step_resolving_pericenters, same 0.0432 yr step, same star/ejection radii), with collisions as
perfect mergers. --shadow shifts the most massive terrestrial planet's heliocentric x by 1e-10 AU, for the Lyapunov
time (the pair is compared afterwards; the integrator is deterministic).

Snapshots every 10 kyr; checkpoint every 1 Myr. A run pauses after its current chunk when final_arc/STOP_LONGTERM
exists or the clock passes STOP_AT (env "HH:MM", default 08:30), and resumes from its checkpoint when rerun.
Output: data/longterm/TAG[_shadow].npz with t, x, u (heliocentric), m, alive, log, energy budget, kept indices.
"""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import sys
import time
import datetime as dtm
from pathlib import Path

import numpy as np
from numba import njit
import nbody.hybrid as hy
from nbody.units import G, M_EARTH

HERE = Path(__file__).parent
DATA = HERE / "data" / "longterm"
DATA.mkdir(parents=True, exist_ok=True)
T_END = float(os.environ.get("T_END_MYR", "100")) * 1e6
DELTA = 1e-10
R_STAR_HIT, R_EJECT, R_IN = 0.2, 100.0, 0.7                     # Rung 6c's
RHO_ROCK = 3.0 / 5.94e-7                                        # 3 g/cm^3 in Msun/AU^3
STOP_FILE = HERE / "STOP_LONGTERM"


def stop_time():
    hh, mm = map(int, os.environ.get("STOP_AT", "08:30").split(":"))
    now = dtm.datetime.now()
    stop = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return stop if stop > now else stop + dtm.timedelta(days=1)


def cut_system(tag, shadow=False):
    """The final state of data/TAG.npz reduced to surviving embryos + giant: (x, u, m, R, comp, kept, M_star)."""
    d = np.load(HERE / "data" / f"{tag}.npz")
    n_emb = int(d["n_emb"])
    alive = d["alive"][-1]
    kept = np.concatenate([np.flatnonzero(alive[:n_emb]), [len(alive) - 1]] if alive[-1] else
                          [np.flatnonzero(alive[:n_emb])])
    x, u, m = d["x"][-1][kept].copy(), d["u"][-1][kept].copy(), d["m"][-1][kept].copy()
    giant = np.load(HERE.parent / "rung5_planet_formation" / "handoff.npz")
    R = (3 * m / (4 * np.pi * RHO_ROCK)) ** (1 / 3)
    if alive[-1]:
        R[-1] = float(giant["R"][0])
    comp = d["comp"][kept].copy()
    if shadow:
        terr = np.arange(len(kept) - (1 if alive[-1] else 0))
        x[terr[np.argmax(m[terr])], 0] += DELTA
    return x, u, m, R, comp, kept, float(d["M_star"]), bool(alive[-1])


@njit
def run_steps(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, n_steps, t0, log, n_log):
    acc = hy.far_accelerations(Q, m, alive, big, rc)
    for k in range(n_steps):
        n_before = n_log
        n_log = hy.step_resolving_pericenters(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log,
                                              t0 + k * dt, acc)
        if n_log > n_before:
            rc[:] = hy.critical_radii(Q, v, m, alive, mu, dt)
            acc[:] = hy.far_accelerations(Q, m, alive, big, rc)
    return n_log


def run(tag, shadow):
    name = tag + ("_shadow" if shadow else "")
    out, ck = DATA / f"{name}.npz", DATA / f"{name}_checkpoint.npz"
    if out.exists() and not ck.exists():
        print(f"{name}: already finished"); return
    if ck.exists():
        c = np.load(ck)
        Q, v, m, R, alive, comp, rc = (np.array(c[k]) for k in ("Q", "v", "m", "R", "alive", "comp", "rc"))
        big, kept, M_star = np.array(c["big"]), c["kept"], float(c["M_star"])
        t, n_log, E0, E_removed = float(c["t"]), int(c["n_log"]), float(c["E0"]), float(c["E_removed"])
        log = np.zeros((2000, 6)); log[:n_log] = c["log"]
        snap = {k: list(c["snap_" + k]) for k in ("t", "x", "u", "m", "alive")}
        print(f"{name}: resuming at {t / 1e6:.2f} Myr", flush=True)
    else:
        x, u, m, R, comp, kept, M_star, has_giant = cut_system(tag, shadow)
        Q, v = hy.from_heliocentric(x, u, m, M_star)
        alive = np.ones(len(m), bool)
        big = np.ones(len(m), bool)
        log, n_log, t, E_removed = np.zeros((2000, 6)), 0, 0.0, 0.0
        snap = dict(t=[], x=[], u=[], m=[], alive=[])
        rc = None
        print(f"{name}: {len(m) - has_giant} embryos ({m[:len(m) - has_giant].sum() / M_EARTH:.2f} Mearth) "
              f"+ {'giant' if has_giant else 'no giant'}; planetesimals and fragments dropped", flush=True)
    mu = G * M_star
    dt = R_IN ** 1.5 / np.sqrt(M_star) / 15                     # Rung 6c's step (0.0432 yr)
    if rc is None:
        rc = hy.critical_radii(Q, v, m, alive, mu, dt)
        E0 = hy.total_energy(Q, v, m, alive, big, mu, M_star)

    def record():
        xh, uh = hy.to_heliocentric(Q, v, m, M_star)
        for key, val in zip(("t", "x", "u", "m", "alive"), (t, xh, uh, m, alive)):
            snap[key].append(np.copy(val))

    if not snap["t"]:
        record()
    steps = int(round(1e4 / dt))
    deadline, t_wall = stop_time(), time.time()
    while t < T_END - 1e-6:
        n_log = run_steps(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, steps, t, log, n_log)
        assert n_log < len(log), "collision log full"
        t += steps * dt
        r_now = np.linalg.norm(Q, axis=1)
        gone = alive & ((r_now < R_STAR_HIT) | (r_now > R_EJECT))
        if gone.any():
            E_before = hy.total_energy(Q, v, m, alive, big, mu, M_star)
            alive[gone] = False
            m[gone] = 0.0
            E_removed += E_before - hy.total_energy(Q, v, m, alive, big, mu, M_star)
            rc[:] = hy.critical_radii(Q, v, m, alive, mu, dt)
        record()
        if len(snap["t"]) % 100 == 1 or t >= T_END - 1e-6:                     # every 1 Myr
            E = hy.total_energy(Q, v, m, alive, big, mu, M_star)
            np.savez(ck, Q=Q, v=v, m=m, R=R, alive=alive, big=big, comp=comp, rc=rc, kept=kept, M_star=M_star,
                     t=t, n_log=n_log, log=log[:n_log], E0=E0, E_removed=E_removed,
                     **{"snap_" + k: np.array(val) for k, val in snap.items()})
            print(f"{name}: {t / 1e6:7.2f} Myr  {int(alive.sum())} bodies  dE/E {(E + E_removed - E0) / abs(E0):+.1e}  "
                  f"{time.strftime('%H:%M')}", flush=True)
            if STOP_FILE.exists() or dtm.datetime.now() >= deadline:
                print(f"{name}: paused at {t / 1e6:.2f} Myr", flush=True)
                return
    np.savez(out, **{k: np.array(val) for k, val in snap.items()}, log=log[:n_log], kept=kept, M_star=M_star,
             E0=E0, E_removed=E_removed, shadow=shadow, delta=DELTA if shadow else 0.0, source=tag)
    ck.unlink()
    print(f"{name}: done, {T_END / 1e6:.0f} Myr in {(time.time() - t_wall) / 3600:.1f} h this session", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], "--shadow" in sys.argv)
