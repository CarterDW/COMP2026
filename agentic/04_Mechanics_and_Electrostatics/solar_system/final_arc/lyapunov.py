"""Final arc, step 7 (Rung 7b): the Lyapunov time of the Solar System, from a fan of shadow copies.

    python lyapunov.py RUN            run (or resume) one member of the fan, then exit
    RUN = ref | d1e-14 ... d1e-06 | ref_half | d1e-10_half

Every run is the step-6 system (Sun + 8 planets, GR, Wisdom-Holman, dt = 0.01 yr); a shadow run shifts Earth's
heliocentric x by delta. The integrator is deterministic, so all shadows share one reference run and the separation
d(t) is computed afterwards from the saved states (analysis: lyapunov_figs.py). The "_half" pair repeats delta =
1e-10 with dt / 2 against its own reference: lambda is a property of the system, not of the step.

Runs advance in chunks of 1e7 steps, checkpointing after each, so they resume exactly where they stopped. A run stops
after its current chunk when final_arc/STOP_LYAPUNOV exists or the clock passes STOP_AT (env, "HH:MM"; default
08:30) -- the user's PC is free in the daytime unless the runs are restarted.
Samples: every 10 yr for the first 10 kyr (the linear phase starts at once), then every 1 kyr, to T_END.
"""
import os
import sys
import time
import datetime as dtm
from pathlib import Path

import numpy as np
import nbody.solar_system as ss
import nbody.hybrid as hy

HERE = Path(__file__).parent
DATA = HERE / "data" / "lyapunov"
DATA.mkdir(parents=True, exist_ok=True)
T_END = float(os.environ.get("T_END_MYR", "50")) * 1e6
CHUNK_STEPS = 10_000_000
EARTH = 2
STOP_FILE = HERE / "STOP_LYAPUNOV"


def parse(run):
    half = run.endswith("_half")
    base = run[:-5] if half else run
    delta = 0.0 if base == "ref" else float(base[1:])
    return delta, (0.005 if half else 0.01)


def stop_time():
    hh, mm = map(int, os.environ.get("STOP_AT", "08:30").split(":"))
    now = dtm.datetime.now()
    stop = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return stop if stop > now else stop + dtm.timedelta(days=1)


def initial(delta):
    x, u, m = ss.initial_state()
    x = x.copy()
    x[EARTH, 0] += delta
    Q, v = hy.from_heliocentric(x, u, m, 1.0)
    return Q, v, m


def run(name):
    delta, dt = parse(name)
    ck = DATA / f"{name}_checkpoint.npz"
    out = DATA / f"{name}.npz"
    if out.exists() and not ck.exists():
        print(f"{name}: already finished"); return
    gr = ss.gr_coefficient()
    if ck.exists():
        c = np.load(ck)
        Q, v, m, t, ts, Qs, vs = c["Q"], c["v"], c["m"], float(c["t"]), list(c["ts"]), list(c["Qs"]), list(c["vs"])
        print(f"{name}: resuming at {t / 1e6:.3f} Myr", flush=True)
    else:
        Q, v, m = initial(delta)
        t, ts, Qs, vs = 0.0, [0.0], [Q.copy()], [v.copy()]
        # the first 10 kyr every 10 yr
        n = int(round(1e4 / dt)); every = int(round(10 / dt))
        A, B = ss.integrate(Q, v, m, 1.0, dt, n, every, gr)
        t = n * dt
        ts += list(np.arange(1, len(A)) * every * dt); Qs += list(A[1:]); vs += list(B[1:])
    deadline = stop_time()
    every = int(round(1000 / dt))
    steps = CHUNK_STEPS - CHUNK_STEPS % every
    while t < T_END - 1e-6:
        n = min(steps, int(round((T_END - t) / dt)))
        n -= n % every
        t0 = t
        A, B = ss.integrate(Q, v, m, 1.0, dt, n, every, gr)
        t = t0 + n * dt
        ts += list(t0 + np.arange(1, len(A)) * every * dt); Qs += list(A[1:]); vs += list(B[1:])
        np.savez(ck, Q=Q, v=v, m=m, t=t, ts=np.array(ts), Qs=np.array(Qs), vs=np.array(vs), delta=delta, dt=dt)
        print(f"{name}: {t / 1e6:8.3f} Myr  {time.strftime('%H:%M:%S')}", flush=True)
        if STOP_FILE.exists() or dtm.datetime.now() >= deadline:
            print(f"{name}: paused at {t / 1e6:.3f} Myr (stop file or STOP_AT)", flush=True)
            return
    np.savez(out, t=np.array(ts), Q=np.array(Qs), v=np.array(vs), m=m, delta=delta, dt=dt)
    ck.unlink()
    print(f"{name}: done, {T_END / 1e6:.0f} Myr", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
