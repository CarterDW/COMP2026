"""Where does the energy error of the Rung 6c runs come from? Step one run from a checkpoint, one step at a time,
recording the energy budget every SAMPLE steps together with what the bodies are doing at that moment.

    python path/to/energy_trace.py CHECKPOINT N_PL N_SPARE M_FRAG_MEARTH KYR      -> data/check/trace_<checkpoint name>.npz + printout

Read-only on the checkpoint. Same step, removal radii and budget as run_rung6c.py (budget = E + sum of collision dE +
energy of removed bodies); removals are applied every SAMPLE steps instead of every 10 kyr, which changes nothing
until a body crosses 0.2 or 100 AU. Recorded per sample: the budget, the closest approach of any body to the giant
(in giant Hill radii), the closest pair of big bodies (in their changeover radius rc), the smallest heliocentric
distance, and the largest number of pericenter substeps; at the end, the largest jumps are listed with that context.
"""
import os
os.environ["NUMBA_NUM_THREADS"] = "1"
import sys
from pathlib import Path
import numpy as np
import nbody.hybrid as hy
from nbody.units import G, M_EARTH

HERE = Path(__file__).parent
CKPT, N_PL, N_SPARE = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
M_FRAG, KYR = float(sys.argv[4]) * M_EARTH, float(sys.argv[5])          # M_FRAG = 0: perfect mergers
SAMPLE = 20
STEP = os.environ.get("TRACE_STEP", "default")         # "plain": no pericenter substeps; "nested": hybrid.step_nested
assert STEP in ("default", "plain", "nested")
R_STAR_HIT, R_EJECT = 0.2, 100.0

c = np.load(CKPT)
Q, v, m, R, alive, comp, rc = (np.array(c[k]) for k in ("Q", "v", "m", "R", "alive", "comp", "rc"))
t0, n_log0 = float(c["t"]), int(c["n_log"])
M_star = float(np.load(HERE.parent / "rung5_planet_formation" / "handoff.npz")["M_star"])
mu = G * M_star
DT_DIV = int(os.environ.get("TRACE_DT_DIV", 1))           # diagnostic: dt / DT_DIV (truncation-error test)
dt = 0.7**1.5 / np.sqrt(M_star) / 15 / DT_DIV
n = len(m)
n_emb = n - 1 - N_PL - N_SPARE
big = np.zeros(n, bool)
big[:n_emb] = True
big[n - 1] = True
# fragments are never big (hybrid._spawn makes them planetesimal-like), so big = embryos + giant
log = np.zeros((n_log0 + 2000, c["log"].shape[1]))
log[:n_log0] = c["log"]
n_log = n_log0
E_removed = 0.0
E0 = hy.total_energy(Q, v, m, alive, big, mu, M_star)
acc = hy.far_accelerations(Q, m, alive, big, rc)
giant = n - 1
n_steps = int(KYR * 1e3 / dt)
rows = []
for k in range(n_steps):
    before = n_log
    args = (Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t0 + k * dt, acc)
    n_sub = hy.pericenter_substeps(Q, v, alive, mu, dt)
    if STEP == "plain":                               # diagnostic: the hybrid step without pericenter substeps
        n_log = hy.step(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t0 + k * dt)
    elif STEP == "nested":
        n_log = hy.step_nested(*args, M_FRAG)
    else:
        n_log = hy.step_fragmenting(*args, M_FRAG) if M_FRAG > 0 else hy.step_resolving_pericenters(*args)
    if n_log > before:
        rc[:] = hy.critical_radii(Q, v, m, alive, mu, dt)
        acc[:] = hy.far_accelerations(Q, m, alive, big, rc)
    if k % SAMPLE:
        continue
    r = np.linalg.norm(Q, axis=1)
    gone = alive & ((r < R_STAR_HIT) | (r > R_EJECT))
    if gone.any():
        E_b = hy.total_energy(Q, v, m, alive, big, mu, M_star)
        alive[gone], m[gone], comp[gone] = False, 0.0, 0.0
        E_removed += E_b - hy.total_energy(Q, v, m, alive, big, mu, M_star)
        rc[:] = hy.critical_radii(Q, v, m, alive, mu, dt)
        acc[:] = hy.far_accelerations(Q, m, alive, big, rc)
    budget = hy.total_energy(Q, v, m, alive, big, mu, M_star) + log[n_log0:n_log, 5].sum() + E_removed
    live = np.flatnonzero(alive)
    others = live[live != giant]
    d_g = np.linalg.norm(Q[others] - Q[giant], axis=1)
    hill = r[giant] * (m[giant] / (3 * M_star)) ** (1 / 3)
    bigs = np.flatnonzero(alive & big)
    bigs = bigs[bigs != giant]
    D = np.linalg.norm(Q[bigs, None] - Q[None, bigs], axis=2) / np.maximum(rc[bigs, None], rc[None, bigs])
    D[np.diag_indices(len(bigs))] = np.inf
    rows.append((t0 + k * dt, budget / E0 - 1, d_g.min() / hill, others[d_g.argmin()], D.min(), r[others].min(),
                 others[r[others].argmin()], n_sub.max(), n_log - n_log0, alive.sum()))
rows = np.array(rows)
name = CKPT.stem.replace("_checkpoint", "")
name += "" if STEP == "default" else "_" + STEP
name += "" if DT_DIV == 1 else f"_dt{DT_DIV}"
np.savez(HERE / "data" / "check" / f"trace_{name}.npz", rows=rows, n_emb=n_emb, giant=giant)

dB = np.diff(rows[:, 1])
print(f"{name}: {KYR:g} kyr from t = {t0 / 1e6:.3f} Myr, {n_steps} steps; budget drift {rows[-1, 1] - rows[0, 1]:.2e}; "
      f"{int(rows[-1, 8])} collisions; {int(rows[0, 9])} -> {int(rows[-1, 9])} bodies")
print(f"sum of |jumps| > 1e-8: {np.abs(dB[np.abs(dB) > 1e-8]).sum():.2e} of total |change| {np.abs(dB).sum():.2e}")
print("largest jumps: t (yr), jump, closest-to-giant (Hill radii, body; e = embryo, p = planetesimal), "
      "closest big pair (rc), min r (AU, body), max pericenter substeps")
for i in np.argsort(-np.abs(dB))[:12]:
    a, b = rows[i], rows[i + 1]
    kind = lambda j: ("e" if j < n_emb else "p") + str(int(j))
    print(f"  {b[0]:.0f}  {dB[i]:+.2e}  giant {min(a[2], b[2]):6.2f} ({kind(b[3])})  pair {min(a[4], b[4]):6.2f}  "
          f"min r {min(a[5], b[5]):.3f} ({kind(b[6])})  substeps {int(max(a[7], b[7]))}")
