"""Final arc, step 6: 1 Myr of the Solar System with GR (1e8 steps of 0.01 yr): energy error and wall time.

Run from anywhere:  python path/to/gr_long.py   -> final_arc/data/gr_long.npz (t, relative energy error, wall time)
"""
import time
from pathlib import Path
import numpy as np
import nbody.solar_system as ss
import nbody.hybrid as hy

HERE = Path(__file__).parent
DT, YEARS, EVERY = 0.01, 1e6, 10000                      # one sample per 100 yr
x, u, m = ss.initial_state()
Q, v = hy.from_heliocentric(x, u, m, 1.0)
gr = ss.gr_coefficient()
E0 = ss.energy(Q, v, m, 1.0, gr)
ss.integrate(Q.copy(), v.copy(), m, 1.0, DT, 10, 10, gr)            # compile
t0 = time.time()
Qs, vs = ss.integrate(Q, v, m, 1.0, DT, int(YEARS / DT), EVERY, gr)
wall = time.time() - t0
dE = np.array([ss.energy(Qs[k], vs[k], m, 1.0, gr) for k in range(len(Qs))]) / E0 - 1
np.savez(HERE / "data" / "gr_long.npz", t=np.arange(len(Qs)) * DT * EVERY, dE=dE, wall=wall, Q=Qs, v=vs, m=m)
print(f"{int(YEARS / DT):.0e} steps in {wall:.0f} s; |dE/E| max {np.abs(dE).max():.2e}, "
      f"mean over first/last 10%: {dE[:len(dE) // 10].mean():.2e} / {dE[-len(dE) // 10:].mean():.2e}")
