"""Final arc, step 6: Mercury's perihelion with and without general relativity.

Run from anywhere, after gr_long.py:  python path/to/gr_mercury.py   -> final_arc/plots/gr_mercury.png

Left: Mercury's longitude of perihelion over 1000 yr in the full Solar System (J2000 start), with and without the
GR term; the gap grows at 43 arcsec/century. Inset: a rosette, Mercury alone with GR made 3e5 times stronger so the
advance shows within 30 orbits. Right: the energy error over 1 Myr (1e8 steps), from gr_long.py.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import nbody.solar_system as ss
import nbody.hybrid as hy
from nbody.units import G
from nbody.plotstyle import BLUE, ORANGE, MAGENTA, INK, MUTED, style, save

HERE = Path(__file__).parent
DT, YEARS, EVERY = 0.01, 1000, 10
x, u, m = ss.initial_state()
curves = {}
for label, gr in [("Newton (planets only)", 0.0), ("with GR", ss.gr_coefficient())]:
    Q, v = hy.from_heliocentric(x, u, m, 1.0)
    Qs, vs = ss.integrate(Q, v, m, 1.0, DT, int(YEARS / DT), EVERY, gr)
    uh = vs + (m[None, :, None] * vs).sum(1)[:, None, :]
    w = np.unwrap(ss.longitude_of_perihelion(Qs[:, 0], uh[:, 0], G * (1 + m[0])))
    curves[label] = np.degrees(w - w[0]) * 3600
t = np.arange(len(w)) * DT * EVERY
rates = {k: np.polyfit(t, c, 1)[0] * 100 for k, c in curves.items()}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1.5, 1]))
for (label, c), color in zip(curves.items(), [BLUE, ORANGE]):
    ax1.plot(t, c / 3600, color=color, lw=1.2, label=f"{label}: {rates[label]:.1f}\"/century")
gap = curves["with GR"] - curves["Newton (planets only)"]
ax1.plot(t, gap / 3600, color=MAGENTA, lw=2, label=f"difference: {np.polyfit(t, gap, 1)[0] * 100:.2f}\"/century "
         "(GR predicts 42.98)")
ax1.set(xlabel="years after J2000", ylabel="advance of Mercury's perihelion (degrees)")
ax1.set_title("Mercury's perihelion: the other planets, plus general relativity", color=INK, fontsize=10)
ax1.legend(frameon=False, fontsize=8, loc="upper left")
style(ax1)

ins = ax1.inset_axes([0.6, 0.12, 0.38, 0.48])
xm, um, mm = ss.initial_state([0])
Qm, vm = hy.from_heliocentric(xm, um, mm * 0.0, 1.0)
P = 2 * np.pi * np.sqrt(ss.ELEMENTS[0, 0] ** 3 / G)
Qr, _ = ss.integrate(Qm, vm, mm * 0.0, 1.0, P / 200, 200 * 30, 1, 3e5 * ss.gr_coefficient())
ins.plot(Qr[:, 0, 0], Qr[:, 0, 1], color=ORANGE, lw=0.5)
ins.plot(0, 0, "o", color=INK, ms=4)
ins.set_aspect("equal")
ins.set_xticks([])
ins.set_yticks([])
ins.set_title("Mercury alone, GR x 300,000: 30 orbits", fontsize=7, color=MUTED)

d = np.load(HERE / "data" / "gr_long.npz")
ax2.plot(d["t"] / 1e6, d["dE"], color=INK, lw=0.6)
ax2.axhline(0, color=MUTED, lw=0.8)
ax2.set(xlabel="time (Myr)", ylabel="relative energy error")
ax2.set_title(f"1 Myr with GR: 1e8 steps in {float(d['wall']) / 60:.0f} min, no secular drift", color=INK, fontsize=10)
style(ax2)
save(fig, HERE / "plots", "gr_mercury.png")
print({k: round(r, 2) for k, r in rates.items()})
