"""Final arc, step 1: midplane temperature of the accretion-heated disk, T(r, t).

Run from anywhere:  python path/to/disk_thermal_map.py   -> final_arc/plots/disk_thermal.png

Left: T(r, t) with the silicate (1000 K) and snow (170 K) lines; dashed, where the passive law puts them. Time is
since the collapse began (Rung 4b's clock; the star forms at 10 kyr). Middle: the accretion rate that heats it.
Right: the silicate line's radius for three dust opacities (the decision point of step 1).
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import nbody.disk_thermal as th
from nbody.plotstyle import BLUE, ORANGE, AQUA, MAGENTA, INK, MUTED, style, save

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "rung5_planet_formation"))
from initial_disk import planet_forming_disk, ALPHA          # noqa: E402

hist = th.AccretionHistory(planet_forming_disk())
r = np.geomspace(0.05, 10, 300)
t = np.geomspace(hist.t_form * 1.001, 3e6, 300)


def temperature_map(kappa):
    T = np.empty((len(t), len(r)))
    for k, tk in enumerate(t):
        T[k], _ = th.midplane_temperature(r, hist.star_mass(tk), hist.rate(tk), hist.star_radius(tk), ALPHA, kappa)
    return T


T = temperature_map(th.KAPPA_DUST)
sil = {kap: np.array([th.line_radius(r, row, th.T_SILICATE) for row in temperature_map(kap)]) for kap in (1.0, 10.0)}
sil[th.KAPPA_DUST] = np.array([th.line_radius(r, row, th.T_SILICATE) for row in T])
snow = np.array([th.line_radius(r, row, th.T_SNOW) for row in T])

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
pc = ax1.pcolormesh(r, t, T, norm=LogNorm(50, 2000), cmap="inferno", shading="auto", rasterized=True)
fig.colorbar(pc, ax=ax1, label="midplane temperature (K)")
ax1.contour(r, t, T, [th.T_SNOW, th.T_SILICATE, th.T_DUST], colors=[AQUA, ORANGE, "white"], linewidths=1.6)
for T_line, c in [(th.T_SNOW, AQUA), (th.T_SILICATE, ORANGE)]:
    ax1.axvline((th.passive(1.0) / T_line) ** 2, color=c, ls="--", lw=1)
ax1.text(0.06, 2e6, "1500 K: dust destroyed (thermostat)", color="white", fontsize=8)
ax1.set(xscale="log", yscale="log", xlabel="r (AU)", ylabel="time since collapse began (yr)")
ax1.set_title("Accretion-heated disk: snow line (aqua) and silicate line (orange)\ndashed: the passive law of Rungs 5-6",
              color=INK, fontsize=10)

ax2.loglog(t, hist.rate(t), color=INK, lw=2, label="total")
ax2.loglog(t, hist.star_rate(t) + 1e-30, color=MAGENTA, lw=1, ls="--", label="infall onto the star (Rung 4b)")
ax2.loglog(t, hist.disk_rate(t), color=BLUE, lw=1, ls="--", label="viscous disk (Rung 5)")
ax2.axvline(hist.t_end, color=MUTED, lw=0.8)
ax2.set(ylim=(1e-9, 3e-4), xlabel="time since collapse began (yr)", ylabel="accretion rate (Msun/yr)")
ax2.set_title(f"What heats it: the infall tail (tau = {hist.tau / 1e3:.0f} kyr), then the disk", color=INK, fontsize=10)
ax2.legend(frameon=False, fontsize=8)

for kap, c in [(1.0, AQUA), (th.KAPPA_DUST, ORANGE), (10.0, MAGENTA)]:
    ax3.loglog(t, sil[kap], color=c, lw=2, label=f"kappa = {kap:g} cm^2/g")
ax3.axhline(1.0, color=MUTED, lw=0.8)
ax3.axhline((th.passive(1.0) / th.T_SILICATE) ** 2, color=INK, ls="--", lw=1, label="passive disk")
ax3.set(xlabel="time since collapse began (yr)", ylabel="silicate line (AU)", ylim=(0.05, 10))
ax3.set_title("How far out rock evaporates, for three dust opacities", color=INK, fontsize=10)
ax3.legend(frameon=False, fontsize=8)
for ax in (ax1, ax2, ax3):
    style(ax)
save(fig, HERE / "plots", "disk_thermal.png")

for kap in sorted(sil):
    s = sil[kap]
    beyond = t[s > 1.0]
    print(f"kappa {kap:4g}: silicate line max {np.nanmax(s):.2f} AU at {t[np.nanargmax(s)] / 1e3:.0f} kyr; "
          + (f"beyond 1 AU from {beyond[0] / 1e3:.0f} to {beyond[-1] / 1e3:.0f} kyr" if len(beyond) else "never beyond 1 AU")
          + f"; at 1 Myr {np.interp(1e6, t, s):.3f} AU")
print(f"snow line: max {np.nanmax(snow):.1f} AU; at 1 Myr {np.interp(1e6, t, snow):.2f} AU (passive {(th.passive(1) / th.T_SNOW) ** 2:.2f})")
