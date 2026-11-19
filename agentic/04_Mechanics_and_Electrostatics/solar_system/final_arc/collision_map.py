"""Final arc, step 4: the collision outcome map, and what the Rung 6 "perfect mergers" would have been.

Run from anywhere:  python path/to/collision_map.py   -> final_arc/plots/collision_map.png, collision_fates.png

The map is Leinhardt & Stewart (2012) for four mass ratios, in units of the mutual escape speed (size-independent in
the gravity regime). The y axis is b^2, so impacts at random geometry (P(b) = 2b) are uniform on it. Rung 6 recorded
each merger's masses and energy loss but not its impact angle: the impact speed is reconstructed from the energy loss
(nbody.collisions.impact_speed_from_energy_loss), and each collision is drawn at a random height. The fates figure
averages each collision's outcome over random impact geometry instead.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import nbody.collisions as col
from nbody.plotstyle import BLUE, ORANGE, AQUA, YELLOW, MAGENTA, INK, MUTED, style, save
from nbody.units import M_EARTH

HERE = Path(__file__).parent
DATA = HERE.parent / "rung6_terrestrial" / "data"
COLORS = [BLUE, AQUA, YELLOW, ORANGE, MAGENTA]
CMAP, NORM = ListedColormap(COLORS), BoundaryNorm(np.arange(-0.5, 5.5), 5)
PANELS = [(1.0, (0.6, 1.01)), (0.3, (0.2, 0.6)), (0.1, (0.05, 0.2)), (0.02, (0.0, 0.05))]   # gamma, bin of gamma
M_TARGET = 0.5 * M_EARTH                    # any value: the map in units of v_esc is size-independent
rng = np.random.default_rng(0)


def collisions():
    """Every embryo/planetesimal merger in the 16 Rung 6 runs: target, projectile, impact speed, run set."""
    rows = []
    for path in sorted(DATA.glob("terrestrial_seed*.npz")):
        d = np.load(path)
        giant = d["m"].shape[1] - 1
        log = d["log"][d["log"][:, 1] != giant]                     # the gas giant is outside the model
        m_t, m_p = np.maximum(log[:, 3], log[:, 4]), np.minimum(log[:, 3], log[:, 4])
        v = col.impact_speed_from_energy_loss(log[:, 3], log[:, 4], log[:, 5])
        rows += [(a, b, c, "_pl" in path.stem) for a, b, c in zip(m_t, m_p, v)]
    m_t, m_p, v, swarm = map(np.array, zip(*rows))
    return m_t, m_p, v, swarm


m_t, m_p, v, swarm = collisions()
gamma, x = m_p / m_t, v / col.escape_speed(m_t, m_p)

# Figure 1: the map
v_grid = np.linspace(0.8, 6, 500)
b2_grid = np.linspace(0, 0.999, 400)
fig, axes = plt.subplots(1, 4, figsize=(17, 4.8), sharey=True)
for ax, (g, (lo, hi)) in zip(axes, PANELS):
    V, B2 = np.meshgrid(v_grid, b2_grid)
    out = col.outcome(M_TARGET, g * M_TARGET, V * col.escape_speed(M_TARGET, g * M_TARGET), np.sqrt(B2))
    ax.pcolormesh(V, B2, out["regime"], cmap=CMAP, norm=NORM, shading="auto", rasterized=True)
    ax.axhline(out["b_crit"].flat[0] ** 2, color="white", lw=1, ls="--")
    ax.text(5.9, out["b_crit"].flat[0] ** 2 + 0.015, "grazing", color="white", fontsize=8, ha="right")
    sel = (gamma >= lo) & (gamma < hi)
    ax.scatter(np.minimum(x[sel], 5.95), rng.uniform(0, 0.999, sel.sum()), s=9, color="white", edgecolor=INK,
               lw=0.4, zorder=3)
    ax.set_title(f"mass ratio {g:g}\nRung 6 collisions with {lo:g} <= gamma < {min(hi, 1):g}: {sel.sum()}",
                 color=INK, fontsize=9)
    ax.set_xlabel("impact speed / mutual escape speed")
    ax.set_xlim(0.8, 6)
for ax in axes[:1]:
    ticks = np.array([0, 0.3, 0.5, 0.7, 0.85, 0.95])
    ax.set_yticks(ticks**2, [f"{t:g}  ({np.degrees(np.arcsin(t)):.0f} deg)" for t in ticks])
    ax.set_ylabel("impact parameter b  (spaced so random impacts are uniform)")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
fig.legend(handles, col.NAMES, loc="lower center", ncol=5, frameon=False, fontsize=9)
fig.suptitle("Collision outcomes (Leinhardt & Stewart 2012, strengthless planet-size bodies). White dots: every "
             "Rung 6 merger, at its reconstructed speed and a random impact angle", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
fig.savefig(HERE / "plots" / "collision_map.png", dpi=150)
plt.close(fig)
print("saved plots/collision_map.png")

# Figure 2: each collision's outcome averaged over random geometry (P(b) = 2b)
b = np.sqrt((np.arange(400) + 0.5) / 400)                           # equal-probability impact parameters
out = col.outcome(m_t[:, None], m_p[:, None], v[:, None], b[None, :])
frac = np.stack([(out["regime"] == k).mean(axis=1) for k in range(5)], axis=1)       # (n_collisions, 5)
lost = (out["debris"] + out["M_proj"]).mean(axis=1) / (m_t + m_p)    # mass that does not end in the target
print(f"{len(v)} Rung 6 mergers (excluding the giant). Expected outcomes over random impact geometry:")
for label, sel in [("embryos only", ~swarm), ("with planetesimals", swarm), ("all", np.ones_like(swarm))]:
    f = frac[sel].mean(axis=0)
    print(f"  {label:20s} n = {sel.sum():3d}: " + ", ".join(f"{n} {100 * p:.0f}%" for n, p in zip(col.NAMES, f))
          + f"; mass not accreted {100 * np.sum(lost[sel] * (m_t + m_p)[sel]) / np.sum((m_t + m_p)[sel]):.0f}%")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
edges = np.array([0.99, 1.1, 1.25, 1.5, 2, 3, 8])
centers = np.arange(len(edges) - 1)
which = np.digitize(x, edges) - 1
bottom = np.zeros(len(centers))
for k in range(5):
    h = np.array([frac[which == i, k].sum() for i in centers])
    ax1.bar(centers, h, bottom=bottom, color=COLORS[k], label=col.NAMES[k], width=0.8)
    bottom += h
ax1.set_ylim(0, 1.08 * bottom.max())
ax1.set_xticks(centers, [f"{edges[i]:g}-{edges[i + 1]:g}" for i in centers])
ax1.set_xlabel("impact speed / mutual escape speed")
ax1.set_ylabel("Rung 6 mergers (expected outcomes)")
ax1.set_title("What the Rung 6 'perfect mergers' would have been, by impact speed", color=INK, fontsize=10)
ax1.legend(frameon=False, fontsize=8)
style(ax1)
for k, (label, sel) in enumerate([("embryos\nonly", ~swarm), ("with\nplanetesimals", swarm)]):
    f = frac[sel].mean(axis=0)
    left = 0.0
    for j in range(5):
        ax2.barh(k, f[j], left=left, color=COLORS[j], height=0.6)
        if f[j] > 0.06:
            ax2.text(left + f[j] / 2, k, f"{100 * f[j]:.0f}%", ha="center", va="center", fontsize=9, color="white")
        left += f[j]
ax2.set_yticks([0, 1], ["embryos\nonly", "with\nplanetesimals"])
ax2.set_xlim(0, 1)
ax2.set_xlabel("fraction of mergers")
ax2.set_title("Only about half were really mergers", color=INK, fontsize=10)
style(ax2)
save(fig, HERE / "plots", "collision_fates.png")
