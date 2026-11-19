"""Final arc, step 0: family trees and feeding zones of the Rung 6 planets, from the saved runs (no new simulation).

Run from anywhere:  python path/to/genealogy_plots.py
    -> printed scorecard table, plots/genealogy_seed7_pl200.png, plots/genealogy_all_pl200.png, plots/feeding_zones.png

Family tree ("river"): every body's semi-major axis through time, colored by the planet that ends up holding its
mass; gray for bodies that end in the star, are ejected, or survive as leftovers. A dot marks each merger, sized by
the absorbed mass. Feeding zones: for every planet, where each of its parcels started. Water: 76% of the solids that
start beyond the 2.7 AU snow line is ice (Hayashi 1981), assuming ice survives every impact (an upper limit).
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import nbody.genealogy as gen
import nbody.scorecard as sc
from nbody.plotstyle import BLUE, ORANGE, AQUA, YELLOW, MAGENTA, INK, MUTED, GRID, style, save
from nbody.units import M_EARTH

HERE = Path(__file__).parent
PLANET_COLORS = [BLUE, ORANGE, AQUA, MAGENTA, YELLOW, "#7b5cd6", "#8a6d3b", "#3f8f9c"]
LEFTOVER, LOST, GIANT_FED = "#c9c8c3", "#e4e3df", "#8c7b6b"
SHOWCASE = 7


def run(seed, tag):
    d = gen.load(HERE / "data" / f"terrestrial_seed{seed}{tag}.npz")
    g = gen.genealogy(d)
    return d, g, sc.planets(d, g)


def river(ax, d, g, P, label_planets=True):
    a_t = gen.tracks(d)
    t = np.maximum(d["t"], 1.0) / 1e6
    order = np.argsort(P["a"])
    color_of = {k: PLANET_COLORS[i % len(PLANET_COLORS)] for i, k in enumerate(P["index"][order])}
    giant = len(g["root"]) - 1
    color_of[giant] = GIANT_FED                                         # bodies the giant swallows
    n_emb = int(d["n_emb"])
    for k in np.argsort(-g["m0"]):                                       # big bodies drawn last, on top
        k = int(k)
        root = int(g["root"][k])
        color = color_of.get(root, LOST if g["fate"][root] != gen.ALIVE else LEFTOVER)
        if k == giant:
            color = INK
        lw = 2.4 if k == giant else (0.5 + 4 * (g["m0"][k] / M_EARTH) ** (1 / 3) if k < n_emb else 0.35)
        ax.plot(t, a_t[:, k], color=color, lw=lw, alpha=0.9 if root in color_of else 0.6,
                zorder=3 if root in color_of else 1, solid_capstyle="butt")
    for t_m, keep, gone, m_keep, m_gone in d["log"][:, :5]:            # merger dots at the survivor's position
        i = np.searchsorted(d["t"], t_m)
        i = min(i, len(d["t"]) - 1)
        root = int(g["root"][int(keep)])
        if root in color_of and np.isfinite(a_t[i, int(keep)]):
            ax.scatter(max(t_m, 1.0) / 1e6, a_t[i, int(keep)], s=6 + 400 * (m_gone / M_EARTH), color=color_of[root],
                       edgecolor="white", linewidth=0.6, zorder=4)
    for k, a, m, w in zip(P["index"], P["a"], P["m"], P["water"]):
        ax.scatter(t[-1] * 1.08, a, s=60 * m ** (2 / 3) * 4, color=color_of[int(k)], edgecolor=INK, lw=0.6,
                   zorder=5, clip_on=False)
        if label_planets:
            ax.text(t[-1] * 1.3, a, f"{m:.2f} Me, {100 * w:.0f}% water", va="center", fontsize=7.5, color=INK)
    ax.axhline(gen.SNOW_LINE, color=MUTED, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.01, t[-1])
    ax.set_ylim(0.3, 12)
    ax.set_yticks([0.5, 1, 2, 2.7, 5, 10], ["0.5", "1", "2", "2.7", "5", "10"])
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    style(ax)


# Scorecard for every Rung 6 run
S = sc.SOLAR
rows = [("Solar System", sc.score(S["a"], S["e"], S["inc"], S["m"], S["giant_a"], S["water"]))]
for tag, label in [("", "embryos"), ("_pl200", "+planetesimals")]:
    for s in range(1, 9):
        d, g, P = run(s, tag)
        rows.append((f"seed {s} {label}", sc.score(P["a"], P["e"], P["inc"], P["m"], P["giant_a"], P["water"])))
print(sc.table(rows))

# Figure 1: one run's family tree, large
d, g, P = run(SHOWCASE, "_pl200")
fig, ax = plt.subplots(figsize=(11, 6))
river(ax, d, g, P)
ax.text(0.0105, gen.SNOW_LINE * 1.04, "snow line", color=MUTED, fontsize=8)
ax.set_xlabel("time  [Myr]")
ax.set_ylabel("semi-major axis  [AU]")
st = sc.score(P["a"], P["e"], P["inc"], P["m"], P["giant_a"], P["water"])
ax.set_title(f"Family tree of every planet, seed {SHOWCASE} (47 embryos + 200 planetesimals + giant at 6.1 AU): "
             f"each track is one body, colored by the planet that absorbs it;\n gray tracks end in the star, "
             f"are ejected, or are leftovers at 20 Myr; dots are mergers (area ~ mass absorbed); black is the giant, brown what it swallows",
             color=INK, fontsize=9, loc="left")
fig.subplots_adjust(right=0.82)
fig.savefig(HERE / "plots" / f"genealogy_seed{SHOWCASE}_pl200.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print(f"saved plots/genealogy_seed{SHOWCASE}_pl200.png")

# Figure 2: all eight runs with planetesimals
fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True, sharey=True)
for s, ax in zip(range(1, 9), axes.flat):
    d, g, P = run(s, "_pl200")
    river(ax, d, g, P, label_planets=False)
    ax.set_title(f"seed {s}: " + ", ".join(f"{m:.2f}" for m in P["m"][np.argsort(P["a"])]) + " Me", color=INK,
                 fontsize=8.5)
for ax in axes[1]:
    ax.set_xlabel("time  [Myr]")
for ax in axes[:, 0]:
    ax.set_ylabel("a  [AU]")
fig.suptitle("Family trees of all eight Rung 6 runs with planetesimals: same disk, same giant, different random "
             "phases", color=INK)
save(fig, HERE / "plots", "genealogy_all_pl200.png")

# Figure 3: feeding zones and water
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
for s in range(1, 9):
    d, g, P = run(s, "_pl200")
    n_emb = int(d["n_emb"])
    for k, a_fin in zip(P["index"], P["a"]):
        parcels = np.flatnonzero(g["root"] == k)
        jitter = a_fin * (1 + 0.012 * (s - 4.5))
        is_emb = parcels < n_emb
        ax1.scatter(np.full(is_emb.sum(), jitter), g["a0"][parcels[is_emb]], s=900 * g["m0"][parcels[is_emb]] / M_EARTH,
                    color=BLUE, alpha=0.55, edgecolor="white", lw=0.4)
        ax1.scatter(np.full((~is_emb).sum(), jitter), g["a0"][parcels[~is_emb]], s=900 * g["m0"][parcels[~is_emb]] /
                    M_EARTH, color=ORANGE, alpha=0.7, edgecolor="white", lw=0.3)
lims = [0.6, 5]
ax1.plot(lims, lims, color=MUTED, lw=1, ls="--")
ax1.axhline(gen.SNOW_LINE, color=MUTED, lw=0.8, ls=":")
ax1.text(0.62, gen.SNOW_LINE * 1.03, "snow line: material above is 76% ice", color=MUTED, fontsize=8)
ax1.text(3.3, 3.55, "local material", color=MUTED, fontsize=8, rotation=37)
ax1.scatter([], [], s=60, color=BLUE, label="from embryos")
ax1.scatter([], [], s=60, color=ORANGE, label="from planetesimals")
for a_ss in S["a"]:
    ax1.axvline(a_ss, color=YELLOW, lw=2, alpha=0.8, zorder=2)
ax1.text(1.0, 4.6, "Venus, Earth, Mars", color=YELLOW, fontsize=8, ha="center")
ax1.set_xscale("log")
ax1.set_yscale("log")
ax1.set_xlim(*lims)
ax1.set_ylim(0.6, 5)
ax1.xaxis.set_minor_formatter(NullFormatter())
ax1.yaxis.set_minor_formatter(NullFormatter())
for ax in (ax1,):
    ax.set_xticks([0.7, 1, 1.5, 2, 3, 4], ["0.7", "1", "1.5", "2", "3", "4"])
    ax.set_yticks([0.7, 1, 1.5, 2, 2.7, 4], ["0.7", "1", "1.5", "2", "2.7", "4"])
ax1.set_xlabel("final semi-major axis of the planet  [AU]")
ax1.set_ylabel("where its material started  [AU]")
ax1.set_title("Feeding zones: every parcel of every planet, 8 runs (area ~ mass)", color=INK, fontsize=10)
ax1.legend(frameon=False, fontsize=8, loc="lower right")
style(ax1)

for tag, filled, label in [("", False, "embryos only"), ("_pl200", True, "with planetesimals")]:
    for s in range(1, 9):
        d, g, P = run(s, tag)
        ax2.scatter(P["a"], P["water"], s=50 * P["m"] ** (2 / 3) * 3, facecolor=BLUE if filled else "none",
                    edgecolor=BLUE, lw=1, alpha=0.75, label=label if s == 1 else None)
ax2.axhspan(2.3e-4, 1e-3, color=YELLOW, alpha=0.35, lw=0)
ax2.scatter([1.0], [2.3e-4], s=150, color=YELLOW, edgecolor=INK, lw=0.6, zorder=5)
ax2.text(1.08, 1.5e-4, "Earth: oceans to ~0.1%", color=INK, fontsize=8)
ax2.axvline(gen.SNOW_LINE, color=MUTED, lw=0.8, ls=":")
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_ylim(1e-4, 1.5)
ax2.set_xlim(0.6, 5)
ax2.set_xticks([0.7, 1, 1.5, 2, 3, 4], ["0.7", "1", "1.5", "2", "3", "4"])
ax2.xaxis.set_minor_formatter(NullFormatter())
ax2.set_xlabel("semi-major axis  [AU]")
ax2.set_ylabel("water mass fraction (upper limit: no loss in impacts)")
ax2.set_title("Our planets are water worlds: ~1000x Earth", color=INK, fontsize=10)
ax2.legend(frameon=False, fontsize=8, loc="lower right")
style(ax2)
save(fig, HERE / "plots", "feeding_zones.png")
