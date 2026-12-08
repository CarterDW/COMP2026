"""Final arc, step 5: the physics ladder and the necessity matrix, from the finished Rung 6c runs (no new compute).

Run from anywhere:  python path/to/ladder.py
  -> final_arc/plots/physics_ladder.png, final_arc/plots/necessity_matrix.png, final_arc/ladder_scorecard.txt

The ladder adds one ingredient per row (arm A, the hot-disk solids, is skipped: steps 2-3 were not run, so there are
no hot-disk solids to add). The full model is arm C: Rung 6 + the mass-matched inner disk (1.87 Mearth inside 1.5 AU)
+ fragmentation. The removal test takes one ingredient out at a time.

The bar, stated before looking at the removal runs (plan, step 5): for each scorecard column, sigma is the seed-to-seed
standard deviation of the full model's 8 seeds. Removing an ingredient shifts the column by
z = (mean of the removal runs - mean of the full model) / sigma, and the ingredient is "needed" for that column only if
|z| > 2. AMD and S_c are compared as log10 (they vary by factors, not by amounts).

Water is not in the matrix: nbody.genealogy assumes perfect mergers, and fragment genealogies are not tracked. The giant's
semi-major axis is not either (6.09-6.11 AU in every run that has one).
Unfinished runs (compute frozen 2026-12-03): e, i x1/3 (stronger gas-era damping) reached 13.3-16.3 of 20 Myr, so that row compares both models at
the latest time all four reached; e, i x3 (weaker damping) reached only ~2 Myr and is shown as not finished.
"""
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from nbody.orbits import orbital_elements
from nbody.scorecard import SOLAR, M_PLANET, A_MAX, score
from nbody.units import G, M_EARTH
from nbody.plotstyle import BLUE, ORANGE, INK, MUTED, GRID, style, save

HERE = Path(__file__).parent
DATA, R6 = HERE / "data", HERE.parent / "rung6_terrestrial" / "data"
PLOTS = HERE / "plots"
SEEDS8, SEEDS4 = range(1, 9), range(1, 5)
BAR = 2.0
COLS = [("n", "planets", False), ("m_max", "largest mass", False), ("a_largest", "where the\nlargest is", False),
        ("amd", "AMD\n(log)", True), ("s_c", "S_c\n(log)", True), ("m_in_1p5", "mass inside\n1.5 AU", False),
        ("m_mars_zone", "mass at\n1.3-2 AU", False)]
lines = []


def log(s=""):
    print(s)
    lines.append(s)


# ------------------------------------------------------------------ scorecards
def system(x, u, m, alive, n_emb, mu):
    """Planets (surviving embryos > 0.05 Mearth inside 5 AU) of one snapshot."""
    live = np.flatnonzero(alive[:n_emb])
    a, e, inc = orbital_elements(x[live], u[live], mu)
    mm = m[live] / M_EARTH
    keep = (mm > M_PLANET) & (a < A_MAX) & (a > 0)
    return dict(a=a[keep], e=e[keep], inc=inc[keep], m=mm[keep])


def card(sysd):
    return score(sysd["a"], sysd["e"], sysd["inc"], sysd["m"], np.nan, np.zeros_like(sysd["m"]))


def final(path):
    d = np.load(path)
    mu = G * float(d["M_star"])
    s = system(d["x"][-1], d["u"][-1], d["m"][-1], d["alive"][-1], int(d["n_emb"]), mu)
    return s, card(s), float(d["t"][-1]) / 1e6


def at_time(path, t_myr, ref):
    """Scorecard of a finished run (.npz) or a checkpoint at time t_myr. ref: a finished run of the same seed, for
    n_emb and M_star (checkpoints don't store them; the e, i scaling doesn't change either)."""
    r = np.load(ref)
    n_emb, mu = int(r["n_emb"]), G * float(r["M_star"])
    d = np.load(path)
    if "snap_t" in d.files:
        t, x, u, m, al = d["snap_t"], d["snap_x"], d["snap_u"], d["snap_m"], d["snap_alive"]
    else:
        t, x, u, m, al = d["t"], d["x"], d["u"], d["m"], d["alive"]
    k = int(np.argmin(np.abs(t / 1e6 - t_myr)))
    assert abs(t[k] / 1e6 - t_myr) < 0.011, f"{path.name}: no snapshot within 10 kyr of {t_myr} Myr"
    s = system(x[k], u[k], m[k], al[k], n_emb, mu)
    return s, card(s)


def budget(logpath):
    hits = re.findall(r"budget dE/E (\S+)$", logpath.read_text(), re.M)
    return float(hits[-1]) if hits else np.nan


def last_time(logpath):
    t = re.findall(r"t =\s+([\d.]+) Myr", logpath.read_text())
    return float(t[-1]) if t else np.nan


arm_c = lambda s: DATA / f"rung6c_seed{s}_pl200_inner1.87_frag.npz"
ARMS = {   # the ladder, bottom to top
    "Embryos only (Rung 6)": [R6 / f"terrestrial_seed{s}.npz" for s in SEEDS8],
    "+ planetesimal swarm (Rung 6)": [R6 / f"terrestrial_seed{s}_pl200.npz" for s in SEEDS8],
    "+ mass-matched inner disk (arm B)": [DATA / f"rung6c_seed{s}_pl200_inner1.87.npz" for s in SEEDS8],
    "+ fragmentation (arm C, the full model)": [arm_c(s) for s in SEEDS8],
}
REMOVALS = {
    "fragmentation\n(perfect mergers = arm B)": [DATA / f"rung6c_seed{s}_pl200_inner1.87.npz" for s in SEEDS8],
    "planetesimal swarm\n(all solids in embryos)": [DATA / f"rung6c_seed{s}_inner1.87_frag_nested.npz" for s in SEEDS4],
    "giant planet\n(no 2.5 MJ at 6.1 AU)": [DATA / f"rung6c_seed{s}_pl200_inner1.87_frag_nogiant.npz" for s in SEEDS4],
}
ECC_LO = [DATA / f"rung6c_seed{s}_pl200_inner1.87_frag_ecc0.333_nested_checkpoint.npz" for s in SEEDS4]
ECC_HI_LOGS = [DATA / f"rung6c_seed{s}_pl200_inner1.87_frag_ecc3_nested.log" for s in SEEDS4]

cards, systems_by_arm, times = {}, {}, {}
for name, paths in {**ARMS, **REMOVALS}.items():
    if name in cards:
        continue
    out = [final(p) for p in paths]
    systems_by_arm[name] = [o[0] for o in out]
    cards[name] = [o[1] for o in out]
    times[name] = [o[2] for o in out]
    assert all(abs(t - 20) < 0.02 for t in times[name]), f"{name}: not every run reached 20 Myr: {times[name]}"

# ------------------------------------------------------------------ check 1: same scorecards as the Rung 6 table
log("=== Check 1: Rung 6 scorecards recomputed here match final_arc/scorecard_rung6.txt ===")
ref = {}
for row in (HERE / "scorecard_rung6.txt").read_text().splitlines()[2:]:
    parts = row.split()
    label = " ".join(parts[:3])
    ref[label] = dict(n=int(parts[3]), m_max=float(parts[4]), amd=float(parts[6]), m_in_1p5=float(parts[8]))
worst = 0.0
for arm, tag in (("Embryos only (Rung 6)", "embryos"), ("+ planetesimal swarm (Rung 6)", "+planetesimals")):
    for s, c in zip(SEEDS8, cards[arm]):
        r = ref[f"seed {s} {tag}"]
        assert c["n"] == r["n"], f"seed {s} {tag}: n {c['n']} vs {r['n']}"
        worst = max(worst, abs(c["m_max"] - r["m_max"]), abs(c["m_in_1p5"] - r["m_in_1p5"]),
                    abs(c["amd"] - r["amd"]) * 100)
log(f"16 systems: planet counts identical; largest mass, mass inside 1.5 AU and 100 x AMD within {worst:.3f} "
    f"(the table rounds to 0.01 / 0.0001): {'PASS' if worst <= 0.006 else 'FAIL'}")

# ------------------------------------------------------------------ the shifts
def values(cs, key, logv):
    v = np.array([c[key] for c in cs], float)
    return np.log10(v) if logv else v


def shifts(full_cards, cs):
    z = []
    for key, _, logv in COLS:
        f = values(full_cards, key, logv)
        z.append((values(cs, key, logv).mean() - f.mean()) / f.std(ddof=1))
    return np.array(z)


FULL = "+ fragmentation (arm C, the full model)"
log("\n=== Check 2: the bar is honest (split-half null test of the full model) ===")
z_null = shifts(cards[FULL][4:], cards[FULL][:4])
log("full model, seeds 1-4 vs seeds 5-8 (z in units of seeds 5-8's scatter): "
    + ", ".join(f"{lab.split(chr(10))[0]} {z:+.2f}" for (_, lab, _), z in zip(COLS, z_null)))
log(f"largest |z| = {np.abs(z_null).max():.2f}; expected below the bar of {BAR:g} for nearly every column: "
    f"{'PASS' if np.sum(np.abs(z_null) > BAR) <= 1 else 'FAIL'}")

Z, row_names, notes = [], [], []
for name in REMOVALS:
    Z.append(shifts(cards[FULL], cards[name])); row_names.append(name)
    notes.append(f"{len(cards[name])} seeds, 20 Myr")

# stronger gas-era damping (e, i x 1/3): unfinished, so compare both models at the latest time all four runs reached
t_lo = min(float(np.load(p)["snap_t"][-1]) for p in ECC_LO) / 1e6
t_lo = np.floor(t_lo * 100) / 100
lo = [at_time(p, t_lo, arm_c(s))[1] for p, s in zip(ECC_LO, SEEDS4)]
full_lo = [at_time(arm_c(s), t_lo, arm_c(s))[1] for s in SEEDS8]
Z.append(shifts(full_lo, lo)); row_names.append("stronger gas damping\n(embryo e, i x 1/3)")
notes.append(f"4 seeds, compared at {t_lo:.2f} Myr (unfinished)")
t_hi = [last_time(p) for p in ECC_HI_LOGS]
Z.append(np.full(len(COLS), np.nan)); row_names.append("weaker gas damping\n(embryo e, i x 3)")
notes.append(f"not finished ({min(t_hi):.1f}-{max(t_hi):.1f} of 20 Myr)")
Z = np.array(Z)

log("\n=== The necessity matrix (z = shift / full-model seed scatter; needed if |z| > 2) ===")
log(f"{'ingredient removed or changed':42s}" + "".join(f"{lab.split(chr(10))[0]:>14s}" for _, lab, _ in COLS) + "   runs")
for name, z, note in zip(row_names, Z, notes):
    log(f"{name.replace(chr(10), ' '):42s}" + "".join(f"{v:>+14.1f}" if np.isfinite(v) else f"{'n/a':>14s}" for v in z)
        + f"   {note}")

# ------------------------------------------------------------------ energy budgets
log("\n=== Energy budget at the end of each run, (E_now + losses + removed) / E0 - 1 ===")
for name, paths in {**ARMS, **REMOVALS}.items():
    logs_ = [p.with_suffix(".log") for p in paths]
    b = [budget(p) for p in logs_ if p.exists()]
    if b:
        log(f"{name.replace(chr(10), ' '):45s} |dE/E| median {np.median(np.abs(b)):.1e}, max {np.max(np.abs(b)):.1e}")
log("Rung 6 baselines (first two rows) switched code mid-run (7-9.6 and 10.3-14.7 Myr), and seeds 4 and 6 carry energy "
    "jumps from single plunging planetesimals. The no-swarm runs use hybrid.step_nested; arm C does not.")

# ------------------------------------------------------------------ the ladder table
log("\n=== Scorecards: median [min, max] over seeds ===")
sol = score(SOLAR["a"], SOLAR["e"], SOLAR["inc"], SOLAR["m"], SOLAR["giant_a"], SOLAR["water"])
fmt = {"n": "{:.0f}", "m_max": "{:.2f}", "a_largest": "{:.2f}", "amd": "{:.4f}", "s_c": "{:.0f}",
       "m_in_1p5": "{:.2f}", "m_mars_zone": "{:.2f}"}
short = {"n": "planets", "m_max": "largest", "a_largest": "at", "amd": "AMD", "s_c": "S_c", "m_in_1p5": "M<1.5",
         "m_mars_zone": "M1.3-2"}
log(f"{'Solar System':45s}" + " | ".join(f"{short[k]} " + fmt[k].format(sol[k]) for k, _, _ in COLS))
for name in list(ARMS) + list(REMOVALS):
    cs = cards[name]
    cells = []
    for k, lab, _ in COLS:
        v = np.array([c[k] for c in cs], float)
        cells.append(f"{short[k]} " + fmt[k].format(np.median(v)) + f" [{fmt[k].format(v.min())}, {fmt[k].format(v.max())}]")
    log(f"{name.replace(chr(10), ' '):45s}" + " | ".join(cells))

# ------------------------------------------------------------------ figure 1: the physics ladder
def representative(cs, all_cs):
    """The seed whose scorecard sits closest to the arm's median (columns scaled by their spread)."""
    M = np.array([[np.log10(c[k]) if lg else c[k] for k, _, lg in COLS] for c in cs])
    med, sd = np.median(M, 0), M.std(0) + 1e-12
    return int(np.argmin(np.sum(((M - med) / sd) ** 2, 1)))


rows = [("The Solar System", None)] + [(n, n) for n in reversed(list(ARMS))]
fig, (ax, axt) = plt.subplots(1, 2, figsize=(15, 7.6), width_ratios=[1.35, 1])
for i, (label, arm) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.axhspan(y - 0.45, y + 0.45, color=GRID, alpha=0.35 if i % 2 == 0 else 0.0, lw=0)
    if arm is None:
        planets = [dict(a=SOLAR["a"], e=SOLAR["e"], m=SOLAR["m"])]
        col = INK
        others = []
    else:
        k = representative(cards[arm], cards[arm])
        planets = [systems_by_arm[arm][k]]
        others = [s for j, s in enumerate(systems_by_arm[arm]) if j != k]
        col = ORANGE if "full model" in arm else BLUE
        ax.text(5.6, y + 0.3, f"seed {list(SEEDS8)[k]}", color=MUTED, fontsize=8, ha="right")
    for s in others:                                   # the other seeds, small, just below the row
        ax.scatter(s["a"], np.full(len(s["a"]), y - 0.3), s=6 + 20 * s["m"], color=col, alpha=0.25, lw=0)
    for s in planets:
        for a, e, m in zip(s["a"], s["e"], s["m"]):
            ax.plot([a * (1 - e), a * (1 + e)], [y, y], color=col, lw=1.4, alpha=0.7, solid_capstyle="round")
            ax.scatter([a], [y], s=40 + 260 * m ** (2 / 3) * 1.6, color=col, edgecolor="white", lw=1.2, zorder=3)
    ax.text(0.31, y + 0.3, label, color=INK, fontsize=10, va="center", fontweight="bold" if arm is None else None)
ax.set_xscale("log")
ax.set_xlim(0.3, 6)
ax.set_xticks([0.4, 0.7, 1, 1.5, 2, 3, 5], ["0.4", "0.7", "1", "1.5", "2", "3", "5"])
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_yticks([])
ax.set_xlabel("semi-major axis [AU]   (bars: pericenter to apocenter; faint dots: the other 7 seeds)")
style(ax)
ax.grid(False, axis="y")
ax.set_title("The physics ladder: one ingredient added per row, a representative system each", color=INK,
             loc="left", fontsize=11)

axt.axis("off")
heads = ["planets", "largest [Me]", "AMD", "M<1.5 AU", "M 1.3-2 AU"]
keys = ["n", "m_max", "amd", "m_in_1p5", "m_mars_zone"]
f2 = {"n": "{:.0f}", "m_max": "{:.2f}", "amd": "{:.3f}", "m_in_1p5": "{:.2f}", "m_mars_zone": "{:.2f}"}
for j, h in enumerate(heads):
    axt.text(0.02 + 0.2 * j, len(rows) - 0.5, h, transform=axt.transData, fontsize=9, color=MUTED, ha="left")
for i, (label, arm) in enumerate(rows):
    y = len(rows) - 1 - i
    for j, k in enumerate(keys):
        if arm is None:
            txt = f2[k].format(sol[k])
        else:
            v = np.array([c[k] for c in cards[arm]], float)
            txt = f2[k].format(np.median(v)) + f"\n[{f2[k].format(v.min())}–{f2[k].format(v.max())}]"
        axt.text(0.02 + 0.2 * j, y, txt, fontsize=9.5 if arm is None else 9, color=INK, va="center", ha="left")
axt.set_xlim(0, 1)
axt.set_ylim(-0.6, len(rows) - 0.4)                    # same rows as the ladder
axt.set_title("Scorecard: median [range] over 8 seeds", color=INK, loc="left", fontsize=11)
fig.text(0.01, 0.005, "Arm A (hot-disk solids) is skipped: steps 2-3 were not run. Rung 6 rows: code switched mid-run; "
         "seeds 4 and 6 carry energy jumps.", color=MUTED, fontsize=8)
PLOTS.mkdir(exist_ok=True)
save(fig, PLOTS, "physics_ladder.png")

# ------------------------------------------------------------------ figure 2: the necessity matrix
cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#e6e5e1", ORANGE])
fig, ax = plt.subplots(figsize=(12, 5.4))
shown = np.clip(Z, -5, 5)
ax.imshow(np.where(np.isfinite(shown), shown, 0), cmap=cmap, vmin=-5, vmax=5, aspect="auto")
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]):
        if not np.isfinite(Z[i, j]):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor=GRID, hatch="///", lw=0))
            continue
        strong = abs(Z[i, j]) > BAR
        ax.text(j, i, f"{Z[i, j]:+.1f}", ha="center", va="center", fontsize=10, color=INK,
                fontweight="bold" if strong else None)
        if strong:
            ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor=INK, lw=1.6))
ax.set_xticks(range(len(COLS)), [lab for _, lab, _ in COLS], fontsize=9)
ax.set_yticks(range(len(row_names)), [f"{n}\n{note}" for n, note in zip(row_names, notes)], fontsize=8.5)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("The necessity matrix: what each removed ingredient does to the scorecard\n"
             f"z = shift of the mean / seed scatter of the full model (arm C, 8 seeds); boxed: |z| > {BAR:g}, "
             "the ingredient is needed for that row", color=INK, loc="left", fontsize=10)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-5, 5))
cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
cb.set_label("z  (blue: lower without it, orange: higher; clipped at ±5)", fontsize=8.5)
save(fig, PLOTS, "necessity_matrix.png")

(HERE / "ladder_scorecard.txt").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------ the talk version of the matrix: plain words, same numbers
PLAIN_ROWS = ["No fragmentation\n(perfect mergers)", "No planetesimal swarm", "No giant planet",
              "Stronger gas damping\n(compared at 13 Myr)", "Weaker gas damping\n(not finished)"]
PLAIN_COLS = ["number of\nplanets", "biggest\nplanet's mass", "where the\nbiggest is", "how excited\nthe orbits are",
              "how bunched\ntogether", "mass inside\n1.5 AU", "mass in the\nMars zone"]
fig, ax = plt.subplots(figsize=(13, 5.6))
ax.imshow(np.where(np.isfinite(shown), shown, 0), cmap=cmap, vmin=-5, vmax=5, aspect="auto")
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]):
        if not np.isfinite(Z[i, j]):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor=GRID, hatch="///", lw=0))
            continue
        strong = abs(Z[i, j]) > BAR
        ax.text(j, i, f"{Z[i, j]:+.1f}", ha="center", va="center", fontsize=13, color=INK,
                fontweight="bold" if strong else None)
        if strong:
            ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor=INK, lw=2))
ax.set_xticks(range(len(COLS)), PLAIN_COLS, fontsize=12)
ax.set_yticks(range(len(PLAIN_ROWS)), PLAIN_ROWS, fontsize=12.5)
ax.xaxis.tick_top()
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
cb.set_label("change, in units of the normal\nrun-to-run variation", fontsize=11)
cb.set_ticks([-4, -2, 0, 2, 4], labels=["−4\nlower", "−2", "0", "+2", "+4\nhigher"])
fig.text(0.01, 0.015, "Boxed: changed by more than twice the normal variation, so that physics is needed for that number.",
         fontsize=11, color=MUTED)
save(fig, PLOTS, "necessity_matrix_talk.png")
