"""Final arc, step 8: the long-term fate of the step-5 systems, from the runs of longterm.py (no new compute; frozen
2026-12-03).

Run from anywhere:  python path/to/longterm_figs.py  ->  final_arc/plots/longterm_fate.png, final_arc/longterm_log.txt

Each system is a finished Rung 6c run's final state at 20 Myr, cut to its surviving embryos and the giant (leftover
planetesimals and fragments dropped: an approximation, since they would keep damping the planets a little longer),
then run on with perfect mergers. 7 of 18 reached 100 Myr more; the rest stopped where the checkpoints are (their
snapshot history is used up to that time). The shadow copies for the Lyapunov time were never run, so the plan's
"Lyapunov time vs planet count" panel is not made.

Planets are bodies above 0.05 Mearth inside 5 AU, excluding the giant, as in the step-5 scorecard. Ages are counted
from the start of the disk: a system's longterm t = 0 is its age 20 Myr.
"""
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from nbody.orbits import orbital_elements
from nbody.scorecard import SOLAR, score, M_PLANET, A_MAX
from nbody.units import G, M_EARTH
from nbody.plotstyle import BLUE, ORANGE, INK, MUTED, GRID, style, save

HERE = Path(__file__).parent
D, PLOTS = HERE / "data" / "longterm", HERE / "plots"
T0 = 20.0                    # Myr: age at the hand-off
STRIDE = 10                  # snapshots are 10 kyr apart; analyse every 100 kyr
ARMS = {"arm B (perfect mergers)": ("pl200_inner1.87", BLUE),
        "arm C (fragmentation)": ("pl200_inner1.87_frag", ORANGE),
        "no swarm (perfect mergers)": ("inner1.87_frag", MUTED)}
lines = []


def log(s=""):
    print(s)
    lines.append(s)


def load(tag):
    f = D / f"{tag}.npz"
    if f.exists():
        d = np.load(f, allow_pickle=True)
        return dict(t=d["t"], x=d["x"], u=d["u"], m=d["m"], alive=d["alive"], log=d["log"], M_star=float(d["M_star"]),
                    finished=True, kept=d["kept"])
    d = np.load(D / f"{tag}_checkpoint.npz", allow_pickle=True)
    return dict(t=d["snap_t"], x=d["snap_x"], u=d["snap_u"], m=d["snap_m"], alive=d["snap_alive"], log=d["log"],
                M_star=float(d["M_star"]), finished=False, kept=d["kept"])


def has_giant(tag, kept):
    src = np.load(HERE / "data" / f"{tag}.npz")
    return bool(src["alive"][-1][-1]) and kept[-1] == src["alive"].shape[1] - 1


def planets_at(d, k, giant):
    mu = G * d["M_star"]
    n = d["m"].shape[1] - (1 if giant else 0)
    live = np.flatnonzero(d["alive"][k, :n])
    a, e, inc = orbital_elements(d["x"][k, live], d["u"][k, live], mu)
    m = d["m"][k, live] / M_EARTH
    keep = (m > M_PLANET) & (a < A_MAX) & (a > 0)
    return a[keep], e[keep], inc[keep], m[keep]


def amd(a, e, inc, m):
    return score(a, e, inc, m, np.nan, np.zeros_like(m))["amd"] if len(m) else np.nan


def budget(tag):
    hits = re.findall(r"dE/E ([+-][\d.e+-]+)", (D / f"{tag}.log").read_text())
    return float(hits[-1])


systems = []
for arm, (suffix, col) in ARMS.items():
    for s in range(1, 9):
        tag = f"rung6c_seed{s}_{suffix}"
        if not (D / f"{tag}.log").exists():
            continue
        d = load(tag)
        g = has_giant(tag, d["kept"])
        ks = np.arange(0, len(d["t"]), STRIDE)
        if ks[-1] != len(d["t"]) - 1:
            ks = np.append(ks, len(d["t"]) - 1)
        t = T0 + d["t"][ks] / 1e6
        A, N = [], []
        for k in ks:
            a, e, inc, m = planets_at(d, k, g)
            A.append(amd(a, e, inc, m)); N.append(len(m))
        n_body0 = int(d["alive"][0].sum()); n_body1 = int(d["alive"][-1].sum())
        merges = d["log"][:, 0] / 1e6 + T0 if len(d["log"]) else np.array([])
        lost = n_body0 - n_body1 - len(merges)                     # removed: hit the star or ejected
        systems.append(dict(tag=tag, arm=arm, col=col, seed=s, t=t, amd=np.array(A), n=np.array(N), giant=g,
                            finished=d["finished"], merges=merges, lost=lost, budget=budget(tag), d=d))

# ------------------------------------------------------------------ check 1: the hand-off reproduces step 5
log("=== Check 1: each system's first snapshot has the step-5 final planets (count and AMD) ===")
worst = 0.0
for s in systems:
    src = np.load(HERE / "data" / f"{s['tag']}.npz")
    mu = G * float(src["M_star"])
    n_emb = int(src["n_emb"])
    live = np.flatnonzero(src["alive"][-1][:n_emb])
    a, e, inc = orbital_elements(src["x"][-1][live], src["u"][-1][live], mu)
    m = src["m"][-1][live] / M_EARTH
    keep = (m > M_PLANET) & (a < A_MAX) & (a > 0)
    n5, amd5 = int(keep.sum()), amd(a[keep], e[keep], inc[keep], m[keep])
    assert n5 == s["n"][0], f"{s['tag']}: {n5} planets at step 5 vs {s['n'][0]} at the hand-off"
    worst = max(worst, abs(amd5 - s["amd"][0]) / amd5)
log(f"{len(systems)} systems: planet counts identical; AMD relative difference at most {worst:.1e}: "
    f"{'PASS' if worst < 1e-6 else 'FAIL'}")

# ------------------------------------------------------------------ check 2: energy
log("\n=== Check 2: energy budget at the last checkpoint, (E + removed - E0) / |E0| ===")
b = np.array([abs(s["budget"]) for s in systems])
log(f"median {np.median(b):.1e}, max {b.max():.1e} ({systems[int(np.argmax(b))]['tag']}); "
    f"{'PASS' if b.max() < 1e-3 else 'FAIL'} against 1e-3 (the step-5 runs' own level)")

# ------------------------------------------------------------------ the answers
log("\n=== Each system (ages in Myr; planets > 0.05 Mearth inside 5 AU) ===")
log(f"{'system':42s} {'reached':>8s} {'planets':>9s} {'AMD':>17s} {'mergers':>8s} {'removed':>8s} {'giant':>6s}")
for s in systems:
    log(f"{s['tag']:42s} {s['t'][-1]:8.1f} {s['n'][0]:>4d} -> {s['n'][-1]:<3d} {s['amd'][0]:.4f} -> {s['amd'][-1]:.4f} "
        f"{len(s['merges']):8d} {s['lost']:8d} {'yes' if s['giant'] else 'no':>6s}")
sol_amd = score(SOLAR["a"], SOLAR["e"], SOLAR["inc"], SOLAR["m"], SOLAR["giant_a"], SOLAR["water"])["amd"]
fin = [s for s in systems if s["finished"]]
changed = [s for s in systems if s["n"][-1] != s["n"][0]]
log(f"\nStable? {len(changed)} of {len(systems)} systems changed their planet count after 20 Myr "
    f"({sum(len(s['merges']) for s in systems)} mergers, {sum(s['lost'] for s in systems)} bodies removed in all).")
first = [s["merges"].min() for s in systems if len(s["merges"])]
if first:
    log(f"   first merger after the hand-off: median age {np.median(first):.0f} Myr (range {min(first):.0f}-{max(first):.0f})")
ratio = np.array([s["amd"][-1] / s["amd"][0] for s in systems])
log(f"Cooling toward the Solar System? final/initial AMD: median {np.median(ratio):.2f} (range {ratio.min():.2f}-"
    f"{ratio.max():.2f}); systems within 2x of the Solar System's {sol_amd:.4f} at the end: "
    f"{sum(s['amd'][-1] < 2 * sol_amd for s in systems)} of {len(systems)}")
log("Lyapunov time vs planet count: not available (the shadow copies were never run; compute frozen 2026-12-03).")

# ------------------------------------------------------------------ figure
fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), width_ratios=[1.3, 1.1, 0.9])
for s in systems:
    ax = axs[0]
    ax.semilogy(s["t"], s["amd"], color=s["col"], lw=1.3, alpha=0.85)
    if not s["finished"]:
        ax.plot(s["t"][-1], s["amd"][-1], "o", mfc="white", mec=s["col"], ms=5, mew=1.3)
    jitter = {"arm B (perfect mergers)": -0.12, "arm C (fragmentation)": 0.12}.get(s["arm"], 0.0)
    axs[1].step(s["t"], s["n"] + jitter + 0.03 * (s["seed"] - 4.5), where="post", color=s["col"], lw=1.2, alpha=0.8)
    axs[2].loglog(s["amd"][0], s["amd"][-1], "o", color=s["col"], ms=8 if s["finished"] else 6,
                  mfc=s["col"] if s["finished"] else "white", mec=s["col"] if not s["finished"] else "white", mew=1.3)
for ax in axs[:2]:
    ax.set_xlabel("age [Myr]")
    ax.set_xlim(T0 - 2, T0 + 102)
    style(ax)
axs[0].axhline(sol_amd, color=INK, lw=1.2, ls="--")
axs[0].text(T0 + 1, sol_amd * 1.15, "Solar System", color=INK, fontsize=8.5)
axs[0].set_ylabel("AMD of the planets")
axs[0].set_title("Do the orbits calm down?", loc="left", color=INK, fontsize=10)
axs[1].set_ylabel("planets (> 0.05 Mearth inside 5 AU)")
axs[1].set_title("Are they stable? Planet count after formation", loc="left", color=INK, fontsize=10)
lim = np.array([1e-3, 0.2])
axs[2].loglog(lim, lim, color=MUTED, lw=1, ls="--")
axs[2].text(1.3e-3, 1.7e-3, "no change", color=MUTED, fontsize=8, rotation=38)
axs[2].plot([sol_amd], [sol_amd], "*", color=INK, ms=14)
axs[2].text(sol_amd * 1.2, sol_amd * 0.75, "Solar System", color=INK, fontsize=8.5)
axs[2].set_xlabel("AMD at 20 Myr")
axs[2].set_ylabel("AMD at the end")
axs[2].set_title("Start vs end", loc="left", color=INK, fontsize=10)
style(axs[2])
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=c, lw=2, label=a) for a, (_, c) in ARMS.items()] + \
          [Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, label="run stopped early (compute frozen)")]
axs[1].legend(handles=handles, frameon=False, fontsize=8, loc="upper right")
fig.suptitle("Step 8: the simulated systems after formation, 20 -> 120 Myr (embryos + giant only; planetesimals "
             "dropped, perfect mergers)", color=INK, fontsize=11)
PLOTS.mkdir(exist_ok=True)
save(fig, PLOTS, "longterm_fate.png")
(HERE / "longterm_log.txt").write_text("\n".join(lines) + "\n")
