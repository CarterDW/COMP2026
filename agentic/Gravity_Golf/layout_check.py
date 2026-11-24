"""Compare course layouts: uniform (planets anywhere) vs relay (blocker + detour chain).

Plots: results/layout_engagement.png   how many planets the sinking shots actually use
       results/layout_gallery.png      four relay courses with a sinking shot that uses the most planets
Log:   results/layout_log.txt
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import golf as g
import relevance as rel

lines = []
def log(s=""):
    print(s, flush=True); lines.append(s)

INK, INK2 = "#0b0b0b", "#52514e"
COL = {"uniform": "#a7a59c", "relay": "#2a78d6"}
NC = 200
res = {}
for layout in ("uniform", "relay"):
    for N in (2, 3, 4):
        c = g.make_courses(NC, N, hard=True, seed=777 + N, layout=layout)
        for tier, t_max in ((1, g.T_MAX_TIER1), (2, g.T_MAX)):
            f2, most, best, sf = rel.engagement(c, t_max)
            inf, use = rel.ablation(c, t_max)
            res[layout, N, tier] = (f2, most, best, sf, inf, use, c)
            log(f"{layout:7s} N={N} tier {tier}: sinking shots using >= 2 planets (median over courses) "
                f"{100*np.nanmedian(f2):5.1f}%; courses where some sink uses >= 2: {100*np.mean(most >= 2):5.1f}%, "
                f">= 3: {100*np.mean(most >= 3):5.1f}%; unsolved on 64^2 grid {np.sum(most < 0)}; "
                f"sink fraction {100*sf.mean():.2f}%; planets with influence < 2%: {100*np.nanmean(inf < 0.02):.1f}%")

fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True, sharey=True)
for ax, tier in zip(axs, (1, 2)):
    x = np.arange(3)
    for k, layout in enumerate(("uniform", "relay")):
        for j, thr in enumerate((2, 3)):
            p = [np.mean(res[layout, N, tier][1] >= thr) for N in (2, 3, 4)]
            ax.bar(x + (k * 2 + j - 1.5) * 0.19, 100 * np.array(p), 0.17, color=COL[layout],
                   alpha=1.0 if thr == 2 else 0.55, edgecolor="white", lw=1,
                   label=f"{layout}: some sink passes ≥ {thr} planets")
    ax.set_xticks(x, [f"{N} planets" for N in (2, 3, 4)])
    ax.set_title(f"Tier {tier} (T_max = {g.T_MAX_TIER1 if tier == 1 else g.T_MAX:g}): "
                 "courses whose sinking shots chain slingshots", color=INK, loc="left", fontsize=10)
    ax.grid(True, axis="y", color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel(f"courses (%), {NC} per bar; close pass = within 3 radii")
axs[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.savefig("results/layout_engagement.png", dpi=150)
plt.close(fig)

import torch, render
fig, axs = plt.subplots(2, 2, figsize=(10, 10), facecolor=render.SKY_BOT)
fig.subplots_adjust(0.005, 0.005, 0.995, 0.995, 0.01, 0.01)
for ax, (N, tier) in zip(axs.ravel(), ((3, 1), (4, 1), (3, 2), (4, 2))):
    f2, most, best, sf, inf, use, c = res["relay", N, tier]
    i = int(np.argmax(most + 0.001 * np.nan_to_num(f2)))
    ci = {k: c[k][i:i + 1] for k in ("hole", "pos", "mass", "radius")}; ci["N"] = N
    t_max = g.T_MAX_TIER1 if tier == 1 else g.T_MAX
    th_h = math.atan2(ci["hole"][0, 1], ci["hole"][0, 0] - g.TEE[0])
    r = g.simulate(ci, np.array([th_h, best[i, 0]]), np.array([1.5, best[i, 1]]), t_max=t_max,
                   dtype=g.GAME_DTYPE, record_every=4)
    tr, te, ts = r["traj"].cpu().numpy(), r["t_event"].cpu().numpy(), r["t"]
    render.draw_course(ax, ci, seed=50 + 10 * tier + N)
    for j in (0, 1):
        kk = int(np.searchsorted(ts, te[j])) + 1
        render.draw_shot(ax, tr[j, :kk], int(r["outcome"][j]), width=1.6 if j == 0 else 2.4)
    render.caption(ax, f"relay · {N} planets · tier {tier} · sink passes "
                       f"{most[i]} planets · {te[1]:.1f}-unit flight")
fig.savefig("results/layout_gallery.png", dpi=110, facecolor=render.SKY_BOT)
plt.close(fig)
open("results/layout_log.txt", "w").write("\n".join(lines) + "\n")
