"""Step 6: the headline figure, the agent's shot as a movie, and the answer.

    python step6.py      -> results/step6_headline.png, results/step6_shot.{gif,mp4}, results/step6_log.txt

1. Success vs simulations per course (log x) on the hard held-out courses with N = 2-4, in the full game
   (tier 2, T_max = 20): random shots (1 - (1 - p)^B per course, p = the course's sinking fraction on step 2's 128 x 128 grid), CMA-ES at
   each budget (step 2's first sink), the exhaustive grid (16384) and grid + refinement (~21500), the one-shot
   policies (MLP wide_s1 and Deep Sets t2_ds_s1, 1 simulation), and Deep Sets + CMA-ES refine (budgets 30 and
   100 including the policy's shot, step 4). Step 5's in-flight controller was dropped (one shot is the game).
2. A movie of the Deep Sets shot on a 4-planet course next to the CMA-ES shot, on the same clock.
3. How many simulations of per-course search the policy is worth: the CMA-ES budget at which CMA-ES matches the
   policy's one-shot success.
"""
import sys, math
import numpy as np
import torch
sys.argv = ["step4.py", "--figures", "--tier", "2"]
import step4
import step3 as s3
import golf as g
import render
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import imageio_ffmpeg

OUT = "results/"
LOG = []


def log(x=""):
    print(x, flush=True); LOG.append(x)


o2 = np.load(OUT + "step2_tier2.npz")
sel = np.isin(o2["N"], (2, 3, 4))
ref = np.load(OUT + "step4_refine_tier2.npz")
rsel = np.isin(ref["N"], (2, 3, 4))
c = {k: s3.TEST[k] for k in ("hole", "pos", "mass", "radius")}
idx = np.flatnonzero(np.isin(s3.TEST_N, (2, 3, 4)))
assert np.array_equal(s3.TEST_N[idx], o2["N"][sel])            # the same 1500 courses as step 2


def one_shot(run, cls):
    pol = step4.load(run, cls)
    th, v = step4.shots(pol, {k: c[k][idx] for k in c})
    oc, _, _ = g.run_shots(s3.TEST, idx, th, v, t_max=g.T_MAX)
    return oc == g.SUNK, th, v


ds_ok, ds_th, ds_v = one_shot("t2_ds_s1", step4.DeepSets)
mlp_ok, _, _ = one_shot("t2_wide_s1", step4.MLP)
B = np.unique(np.round(np.logspace(0, math.log10(3000), 200)).astype(int))
cma = np.array([np.mean(o2["cma_first"][sel] <= b) for b in B])
p = o2["grid_frac"][sel]                 # each course's sinking fraction over all 16384 grid shots (step 2's
#                                          rand_frac rests on 16 random shots, so most courses read p = 0)
rand = np.array([np.mean(1 - (1 - p) ** b) for b in B])
ref_first = ref["first"][rsel]
pts = {"Deep Sets, one shot": (1, ds_ok.mean()), "MLP, one shot": (1, mlp_ok.mean()),
       "Deep Sets + CMA-ES, 30": (30, np.mean(ref_first <= 30)), "Deep Sets + CMA-ES, 100": (100, np.mean(ref_first <= 100)),
       "grid, 16384": (16384, o2["grid_solved"][sel].mean()), "grid + refine, ~21500": (21504, o2["exh_solved"][sel].mean())}
worth = float(np.interp(ds_ok.mean(), cma, B)) if ds_ok.mean() <= cma.max() else np.inf
for name, (b, s) in pts.items():
    log(f"{name}: {100 * s:.1f}% at {b} simulation{'s' * (b > 1)}")
log(f"CMA-ES: {100 * np.interp(30, B, cma):.1f}% at 30, {100 * np.interp(100, B, cma):.1f}% at 100, "
    f"{100 * cma[-1]:.1f}% at 3000; random shots: {100 * np.interp(100, B, rand):.1f}% at 100, {100 * rand[-1]:.1f}% at 3000")
log(f"the one-shot Deep Sets policy ({100 * ds_ok.mean():.1f}%) is worth ~{worth:.0f} CMA-ES simulations per course "
    f"on 2-4 planet courses")

fig, ax = plt.subplots(figsize=(9, 5.4))
ax.plot(B, 100 * rand, color="#9a9a9a", lw=1.8, label="random shots")
ax.plot(B, 100 * cma, color="#2a78d6", lw=2.2, label="CMA-ES (search each course from scratch)")
style = {"Deep Sets, one shot": ("*", "#eb6834", 16), "MLP, one shot": ("o", "#9a6b3a", 8),
         "Deep Sets + CMA-ES, 30": ("D", "#eb6834", 8), "Deep Sets + CMA-ES, 100": ("D", "#eb6834", 8),
         "grid, 16384": ("s", "#5a5a5a", 7), "grid + refine, ~21500": ("s", "#1d1d1d", 7)}
offs = {"Deep Sets, one shot": (9, -4), "MLP, one shot": (9, -4), "Deep Sets + CMA-ES, 30": (-118, -30),
        "Deep Sets + CMA-ES, 100": (8, -30), "grid, 16384": None, "grid + refine, ~21500": (-112, -30)}
for name, (b, s) in pts.items():
    m, col, ms = style[name]
    ax.plot(b, 100 * s, m, color=col, ms=ms, mec="white", mew=0.8, zorder=5)
    if offs[name] is None:
        continue
    label = "exhaustive grid\n(16k–21k shots): 100%" if name.startswith("grid") else f"{name}: {100 * s:.1f}%"
    ax.annotate(label, (b, 100 * s), xytext=offs[name], textcoords="offset points", fontsize=8, color=col)
ax.axvline(worth, color="#eb6834", ls=":", lw=1)
ax.set(xscale="log", xlim=(0.8, 4e4), ylim=(0, 104), xlabel="simulated shots per course",
       ylabel="held-out 2–4 planet courses sunk (%)",
       title=f"One shot from the trained policy is worth ~{worth:.0f} shots of per-course search")
ax.grid(True, color="#e4e3df", lw=0.6)
ax.legend(fontsize=8, loc="lower right", frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "step6_headline.png", dpi=120)
plt.close(fig)

# ---- movie: the Deep Sets shot and the CMA-ES shot on a 4-planet course, same clock ----------------------------
four = np.flatnonzero((s3.TEST_N[idx] == 4) & ds_ok & np.isfinite(o2["cma_first"][sel]))
k = int(four[np.argmax(o2["cma_first"][sel][four] * (o2["cma_first"][sel][four] < 400))])   # a hole that cost CMA-ES a lot
i = int(idx[k])
cc = {kk: c[kk][i:i + 1] for kk in c}
shots = [("trained policy: one shot", ds_th[k], ds_v[k], "#ffd27f"),
         (f"CMA-ES: found after {int(o2['cma_first'][i])} tries", o2["cma_shot"][i, 0], o2["cma_shot"][i, 1], "#ff8fd0")]
trajs = []
for name, th, v, col in shots:
    r = g.simulate(cc, np.array([th]), np.array([v]), t_max=g.T_MAX, dtype=g.GAME_DTYPE, record_every=4, graph=False)
    kk = int(np.searchsorted(r["t"], float(r["t_event"][0]))) + 1
    trajs.append((r["traj"].cpu().numpy()[0, :kk], r["t"][:kk], g.OUTCOME_NAMES[int(r["outcome"][0])]))
log(f"movie: test course {i} (4 planets); policy {trajs[0][2]} at t = {trajs[0][1][-1]:.2f}, CMA-ES {trajs[1][2]} at "
    f"t = {trajs[1][1][-1]:.2f}")

bgs = []
for _ in shots:                                              # course background once, as an image
    f, a = plt.subplots(figsize=(4.8, 4.8), dpi=100, facecolor=render.SKY_BOT)
    f.subplots_adjust(0, 0, 1, 1)
    cc["N"] = 4
    render.draw_course(a, cc, seed=i)
    f.canvas.draw()
    bgs.append(np.asarray(f.canvas.buffer_rgba())[..., :3].copy())
    plt.close(f)
t_end = max(t[-1] for _, t, _ in trajs)
times = np.concatenate([np.linspace(0, t_end, 70), np.full(14, t_end)])
fig, axs = plt.subplots(1, 2, figsize=(9.6, 5.1), dpi=100, facecolor=render.SKY_BOT)
fig.subplots_adjust(0.005, 0.005, 0.995, 0.9, 0.01, 0)
lines, heads = [], []
for a, bgimg, (name, _, _, col) in zip(axs, bgs, shots):
    a.imshow(bgimg, extent=[-g.BOX, g.BOX, -g.BOX, g.BOX], origin="upper")
    a.set_xlim(-g.BOX, g.BOX); a.set_ylim(-g.BOX, g.BOX); a.axis("off")
    a.set_title(name, color=render.TEXT, fontsize=11)
    lines.append(a.plot([], [], color=col, lw=2.2)[0])
    heads.append(a.plot([], [], "o", color="white", ms=4)[0])
txt = fig.suptitle("", color=render.TEXT, fontsize=10, y=0.985)


def frame(n):
    tt = times[n]
    for (tr, t, oc), ln, hd in zip(trajs, lines, heads):
        m = t <= tt
        ln.set_data(tr[m, 0], tr[m, 1])
        hd.set_data([tr[m][-1, 0]], [tr[m][-1, 1]])
    txt.set_text(f"held-out course with 4 planets · t = {tt:.2f}")
    return lines + heads + [txt]


anim = FuncAnimation(fig, frame, frames=len(times), blit=False)
anim.save(OUT + "step6_shot.gif", writer=PillowWriter(fps=14), savefig_kwargs={"facecolor": render.SKY_BOT})
w = None
for n in range(len(times)):
    frame(n); fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    if w is None:
        h_, w_ = (img.shape[0] // 2) * 2, (img.shape[1] // 2) * 2
        w = imageio_ffmpeg.write_frames(OUT + "step6_shot.mp4", (w_, h_), fps=14,
                                        output_params=["-pix_fmt", "yuv420p", "-crf", "24"])
        w.send(None)
    w.send(np.ascontiguousarray(img[:h_, :w_]))
w.close()
open(OUT + "step6_log.txt", "w").write("\n".join(LOG) + "\n")
