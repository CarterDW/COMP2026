"""Final arc, step 4b: four staged collisions in the fragmenting integrator, seen from the target.

Run from anywhere:  python path/to/collision_gallery.py   -> final_arc/plots/collision_gallery.png

Same staged setup as test_fragmenting.py (0.5 Mearth target at 1 AU), but with a 30-minute step so the hours after
impact are resolved. Tracks are positions relative to the pair's center of mass, in target radii, in an oblique view
(VIEW): the projectile arrives along x, and fragments leave on a ring perpendicular to the line of centers, which
the view shows as an ellipse.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import nbody.collisions as col
import nbody.hybrid as hy
from nbody.plotstyle import BLUE, ORANGE, AQUA, YELLOW, MAGENTA, INK, MUTED, style, save
import test_fragmenting as T

HERE = Path(__file__).parent
DT = 30 / (365.25 * 24 * 60)                     # 30 minutes, in years
N_STEPS = 400
VIEW = np.array([[1.0, -0.55, 0.0], [0.0, -0.35, 1.0]])     # screen axes from (x, y, z)
CASES = [(0.3, 1.0, 0.0), (0.3, 1.5, 0.2), (0.3, 1.6, 0.85), (1.0, 4.0, 0.1)]
COLORS = [BLUE, AQUA, YELLOW, MAGENTA]

fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
for ax, (g, vv, b), color in zip(axes, CASES, COLORS):
    st, v_imp = T.staged(g, vv, b, d0_radii=4.0)
    s = {k: np.array(val) for k, val in st.items()}
    s["rc"][:] = hy.critical_radii(s["Q"], s["v"], s["m"], s["alive"], T.MU, DT)
    log, n_log = np.zeros((20, hy.LOG_COLS_FRAG)), 0
    acc = hy.far_accelerations(s["Q"], s["m"], s["alive"], s["big"], s["rc"])
    track = np.full((N_STEPS, len(s["m"]), 2), np.nan)
    M_pair = s["m"][:2].sum()
    for i in range(N_STEPS):
        before = n_log
        n_log = hy.step_fragmenting(s["Q"], s["v"], s["m"], s["R"], s["alive"], s["big"], s["comp"], s["rc"], T.MU,
                                    T.M_STAR, DT, log, n_log, i * DT, acc, T.M_FRAG)
        if n_log > before:
            s["rc"][:] = hy.critical_radii(s["Q"], s["v"], s["m"], s["alive"], T.MU, DT)
            acc[:] = hy.far_accelerations(s["Q"], s["m"], s["alive"], s["big"], s["rc"])
        live = s["alive"]
        com = (s["m"][live, None] * s["Q"][live]).sum(0) / s["m"][live].sum()
        track[i, live] = (s["Q"][live] - com) @ VIEW.T / st["R"][0]
    regime = int(log[0, 6])
    for k in range(len(s["m"])):
        if np.isfinite(track[:, k, 0]).any():
            lw = 2.5 if k == 0 else (1.8 if k == 1 else 0.6)
            ax.plot(track[:, k, 0], track[:, k, 1], color=INK if k == 0 else color, lw=lw, alpha=0.9)
    ax.add_patch(plt.Circle(track[-1, 0], s["R"][0] / st["R"][0], color=INK, alpha=0.25))
    n_f = int(log[0, 8])
    if regime == col.HIT_AND_RUN:
        fate = f"both survive: target {log[0, 9] / st['m'][0]:.0%}, projectile {log[0, 10] / st['m'][1]:.0%} of its mass"
    else:
        fate = f"remnant {log[0, 9] / M_pair:.0%} of the pair" + (f", {n_f} fragments" if n_f else "")
    ax.set_title(f"{col.NAMES[regime]}\nmass ratio {g:g}, v = {log[0, 11] / col.escape_speed(st['m'][0], st['m'][1]):.2f}"
                 f" v_esc, b = {log[0, 12]:.2f}\n{fate}", color=INK, fontsize=9)
    ax.set_aspect("equal")
    lim = 40
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("target radii")
    style(ax)
axes[0].set_ylabel("target radii  (oblique view)")
fig.suptitle(f"Collisions in the integrator: {N_STEPS * 0.5:.0f} hours after a staged impact, in 30-minute steps "
             "(black: target; thin: fragments)", color=INK, fontsize=11)
save(fig, HERE / "plots", "collision_gallery.png")
