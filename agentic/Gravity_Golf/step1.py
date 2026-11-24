"""Step 1: the reward landscape over (theta, v0).

Plots:  results/step1_landscape.png    log d_min maps for 1-, 2- and 4-planet courses, with three
                                        sinking shots from different basins drawn on each course
        results/step1_zoom.png         full map, x100 and x10^4 zooms on a sink boundary (1 vs 4 planets)
        results/step1_uncertainty.png  f(eps) = fraction of shot pairs eps apart whose outcomes differ
Log:    results/step1_log.txt
Cache:  results/step1_cache.npz (rerun with --fresh to resimulate)

Everything here runs in float64: the GPU integrator is launch-bound, so float64 costs almost nothing
and removes rounding as a source of fake fractal structure.
"""
import math, sys, time, os
import numpy as np
import torch
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.colors import to_rgb
import functools
import golf as g

# steps 0-1 were run with the original flight limit T_max = 4 (the game now uses 20)
g.T_MAX = 4.0
g.simulate = functools.partial(g.simulate, t_max=g.T_MAX)

OUT = "results/"
F64 = torch.float64
FRESH = "--fresh" in sys.argv
log_lines = []


def log(s=""):
    print(s, flush=True)
    log_lines.append(s)


C_SUNK, C_PLANET = "#eb6834", "#3d3b35"
C_PICK = ["#6250d6", "#1baf7a", "#e87ba4"]
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
CMAP = plt.get_cmap("Blues_r")
LOG_D_MAX = math.log10(2.4 / g.R_HOLE)

TH_RANGE = (-math.pi, math.pi)
V_RANGE = (0.3, 3.0)
NPIX = 512


def course(planets, hole):
    """planets: list of (x, y, M)."""
    pl = np.array(planets, float).reshape(-1, 3)
    m = pl[None, :, 2]
    return dict(hole=np.array([hole], float), pos=pl[None, :, :2].copy(), mass=m,
                radius=g.planet_radius(m), N=pl.shape[0])


COURSES = {
    "1 planet": course([(0.0, 0.02, 0.12)], (0.8, 0.0)),
    "2 planets": course([(-0.15, 0.08, 0.10), (0.4, -0.05, 0.07)], (0.8, 0.2)),
    "4 planets": course([(-0.25, 0.1, 0.10), (0.15, -0.2, 0.12), (0.35, 0.3, 0.07),
                         (-0.1, -0.55, 0.08)], (0.8, -0.1)),
}
EMPTY = course([], (0.8, 0.0))


def run(c, th, v, batch=2**19):
    th = np.asarray(th, float).ravel(); v = np.asarray(v, float).ravel()
    oc = np.empty(th.size, np.int8); dm = np.empty(th.size)
    for i in range(0, th.size, batch):
        r = g.simulate(c, th[i:i + batch], v[i:i + batch], dtype=F64)
        oc[i:i + batch] = r["outcome"].cpu().numpy()
        dm[i:i + batch] = r["dmin"].cpu().numpy()
    return oc, dm


def grid(c, th_rng, v_rng, n=NPIX):
    ths = np.linspace(*th_rng, n, endpoint=False) + (th_rng[1] - th_rng[0]) / (2 * n)
    vs = np.linspace(*v_rng, n, endpoint=False) + (v_rng[1] - v_rng[0]) / (2 * n)
    TH, V = np.meshgrid(ths, vs)                   # rows = v, cols = theta
    oc, dm = run(c, TH, V)
    return oc.reshape(n, n), dm.reshape(n, n), ths, vs


def rgb_image(oc, dm):
    x = np.clip(np.log10(np.maximum(dm, 1e-12) / g.R_HOLE), 0, LOG_D_MAX) / LOG_D_MAX
    img = CMAP(0.08 + 0.92 * x)[..., :3]
    img[oc == g.SUNK] = to_rgb(C_SUNK)
    img[oc == g.CRASH] = to_rgb(C_PLANET)
    return img


def theta_hole(c):
    return math.atan2(c["hole"][0, 1] - g.TEE[1], c["hole"][0, 0] - g.TEE[0])


# ------------------------------------------------------------------ simulate (cached)
cache = OUT + "step1_cache.npz"
if os.path.exists(cache) and not FRESH:
    Z = dict(np.load(cache))
    log("(loaded landscapes from cache)")
else:
    Z = {}
    t0 = time.time()
    for name, c in COURSES.items():
        oc, dm, ths, vs = grid(c, TH_RANGE, V_RANGE)
        Z[name + "/oc"], Z[name + "/dm"] = oc, dm
    Z["ths"], Z["vs"] = ths, vs
    log(f"landscapes: 3 x {NPIX}^2 shots in {time.time()-t0:.1f} s")

ths, vs = Z["ths"], Z["vs"]

# ------------------------------------------------------------------ check 1: straight-shot limit
log("\n=== Check 1: no planets, the straight-shot band ===")
D = 1.6
hw_pred = math.asin(g.R_HOLE / D)
dth = np.linspace(-0.05, 0.05, 20001)
oc, _ = run(EMPTY, dth, np.full_like(dth, 2.0))
hw_meas = (oc == g.SUNK).sum() * (dth[1] - dth[0]) / 2
log(f"half-width at v0 = 2: measured {hw_meas:.6f} rad, predicted arcsin(r_h/D) = {hw_pred:.6f} rad "
    f"(diff {hw_meas-hw_pred:+.1e}; one grid step is {dth[1]-dth[0]:.0e})")
vv = np.linspace(0.35, 0.45, 20001)
oc, _ = run(EMPTY, np.zeros_like(vv), vv)
vmin_meas = vv[np.argmax(oc == g.SUNK)]
vmin_pred = (D - g.R_HOLE) / g.T_MAX
log(f"minimum speed at theta = 0: measured {vmin_meas:.5f}, predicted (D - r_h)/T_max = {vmin_pred:.5f}")
ok1 = abs(hw_meas - hw_pred) < 1e-4 and abs(vmin_meas - vmin_pred) < 1e-3
log(f"check: {'PASS' if ok1 else 'FAIL'}")

# ------------------------------------------------------------------ check 2: one planet, Kepler asymptotes
log("\n=== Check 2: one planet at high v0, Kepler-asymptote model ===")
cA = COURSES["1 planet"]
P = cA["pos"][0, 0]; GM = cA["mass"][0, 0]; RA = cA["radius"][0, 0]; H = cA["hole"][0]


def asymptote_model(th, v0):
    """Distance from the hole to the outgoing Kepler asymptote, and whether the shot is legal
    (heading in, pericenter outside the planet, hole ahead on the outgoing ray)."""
    u = np.stack([np.cos(th), np.sin(th)], -1)
    rvec = g.TEE - P
    vinf = np.sqrt(v0**2 - 2 * GM / np.linalg.norm(rvec))
    h = rvec[0] * v0 * u[..., 1] - rvec[1] * v0 * u[..., 0]
    binf = np.abs(h) / vinf
    delta = 2 * np.arctan(GM / (binf * vinf**2))
    s = np.sign(h) * delta
    q = g.TEE + np.sum((P - g.TEE) * u, -1)[..., None] * u
    n = (q - P) / np.linalg.norm(q - P, axis=-1, keepdims=True)
    cs, sn = np.cos(s), np.sin(s)
    rot = lambda w: np.stack([cs * w[..., 0] - sn * w[..., 1], sn * w[..., 0] + cs * w[..., 1]], -1)
    up, nq = rot(u), rot(n)
    qp = P + binf[..., None] * nq
    w = H - qp
    d = np.abs(w[..., 0] * up[..., 1] - w[..., 1] * up[..., 0])
    a = GM / vinf**2
    rp = a * (np.sqrt(1 + (binf / a) ** 2) - 1)
    legal = (np.sum((P - g.TEE) * u, -1) > 0) & (rp > RA) & (np.sum(w * up, -1) > 0)
    return d, legal


def runs_of(mask, x):
    """Centers and widths of contiguous True runs."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    st = np.flatnonzero(np.diff(m) == 1); en = np.flatnonzero(np.diff(m) == -1) - 1
    return [(0.5 * (x[a] + x[b]), x[b] - x[a]) for a, b in zip(st, en)]


thf = np.linspace(-math.pi, math.pi, 400001)
model_lines = []
for v0 in np.linspace(1.5, 3.0, 61):
    d, legal = asymptote_model(thf, v0)
    model_lines.append([(v0, c) for c, w in runs_of(legal & (d < g.R_HOLE), thf)])
check2 = []
for v0 in (2.0, 2.5, 3.0):
    d, legal = asymptote_model(thf, v0)
    for cpred, wpred in runs_of(legal & (d < g.R_HOLE), thf):
        tt = np.linspace(cpred - 0.15, cpred + 0.15, 6001)
        oc, _ = run(cA, tt, np.full_like(tt, v0))
        meas = runs_of(oc == g.SUNK, tt)
        if not meas:
            log(f"v0 = {v0}: predicted band at {math.degrees(cpred):.2f} deg, none found in simulation")
            check2.append(False)
            continue
        cm, wm = min(meas, key=lambda r: abs(r[0] - cpred))
        off = cm - cpred
        check2.append(abs(off) < wm / 2)
        log(f"v0 = {v0}: band at {math.degrees(cm):+8.3f} deg (sim) vs {math.degrees(cpred):+8.3f} deg (model); "
            f"offset {math.degrees(off):+.3f} deg, width {math.degrees(wm):.3f} (sim) / {math.degrees(wpred):.3f} (model)")
log(f"check (every offset < half the band width): {'PASS' if all(check2) else 'FAIL'}")

# ------------------------------------------------------------------ difficulty
log("\n=== Difficulty: fraction of the (theta, v0) grid ===")
for name in COURSES:
    oc = Z[name + "/oc"]
    log(f"{name}: sunk {100*np.mean(oc==g.SUNK):.2f}%, crash {100*np.mean(oc==g.CRASH):.1f}%, "
        f"out {100*np.mean(oc==g.OUT):.1f}%, timeout {100*np.mean(oc==g.TIMEOUT):.1f}%")

# ------------------------------------------------------------------ figure 1: landscapes
def pick_basins(oc, k=3):
    lab, nlab = ndimage.label(oc == g.SUNK, structure=np.ones((3, 3)))
    if nlab == 0:
        return []
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, nlab + 1))
    picks = []
    for l in np.argsort(sizes)[::-1][:k] + 1:
        iy, ix = np.nonzero(lab == l)
        j = np.argmin((iy - iy.mean())**2 + (ix - ix.mean())**2)
        picks.append((iy[j], ix[j], int(sizes[l - 1])))
    return picks


def draw_course(ax, c):
    for p, r in zip(c["pos"][0], c["radius"][0]):
        ax.add_patch(Circle(p, r, color=C_PLANET, zorder=3))
    ax.add_patch(Circle(c["hole"][0], g.R_HOLE, fc="white", ec=INK, lw=1.4, zorder=3))
    ax.plot(*g.TEE, "^", color=INK, ms=8, zorder=4)
    ax.set_xlim(-g.BOX, g.BOX); ax.set_ylim(-g.BOX, g.BOX); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#c9c7bf")


ext = [math.degrees(TH_RANGE[0]), math.degrees(TH_RANGE[1]), V_RANGE[0], V_RANGE[1]]
fig, axs = plt.subplots(3, 2, figsize=(13, 13), width_ratios=[1.75, 1], constrained_layout=True)
for row, (name, c) in enumerate(COURSES.items()):
    oc, dm = Z[name + "/oc"], Z[name + "/dm"]
    a1, a2 = axs[row]
    a1.imshow(rgb_image(oc, dm), origin="lower", extent=ext, aspect="auto", interpolation="nearest")
    a1.axvline(math.degrees(theta_hole(c)), color="white", lw=0.8, ls=":")
    if name == "1 planet":
        pts = np.array([p for L in model_lines for p in L])
        a1.plot(np.degrees(pts[:, 1]), pts[:, 0], ".", color="white", ms=1.6, label="Kepler-asymptote model")
        lg = a1.legend(loc="lower left", frameon=True, fontsize=8, markerscale=6, facecolor=INK2, edgecolor=INK2)
        [t.set_color("white") for t in lg.get_texts()]
    picks = pick_basins(oc)
    sel = []
    for k, (iy, ix, size) in enumerate(picks):
        a1.plot(math.degrees(ths[ix]), vs[iy], "o", ms=10, mfc=C_PICK[k], mec="white", mew=1.5)
        a1.text(math.degrees(ths[ix]), vs[iy], str(k + 1), color="white", fontsize=7,
                ha="center", va="center", fontweight="bold")
        sel.append((ths[ix], vs[iy]))
    a1.set_xlabel("launch angle θ (deg)"); a1.set_ylabel("launch speed v₀")
    a1.set_xticks(np.arange(-180, 181, 45))
    a1.set_title(f"{name}: {100*np.mean(oc==g.SUNK):.2f}% of shots sink", color=INK, loc="left")
    draw_course(a2, c)
    if sel:
        sel = np.array(sel)
        r = g.simulate(c, sel[:, 0], sel[:, 1], dtype=F64, record_every=2)
        tr = r["traj"].cpu().numpy(); te = r["t_event"].cpu().numpy()
        for k in range(len(sel)):
            kk = int(np.searchsorted(r["t"], te[k])) + 1
            a2.plot(tr[k, :kk, 0], tr[k, :kk, 1], color=C_PICK[k], lw=2)
            mid = tr[k, kk // 2]
            a2.text(mid[0], mid[1], str(k + 1), color="white", fontsize=7, ha="center", va="center",
                    fontweight="bold", bbox=dict(boxstyle="circle,pad=0.25", fc=C_PICK[k], ec="white"))
    a2.set_title("the three largest sinking basins", color=INK2, fontsize=9)
sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap(CMAP(np.linspace(0.08, 1, 256))),
                           norm=matplotlib.colors.Normalize(0, LOG_D_MAX))
cb = fig.colorbar(sm, ax=axs[:, 0], location="top", shrink=0.6, pad=0.01)
cb.set_label("closest approach to the hole, log₁₀(d_min / r_hole)      orange = sunk, charcoal = crashed")
fig.savefig(OUT + "step1_landscape.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ figure 2: zooms
def zoom_target(oc, margin=24):
    """A sunk-edge pixel in the region where outcome boundaries are packed most densely."""
    sunk = oc == g.SUNK
    edge = sunk & ~ndimage.binary_erosion(sunk, structure=np.ones((3, 3)))
    edge[:margin] = edge[-margin:] = False; edge[:, :margin] = edge[:, -margin:] = False
    o = oc.astype(int)
    changes = (np.diff(o, axis=0, prepend=o[:1]) != 0).astype(float) + (np.diff(o, axis=1, prepend=o[:, :1]) != 0)
    busy = ndimage.uniform_filter(changes, size=21)
    score = np.where(edge, busy, -1)
    return np.unravel_index(np.argmax(score), score.shape)


log("\n=== Zooms ===")
zoom = {}
for name in ("1 planet", "4 planets"):
    c = COURSES[name]
    key = name + "/zoom"
    levels = [(TH_RANGE, V_RANGE, Z[name + "/oc"], Z[name + "/dm"])]
    for lev in (1, 2):
        th_r, v_r, oc, dm = levels[-1]
        if key + f"{lev}/oc" in Z:
            rr = Z[key + f"{lev}/rng"]
            levels.append(((rr[0], rr[1]), (rr[2], rr[3]), Z[key + f"{lev}/oc"], Z[key + f"{lev}/dm"]))
            continue
        iy, ix = zoom_target(oc)
        tth = np.linspace(*th_r, NPIX, endpoint=False) + (th_r[1] - th_r[0]) / (2 * NPIX)
        tvv = np.linspace(*v_r, NPIX, endpoint=False) + (v_r[1] - v_r[0]) / (2 * NPIX)
        wt, wv = (th_r[1] - th_r[0]) / 100, (v_r[1] - v_r[0]) / 100
        nth = (tth[ix] - wt / 2, tth[ix] + wt / 2)
        nv = (tvv[iy] - wv / 2, tvv[iy] + wv / 2)
        oc2, dm2, _, _ = grid(c, nth, nv)
        Z[key + f"{lev}/oc"], Z[key + f"{lev}/dm"] = oc2, dm2
        Z[key + f"{lev}/rng"] = np.array([*nth, *nv])
        levels.append((nth, nv, oc2, dm2))
    zoom[name] = levels
    for lev, (th_r, v_r, oc, _) in enumerate(levels[1:], 1):
        log(f"{name}, zoom x{100**lev}: theta {math.degrees(th_r[0]):.5f}..{math.degrees(th_r[1]):.5f} deg, "
            f"v0 {v_r[0]:.6f}..{v_r[1]:.6f}; outcomes present: "
            f"{sorted(g.OUTCOME_NAMES[k] for k in np.unique(oc))}")

fig, axs = plt.subplots(2, 3, figsize=(14, 8.6), constrained_layout=True)
for row, name in enumerate(("1 planet", "4 planets")):
    levels = zoom[name]
    for col, (th_r, v_r, oc, dm) in enumerate(levels):
        ax = axs[row, col]
        e = [math.degrees(th_r[0]), math.degrees(th_r[1]), v_r[0], v_r[1]]
        ax.imshow(rgb_image(oc, dm), origin="lower", extent=e, aspect="auto", interpolation="nearest")
        if col < 2:
            n_th, n_v = levels[col + 1][0], levels[col + 1][1]
            ax.add_patch(Rectangle((math.degrees(n_th[0]), n_v[0]), math.degrees(n_th[1] - n_th[0]),
                                   n_v[1] - n_v[0], fill=False, ec="white", lw=1.5))
            ax.add_patch(Rectangle((math.degrees(n_th[0]), n_v[0]), math.degrees(n_th[1] - n_th[0]),
                                   n_v[1] - n_v[0], fill=False, ec=INK, lw=0.6))
        ax.set_title(f"{name}, " + ("full range" if col == 0 else f"zoom ×{100**col:,}"),
                     color=INK, loc="left", fontsize=10)
        ax.ticklabel_format(useOffset=True, style="plain")
        ax.set_xlabel("θ (deg)"); ax.set_ylabel("v₀")
fig.suptitle("Zooming into a sink boundary (orange = sunk, charcoal = crashed, blue = closest approach)",
             color=INK)
fig.savefig(OUT + "step1_zoom.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ check 3: uncertainty exponent
log("\n=== Check 3: uncertainty exponent ===")
EPS = np.logspace(-8, -2, 13)
REGIONS = {"full box": (V_RANGE, 1_000_000), "slow strip v0 < 0.6": ((0.3, 0.6), 2_000_000)}
fe = {}
for name, c in COURSES.items():
    for reg, (vr, npair) in REGIONS.items():
        k = f"{name}/{reg}/ndiff"
        if k in Z:
            fe[name, reg] = (Z[k] / npair, Z[k]); continue
        rng = np.random.default_rng(11)
        u = np.stack([rng.uniform(0, 1, npair),
                      rng.uniform((vr[0] - V_RANGE[0]) / (V_RANGE[1] - V_RANGE[0]),
                                  (vr[1] - V_RANGE[0]) / (V_RANGE[1] - V_RANGE[0]), npair)], 1)
        phi = rng.uniform(0, 2 * math.pi, npair)
        dirn = np.stack([np.cos(phi), np.sin(phi)], 1)
        to_shot = lambda w: (TH_RANGE[0] + (TH_RANGE[1] - TH_RANGE[0]) * w[:, 0],
                             V_RANGE[0] + (V_RANGE[1] - V_RANGE[0]) * w[:, 1])
        t0 = time.time()
        oc0, _ = run(c, *to_shot(u), batch=2**20)
        ndiff = np.zeros(len(EPS), int)
        for j, e in enumerate(EPS):
            w = u + e * dirn
            bad = (w < 0).any(1) | (w > 1).any(1)
            w[bad] = u[bad] - e * dirn[bad]
            o, _ = run(c, *to_shot(w), batch=2**20)
            ndiff[j] = (o != oc0).sum()
        Z[k] = ndiff
        fe[name, reg] = (ndiff / npair, ndiff)
        log(f"{name}, {reg}: {npair*(len(EPS)+1):,} shots in {time.time()-t0:.0f} s")
        np.savez_compressed(cache, **Z)

np.savez_compressed(cache, **Z)
MINC = 30
for (name, reg), (f, nd) in fe.items():
    ok = nd >= MINC
    sl = np.polyfit(np.log10(EPS[ok & (EPS <= 1e-4)]), np.log10(f[ok & (EPS <= 1e-4)]), 1)[0] \
        if (ok & (EPS <= 1e-4)).sum() >= 3 else np.nan
    loc = [f"{math.sqrt(EPS[j]*EPS[j+1]):.0e}:{np.log10(f[j+1]/f[j])/np.log10(EPS[j+1]/EPS[j]):.2f}"
           for j in range(len(EPS) - 1) if ok[j] and ok[j + 1]]
    log(f"{name}, {reg}: alpha (fit over eps <= 1e-4 with >= {MINC} pairs) = {sl:.3f}")
    log("   counts:       " + ", ".join(f"{e:.0e}:{n}" for e, n in zip(EPS, nd)))
    log("   local slopes: " + ", ".join(loc))

fig, axs = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True, sharex=True)
cols = {"1 planet": "#2a78d6", "2 planets": "#1baf7a", "4 planets": "#eb6834"}
for col, reg in enumerate(REGIONS):
    a1, a2 = axs[0, col], axs[1, col]
    for name in COURSES:
        f, nd = fe[name, reg]
        ok = nd >= MINC
        a1.loglog(EPS[ok], f[ok], "o-", color=cols[name], ms=6, lw=2, mec="white", mew=1, label=name)
        a1.loglog(EPS[~ok & (nd > 0)], f[~ok & (nd > 0)], "o", color=cols[name], ms=6, mfc="none")
        j = np.flatnonzero(ok[:-1] & ok[1:])
        em = np.sqrt(EPS[j] * EPS[j + 1])
        slope = np.log10(f[j + 1] / f[j]) / np.log10(EPS[j + 1] / EPS[j])
        err = np.sqrt(1 / nd[j] + 1 / nd[j + 1]) / np.log(EPS[j + 1] / EPS[j])
        a2.errorbar(em, slope, yerr=err, fmt="o-", color=cols[name], ms=6, lw=1.6, capsize=2,
                    mec="white", mew=1, label=name)
    a2.axhline(1, color=INK2, ls="--", lw=1)
    a2.text(EPS[0] * 1.2, 1.02, "α = 1: smooth boundary", color=INK2, fontsize=8, va="bottom")
    a1.set_title(f"{reg}: f(ε)", color=INK, loc="left")
    a2.set_title(f"{reg}: local slope α(ε)", color=INK, loc="left")
    a1.set_ylabel("fraction of pairs with different outcomes")
    a2.set_ylabel("d log f / d log ε")
    a2.set_xlabel("pair separation ε (fraction of the full (θ, v₀) box)")
    a2.set_ylim(0, 1.4)
    for a in (a1, a2):
        a.grid(True, which="major", color="#e4e3df", lw=0.6)
    a1.legend(frameon=False, loc="upper left")
fig.suptitle(f"Uncertainty exponent (open circles: fewer than {MINC} differing pairs)", color=INK)
fig.savefig(OUT + "step1_uncertainty.png", dpi=140)
plt.close(fig)

open(OUT + "step1_log.txt", "w").write("\n".join(log_lines) + "\n")
