"""Pretty course renderer: every picture of a course (trajectory strips, GIFs) goes through here.

    fig, ax = new_canvas()
    draw_course(ax, course, seed=0)                    # sky, gravity contours, planets, hole, tee
    draw_shot(ax, traj, outcome)                       # comet-trail trajectory, colored by outcome

`course` is one course in golf.make_courses format (leading dimension 1). Run this file for a demo:
results/render_demo.png (the 4-planet course from step 1, T_max = 20).
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle
import golf as g

SKY_TOP, SKY_BOT = "#0d1230", "#03040b"
NEBULA = ["#1d5c7a", "#5d2d74", "#2a3f8f"]
STAR_COLORS = ["#ffffff", "#d6e6ff", "#fff0d4", "#ffdcea"]
CONTOUR = "#86d4ff"
TEXT = "#cfd6e6"
SHOT = {g.SUNK: "#ffd27f", g.OUT: "#8fd8ff", g.TIMEOUT: "#b9a6ff", g.CRASH: "#ff7a59"}
PORTAL, PORTAL_RIM, PORTAL_CORE = "#b18cff", "#f1e8ff", "#120a24"

# planet looks: (kind, surface colors, atmosphere color)
PLANET_TYPES = [
    ("gas", ["#e3b27a", "#a8643a", "#f4dcb4"], "#ffc38a"),     # tan-and-rust gas giant
    ("gas", ["#7cc5c9", "#2f6f86", "#c9f0ee"], "#8fe8ff"),     # teal ice giant
    ("rock", ["#b0583f", "#5e2a22", "#d98a63"], "#ff9b7a"),    # red desert world
    ("ocean", ["#2f6fb3", "#1f8a6a", "#e8f2ff"], "#8cc8ff"),   # ocean world with land and clouds
    ("ice", ["#dfe9f7", "#9fb6d6", "#ffffff"], "#cfe6ff"),     # icy moon
    ("rock", ["#8d8a86", "#4a4846", "#bdb8b0"], "#c8c8d8"),    # grey cratered moon
]


def _noise(n, sigma, rng):
    z = gaussian_filter(rng.standard_normal((n, n)), sigma)
    return (z - z.min()) / (z.max() - z.min() + 1e-12)


def planet_rgba(kind, cols, atmo, rng, res=96, halo=1.9):
    """RGBA image of a lit sphere (radius 1) with an atmosphere out to `halo` radii."""
    n = 2 * int(res * halo) + 1
    u = np.linspace(-halo, halo, n)
    U, V = np.meshgrid(u, u)                        # V increases upward (imshow origin="lower")
    rr = np.hypot(U, V)
    inside = rr <= 1
    Z = np.sqrt(np.clip(1 - rr**2, 0, None))
    L = np.array([-0.55, 0.55, 0.63]); L /= np.linalg.norm(L)
    lam = np.clip(U * L[0] + V * L[1] + Z * L[2], 0, None)
    shade = 0.10 + 0.90 * lam**0.85
    c0, c1, c2 = (np.array(to_rgb(c)) for c in cols)
    tilt = rng.uniform(-0.35, 0.35)
    Vt = V * math.cos(tilt) + U * math.sin(tilt)
    if kind == "gas":
        wob = _noise(n, n / 40, rng)
        b = 0.5 + 0.5 * np.sin(Vt * rng.uniform(9, 14) + 3.0 * wob)
        fine = 0.5 + 0.5 * np.sin(Vt * 37 + 6 * _noise(n, n / 60, rng))
        tex = (c1 * (1 - b[..., None]) + c0 * b[..., None]) * (0.85 + 0.15 * fine[..., None])
        # one storm spot
        sx, sy = rng.uniform(-0.4, 0.3), rng.uniform(-0.5, 0.3)
        spot = np.exp(-(((U - sx) / 0.16) ** 2 + ((Vt - sy) / 0.09) ** 2))
        tex = tex * (1 - 0.7 * spot[..., None]) + c2 * 0.7 * spot[..., None]
    elif kind == "ocean":
        land = _noise(n, n / 18, rng) > 0.58
        tex = np.where(land[..., None], c1, c0)
        cloud = np.clip((_noise(n, n / 25, rng) - 0.55) * 3, 0, 1)
        tex = tex * (1 - 0.8 * cloud[..., None]) + c2 * 0.8 * cloud[..., None]
    else:  # rock / ice
        m = _noise(n, n / 22, rng) * 0.65 + _noise(n, n / 70, rng) * 0.35
        tex = c1 * (1 - m[..., None]) + c0 * m[..., None]
        for _ in range(rng.integers(6, 14)):        # craters: dark floor, bright rim on the lit side
            cx, cy, cr = rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8), rng.uniform(0.05, 0.17)
            d = np.hypot(U - cx, V - cy) / cr
            floor = np.clip(1 - d, 0, 1) ** 0.5
            rim = np.exp(-((d - 1) / 0.18) ** 2) * np.clip(-(U - cx) * 0.7 + (V - cy) * 0.7, 0, None) / cr
            tex = tex * (1 - 0.35 * floor[..., None]) + c2 * 0.25 * np.clip(rim, 0, 1)[..., None]
        if kind == "ice":
            streak = 0.5 + 0.5 * np.sin((U * 3 + V * 7) + 4 * _noise(n, n / 30, rng))
            tex = tex * (0.9 + 0.1 * streak[..., None])
    rgb = tex * shade[..., None] * (0.55 + 0.45 * Z[..., None])        # limb darkening
    if kind in ("ocean", "ice"):                                       # specular glint
        H = L + np.array([0, 0, 1.0]); H /= np.linalg.norm(H)
        spec = np.clip(U * H[0] + V * H[1] + Z * H[2], 0, 1) ** 60
        rgb = rgb + 0.6 * spec[..., None]
    a_col = np.array(to_rgb(atmo))
    rim_in = np.exp(-(1 - rr) / 0.07) * inside * (0.25 + 0.75 * lam)
    rgb = rgb * (1 - 0.45 * rim_in[..., None]) + a_col * 0.45 * rim_in[..., None]
    # atmosphere outside the disk, brighter toward the light
    lit = 0.35 + 0.65 * np.clip((U * L[0] + V * L[1]) / np.maximum(rr, 1e-9), 0, 1)
    halo_a = 0.55 * np.exp(-(rr - 1) / 0.13) * lit * (~inside)
    edge = np.clip((1 - rr) * res, 0, 1)                               # antialiased limb
    alpha = np.maximum(edge, halo_a)
    rgb = np.where(inside[..., None], rgb, a_col)
    return np.dstack([np.clip(rgb, 0, 1), np.clip(alpha, 0, 1)])


def new_canvas(size=8.0, dpi=150):
    fig = plt.figure(figsize=(size, size), dpi=dpi, facecolor=SKY_BOT)
    ax = fig.add_axes([0, 0, 1, 1])
    return fig, ax


def draw_sky(ax, rng, box=g.BOX, n=900):
    y = np.linspace(0, 1, n)[:, None]
    top, bot = np.array(to_rgb(SKY_TOP)), np.array(to_rgb(SKY_BOT))
    cx, cy = rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7)
    X, Y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    glow = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / 0.25)[..., None]
    img = bot + (top - bot) * (0.35 * y[..., None] + 0.65 * glow)
    for col in NEBULA:
        f = _noise(n, n / 9, rng)
        wisps = _noise(n, n / 40, rng)
        m = np.clip((f - 0.55) * 3.2, 0, 1) * (0.6 + 0.4 * wisps)
        img = img + np.array(to_rgb(col)) * 0.32 * m[..., None]
    ax.imshow(np.clip(img, 0, 1), extent=[-box, box, -box, box], origin="lower",
              interpolation="bicubic", zorder=0)
    ns = 900
    xs, ys = rng.uniform(-box, box, ns), rng.uniform(-box, box, ns)
    b = rng.pareto(2.2, ns) + 0.2
    cols = [STAR_COLORS[i] for i in rng.integers(0, len(STAR_COLORS), ns)]
    ax.scatter(xs, ys, s=np.clip(b * 1.1, 0.15, 7), c=cols, alpha=np.clip(0.35 + 0.25 * b, 0, 1),
               linewidths=0, zorder=1)
    big = np.argsort(b)[-14:]
    for i in big:                                   # a few bright stars with halos and spikes
        ax.scatter(xs[i], ys[i], s=60 * b[i] ** 0.6, c=cols[i], alpha=0.07, linewidths=0, zorder=1)
        L = 0.012 * b[i] ** 0.5
        for ang in (0, math.pi / 2):
            ax.plot([xs[i] - L * math.cos(ang), xs[i] + L * math.cos(ang)],
                    [ys[i] - L * math.sin(ang), ys[i] + L * math.sin(ang)],
                    color=cols[i], lw=0.5, alpha=0.5, zorder=1, solid_capstyle="round")


def draw_potential(ax, c, box=g.BOX, n=420):
    u = np.linspace(-box, box, n)
    X, Y = np.meshgrid(u, u)
    phi = np.zeros_like(X)
    inside = np.zeros(X.shape, bool)
    for p, m, r in zip(c["pos"][0], c["mass"][0], c["radius"][0]):
        if m <= 0:
            continue
        d = np.hypot(X - p[0], Y - p[1])
        phi += m / np.maximum(d, 1e-6)
        inside |= d < 1.6 * r
    if not np.any(c["mass"][0] > 0):
        return
    phi = np.ma.array(phi, mask=inside)
    levels = np.geomspace(0.12, 2.5, 10)
    ax.contour(X, Y, phi, levels=levels, colors=CONTOUR, linewidths=0.6, alpha=0.16, zorder=2)


def draw_planets(ax, c, rng):
    for p, m, r in zip(c["pos"][0], c["mass"][0], c["radius"][0]):
        if m <= 0:
            continue
        big = m > 0.09
        pool = [t for t in PLANET_TYPES if (t[0] == "gas") == big] or PLANET_TYPES
        kind, cols, atmo = pool[rng.integers(0, len(pool))]
        img = planet_rgba(kind, cols, atmo, rng)
        h = 1.9 * r
        ax.imshow(img, extent=[p[0] - h, p[0] + h, p[1] - h, p[1] + h], origin="lower",
                  interpolation="antialiased", zorder=4)


def draw_hole(ax, c):
    hx, hy = c["hole"][0]
    rh = g.R_HOLE
    for k in range(14):
        ax.add_patch(Circle((hx, hy), rh * (1 + 0.22 * k), color=PORTAL, alpha=0.045, lw=0, zorder=3))
    ax.add_patch(Circle((hx, hy), rh, color=PORTAL_CORE, zorder=5))
    for k, a in enumerate((0.12, 0.25, 0.45)):
        ax.add_patch(Circle((hx, hy), rh * (0.35 + 0.2 * k), fill=False, ec=PORTAL, lw=0.8, alpha=a, zorder=5))
    ax.add_patch(Circle((hx, hy), rh, fill=False, ec=PORTAL, lw=6, alpha=0.35, zorder=5))
    ax.add_patch(Circle((hx, hy), rh, fill=False, ec=PORTAL_RIM, lw=1.6, zorder=6))


def draw_tee(ax):
    tx, ty = g.TEE
    for k in range(8):
        ax.add_patch(Circle((tx, ty), 0.008 * (1 + 0.6 * k), color="#ffe1a8", alpha=0.06, lw=0, zorder=6))
    ax.add_patch(Circle((tx, ty), 0.018, fill=False, ec="#ffe1a8", lw=1.0, alpha=0.8, zorder=6))
    ax.add_patch(Circle((tx, ty), 0.007, color="#fff6e0", zorder=7))


def draw_course(ax, c, seed=0, box=g.BOX, contours=True):
    rng = np.random.default_rng(seed)
    draw_sky(ax, rng, box)
    if contours:
        draw_potential(ax, c, box)
    draw_hole(ax, c)
    draw_planets(ax, c, rng)
    draw_tee(ax)
    ax.set_xlim(-box, box); ax.set_ylim(-box, box); ax.set_aspect("equal")
    ax.axis("off")


def draw_shot(ax, traj, outcome, width=2.2, fade=True):
    """traj: (frames, 2) positions up to the event. A comet trail: thin and faint at the tee,
    bright at the end; a sparkle in the hole, a burst on a crash."""
    col = SHOT[int(outcome)]
    seg = np.stack([traj[:-1], traj[1:]], 1)
    k = np.linspace(0, 1, len(seg))
    rgb = np.array(to_rgb(col))
    a = (0.12 + 0.88 * k ** 1.5) if fade else np.ones_like(k)
    for lw_mult, a_mult, z in ((5.0, 0.10, 7), (1.0, 1.0, 8)):
        lc = LineCollection(seg, colors=np.column_stack([np.tile(rgb, (len(seg), 1)), a * a_mult]),
                            linewidths=width * (0.35 + 0.65 * k) * lw_mult, capstyle="butt", zorder=z)
        ax.add_collection(lc)
    end = traj[-1]
    if outcome == g.SUNK:
        for s, al in ((700, 0.06), (260, 0.14), (90, 0.35)):
            ax.scatter(*end, s=s, color=col, alpha=al, linewidths=0, zorder=9)
        ax.scatter(*end, s=140, marker="*", color="#fff7dc", linewidths=0, zorder=10)
    elif outcome == g.CRASH:
        rng = np.random.default_rng(int(1e6 * abs(end[0] + end[1])) % 2**32)
        for ang in rng.uniform(0, 2 * math.pi, 9):
            L = rng.uniform(0.015, 0.04)
            ax.plot([end[0], end[0] + L * math.cos(ang)], [end[1], end[1] + L * math.sin(ang)],
                    color=col, lw=1.0, alpha=0.8, zorder=9, solid_capstyle="round")
        ax.scatter(*end, s=60, color="#ffd9c7", linewidths=0, zorder=10)
    else:
        ax.scatter(*end, s=110, color=col, alpha=0.18, linewidths=0, zorder=9)
        ax.scatter(*end, s=16, color="#ffffff", linewidths=0, zorder=10)


def caption(ax, text, box=g.BOX):
    ax.text(-box + 0.05, -box + 0.05, text, color=TEXT, fontsize=9, alpha=0.85, zorder=20,
            family="DejaVu Sans", va="bottom")


if __name__ == "__main__":
    import torch
    pl = np.array([(-0.25, 0.1, 0.10), (0.15, -0.2, 0.12), (0.35, 0.3, 0.07), (-0.1, -0.55, 0.08)])
    c = dict(hole=np.array([[0.8, -0.1]]), pos=pl[None, :, :2].copy(), mass=pl[None, :, 2],
             radius=g.planet_radius(pl[None, :, 2]), N=4)
    # find shots worth drawing: a quick sink, a long looping sink, misses and crashes
    th, v = np.meshgrid(np.linspace(-math.pi, math.pi, 256), np.linspace(0.3, 3.0, 256))
    th, v = th.ravel(), v.ravel()
    r = g.simulate(c, th, v, dtype=torch.float64)
    oc, te = r["outcome"].cpu().numpy(), r["t_event"].cpu().numpy()
    sunk = np.flatnonzero(oc == g.SUNK)
    sunk = sunk[np.argsort(te[sunk])]
    rng = np.random.default_rng(4)
    pick = [sunk[0], sunk[len(sunk) // 2], sunk[-1]]
    pick += list(rng.choice(np.flatnonzero((oc == g.OUT) & (te > 1.5)), 3, replace=False))
    pick += list(rng.choice(np.flatnonzero((oc == g.CRASH) & (te > 1.0)), 2, replace=False))
    pick = np.array(pick)
    rr = g.simulate(c, th[pick], v[pick], dtype=torch.float64, record_every=4)
    tr, t_ev, ts = rr["traj"].cpu().numpy(), rr["t_event"].cpu().numpy(), rr["t"]
    fig, ax = new_canvas()
    draw_course(ax, c, seed=3)
    order = np.argsort([oc[i] == g.SUNK for i in pick])          # sunk shots drawn on top
    for j in order:
        kk = int(np.searchsorted(ts, t_ev[j])) + 1
        draw_shot(ax, tr[j, :kk], rr["outcome"][j].item())
    caption(ax, f"4 planets · T_max 20 · gold: sunk (flights of {te[pick[0]]:.1f}, {te[pick[1]]:.1f} "
                f"and {te[pick[2]]:.1f}) · blue: out · red: crashed")
    fig.savefig("results/render_demo.png", dpi=150, facecolor=SKY_BOT)
    print("sunk shots:", [(round(float(np.degrees(th[i])), 2), round(float(v[i]), 3), round(float(te[i]), 2))
                         for i in pick[:3]])
