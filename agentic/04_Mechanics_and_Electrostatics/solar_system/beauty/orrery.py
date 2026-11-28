"""Beauty render 5: the inner system assembling, 0-20 Myr after the gas (Rung 6, 200 planetesimals, seed 1).

    python beauty/orrery.py               -> beauty/out/orrery_hero.png, beauty/out/orrery_panels.png
    python beauty/orrery.py movie I N     -> frames for beauty/out/orrery.mp4 (worker I of N)

Every body sits on its own osculating ellipse from the run (eccentricity vector, orbit normal and semi-major axis,
interpolated between the 10 kyr snapshots) with a fading trail along it. Colour is genealogy: each body's material
is tracked through the run's collision log as a mass-weighted average of where its pieces started, from red (inner,
dry) to blue-white (outer, icy). Collisions flash. Orbital phases are for display only (the snapshots are thousands
of orbits apart), and planet sizes are exaggerated.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from common import starfield, glow, splat, tonemap, palette
from collapse import label
from ignition import bb, frame
from formation import sphere_planet

from nbody.units import G, M_EARTH

HERE = Path(__file__).parent
OUT = HERE / "out"
SEED = 1
d = np.load(HERE.parent / "rung6_terrestrial" / "data" / f"terrestrial_seed{SEED}_pl200.npz")
T, X, U, MASS, ALIVE, LOG = d["t"], d["x"], d["u"], d["m"], d["alive"], d["log"]
MU = G * float(d["M_star"])
NB = MASS.shape[1]
GIANT = int(np.argmax(MASS[0]))
ORIGIN = palette([(0.0, (1.0, 0.35, 0.18)), (0.3, (1.0, 0.62, 0.30)), (0.55, (0.95, 0.85, 0.65)),
                  (0.78, (0.45, 0.75, 1.0)), (1.0, (0.75, 0.92, 1.0))])


def origins():
    """Per snapshot, each body's mass-weighted starting semi-major axis, merging along the collision log."""
    a0 = semi_major(X[0], U[0])
    a0[GIANT] = np.nan
    cur = a0.copy(); mass = MASS[0].copy()
    out = np.zeros((len(T), NB))
    ev = LOG[np.argsort(LOG[:, 0])]
    e = 0
    for k in range(len(T)):
        while e < len(ev) and ev[e, 0] <= T[k]:
            i, j = int(ev[e, 1]), int(ev[e, 2])
            if i != GIANT and j != GIANT and j < NB and i < NB:
                mi, mj = ev[e, 3], ev[e, 4]
                cur[i] = (mi * cur[i] + mj * cur[j]) / (mi + mj)
            e += 1
        out[k] = cur
    return out


def semi_major(x, u):
    r = np.linalg.norm(x, axis=1)
    return -MU / (2 * (0.5 * np.sum(u ** 2, 1) - MU / np.maximum(r, 1e-9)))


def orbit_frame(x, u):
    """a, eccentricity vector, unit orbit normal for each body."""
    r = np.linalg.norm(x, axis=1)[:, None]
    L = np.cross(x, u)
    ev = np.cross(u, L) / MU - x / np.maximum(r, 1e-9)
    return semi_major(x, u), ev, L / np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-12)


def on_orbit(a, ev, Lh, M):
    """Positions on the ellipses (a, e vector, normal) at mean anomalies M (broadcast: M has shape (N,) or (N, K))."""
    e = np.clip(np.linalg.norm(ev, axis=1), 0, 0.97)
    P = ev - (ev * Lh).sum(1, keepdims=True) * Lh                            # keep periapsis in the orbit plane
    fallback = np.cross(Lh, np.array([0.0, 0.0, 1.0]) + 1e-3)
    P = np.where(np.linalg.norm(P, axis=1, keepdims=True) > 1e-9, P, fallback)
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    Q = np.cross(Lh, P)
    M = np.asarray(M, float)
    ee = e if M.ndim == 1 else e[:, None]
    E = M.copy()
    for _ in range(12):
        E = E - (E - ee * np.sin(E) - M) / (1 - ee * np.cos(E))
    c1 = (np.cos(E) - ee)
    c2 = np.sqrt(1 - ee ** 2) * np.sin(E)
    aa = a if M.ndim == 1 else a[:, None]
    if M.ndim == 1:
        return aa[:, None] * (c1[:, None] * P + c2[:, None] * Q)
    return aa[..., None] * (c1[..., None] * P[:, None] + c2[..., None] * Q[:, None])


ORIG = origins()
HAZE = {}


def state_at(tf, M_disp):
    """Interpolated orbits at time tf (yr) with display mean anomalies M_disp."""
    kf = float(np.interp(tf, T, np.arange(len(T))))
    k = min(int(kf), len(T) - 2); w = kf - k
    a0, e0, L0 = orbit_frame(X[k], U[k])
    a1, e1, L1 = orbit_frame(X[k + 1], U[k + 1])
    ok1 = ALIVE[k + 1]
    a = np.where(ok1, (1 - w) * a0 + w * a1, a0)
    ev = np.where(ok1[:, None], (1 - w) * e0 + w * e1, e0)
    Lh = np.where(ok1[:, None], (1 - w) * L0 + w * L1, L0)
    Lh = Lh / np.maximum(np.linalg.norm(Lh, axis=1, keepdims=True), 1e-12)
    m = np.where(ok1, (1 - w) * MASS[k] + w * MASS[k + 1], MASS[k])
    wt = np.where(ok1, 1.0, 1 - w) * ALIVE[k]
    good = (a > 0) & np.isfinite(a) & (wt > 0)
    return dict(t=tf, a=np.where(good, a, 1.0), ev=ev, Lh=Lh, m=m, w=wt * good, orig=ORIG[k], M=M_disp)


def render(st, n=1080, half=7.0, incl=58.0, pa=-10.0, seed=2, flashes=(), trail=1.0):
    ex, ey, ez = frame(incl)
    c, s_ = np.cos(np.radians(pa)), np.sin(np.radians(pa))

    def to_screen(P):
        V = P[..., :1] * ex + P[..., 1:2] * ey + P[..., 2:3] * ez
        x_, y_ = c * V[..., 0] - s_ * V[..., 1], s_ * V[..., 0] + c * V[..., 1]
        return n / 2 + x_ / half * n / 2, n / 2 - y_ / half * n / 2, V[..., 2]

    img = starfield(n, seed=seed, density=0.9) * 0.08
    live = np.flatnonzero(st["w"] > 0)
    me = st["m"] / M_EARTH
    pos = on_orbit(st["a"], st["ev"], st["Lh"], st["M"])
    col = ORIGIN((np.nan_to_num(st["orig"], nan=2.0) - 0.6) / (3.6 - 0.6))
    # zodiacal glow: the leftover swarm, smoothed
    sm = live[(me[live] < 0.03)]
    gx, gy, _ = to_screen(pos[sm])
    haze = splat(gx, gy, st["w"][sm], np.full(len(sm), n / 13), n, nbins=1)
    haze = haze / HAZE.setdefault(n, haze.max() + 1e-12)
    img += haze[..., None] * np.array([0.50, 0.40, 0.62]) * 0.16
    # trails along each orbit, fading behind the body
    K = 90
    for group, frac, bright, sig in ((sm, 0.10, 1.0, 1.0), (live[me[live] >= 0.03], 0.40, 1.0, 1.6)):
        group = group[group != GIANT]
        if not len(group):
            continue
        s = np.linspace(0, 2 * np.pi * frac * trail, K)
        P = on_orbit(st["a"][group], st["ev"][group], st["Lh"][group], st["M"][group][:, None] - s[None])
        tx, ty, _ = to_screen(P)
        fade = (1 - s / s[-1]) ** 1.6 if s[-1] > 0 else np.ones_like(s)
        wts = (st["w"][group][:, None] * fade[None] * bright)
        for ch in range(3):
            img[..., ch] += splat(tx.ravel(), ty.ravel(), (wts * col[group, ch][:, None]).ravel(),
                                  np.full(tx.size, sig * n / 1080), n, nbins=1) * (0.35 if group is sm else 0.9)
    # the giant's orbit, faint and full
    s = np.linspace(0, 2 * np.pi, 1500)
    P = on_orbit(st["a"][[GIANT]], st["ev"][[GIANT]], st["Lh"][[GIANT]], st["M"][[GIANT]][:, None] - s[None])
    tx, ty, _ = to_screen(P)
    img += splat(tx.ravel(), ty.ravel(), np.full(tx.size, 1.0), np.full(tx.size, 0.9), n, nbins=1)[..., None] * \
        np.array([1.0, 0.75, 0.5]) * 0.05
    # planetesimals: small glints
    px, py, _ = to_screen(pos[sm])
    pts = splat(px, py, st["w"][sm], np.full(len(sm), 0.8 * n / 1080), n, nbins=1)
    img += pts[..., None] * (col[sm].mean(0) * 0.5 + 0.5) * 2.0
    # the star
    glow(img, n / 2, n / 2, bb(5432 * 1.05), radius=n * 0.010, strength=2.2, core=n * 0.004, spike_len=3.0)
    # collision flashes
    for p_, amp in flashes:
        sx, sy, _ = to_screen(np.asarray(p_))
        glow(img, sx, sy, bb(3500), radius=n * 0.01 * (0.5 + amp), strength=1.2 * amp, spikes=False, core=n * 0.002)
    # planets, back to front
    big = live[me[live] >= 0.03]
    sx_, sy_, sz_ = to_screen(pos[big])
    for b in np.argsort(sz_):
        i = big[b]
        giant = i == GIANT
        rad = n * (0.022 if giant else 0.014 * me[i] ** (1 / 3)) * st["w"][i] ** 0.5
        if rad < 0.6:
            continue
        Lhat = -pos[i] / np.linalg.norm(pos[i])
        Lv = Lhat[0] * ex + Lhat[1] * ey + Lhat[2] * ez
        Lv = np.array([c * Lv[0] - s_ * Lv[1], s_ * Lv[0] + c * Lv[1], Lv[2]])
        if giant:
            glow(img, sx_[b], sy_[b], bb(2800), radius=rad * 1.3, strength=0.08, spikes=False)
            sphere_planet(img, sx_[b], sy_[b], rad, Lv, True, seed=5)
        else:
            rocky(img, sx_[b], sy_[b], rad, Lv, col[i], seed=int(i))
    return img


def rocky(img, cx, cy, rad, Lv, tint, seed=0):
    """A small rocky planet: mottled surface tinted by its origin colour, oceans and clouds on the icier ones."""
    r = np.random.default_rng(seed)
    n = img.shape[0]
    x0, x1 = int(max(cx - rad - 2, 0)), int(min(cx + rad + 3, n))
    y0, y1 = int(max(cy - rad - 2, 0)), int(min(cy + rad + 3, n))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    Xs, Ys = (xx + 0.5 - cx) / rad, -(yy + 0.5 - cy) / rad
    rr = Xs ** 2 + Ys ** 2
    Z = np.sqrt(np.clip(1 - rr, 0, 1))
    lam = np.clip(Xs * Lv[0] + Ys * Lv[1] + Z * Lv[2], 0, None)
    mott = ndimage.gaussian_filter(r.standard_normal(Xs.shape), max(rad / 5, 0.6))
    mott = mott / (mott.std() + 1e-9)
    icy = float(np.clip((tint[2] - tint[0] + 0.3) / 0.9, 0, 1))
    land = np.asarray(tint) * (0.75 + 0.25 * np.tanh(mott))[..., None]
    sea = np.array([0.12, 0.30, 0.65])
    base = np.where((mott[..., None] < 0.3 - 0.0) & (icy > 0.35), sea, land) if icy > 0.35 else land
    cloud = np.clip(ndimage.gaussian_filter(r.standard_normal(Xs.shape), max(rad / 3, 0.6)) * 2.5, 0, 1)[..., None] * icy
    base = base * (1 - 0.7 * cloud) + 0.95 * cloud
    shade = (0.05 + 1.5 * lam ** 0.85)[..., None]
    rim = np.exp(-(Z / 0.25) ** 2)[..., None] * np.clip(lam * 3, 0, 1)[..., None] * np.array([0.5, 0.7, 1.0]) * 0.5
    col = base * shade + rim
    edge = np.clip((1 - np.sqrt(rr)) * rad + 0.5, 0, 1)[..., None]
    sub = img[y0:y1, x0:x1]
    sub[:] = sub * (1 - edge) + col * edge


HOLD = 110                                                                    # ~4.5 s on the initial conditions
NMAIN = 600
HOLD_END = 300                                                                # ~12.5 s on the finished system
NQ = HOLD + NMAIN + HOLD_END
DTAU_MAIN, DTAU_HOLD = 0.05, 0.012                                            # display years per frame (holds: slow orbits)
MOVIE_T = lambda f: 20e6 * f ** 2.2                                           # most frames in the violent early phase


def movie_clock(q):
    """(data time, display years per frame) for frame q: hold at t = 0, run 0-20 Myr, hold at 20 Myr; the orbital
    speed eases between the slow holds and the main run over 30 frames."""
    if q < HOLD:
        t = 0.0
    elif q < HOLD + NMAIN:
        t = MOVIE_T((q - HOLD) / (NMAIN - 1))
    else:
        t = float(T[-1])
    ease = lambda x: 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))
    w = ease((q - (HOLD - 15)) / 30) * (1 - ease((q - (HOLD + NMAIN - 15)) / 30))
    return min(t, float(T[-1])), DTAU_HOLD + (DTAU_MAIN - DTAU_HOLD) * w


def movie_states():
    """Display mean anomalies advance at each body's current mean motion; data time follows movie_clock."""
    r = np.random.default_rng(3)
    M = r.uniform(0, 2 * np.pi, NB)
    out = []
    for q in range(NQ):
        t, dtau = movie_clock(q)
        st = state_at(t, M.copy())
        out.append(st)
        M = M + np.sqrt(MU / st["a"] ** 3) * dtau
    return out


def flashes_at(states, q, decay=10):
    """Collision flashes visible at frame q: events in the last `decay` frames, at the survivor's display position."""
    fl = []
    for qq in range(max(0, q - decay), q + 1):
        t0 = states[qq - 1]["t"] if qq else -1
        t1 = states[qq]["t"]
        for ev in LOG[(LOG[:, 0] > t0) & (LOG[:, 0] <= t1)]:
            i = int(ev[1])
            if i >= NB or i == GIANT:
                continue
            st = states[q]
            p = on_orbit(st["a"][[i]], st["ev"][[i]], st["Lh"][[i]], st["M"][[i]])[0]
            amp = (1 - (q - qq) / (decay + 1)) * min(1.0, 0.4 + (ev[3] + ev[4]) / M_EARTH)
            fl.append((p, amp))
    return fl


def movie():
    from common import chunk_args, FRAMES
    me, nproc = chunk_args()
    d_ = FRAMES / "orrery"; d_.mkdir(parents=True, exist_ok=True)
    states = movie_states()
    render(states[0])                                                         # fixes the haze normalisation (HAZE)
    F = ImageFont.truetype("DejaVuSans.ttf", 24); F2 = ImageFont.truetype("DejaVuSans.ttf", 36)
    for q in range(me, NQ, nproc):
        f = d_ / f"f{q:05d}.png"
        if f.exists():
            continue
        st = states[q]
        img = render(st, flashes=flashes_at(states, q))
        im = Image.fromarray(tonemap(img, exposure=1.0))
        dr = ImageDraw.Draw(im)
        nb = int((st["w"] > 0).sum())
        fade = min(1.0, min(q, HOLD - 1 - q) / 12) if q < HOLD else (min(1.0, (q - HOLD - NMAIN) / 12) if q >= HOLD + NMAIN else 0)
        if fade > 0:
            v_ = lambda c_: tuple(int(x * fade) for x in c_)
            F3 = ImageFont.truetype("DejaVuSans.ttf", 22)
            if q < HOLD:
                dr.text((40, 130), f"The start: {int(d['n_emb'])} embryos and {int(d['n_pl'])} planetesimals on nearly circular orbits,",
                        fill=v_((220, 200, 160)), font=F3)
                dr.text((40, 160), "the giant already in place at 6 AU. Colour: where each body starts.", fill=v_((220, 200, 160)), font=F3)
            else:
                dr.text((40, 130), "The end: the rocky planets that survived, with their masses and orbits.", fill=v_((220, 200, 160)), font=F3)
                planet_labels(dr, st, v_)
        dr.text((40, 36), "Rocky planets assemble", fill=(235, 238, 250), font=F2)
        dr.text((40, 86), f"{st['t'] / 1e6:5.2f} million years · {nb} bodies left", fill=(165, 175, 205), font=F)
        dr.text((40, 1080 - 50), "simulated · 14 AU across · colour: where each planet's material started (red inner, blue outer)",
                fill=(120, 130, 165), font=ImageFont.truetype("DejaVuSans.ttf", 19))
        im.save(f)


def planet_labels(dr, st, v_, n=1080, half=7.0, incl=58.0, pa=-10.0, min_me=0.08):
    """Label the final planets (above min_me Earth masses) with mass and semi-major axis, next to their screen position."""
    ex, ey, ez = frame(incl)
    c, s_ = np.cos(np.radians(pa)), np.sin(np.radians(pa))
    pos = on_orbit(st["a"], st["ev"], st["Lh"], st["M"])
    F = ImageFont.truetype("DejaVuSans.ttf", 18)
    me = st["m"] / M_EARTH
    items = []
    for i in np.flatnonzero((st["w"] > 0) & (me >= min_me)):
        V = pos[i, 0] * ex + pos[i, 1] * ey + pos[i, 2] * ez
        x_, y_ = c * V[0] - s_ * V[1], s_ * V[0] + c * V[1]
        X_, Y_ = n / 2 + x_ / half * n / 2, n / 2 - y_ / half * n / 2
        txt = f"giant · {me[i]:.0f} M⊕ · {st['a'][i]:.1f} AU" if i == GIANT else f"{me[i]:.2f} M⊕ · {st['a'][i]:.2f} AU"
        items.append([X_, Y_, txt])
    # labels in two columns (left and right of the star), stacked without overlap, joined to planets by leader lines
    for side in (-1, 1):
        col = sorted([it for it in items if (it[0] < n / 2) == (side < 0)], key=lambda it: it[1])
        ys, last = [], -1e9
        for it in col:
            y = max(it[1] - 70, last + 30)
            ys.append(y); last = y
        for it, y in zip(col, ys):
            tw = dr.textlength(it[2], font=F)
            lx = (it[0] - 60 - tw) if side < 0 else (it[0] + 60)
            lx = min(max(lx, 12), n - 12 - tw)
            end = (lx + tw + 4, y + 10) if side < 0 else (lx - 4, y + 10)
            dr.line([(it[0], it[1]), end], fill=v_((120, 135, 180)), width=1)
            dr.text((lx, y), it[2], fill=v_((215, 225, 248)), font=F)


def still_state(tf):
    r = np.random.default_rng(3)
    return state_at(tf, r.uniform(0, 2 * np.pi, NB))


if __name__ == "__main__" and "movie" in sys.argv:
    movie()
elif __name__ == "__main__":
    tiles = []
    for myr, title in ((0.0, "Embryos and planetesimals"), (1.0, "Giant impacts"), (5.0, "Clearing"), (20.0, "Settled")):
        st = still_state(min(myr * 1e6, T[-1]))
        nb = int((st["w"] > 0).sum())
        tiles.append(label(Image.fromarray(tonemap(render(st, n=1000), exposure=1.0)), title,
                           f"{myr:g} Myr · {nb} bodies · 14 AU across"))
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 3 * 6, tiles[0].height), (4, 5, 12))
    xo = 0
    for t_ in tiles:
        sheet.paste(t_, (xo, 0)); xo += t_.width + 6
    sheet.save(OUT / "orrery_panels.png")
    st = still_state(T[-1])
    label(Image.fromarray(tonemap(render(st, n=2000, half=6.8, trail=1.3), exposure=1.0)), "A finished planetary system",
          "simulated, 20 Myr · colour: where each planet's material started (red inner, blue outer) · sizes exaggerated").save(OUT / "orrery_hero.png")
    print("written")
