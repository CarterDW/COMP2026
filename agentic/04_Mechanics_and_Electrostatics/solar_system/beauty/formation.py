"""Beauty render 4: planets forming in the gas disk (Rung 5, pebbles + migration, alpha_turb = 1e-4).

    python beauty/formation.py           -> beauty/out/formation_panels.png, beauty/out/formation_hero.png

From the run: every body's position and mass (embryos, the giant, the planetesimal tracers), and the gas disk's
surface density and scale height (nbody.gas_effects.disk_state, the same similarity solution the run used). The
giant's gap uses the run's own gap model (Kanagawa et al.: depth 1/(1 + 0.04 K), width 0.41 (q^2 h^-3 / alpha)^1/4 R),
and its spiral wakes follow the linear wake shape (Rafikov 2002; Muto et al. 2012). Added for the picture only:
the disk's streaky texture, colours by radius, the brighter far side, and planet sizes (exaggerated so they show).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).parent))
from common import starfield, glow, splat, tonemap, palette
from collapse import label
from ignition import bb, frame

from nbody.gas_effects import disk_state
from nbody.units import M_EARTH, G

HERE = Path(__file__).parent
OUT = HERE / "out"
d = np.load(HERE.parent / "rung5_planet_formation" / "data" / "formation_pebbles_migration_aturb1e-4.npz")
T, X, MASS, ALIVE, BIG = d["t"], d["x"], d["m"], d["alive"], d["big"]
DISK, MSTAR = d["disk_params"], float(d["M_star"])
ALPHA_T = float(DISK[8])
GASCOL = palette([(0.0, (1.0, 0.92, 0.75)), (0.18, (1.0, 0.66, 0.30)), (0.38, (0.98, 0.38, 0.36)),
                  (0.58, (0.80, 0.30, 0.62)), (0.78, (0.45, 0.32, 0.85)), (1.0, (0.22, 0.30, 0.80))])
LNR0, LNR1 = np.log(0.3), np.log(60.0)


def texture(seed=2, nu=700, nphi=2800):
    """Streaky turbulence in (ln R, phi), stretched along the orbit, plus faint concentric ripples."""
    r = np.random.default_rng(seed)
    tex = np.zeros((nu, nphi))
    for su, sp, a in ((1.5, 14, 0.5), (4, 40, 0.35), (10, 120, 0.25)):
        n_ = ndimage.gaussian_filter(r.standard_normal((nu, nphi)), (su, sp), mode=("nearest", "wrap"))
        tex += a * n_ / n_.std()
    ripple = ndimage.gaussian_filter1d(r.standard_normal(nu), 3)
    tex += 0.6 * ripple[:, None] / ripple.std()
    return np.exp(0.16 * tex)


TEX = texture()


def wake_phi(R, Rp, hp, sgn_rot):
    """Azimuth offset of the planet's linear spiral wake at radius R (Muto et al. 2012, Omega ~ R^-1.5, cs ~ R^-0.25)."""
    a, b = 1.5, 0.25
    q = R / Rp
    f = q ** (1 + b) * (1 / (1 + b) - q ** -a / (1 - a + b)) - (1 / (1 + b) - 1 / (1 - a + b))
    return -sgn_rot * np.sign(R - Rp) * f / hp


def snapshot(k):
    """The state of snapshot k in the form scene() takes."""
    return dict(t=float(T[k]), x=X[k], m=MASS[k], big=BIG[k] & ALIVE[k], small=~BIG[k] & ALIVE[k],
                w=np.ones(len(MASS[k])), ids=np.arange(len(MASS[k])))


def scene(st, n, half, incl=64.0, pa=-14.0, seed=0, norm=None, sky=0.07, tau=None, edge=False):
    """Render a state (snapshot() or a movie frame); returns linear image and the disk normalisation used.

    tau: display time in years by which the gas texture has turned (differentially); None for stills."""
    if isinstance(st, (int, np.integer)):
        st = snapshot(st)
    t = st["t"]
    Xk, Mk, Wk = st["x"], st["m"], st["w"]
    ex, ey, ez = frame(incl)
    c, s_ = np.cos(np.radians(pa)), np.sin(np.radians(pa))
    # pixel -> point on the midplane (orthographic camera looking along -z of view coordinates)
    yy, xx = np.mgrid[:n, :n]
    sx, sy = (xx + 0.5 - n / 2) / (n / 2) * half, -(yy + 0.5 - n / 2) / (n / 2) * half
    vx, vy = c * sx + s_ * sy, -s_ * sx + c * sy                              # undo the screen rotation
    vz = -(vx * ez[0] + vy * ez[1]) / ez[2]                                  # on the plane n . v = 0
    bx = vx * ex[0] + vy * ex[1] + vz * ex[2]
    by = vx * ey[0] + vy * ey[1] + vz * ey[2]
    R = np.hypot(bx, by) + 1e-6
    phi = np.arctan2(by, bx)
    sig, H, _, _ = disk_state(R.ravel(), t, DISK)
    sig, H = sig.reshape(R.shape), H.reshape(R.shape)
    # planets: gaps and wakes
    live = np.flatnonzero(st["big"])
    sgn = 1.0
    gapf = np.ones_like(R); wake = np.zeros_like(R)
    for i in live:
        Rp = np.hypot(*Xk[i, :2]); php = np.arctan2(Xk[i, 1], Xk[i, 0])
        q = Mk[i] / MSTAR
        hp = float(disk_state(np.array([Rp]), t, DISK)[1][0]) / Rp
        K = hp ** -5 * q ** 2 / ALPHA_T
        depth = 1 / (1 + 0.04 * K)
        width = 0.41 * (q ** 2 * hp ** -3 / ALPHA_T) ** 0.25 * Rp
        gapf *= 1 - (1 - depth) * np.exp(-(np.abs(R - Rp) / (0.5 * width + 1e-9)) ** 4)
        if q * MSTAR > 10 * M_EARTH:
            dphi = np.angle(np.exp(1j * (phi - php - wake_phi(R, Rp, hp, sgn))))
            arc = dphi * R / (H * 2.6)
            amp = min(1.0, q / 3e-4) * 2.2 * np.exp(-np.abs(np.log(R / Rp)) / 0.7)
            wake += Wk[i] * amp * np.exp(-arc ** 2) * (np.abs(R - Rp) > 0.3 * width)
    # texture lookup, sheared a little with time so frames differ
    u = (np.log(R) - LNR0) / (LNR1 - LNR0) * (TEX.shape[0] - 1)
    turn = t / 2e5 if tau is None else -np.sqrt(G * MSTAR / np.maximum(R, 3.0) ** 3) * tau
    p = ((phi + turn) % (2 * np.pi)) / (2 * np.pi) * TEX.shape[1]
    tex = ndimage.map_coordinates(TEX, [u.ravel(), p.ravel()], order=1, mode="nearest").reshape(R.shape)
    far = 1 + 0.28 * np.clip(by / R, -1, 1) * np.sign(ez[1])               # far side's flared surface faces us
    S = sig * gapf * (1 + wake) * tex * far * R ** -0.7 * np.exp(-(R / 45) ** 4)
    norm = norm or np.quantile(S, 0.995)
    br = np.arcsinh(S / (norm * 0.035)) / np.arcsinh(1 / 0.035)
    br = np.clip(br, 0, 1.3) ** 1.15
    col = GASCOL((np.log(R) - np.log(0.6)) / (np.log(40) - np.log(0.6)))
    img = starfield(n, seed=seed, density=0.8) * sky + col * br[..., None] * 1.15
    img += (bb(np.full((1,), 9000.0))[0] * 0.25) * (wake * br)[..., None]   # wakes catch a little extra light

    def to_screen(P):
        V = P[..., :1] * ex + P[..., 1:2] * ey + P[..., 2:3] * ez
        x_, y_ = c * V[..., 0] - s_ * V[..., 1], s_ * V[..., 0] + c * V[..., 1]
        return n / 2 + x_ / half * n / 2, n / 2 - y_ / half * n / 2, V[..., 2]

    if edge:                                                                 # the run's inner boundary: bodies inside 1 AU are removed
        th = np.linspace(0, 2 * np.pi, 2400)
        dash = (np.floor(th / (2 * np.pi) * 24) % 2) == 0
        ox, oy, _ = to_screen(np.stack([np.cos(th), np.sin(th), 0 * th], 1))
        o = splat(ox[dash], oy[dash], np.full(dash.sum(), 1.0), np.full(dash.sum(), 1.1), n, nbins=1)
        img += o[..., None] * np.array([0.75, 0.85, 1.0]) * 0.9
    # orbits of the big bodies (faint)
    for i in live:
        Rp = np.hypot(*Xk[i, :2])
        th = np.linspace(0, 2 * np.pi, 3000)
        ox, oy, _ = to_screen(np.stack([Rp * np.cos(th), Rp * np.sin(th), 0 * th], 1))
        o = splat(ox, oy, np.full(len(th), 1.0), np.full(len(th), 0.8), n, nbins=1)
        img += o[..., None] * np.array([0.55, 0.65, 0.95]) * (0.06 * 2000 / n) * Wk[i]
    # planetesimals: icy glints with small cross spikes
    small = np.flatnonzero(st["small"])
    px, py, _ = to_screen(Xk[small])
    w = (Mk[small] / 2e-7) ** (1 / 3) * np.random.default_rng(7).uniform(0.5, 1.2, len(Mk))[st["ids"][small]] * Wk[small]
    pts = splat(px, py, w, np.full(len(small), max(0.7, n / 2000)), n, nbins=1)
    L = int(n / 90) | 1
    ker = np.zeros((2 * L + 1, 2 * L + 1)); a = np.arange(-L, L + 1)
    ker[L, :] = np.exp(-np.abs(a) / (L / 3)); ker[:, L] = ker[L, :]; ker[L, L] = 1
    spikes = fftconvolve(pts, ker, mode="same")
    ice = np.array([0.72, 0.86, 1.0])
    img += (pts * 3.0 + spikes * 0.25)[..., None] * ice
    # the star
    glow(img, n / 2, n / 2, bb(4300 * 1.1), radius=n * 0.008, strength=2.2, core=n * 0.0025, spike_len=4.0)
    # embryos and the giant: shaded spheres lit from the star, exaggerated in size
    order = sorted(live, key=lambda i: to_screen(Xk[i])[2])                 # far ones first
    for i in order:
        gx, gy, _ = to_screen(Xk[i])
        me = Mk[i] / M_EARTH
        giant = me > 50
        rad = n * (0.0042 * me ** (1 / 3) if not giant else 0.006 * me ** 0.25) * Wk[i] ** 0.5
        if rad < 0.5:
            continue
        Lhat = -Xk[i] / np.linalg.norm(Xk[i])
        Lv = Lhat[0] * ex + Lhat[1] * ey + Lhat[2] * ez
        Lv = np.array([c * Lv[0] - s_ * Lv[1], s_ * Lv[0] + c * Lv[1], Lv[2]])
        if giant:
            glow(img, gx, gy, bb(2600), radius=rad * 1.6, strength=0.10, spikes=False)
        sphere_planet(img, gx, gy, rad, Lv, giant, seed=int(st["ids"][i]))
    return img, norm


def sphere_planet(img, cx, cy, rad, Lv, giant, seed=0):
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
    if giant:
        ph = r.uniform(0, 6.28)
        lat = Ys + 0.04 * np.sin(9 * Xs + ph)
        band = 0.5 + 0.5 * np.sin(lat * 13 + 1.7 * np.sin(lat * 5 + ph))
        base = palette([(0, (0.62, 0.38, 0.22)), (0.5, (0.93, 0.78, 0.58)), (1, (0.98, 0.90, 0.78))])(band)
    else:
        mott = ndimage.gaussian_filter(r.standard_normal(Xs.shape), max(rad / 4, 0.5))
        base = np.array([0.62, 0.74, 0.92])[None, None] * (0.85 + 0.3 * mott / (mott.std() + 1e-9))[..., None]
    fill = 0.22 * (0.6 + 0.4 * Ys)                                           # glow of the lit disk around it
    shade = (fill + 1.5 * lam ** 0.9)[..., None]
    rim = np.exp(-(Z / 0.22) ** 2)[..., None] * (np.clip(lam * 3, 0, 1) + 0.9 * max(-Lv[2], 0))[..., None]
    col = base * shade + rim * (np.array([1.0, 0.72, 0.45]) if giant else np.array([0.6, 0.8, 1.0])) * 0.7
    edge = np.clip((1 - np.sqrt(rr)) * rad + 0.5, 0, 1)[..., None]
    sub = img[y0:y1, x0:x1]
    sub[:] = sub * (1 - edge) + col * edge


def at_time(myr):
    return int(np.argmin(np.abs(T - myr * 1e6)))


NQ = 480
MOVIE_T = lambda f: 1e6 * np.interp(f, [0, 0.15, 0.7, 1], [1.0, 1.15, 1.75, 3.0])   # linger where the giant forms
DTAU = 0.2                                                                    # display years per frame: migration reads as a spiral


def movie_states():
    """Per frame: data time from the run, every body's radius, height and mass interpolated between snapshots, and an
    orbital angle that advances smoothly at the local Kepler rate (snapshots are 10 kyr apart, hundreds of orbits)."""
    kf = np.interp([MOVIE_T(q / (NQ - 1)) for q in range(NQ)], T, np.arange(len(T)))
    phi = np.arctan2(X[0, :, 1], X[0, :, 0]).copy()
    out = []
    for q in range(NQ):
        k = min(int(kf[q]), len(T) - 2); w = kf[q] - k
        R0_, R1_ = np.hypot(X[k, :, 0], X[k, :, 1]), np.hypot(X[k + 1, :, 0], X[k + 1, :, 1])
        R = np.where(ALIVE[k + 1], (1 - w) * R0_ + w * R1_, R0_)              # a body leaving holds its orbit and fades
        z = np.where(ALIVE[k + 1], (1 - w) * X[k, :, 2] + w * X[k + 1, :, 2], X[k, :, 2])
        m = (1 - w) * MASS[k] + w * MASS[k + 1]
        if q:
            phi = phi + np.sqrt(G * MSTAR / np.maximum(R, 0.05) ** 3) * DTAU
        wt = np.where(ALIVE[k + 1], 1.0, 1 - w) * ALIVE[k]                   # bodies about to merge fade out
        x = np.stack([R * np.cos(phi), R * np.sin(phi), z], 1)
        out.append(dict(t=(1 - w) * T[k] + w * T[k + 1], x=x, m=np.where(ALIVE[k + 1], m, MASS[k]),
                        big=BIG[k] & ALIVE[k] & (wt > 0), small=~BIG[k] & ALIVE[k] & (wt > 0), w=wt, ids=np.arange(len(m))))
    return out


def movie():
    from common import chunk_args, FRAMES
    me, nproc = chunk_args()
    d_ = FRAMES / "formation"; d_.mkdir(parents=True, exist_ok=True)
    _, norm = scene(at_time(1.0), 600, 34.0)
    states = movie_states()
    F = ImageFont.truetype("DejaVuSans.ttf", 24); F2 = ImageFont.truetype("DejaVuSans.ttf", 36)
    for q in range(me, NQ, nproc):
        f = d_ / f"f{q:05d}.png"
        if f.exists():
            continue
        st = states[q]
        img, _ = scene(st, 1080, 30.0, incl=63.0, pa=-13.0, seed=3, norm=norm, tau=q * DTAU, edge=True)
        im = Image.fromarray(tonemap(img, exposure=1.03))
        dr = ImageDraw.Draw(im)
        mg = st["m"][st["big"]].max() / M_EARTH if st["big"].any() else 0
        dr.text((40, 36), "Planets forming", fill=(235, 238, 250), font=F2)
        dr.text((40, 86), f"{st['t'] / 1e6:4.2f} million years · largest body {mg:5.0f} Earth masses", fill=(165, 175, 205), font=F)
        f3 = ImageFont.truetype("DejaVuSans.ttf", 20)
        dr.text((40, 1080 - 106), "Embryos drift inward through the gas (type I migration). The dashed ring at 1 AU",
                fill=(150, 160, 195), font=f3)
        dr.text((40, 1080 - 78), "is the simulation's inner edge, where it stops following them.", fill=(150, 160, 195), font=f3)
        dr.text((40, 1080 - 50), "60 AU across · orbits sped up · planet sizes exaggerated", fill=(120, 130, 165), font=f3)
        im.save(f)


if __name__ == "__main__" and "movie" in sys.argv:
    movie()
elif __name__ == "__main__":
    half = 34.0
    picks = [(1.0, "Thirteen icy embryos"), (1.2, "Migrating inwards, growing"),
             (1.4, "A giant runs away and opens a gap"), (3.0, "One giant; the gas thins")]
    _, norm = scene(at_time(1.0), 600, half)
    tiles = []
    for j, (myr, title) in enumerate(picks):
        k = at_time(myr)
        img, _ = scene(k, 1000, half, seed=j, norm=norm)
        mg = MASS[k][ALIVE[k] & BIG[k]].max() / M_EARTH
        tiles.append(label(Image.fromarray(tonemap(img, exposure=1.0)), title,
                           f"{T[k] / 1e6:.1f} Myr · largest body {mg:,.0f} Earth masses · {2 * half:.0f} AU across"))
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 3 * 6, tiles[0].height), (4, 5, 12))
    xo = 0
    for t_ in tiles:
        sheet.paste(t_, (xo, 0)); xo += t_.width + 6
    sheet.save(OUT / "formation_panels.png")
    if "panels" not in sys.argv:
        k = at_time(1.45)
        img, _ = scene(k, 2000, 26.0, incl=62.0, pa=-12.0, seed=9, norm=norm)
        mg = MASS[k][ALIVE[k] & BIG[k]].max() / M_EARTH
        label(Image.fromarray(tonemap(img, exposure=1.05)), "A giant planet carves its disk",
              f"simulated, {T[k] / 1e6:.2f} Myr · a {mg:,.0f} Earth-mass giant, its gap and wakes · 52 AU across · sizes exaggerated").save(OUT / "formation_hero.png")
    print("written")
