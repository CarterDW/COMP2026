"""Beauty render 1: a cloud collapsing into a star and its disk (Rung 4's SPH run).

    python beauty/collapse.py      -> beauty/out/collapse_panels.png, beauty/out/collapse_hero.png

Column density from the SPH particles (each splatted with 0.6 of its smoothing length), asinh-stretched, coloured by
line-of-sight velocity (blue: towards us, red: away), over a dim starfield, with the protostar as a blackbody glow.
Every frame is seen in the final disk's own frame, tilted 75 degrees from face-on. Pictures, not measurements.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from common import starfield, splat, glow, tonemap, palette, drift_all
from scipy import ndimage

from nbody.plotstyle import blackbody_rgb
from nbody.units import G

HERE = Path(__file__).parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
d = np.load(HERE.parent / "rung4_protostar_disk" / "data" / "collapse.npz", allow_pickle=True)
snaps, T_FF, R0 = list(d["snaps"]), float(d["t_ff"]), float(d["R"])
DOPPLER = palette([(0.0, (0.22, 0.50, 1.0)), (0.35, (0.55, 0.70, 1.0)), (0.5, (1.0, 0.93, 0.86)),
                   (0.65, (1.0, 0.62, 0.45)), (1.0, (1.0, 0.30, 0.22))])


def disk_axes(s):
    """Unit vectors (x, y, z) with z along the angular momentum of the gas within 150 AU of the star."""
    c, cv = s["sink_pos"][0], s["sink_vel"][0]
    x, v = s["pos"] - c, s["vel"] - cv
    near = np.linalg.norm(x, axis=1) < 150
    L = np.cross(x[near], v[near] * s["mass"][near, None]).sum(0)
    z = L / np.linalg.norm(L)
    xa = np.cross([0, 0, 1.0], z); xa /= np.linalg.norm(xa)
    return xa, np.cross(z, xa), z


AXES = disk_axes(snaps[-1])


def render(s, half, n=1400, incl=75.0, seed=0, k=0.6, star_T=4200.0, vscale=None, az=0.0, norms=None, linear=False):
    """norms = (soft, top, vmax) fixes the stretch (movies); otherwise they come from this frame's quantiles."""
    pos, m, h, vel = s["pos"], s["mass"], s["h"], s["vel"]
    has_star = len(s["sink_mass"]) > 0
    c = s["sink_pos"][0] if has_star else np.average(pos, 0, m)
    cv = s["sink_vel"][0] if has_star else np.average(vel, 0, m)
    xa, ya, za = AXES
    x, v = pos - c, vel - cv
    X0, Y0, Z = x @ xa, x @ ya, x @ za
    VX0, VY0, VZ = v @ xa, v @ ya, v @ za
    ca, sa = np.cos(az), np.sin(az)
    X, Y = ca * X0 - sa * Y0, sa * X0 + ca * Y0
    VY = sa * VX0 + ca * VY0
    i = np.radians(incl)
    Ys, vlos = Y * np.cos(i) - Z * np.sin(i), -(VY * np.sin(i) + VZ * np.cos(i))   # screen y, velocity towards us
    px = (X + half) / (2 * half) * n
    py = (half - Ys) / (2 * half) * n
    sig = np.clip(h / (2 * half) * n * k, 0.6, n / 5)
    S = splat(px, py, m, sig, n)
    V = splat(px, py, m * vlos, sig, n) / np.maximum(S, 1e-30)
    if norms is None:
        soft = np.quantile(S[S > 0], 0.7)
        top = np.quantile(np.arcsinh(S / soft), 0.9993)
        vmax = vscale or np.quantile(np.abs(V[S > soft]), 0.95)
    else:
        soft, top, vmax = norms
    br = np.clip(np.arcsinh(S / soft) / top, 0, 1) ** 1.25
    col = DOPPLER(0.5 - 0.5 * np.clip(V / vmax, -1, 1))
    img = starfield(n, seed=seed, density=0.7) * 0.10 + col * br[..., None] * 1.2
    if has_star:
        mass = float(s["sink_mass"][0])
        glow(img, n / 2, n / 2, blackbody_rgb(star_T), radius=n * (0.003 + 0.004 * mass), strength=0.8 + 1.2 * mass,
             core=n * 0.0018)
    return img if linear else tonemap(img, exposure=1.0)


def measure(s, half, n=400, incl=75.0, k=0.6):
    """The stretch (soft, top, vmax) a frame of snapshot s would choose, at resolution n (soft scales as n^-2)."""
    pos, m, h, vel = s["pos"], s["mass"], s["h"], s["vel"]
    c = s["sink_pos"][0] if len(s["sink_mass"]) else np.average(pos, 0, m)
    cv = s["sink_vel"][0] if len(s["sink_mass"]) else np.average(vel, 0, m)
    xa, ya, za = AXES
    x, v = pos - c, vel - cv
    i = np.radians(incl)
    Ys, vlos = (x @ ya) * np.cos(i) - (x @ za) * np.sin(i), -((v @ ya) * np.sin(i) + (v @ za) * np.cos(i))
    px, py = (x @ xa + half) / (2 * half) * n, (half - Ys) / (2 * half) * n
    sig = np.clip(h / (2 * half) * n * k, 0.6, n / 5)
    S = splat(px, py, m, sig, n)
    V = splat(px, py, m * vlos, sig, n) / np.maximum(S, 1e-30)
    soft = np.quantile(S[S > 0], 0.7)
    return soft, np.quantile(np.arcsinh(S / soft), 0.9993), np.quantile(np.abs(V[S > soft]), 0.95)


def drifted(s, dt):
    """Snapshot s moved by dt years. With a protostar: every particle turns about the disk axis at its own measured
    angular velocity (velocity rotated with it), so the disk shears as it really rotates without pretending the gas
    is on ballistic orbits. Before the protostar: ballistic (short intervals only)."""
    out = dict(s)
    if len(s["sink_mass"]):
        c, cv = s["sink_pos"][0], s["sink_vel"][0]
        xa, ya, za = AXES
        x, v = s["pos"] - c, s["vel"] - cv
        X_, Y_, Z_ = x @ xa, x @ ya, x @ za
        VX, VY, VZ = v @ xa, v @ ya, v @ za
        R2 = np.maximum(X_ ** 2 + Y_ ** 2, 4.0)
        ang = (X_ * VY - Y_ * VX) / R2 * dt
        ca, sa = np.cos(ang), np.sin(ang)
        Xn, Yn = ca * X_ - sa * Y_, sa * X_ + ca * Y_
        VXn, VYn = ca * VX - sa * VY, sa * VX + ca * VY
        out["pos"] = c + cv * dt + np.outer(Xn, xa) + np.outer(Yn, ya) + np.outer(Z_, za)
        out["vel"] = cv + np.outer(VXn, xa) + np.outer(VYn, ya) + np.outer(VZ, za)
        out["sink_pos"] = s["sink_pos"] + cv * dt
    else:
        x, v = drift_all(s["pos"].copy(), s["vel"].copy(), 0.0, dt)
        out["pos"], out["vel"] = x, v
    return out


def movie_plan():
    """List of (snapshot j, fraction w, extra years past the end, camera half-width, azimuth, inclination)."""
    ts = np.array([float(s["t"]) for s in snaps]) / T_FF
    plan = []
    for j in range(len(snaps) - 1):
        nf = 16 if 0.8 <= ts[j] < 1.35 else 6
        plan += [(j, f / nf, 0.0) for f in range(nf)]
    P_out = 2 * np.pi * np.sqrt((0.12 * R0) ** 3 / (G * float(snaps[-1]["sink_mass"][0])))      # ~4 kyr at 250 AU
    n_end = 168
    plan += [(len(snaps) - 1, 0.0, P_out * 0.5 * f / n_end) for f in range(n_end)]
    key_t = [0.0, 0.6, 0.9, 1.05, 1.25, 2.0]
    key_h = [1.15, 0.85, 0.42, 0.22, 0.15, 0.13]
    out = []
    for q, (j, w, extra) in enumerate(plan):
        tt = ts[j] + w * 0.05
        half = R0 * np.exp(np.interp(tt, key_t, np.log(key_h)))
        az = 0.5 * q / len(plan) + (2 * np.pi * (q - (len(plan) - n_end)) / n_end if extra > 0 or q >= len(plan) - n_end else 0)
        incl = float(np.interp(tt, [0, 1.0, 1.3], [55, 70, 76]))
        out.append((j, w, extra, half, az, incl))
    return out


def movie():
    from common import chunk_args, FRAMES
    me, nproc = chunk_args()
    d_ = FRAMES / "collapse"; d_.mkdir(parents=True, exist_ok=True)
    plan = movie_plan()
    n = 1080
    dts = np.diff([float(s["t"]) for s in snaps])
    # one stretch per snapshot, smoothed, so the movie does not flicker
    norms = np.array([measure(snaps[j], R0 * np.exp(np.interp(float(snaps[j]["t"]) / T_FF, [0.0, 0.6, 0.9, 1.05, 1.25, 2.0],
                      np.log([1.15, 0.85, 0.42, 0.22, 0.15, 0.13])))) for j in range(len(snaps))])
    norms[:, 0] *= (400 / n) ** 2
    lg = np.log(norms)
    lg = np.array([ndimage.median_filter(lg[:, c], 5, mode="nearest") for c in range(3)]).T
    for q in range(me, len(plan), nproc):
        f = d_ / f"f{q:05d}.png"
        if f.exists():
            continue
        j, w, extra, half, az, incl = plan[q]
        if extra > 0 or j == len(snaps) - 1:
            img = render(drifted(snaps[j], extra), half, n=n, incl=incl, az=az, seed=1, norms=tuple(np.exp(lg[j])), linear=True)
        else:
            nm = tuple(np.exp((1 - w) * lg[j] + w * lg[j + 1]))
            a = render(drifted(snaps[j], w * dts[j]), half, n=n, incl=incl, az=az, seed=1, norms=nm, linear=True)
            b = render(drifted(snaps[j + 1], -(1 - w) * dts[j]), half, n=n, incl=incl, az=az, seed=1, norms=nm, linear=True)
            img = (1 - w) * a + w * b
        im = Image.fromarray(tonemap(img, exposure=1.0))
        ImageDraw.Draw(im).text((30, n - 50), f"t = {(float(snaps[j]['t']) + w * (dts[j] if j < len(dts) else 0) + extra) / 1e3:6.1f} kyr",
                                fill=(165, 175, 205), font=ImageFont.truetype("DejaVuSans.ttf", 24))
        im.save(f)


def label(im, text, sub=None):
    dr = ImageDraw.Draw(im)
    f = ImageFont.truetype("DejaVuSans.ttf", max(16, im.width // 42))
    f2 = ImageFont.truetype("DejaVuSans.ttf", max(12, im.width // 64))
    dr.text((im.width * 0.035, im.height * 0.03), text, fill=(235, 238, 250), font=f)
    if sub:
        dr.text((im.width * 0.035, im.height * 0.03 + f.size * 1.45), sub, fill=(165, 175, 205), font=f2)
    return im


if __name__ == "__main__" and "movie" in sys.argv:
    movie()
elif __name__ == "__main__":
    ts = np.array([float(s["t"]) for s in snaps]) / T_FF
    picks = [0, int(np.argmin(np.abs(ts - 0.7))), int(np.argmin(np.abs(ts - 1.0))), len(snaps) - 1]
    halves = [1.1 * R0, 0.7 * R0, 0.22 * R0, 0.12 * R0]
    titles = ["A cold, slowly turning cloud", "Falling in", "A protostar forms in the centre", "Its disk"]
    tiles = []
    for k, (j, hw, title) in enumerate(zip(picks, halves, titles)):
        im = Image.fromarray(render(snaps[j], hw, n=1000, seed=k))
        tiles.append(label(im, title, f"t = {ts[j]:.2f} free-fall times · {2 * hw:,.0f} AU across"))
    sheet = Image.new("RGB", (sum(t.width for t in tiles) + 3 * 6, tiles[0].height), (4, 5, 12))
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0)); x += t.width + 6
    sheet = label(sheet, "", None)
    dr = ImageDraw.Draw(sheet)
    f = ImageFont.truetype("DejaVuSans.ttf", 18)
    dr.text((sheet.width - 620, sheet.height - 34), "colour: gas moving towards us (blue) or away (red)", fill=(165, 175, 205), font=f)
    sheet.save(OUT / "collapse_panels.png")
    hero = label(Image.fromarray(render(snaps[-1], 0.15 * R0, n=1800, seed=7)), "A newborn star and its spinning disk",
                 f"SPH simulation of a collapsing cloud · {0.30 * R0:,.0f} AU across · blue: towards us, red: away")
    hero.save(OUT / "collapse_hero.png")
    print("written", [p.name for p in OUT.glob("collapse_*.png")])
