"""Beauty render 3: the star switching on (Rung 4b's protostar history).

    python beauty/ignition.py      -> beauty/out/ignition_strip.png, beauty/out/ignition_hero.png

The strip draws the star at five ages, to scale (radius and effective temperature from star_history.npz), with
its central temperature rising to hydrogen ignition underneath. The hero is the star while it is still accreting.

Each star is a rendered sphere: blackbody colour at its effective temperature (linear light), limb darkening that
also reddens towards the edge, convective granulation (cellular noise on the sphere), and starspots, which are
many and large on the young fully convective star and few on the main-sequence one. The magnetic accretion
streams and the inner disk in the hero are an illustration: the 1D model has only an accretion rate, not geometry.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from common import starfield, glow, splat, tonemap, FIRE
from collapse import label

from nbody.plotstyle import blackbody_rgb
from nbody.units import R_SUN, L_SUN

HERE = Path(__file__).parent
OUT = HERE / "out"
h = np.load(HERE.parent / "rung4b_ignition" / "star_history.npz")
_TL = np.linspace(1500, 30000, 600)
_CL = np.array([np.asarray(blackbody_rgb(T)) ** 2.2 for T in _TL])          # linear-light blackbody colours


def bb(T, sat=1.9):
    """Linear-light RGB for an array of temperatures, with saturation exaggerated (sat) for the picture."""
    T = np.clip(np.asarray(T, float), _TL[0], _TL[-1])
    c = np.stack([np.interp(T, _TL, _CL[:, k]) for k in range(3)], -1)
    lum = (c @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    c = np.clip(lum + sat * (c - lum), 0, None)
    return c / c.max(-1, keepdims=True)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame(incl):
    """Body axes in view coordinates (x right, y up, z towards us); spin axis tilted incl degrees from our line of sight."""
    i = np.radians(incl)
    ez = np.array([0.0, np.sin(i), np.cos(i)])
    ex = np.array([1.0, 0.0, 0.0])
    return ex, np.cross(ez, ex), ez


def sphere(img, cx, cy, rad, teff, incl=70.0, seed=0, nspots=0, spot_size=0.12, hot=(), surf=1.0, rot=0.0, ncell=None):
    """Draw an opaque textured star on img (in place). Returns the pixel mask of the disk.

    hot: list of (body unit vector, angular width) accretion hot spots. ncell fixes the granulation (movies), and
    the spots come from their own random stream, so changing nspots keeps the first spots where they were."""
    r = np.random.default_rng(seed)
    rs = np.random.default_rng(seed + 1000)
    n = img.shape[0]
    x0, x1 = int(max(cx - rad - 2, 0)), int(min(cx + rad + 3, img.shape[1]))
    y0, y1 = int(max(cy - rad - 2, 0)), int(min(cy + rad + 3, n))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    X, Y = (xx + 0.5 - cx) / rad, -(yy + 0.5 - cy) / rad
    rr = X ** 2 + Y ** 2
    inside = rr < 1
    Z = np.sqrt(np.clip(1 - rr, 0, 1))
    ex, ey, ez = frame(incl)
    V = np.stack([X, Y, Z], -1)[inside]
    c, s = np.cos(rot), np.sin(rot)
    bx, by, bz = V @ ex, V @ ey, V @ ez
    B = np.stack([c * bx - s * by, s * bx + c * by, bz], 1)                  # body coordinates (spin along z)
    mu = Z[inside]
    # granulation: cellular (Worley) noise, bright cell centres and dark intergranular lanes
    ncell = ncell or int(np.clip(0.09 * rad ** 2, 60, 40000))
    pts = unit(r.standard_normal((ncell, 3)))
    d, ii = cKDTree(pts).query(B, k=2)
    cell = 2.0 / np.sqrt(ncell)                                              # typical cell spacing (radians)
    lane = np.clip((d[:, 1] - d[:, 0]) / (0.9 * cell), 0, 1)
    centre = np.exp(-(d[:, 0] / (0.75 * cell)) ** 2)
    gran = (0.62 + 0.38 * lane ** 0.45) * (0.85 + 0.15 * centre) * r.uniform(0.88, 1.12, ncell)[ii[:, 0]]
    big = unit(r.standard_normal((max(ncell // 40, 12), 3)))                # supergranulation: a gentle mottling
    db, _ = cKDTree(big).query(B, k=2)
    gran *= 0.93 + 0.07 * np.clip((db[:, 1] - db[:, 0]) / (1.6 / np.sqrt(len(big))), 0, 1)
    # starspots (umbra and penumbra) in two latitude belts
    spot = np.ones(len(B))
    for k in range(int(np.ceil(nspots))):
        lat = np.radians(rs.uniform(8, 45)) * rs.choice([-1, 1])
        lon = rs.uniform(0, 2 * np.pi)
        w = spot_size * rs.uniform(0.35, 1.0)
        fade = min(1.0, nspots - k)                                          # the last spot fades in or out
        cvec = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        ang = np.arccos(np.clip(B @ cvec, -1, 1))
        spot *= 1 - fade * (0.45 * np.exp(-(ang / w) ** 4) + 0.4 * np.exp(-(ang / (0.5 * w)) ** 4))
    T_loc = teff * (0.80 + 0.20 * mu ** 0.5) * (0.92 + 0.08 * gran) * (0.7 + 0.3 * spot)
    I = surf * (0.35 + 0.65 * mu) * gran * spot
    col = bb(T_loc) * I[:, None]
    for spot_ in hot:
        hv, hw = spot_[0], spot_[1]
        amp = spot_[2] if len(spot_) > 2 else 1.0
        a = np.arccos(np.clip(B @ hv, -1, 1))
        g = np.exp(-(a / (hw * (0.8 + 0.2 * amp))) ** 2)
        col = col * (1 - 0.6 * g[:, None]) + bb(np.full(len(g), 9000.0)) * (2.2 * surf * amp * g)[:, None]
    # antialiased edge: blend over what is already there
    edge = np.clip((1 - np.sqrt(rr)) * rad + 0.5, 0, 1)
    sub = img[y0:y1, x0:x1]
    full = np.zeros_like(sub)
    full[inside] = col
    sub[:] = sub * (1 - edge[..., None]) + full * edge[..., None]
    mask = np.zeros(img.shape[:2], bool)
    mask[y0:y1, x0:x1] = inside
    return mask


SQ, TOP, OPQ = {}, {}, {}


def corona(img, cx, cy, rad, teff, strength):
    """A soft, slightly hotter-than-photosphere halo around the star (added behind/around it)."""
    n = img.shape[0]
    yy, xx = np.mgrid[:n, :img.shape[1]]
    d = np.hypot(xx - cx, yy - cy) / rad
    halo = strength * (np.exp(-(np.clip(d - 1, 0, None) / 0.06)) * 0.9 + 0.35 / (1 + ((d - 1).clip(0) / 0.35) ** 2) * np.exp(-d / 2.5))
    img += halo[..., None] * bb(teff * 1.15)[None, None]


def at(t):
    k = int(np.argmin(np.abs(h["t"] - t)))
    return {key: float(h[key][k]) for key in h.files}


EPOCHS = [(3e4, "Still feeding", 26), (1.0e5, "Burning deuterium", 26), (1e6, "Contracting", 18),
          (1e7, "Hydrogen stirs", 7), (1e8, "A main-sequence star", 3)]


def strip():
    W, H = 3000, 1000
    img = np.zeros((H, W, 3))
    img += starfield(W, seed=11, density=0.6)[:H] * 0.07
    sc = 250 / max(at(t)["R"] for t, _, _ in EPOCHS)                          # pixels per AU of radius
    radii = [at(t)["R"] * sc for t, _, _ in EPOCHS]
    xs = [W * (k + 0.5) / len(radii) for k in range(len(radii))]
    cy = 410
    for k, ((t, _, nsp), rp, cx) in enumerate(zip(EPOCHS, radii, xs)):
        e = at(t)
        L = e["L_total"] / L_SUN
        corona(img, cx, cy, rp, e["Teff"], 0.25 + 0.12 * np.log10(1 + L))
    for k, ((t, _, nsp), rp, cx) in enumerate(zip(EPOCHS, radii, xs)):
        e = at(t)
        surf = (e["Teff"] / 5432) ** 1.5 * 1.7                                 # hotter is brighter (compressed for display)
        sphere(img, cx, cy, rp, e["Teff"], incl=72, seed=20 + k, nspots=nsp, spot_size=0.16 if k < 3 else 0.09, surf=surf)
    return tonemap(img, exposure=1.0), xs, radii, cy


def timeline(rgb, xs, radii, cy):
    W, H = rgb.shape[1], rgb.shape[0]
    fig = plt.figure(figsize=(W / 200, (H + 700) / 200), dpi=200, facecolor="#04050c")
    ax0 = fig.add_axes([0, 700 / (H + 700), 1, H / (H + 700)])
    ax0.imshow(rgb); ax0.set_axis_off()
    for (t, title, _), cx, rp in zip(EPOCHS, xs, radii):
        e = at(t)
        ax0.text(cx, cy + 250 + 45, title, color="#eef0fa", ha="center", fontsize=15)
        ax0.text(cx, cy + 250 + 115, f"{t:,.0f} yr · {e['R'] / R_SUN:.2f} R☉ · {e['Teff']:,.0f} K\n"
                 f"{e['L_total'] / L_SUN:.2g} L☉", color="#a5afcd", ha="center", va="top", fontsize=10.5, linespacing=1.5)
    ax0.text(40, 50, "A star switches on", color="#eef0fa", fontsize=22, va="top")
    ax0.text(40, 120, "the simulated protostar at five ages, drawn to scale", color="#a5afcd", fontsize=12, va="top")
    ax = fig.add_axes([0.06, 0.09, 0.9, 0.3], facecolor="#04050c")
    t, Tc = h["t"], h["T_c"]
    for lw, al in ((14, 0.05), (8, 0.1), (4, 0.25), (1.6, 1.0)):                 # a glowing line
        pts = np.array([np.log10(t), np.log10(Tc)]).T
        for j in range(0, len(t) - 1, 3):
            ax.plot(t[j:j + 4], Tc[j:j + 4], color=np.clip(FIRE((np.log10(Tc[j]) - 4) / 3), 0, 1),
                    lw=lw, alpha=al, solid_capstyle="round")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e4, 1.5e8); ax.set_ylim(8e3, 2e7)
    iD = np.argmax(h["L_D"] > 0); iH = np.argmax(h["L_H"] > 0.5 * h["L_phot"])
    for i, txt in ((iD, "deuterium ignites"), (iH, "hydrogen takes over")):
        ax.axvline(t[i], color="#8090c0", lw=0.8, ls=":")
        ax.text(t[i] * 1.12, 1.2e4, txt, color="#a5afcd", fontsize=10.5, rotation=90, va="bottom")
    for (te, _, _) in EPOCHS:
        ax.plot([te], [at(te)["T_c"]], "o", ms=7, color="white", mec="#ffd28a", mew=1.5)
    ax.set_xlabel("age  [yr]", color="#a5afcd", fontsize=11)
    ax.set_ylabel("central temperature  [K]", color="#a5afcd", fontsize=11)
    ax.tick_params(colors="#7a84a8", which="both")
    for sp in ax.spines.values():
        sp.set_color("#2a3050")
    fig.savefig(OUT / "ignition_strip.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def hero(n=1800, incl=76.0, tau=0.0, nd=900000, text=True):
    """tau: rotation phase in units of the star's spin period (the star, its field and the disk's inner edge corotate)."""
    e = at(3e4)
    img = starfield(n, seed=4, density=0.8) * 0.08
    cx = cy = n / 2
    rad = 200.0 * n / 1800
    ex, ey, ez = frame(incl)
    toview = lambda b: b[..., :1] * ex + b[..., 1:2] * ey + b[..., 2:3] * ez
    r = np.random.default_rng(9)
    # inner disk: an annulus in the equatorial plane from the magnetospheric truncation radius outwards
    r_in = 3.4
    spin = 2 * np.pi * tau                                                   # star and field rotation angle
    R = r_in * (1 + r.exponential(0.55, nd)) ** 1.0
    ph = r.uniform(0, 2 * np.pi, nd)
    zz = r.normal(0, 0.035, nd) * R
    Bd = np.stack([R * np.cos(ph), R * np.sin(ph), zz], 1)
    Vd = toview(Bd)
    ph0 = ph - spin * (R / r_in) ** -1.5                                     # Keplerian: inner disk turns faster
    tex = 1 + 0.6 * np.sin(4 * ph0 + 3.5 * np.log(R)) * np.exp(-(R - r_in) / 4)     # trailing spiral streaks
    tex *= 1 + 0.4 * np.sin(17 * ph0 - 9 * np.log(R) + r.normal(0, 0.3, nd))
    Td = 1700 * (R / r_in) ** -0.6
    emis = (R / r_in) ** -2.2 * tex
    emis[R < r_in * 1.06] *= 2.5                                                  # the hot inner rim
    px, py = cx + Vd[:, 0] * rad, cy - Vd[:, 1] * rad
    front = Vd[:, 2] > 0
    sig = np.full(nd, 1.6 * n / 1800)
    layers = {}
    for name, m in (("back", ~front), ("front", front)):
        col = np.zeros((n, n, 3))
        cl = bb(Td[m] * 1.4) * emis[m, None]
        for k in range(3):
            col[..., k] = splat(px[m], py[m], cl[:, k], sig[m], n, nbins=1)
        op = splat(px[m], py[m], np.ones(m.sum()), sig[m], n, nbins=1)
        layers[name] = (col, op)
    top = TOP.setdefault(n, np.quantile(np.concatenate([layers[k][0].sum(-1).ravel() for k in layers]), 0.995))
    opq = OPQ.setdefault(n, np.quantile(np.concatenate([layers[k][1].ravel() for k in layers]), 0.99))
    for k in layers:
        layers[k] = (layers[k][0] / top * 0.9, 1 - np.exp(-2.5 * layers[k][1] / opq))
    # magnetospheric accretion streams along dipole field lines r = r_in sin^2(theta), into both hemispheres
    th0 = np.arcsin(np.sqrt(1 / r_in))
    sx, sy, sw, sT, sz, hot = [], [], [], [], [], []
    for k in range(9):
        phi0 = 2 * np.pi * k / 9 + r.normal(0, 0.15)
        phi = phi0 + spin
        for hemi in (1, -1):
            landing = 0.0
            for j in range(5):
                dphi = phi + r.normal(0, 0.06)
                th = np.linspace(th0, np.pi / 2, 1500)
                rr_ = r_in * np.sin(th) ** 2
                thh = th if hemi == 1 else np.pi - th
                b = np.stack([rr_ * np.sin(thh) * np.cos(dphi), rr_ * np.sin(thh) * np.sin(dphi), rr_ * np.cos(thh)], 1)
                v = toview(b)
                f = (rr_ - 1) / (r_in - 1)                                       # 0 at the star, 1 at the disk
                sx.append(cx + v[:, 0] * rad); sy.append(cy - v[:, 1] * rad); sz.append(v[:, 2])
                sw.append((0.5 + 2.5 * (1 - f) ** 2) * r.uniform(0.5, 1.0) * np.ones_like(f))
                # clumps of gas leave the disk slowly and accelerate as they fall (f = 1 - s^2), 0.75 falls per spin
                clump = np.zeros_like(f)
                for b_ in range(3):
                    s_b = (0.75 * tau + 0.37 * j + b_ / 3 + 0.21 * k + (0.5 if hemi < 0 else 0)) % 1.0
                    f_b = 1 - s_b ** 2
                    clump += np.exp(-((f - f_b) / 0.05) ** 2) * (0.6 + 1.6 * (1 - f_b))
                    landing += np.exp(-(1 - s_b) / 0.02) + np.exp(-s_b / 0.05)
                sT.append(2500 + 5500 * (1 - f) ** 3 + 3500 * np.clip(clump, 0, 1.5))   # clumps glow hotter
                sw[-1] = sw[-1] * (0.08 + 3.0 * clump)
            hot.append((np.array([np.sin(th0) * np.cos(phi0), np.sin(th0) * np.sin(phi0), hemi * np.cos(th0)]), 0.055,
                        1 + 1.5 * min(landing, 2.0)))                           # the spot flares as clumps land
    sx, sy, sw, sT, sz = map(np.concatenate, (sx, sy, sw, sT, sz))
    occl = (np.hypot(sx - cx, sy - cy) < rad) & (sz < 0)                           # behind the star
    sstream = np.zeros((n, n, 3))
    keep = ~occl
    cl = bb(sT[keep]) * sw[keep, None]
    for k in range(3):
        sstream[..., k] = splat(sx[keep], sy[keep], cl[:, k], np.full(keep.sum(), 2.2 * n / 1800), n, nbins=1)
    sq = np.quantile(sstream.sum(-1), 0.999)
    sq = SQ.setdefault(n, sq)                                                # fixed after the first frame: no flicker
    sstream = sstream / sq * 1.2 + ndimage.gaussian_filter(sstream, (10 * n / 1800, 10 * n / 1800, 0)) / sq * 0.8
    # composite: sky, far disk, halo, streams behind, star, near disk, streams in front
    col_b, a_b = layers["back"]
    img = img * (1 - a_b[..., None] * 0.6) + col_b
    corona(img, cx, cy, rad, e["Teff"], 0.9)
    behind_star = (sz < 0)
    mask = sphere(img, cx, cy, rad, e["Teff"], incl=incl, seed=3, nspots=22, spot_size=0.15, hot=hot, surf=1.6,
                  rot=-spin, ncell=3600)
    col_f, a_f = layers["front"]
    img = img * (1 - a_f[..., None] * 0.75) + col_f
    img = img + sstream * (1 - mask[..., None] * 0.0)
    glow(img, cx, cy, bb(e["Teff"] * 1.2), radius=rad * 0.9, strength=0.03, spikes=False)
    im = Image.fromarray(tonemap(img, exposure=1.05))
    if not text:
        return im
    return label(im, "A star still feeding", f"age {3e4:,.0f} yr · {e['R'] / R_SUN:.1f} R☉ · {e['Teff']:,.0f} K · "
                 f"accretion streams and disk are an illustration")


def evolution_frame(q, nq, n=1080):
    """Frame q of nq: the star from 20 kyr to 150 Myr (log time), to scale, rotating, with the core temperature below."""
    hold = 60
    u = min(q, nq - hold) / (nq - hold)
    lt = float(np.interp(u, [0, 0.42, 0.60, 0.84, 1], [4.3, 6.5, 7.25, 7.62, np.log10(1.5e8)]))   # slow motion at ignition
    e = at(10 ** lt)
    lt_H = np.log10(h["t"][np.argmax(h["L_H"] > 0.5 * h["L_phot"])])
    flash = float(np.exp(-((lt - lt_H) / 0.018) ** 2))                     # hydrogen ignition: the picture's flourish
    after = float(np.clip((lt - lt_H) / 0.12, 0, 1))
    img = starfield(n, seed=11, density=0.6) * 0.07
    rmax = h["R"].max()
    scale = 300 * n / 1080 / rmax                                          # pixels per AU at the start
    zoom = (e["R"] / rmax) ** -0.55                                       # the camera closes in as the star shrinks
    rp = e["R"] * scale * zoom
    cx, cy = n / 2, 0.40 * n
    L = e["L_total"] / L_SUN
    corona(img, cx, cy, rp, e["Teff"], (0.25 + 0.12 * np.log10(1 + L)) * (1 + 3 * flash + 0.8 * after))
    nsp = float(np.interp(lt, [4.3, 5.0, 6.0, 7.0, 8.0], [26, 26, 18, 7, 3]))
    sphere(img, cx, cy, rp, e["Teff"], incl=72, seed=20, nspots=nsp, spot_size=float(np.interp(lt, [6, 7.5], [0.16, 0.09])),
           surf=(e["Teff"] / 5432) ** 1.5 * 1.7 * (1 + 0.35 * after), rot=-2 * np.pi * q / 120, ncell=5000)
    yy, xx = np.mgrid[:n, :n]
    dd = np.hypot(xx - cx, yy - cy)
    img += (flash * 2.2 * np.exp(-(dd / (0.55 * rp)) ** 2))[..., None] * bb(9000.0)      # white-hot from the core outward
    s_r = (lt - lt_H + 0.01) / 0.12
    if 0 < s_r < 1:                                                        # a ring of light racing outward
        rr_ = rp * (1 + 8 * s_r)
        img += ((1 - s_r) ** 2 * 0.9 * np.exp(-((dd - rr_) / (0.035 * rp + 3)) ** 2))[..., None] * bb(7500.0)
    if flash + after > 0.02:
        glow(img, cx, cy, bb(6500.0), radius=rp * 0.45, strength=1.0 * flash + 0.22 * after, spikes=True, spike_len=9.0)
    im = Image.fromarray(tonemap(img, exposure=1.0 + 0.15 * flash))
    dr = ImageDraw.Draw(im)
    F = lambda s_: ImageFont.truetype("DejaVuSans.ttf", int(s_ * n / 1080))
    sun = 0.00465047 * scale * zoom                                        # the Sun's radius (AU) at the same zoom
    for a0 in np.arange(0, 360, 10):
        dr.arc([cx - sun, cy - sun, cx + sun, cy + sun], a0, a0 + 5, fill=(110, 125, 170), width=max(1, int(2 * n / 1080)))
    dr.text((cx + sun * 0.75 + 8, cy + sun * 0.75 + 4), "the Sun, same scale", fill=(110, 125, 170), font=F(17))
    if lt_H - 0.012 < lt < lt_H + 0.10:
        dr.text((cx + 2, 0.60 * n + 2), "HYDROGEN IGNITES", fill=(10, 10, 20), font=F(44), anchor="mm")
        dr.text((cx, 0.60 * n), "HYDROGEN IGNITES", fill=(255, 232, 190), font=F(44), anchor="mm")
    dr.text((0.04 * n, 0.035 * n), "A star switches on", fill=(235, 238, 250), font=F(40))
    stage = ("feeding on its cloud" if e["L_acc"] > 0.5 * e["L_total"] else
             "burning deuterium" if e["L_D"] > 0.1 * e["L_total"] else
             "contracting, heating its core" if e["L_H"] < 0.5 * e["L_phot"] else "a main-sequence star: hydrogen burning")
    dr.text((0.04 * n, 0.035 * n + 52 * n / 1080), stage, fill=(255, 200, 140), font=F(26))
    info = (f"age {10 ** lt:>13,.0f} yr\nradius {e['R'] / R_SUN:5.2f} R☉\nsurface {e['Teff']:,.0f} K\n"
            f"luminosity {L:5.2f} L☉\ncore {e['T_c'] / 1e6:5.2f} million K")
    dr.multiline_text((0.04 * n, 0.66 * n), info, fill=(190, 198, 225), font=F(24), spacing=8)
    # the core-temperature trace, drawn up to now
    x0, x1, y0, y1 = 0.38 * n, 0.95 * n, 0.67 * n, 0.93 * n
    lx = lambda t_: x0 + (np.log10(t_) - 4) / (np.log10(1.5e8) - 4) * (x1 - x0)
    ly = lambda T_: y1 - (np.log10(T_) - 4) / 3.2 * (y1 - y0)
    dr.line([(x0, y1), (x1, y1)], fill=(60, 68, 100), width=1); dr.line([(x0, y0), (x0, y1)], fill=(60, 68, 100), width=1)
    dr.text((x0, y1 + 8), "age (log)", fill=(120, 130, 165), font=F(18))
    dr.text((x0 + 8, y0 - 26), "core temperature (log)", fill=(120, 130, 165), font=F(18))
    upto = np.flatnonzero(h["t"] <= 10 ** lt)
    tt, TT = h["t"][upto], h["T_c"][upto]
    pts = [(lx(a), ly(b)) for a, b in zip(tt, TT)]
    for i in range(len(pts) - 1):
        cc = np.clip(FIRE((np.log10(TT[i]) - 4) / 3), 0, 1) ** (1 / 2.2) * 255
        dr.line([pts[i], pts[i + 1]], fill=tuple(int(v) for v in cc), width=max(2, int(3 * n / 1080)))
    if pts:
        x_, y_ = pts[-1]; rr = 7 * n / 1080
        dr.ellipse([x_ - rr, y_ - rr, x_ + rr, y_ + rr], fill=(255, 245, 225))
    for lab, i in (("D ignites", np.argmax(h["L_D"] > 0)), ("H takes over", np.argmax(h["L_H"] > 0.5 * h["L_phot"]))):
        xx = lx(h["t"][i])
        dr.line([(xx, y0), (xx, y1)], fill=(90, 100, 140), width=1)
        dr.text((xx + 6, y0 + 4), lab, fill=(120, 130, 165), font=F(17))
    return im


def movie(which):
    from common import chunk_args, FRAMES
    me, nproc = chunk_args()
    d_ = FRAMES / which; d_.mkdir(parents=True, exist_ok=True)
    nq = 520 if which == "ignition_evolution" else 240
    for q in range(me, nq, nproc):
        f = d_ / f"f{q:05d}.png"
        if f.exists():
            continue
        if which == "ignition_evolution":
            evolution_frame(q, nq).save(f)
        else:
            im = hero(n=1080, tau=q / 60, nd=500000, text=False)
            ImageDraw.Draw(im).text((30, 1080 - 50), "a young star feeding along its magnetic field (illustration)",
                                    fill=(165, 175, 205), font=ImageFont.truetype("DejaVuSans.ttf", 22))
            im.save(f)


if __name__ == "__main__" and "movie" in sys.argv:
    movie(sys.argv[sys.argv.index("movie") - 1])
elif __name__ == "__main__":
    rgb, xs, radii, cy = strip()
    timeline(rgb, xs, radii, cy)
    if "strip" not in sys.argv:
        hero().save(OUT / "ignition_hero.png")
    print("written")
