"""Shared pieces for the beauty renders: starfields, glows, SPH splatting, colour stretches.

These are pictures, not measurements: brightness is stretched (asinh) and colours encode density or temperature
qualitatively. The science plots stay in each rung's plots/ folder.
"""
import functools
import subprocess
import sys
from pathlib import Path

import numpy as np
from numba import njit
from scipy import ndimage

from nbody.kepler import kepler_drift

from nbody.plotstyle import blackbody_rgb


def rng(seed):
    return np.random.default_rng(seed)


def starfield(n, seed=0, density=1.0, nebula=True):
    """An (n, n, 3) float image of a deep starfield with faint nebulosity, values ~0-1 (cached; returns a copy)."""
    return _starfield(n, seed, density, nebula).copy()


@functools.lru_cache(maxsize=4)
def _starfield(n, seed, density, nebula):
    r = rng(seed)
    img = np.zeros((n, n, 3))
    if nebula:
        m = max(n // 8, 16)                                                  # smooth structure: build small, zoom up
        neb = np.zeros((m, m, 3))
        for k in range(6):
            col = np.array([(0.10, 0.16, 0.38), (0.28, 0.10, 0.36), (0.06, 0.22, 0.30)][k % 3])
            blob = np.zeros((m, m))
            blob[r.integers(0, n) * m // n, r.integers(0, n) * m // n] = 1
            blob = ndimage.gaussian_filter(blob, m * r.uniform(0.15, 0.35), mode="wrap")
            neb += col[None, None] * (blob / blob.max())[..., None] * 0.35
        noise = ndimage.gaussian_filter(r.standard_normal((m, m)), m / 60 + 0.5, mode="wrap")
        neb *= (0.75 + 0.5 * (noise - noise.min()) / np.ptp(noise))[..., None]
        img += ndimage.zoom(neb, (n / m, n / m, 1), order=1)[:n, :n]
    count = int(density * n * n / 180)
    ys, xs = r.integers(0, n, count), r.integers(0, n, count)
    temps = r.choice([3200, 4500, 5800, 7500, 11000, 20000], count, p=[0.25, 0.25, 0.2, 0.15, 0.1, 0.05])
    bright = r.pareto(2.2, count) * 0.08
    pts = np.zeros((n, n, 3))
    for t in np.unique(temps):
        m = temps == t
        np.add.at(pts, (ys[m], xs[m]), np.asarray(blackbody_rgb(t))[None] * bright[m, None])
    img += ndimage.gaussian_filter(pts, (0.6, 0.6, 0)) * 3 + ndimage.gaussian_filter(pts, (2.5, 2.5, 0)) * 0.6
    return img


def glow(img, x, y, color, radius, strength=1.0, spikes=True, core=None, spike_len=9.0):
    """Additively draw a star: a bright core, a soft halo and four faint diffraction spikes. x, y in pixels."""
    n = img.shape[0]
    yy, xx = np.mgrid[:n, :n]
    d = np.hypot(xx - x, yy - y)
    color = np.asarray(color, float)
    halo = strength * (np.exp(-(d / radius) ** 2) * 2.5 + 0.9 / (1 + (d / (radius * 1.5)) ** 2) * np.exp(-d / (radius * 18)))
    img += halo[..., None] * color[None, None]
    if core is not None:
        img += (np.exp(-(d / core) ** 2) * 3)[..., None] * np.array([1, 1, 1])[None, None]
    if spikes:
        for ang in (np.pi / 4, 3 * np.pi / 4):
            u = (xx - x) * np.cos(ang) + (yy - y) * np.sin(ang)
            w = -(xx - x) * np.sin(ang) + (yy - y) * np.cos(ang)
            sp = strength * 0.6 * np.exp(-(w / (radius * 0.08)) ** 2) * np.exp(-np.abs(u) / (radius * spike_len))
            img += sp[..., None] * color[None, None]
    return img


def splat(px, py, weight, sigma_px, n, nbins=14):
    """Sum of 2D Gaussians (one per particle, width sigma_px) on an n x n grid, by binning particles by width."""
    out = np.zeros((n, n))
    ok = (px >= -3 * sigma_px) & (px < n + 3 * sigma_px) & (py >= -3 * sigma_px) & (py < n + 3 * sigma_px)
    px, py, weight, sigma_px = px[ok], py[ok], weight[ok], sigma_px[ok]
    if not len(px):
        return out
    edges = np.geomspace(max(sigma_px.min(), 0.3), max(sigma_px.max(), 0.31) * 1.0001, nbins + 1)
    idx = np.clip(np.digitize(sigma_px, edges) - 1, 0, nbins - 1)
    for b in range(nbins):
        m = idx == b
        if not m.any():
            continue
        sg = np.sqrt(edges[b] * edges[b + 1])
        f = max(1, int(sg / 4))                                              # wide kernels: work on a coarser grid
        nc = -(-n // f)
        h, _, _ = np.histogram2d(py[m] / f, px[m] / f, bins=nc, range=[[0, nc], [0, nc]], weights=weight[m])
        h = ndimage.gaussian_filter(h, sg / f, mode="constant")
        if f > 1:
            h = ndimage.zoom(h, f, order=1)[:n, :n] / f ** 2
        out += h
    return out


@njit(cache=True)
def drift_all(x, v, mu, dt):
    """Kepler-drift every row of x, v (relative to a central mass with G M = mu) by dt; ballistic if mu == 0."""
    xo, vo = np.empty_like(x), np.empty_like(v)
    for i in range(x.shape[0]):
        if mu > 0:
            a, b = kepler_drift(x[i], v[i], mu, dt)
            xo[i], vo[i] = a, b
        else:
            xo[i], vo[i] = x[i] + v[i] * dt, v[i]
    return xo, vo


FRAMES = Path(__file__).parent / "frames"


def chunk_args():
    """'movie I N' on the command line -> (I, N): this process renders frames I, I+N, I+2N, ..."""
    a = sys.argv[sys.argv.index("movie") + 1:]
    return (int(a[0]), int(a[1])) if len(a) >= 2 else (0, 1)


def write_movie(name, fps=24, gif_width=480, gif_fps=12):
    """frames/<name>/f%05d.png -> out/<name>.mp4 (H.264) and out/<name>.gif (smaller, palette-optimised)."""
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    src = str(FRAMES / name / "f%05d.png")
    out = Path(__file__).parent / "out"
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", src, "-c:v", "libx264", "-preset", "slow",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{name}.mp4")], check=True)
    vf = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=sierra2_4a"
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", src, "-vf", vf, "-loop", "0",
                    str(out / f"{name}.gif")], check=True)


def asinh_stretch(x, soft, top=None):
    y = np.arcsinh(x / soft)
    top = top if top is not None else np.quantile(y, 0.9995)
    return np.clip(y / top, 0, None)


def palette(stops):
    """A function mapping [0, 1] to RGB through the given list of (position, (r, g, b)) stops."""
    pos = np.array([p for p, _ in stops]); cols = np.array([c for _, c in stops], float)
    return lambda t: np.stack([np.interp(np.clip(t, 0, 1), pos, cols[:, k]) for k in range(3)], -1)


NEBULA = palette([(0.0, (0.10, 0.20, 0.75)), (0.3, (0.45, 0.25, 0.85)), (0.55, (0.95, 0.35, 0.55)),
                  (0.78, (1.0, 0.62, 0.30)), (1.0, (1.0, 0.95, 0.85))])
FIRE = palette([(0.0, (0.35, 0.05, 0.10)), (0.35, (0.85, 0.25, 0.10)), (0.65, (1.0, 0.65, 0.25)), (1.0, (1.0, 0.98, 0.9))])


def tonemap(img, exposure=1.0, gamma=1 / 2.2):
    """Soft highlight compression (filmic-ish) and gamma to 8-bit."""
    x = img * exposure
    x = x / (1 + x * 0.35)
    return (np.clip(x, 0, 1) ** gamma * 255).astype(np.uint8)


def bloom(img, sigmas=(2, 8, 24), amount=0.35):
    """Add soft glow around bright regions."""
    out = img.copy()
    bright = np.clip(img - 0.6, 0, None)
    for s in sigmas:
        out += ndimage.gaussian_filter(bright, (s, s, 0)) * amount
    return out
