"""Defects step 1, the first-hour milestone: an Ising quench movie with the domain walls drawn.

    NUMBA_NUM_THREADS=4 python checks/kz_quench_movie.py

Random spins (T = infinity) are dropped to T = 0.5 T_c at t = 0 and evolve under the step-1
checkerboard engine (Glauber acceptance; lattice.ising_sweep says why not Metropolis), L = 512, for 2000 sweeps. Frames are log-spaced in time.
Colours (the convention for every Ising snapshot in this project): up gold, down blue, walls
(unsatisfied bonds) black.

The wall density is the fraction of unsatisfied bonds minus its equilibrium value at 0.5 T_c
(Onsager). Walls are curvature-driven under non-conserved dynamics, so the domain size grows as
t^(1/2) (Allen-Cahn) and the wall density falls as t^(-1/2); step 4 measures this properly.
Outputs: plots/kz_quench.mp4 (2x upsampled, 1024 px), plots/kz_quench.gif (512 px),
plots/kz_quench.png (four frames + wall density vs t, mean of 4 replicas), plots/kz_quench_log.txt
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

import lattice

PLOTS = ROOT / "checks" / "plots"
L, R, F, T_MAX = 512, 4, 0.5, 2000
UP, DOWN, WALL = np.array([232, 176, 74], np.uint8), np.array([59, 111, 182], np.uint8), np.zeros(3, np.uint8)


def render(s, scale):
    """RGB image of one replica: scale = 2 draws walls between sites, scale = 1 marks the site left/below a wall."""
    wx, wy = lattice.ising_walls(s[None])
    wx, wy = wx[0], wy[0]
    img = np.where((s > 0)[..., None], UP, DOWN)
    if scale == 1:
        img[wx | wy] = WALL
        return img
    img = img.repeat(2, 0).repeat(2, 1)
    img[1::2, 1::2][wx] = WALL                      # x-bond (i, j)-(i, j+1): right column of the cell
    img[0::2, 1::2][wx] = WALL
    img[1::2, 0::2][wy] = WALL                      # y-bond (i, j)-(i+1, j): bottom row of the cell
    img[1::2, 1::2][wy] = WALL
    return img


def labelled(img, text):
    im = Image.fromarray(img[::-1])                 # row 0 at the bottom, as in the stills
    d = ImageDraw.Draw(im)
    w = 11 * len(text) * img.shape[0] // 1024 + 10
    d.rectangle([0, 0, w, 22 * img.shape[0] // 1024 + 8], fill=(255, 255, 255))
    d.text((5, 3), text, fill=(0, 0, 0), font_size=20 * img.shape[0] // 1024 + 2)
    return im


def main():
    T = F * lattice.T_C
    rho_eq = (1 + lattice.onsager_u(T) / 2) / 2
    lattice.seed(5)
    s = np.where(np.random.default_rng(5).random((R, L, L)) < 0.5, 1, -1).astype(np.int8)
    beta = np.full(R, 1 / T)
    stops = np.unique(np.round(np.logspace(0, np.log10(T_MAX), 70)).astype(int))

    def rho(s):
        wx, wy = lattice.ising_walls(s)
        return (wx.mean(axis=(1, 2)) + wy.mean(axis=(1, 2))) / 2

    times, dens, frames = [0], [rho(s)], [s[0].copy()]
    t = 0
    for stop in stops:
        while t < stop:
            lattice.ising_sweep(s, beta)
            t += 1
        times.append(t)
        dens.append(rho(s))
        frames.append(s[0].copy())
    times, dens = np.array(times), np.array(dens)
    excess = dens.mean(1) - rho_eq

    # movie: MP4 at 1024 px, GIF at 512 px
    w = imageio_ffmpeg.write_frames(str(PLOTS / "kz_quench.mp4"), (2 * L, 2 * L), fps=10, quality=None,
                                    output_params=["-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    w.send(None)
    gif = []
    for t, f in zip(times, frames):
        text = f"t = {t} sweeps after a quench to 0.5 T_c"
        for _ in range(3 if t in (0, times[-1]) else 1):
            w.send(np.ascontiguousarray(labelled(render(f, 2), text)))
        gif.append(labelled(render(f, 1), text))
    for _ in range(15):
        w.send(np.ascontiguousarray(labelled(render(frames[-1], 2), text)))
    w.close()
    gif[0].save(PLOTS / "kz_quench.gif", save_all=True, append_images=gif[1:] + [gif[-1]] * 15, duration=100, loop=0)

    # stills + wall density
    fig = plt.figure(figsize=(17, 4.3))
    g = fig.add_gridspec(1, 5, wspace=0.12, width_ratios=[1, 1, 1, 1, 1.25])
    for n, target in enumerate((1, 20, 200, T_MAX)):
        k = int(np.argmin(np.abs(times - target)))
        a = fig.add_subplot(g[0, n])
        a.imshow(render(frames[k], 2)[:512, :512], origin="lower", interpolation="nearest")
        a.set(xticks=[], yticks=[], title=f"t = {times[k]} sweeps\n{100 * dens[k, 0]:.1f}% of bonds are wall")
    a = fig.add_subplot(g[0, 4])
    ok = (times > 0) & (excess > 0)
    a.loglog(times[ok], excess[ok], "o-", ms=3, label=f"excess wall density, mean of {R} replicas")
    tt = times[(times >= 20)].astype(float)
    k0 = int(np.argmin(np.abs(times - 20)))
    a.loglog(tt, excess[k0] * (tt / 20) ** -0.5, "k--", label=r"$\propto t^{-1/2}$ (Allen-Cahn)")
    a.set(xlabel="sweeps since the quench", ylabel="unsatisfied bonds minus equilibrium", title="walls shrink")
    a.yaxis.set_label_position("right")
    a.yaxis.tick_right()
    a.legend(fontsize=8)
    fig.suptitle(f"Ising quench, L = {L}, from random spins to T = 0.5 T_c: up gold, down blue, walls black "
                 f"(each still is a 256 x 256 corner)", fontsize=11)
    fig.savefig(PLOTS / "kz_quench.png", dpi=110, bbox_inches="tight")

    late = times >= 50
    slope = np.polyfit(np.log(times[late]), np.log(excess[late]), 1)[0]
    msg = (f"L = {L}, T = {F} T_c, {T_MAX} sweeps, {R} replicas; equilibrium wall density {rho_eq:.2e}\n"
           + "t, excess wall density: " + ", ".join(f"{a}: {b:.3e}" for a, b in zip(times[::7], excess[::7]))
           + f"\nlog-log slope of the excess wall density for t >= 50: {slope:.3f} (Allen-Cahn: -0.5; step 4 measures it)")
    print(msg)
    (PLOTS / "kz_quench_log.txt").write_text(msg + "\n")


if __name__ == "__main__":
    main()
