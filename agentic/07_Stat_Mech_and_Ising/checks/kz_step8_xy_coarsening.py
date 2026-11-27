"""Defects step 8: XY coarsening after an instant quench, and vortex-pair annihilation.

    NUMBA_NUM_THREADS=4 python checks/kz_step8_xy_coarsening.py     # resumable: runs saved to plots/kz_step8_data/

Engine: the phase-0 XY Metropolis (lattice.xy_sweep), step size tuned at T = 0.3 on a copy (lattice.tune_delta) and
then frozen, as in phase 0's quench movie. Quench: random angles (T = infinity) to T = 0.3, L = 256, 16 replicas,
measured to t = 10^4 sweeps on a log time axis. Theory (Yurke et al. 1993; Bray 1994): l ~ (t / ln t)^(1/2) and
n_v ~ ln(t / t0) / t, because the pair attraction is logarithmic and the drag carries a ln R.
Checks:
- Mechanism: one vortex-antivortex pair at separation R0 = 10, 20, 40, 80 annihilates in t_ann ~ R0^2 ln(R0 / a).
  Two oppositely oriented pairs are planted far apart (zero total dipole moment, so no spurious vortices on the
  periodic seam; see kt_step2_vortices.planted), L = 6 R0, 8 replicas (4 at R0 = 80): 16 (8) annihilation times. The log form
  must beat a pure R0^2 fit (lower chi^2 with one more parameter, and chi^2/dof < 3).
- n_v(t) follows A ln(t / t0) / t for t >= 100 better than a pure A / t (which leaves a systematic residual).
- The structure factor of the spin field, S(k) = |FFT e^{i theta}|^2 / N, collapses as S / l^2 against k l for
  t = 100 - 3000 (rms of log S on a common k l grid < 0.15), l = 2 pi / <k>_S.
- Total vortex charge is zero in every frame of every replica.
Signature: the coarsening movie (hue = angle, vortices as dots, log time) and n_v(t) with both fits.
Outputs: plots/kz_step8_xy.png, plots/kz_step8_movie.{mp4,gif}, plots/kz_step8_log.txt
"""

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checks"))

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import curve_fit

import lattice
from checks._runner import run
from kt_step2_vortices import planted

PLOTS = ROOT / "checks" / "plots"
DATA = PLOTS / "kz_step8_data"
DATA.mkdir(exist_ok=True)
T = 0.3
RES = {}


def delta_at(T_, L=64):
    th = np.random.default_rng(1).uniform(0, 2 * np.pi, (4, L, L))
    return float(lattice.tune_delta(th, np.full(4, 1 / T_)).mean())


DELTA = None


def radial_S(th):
    R, L, _ = th.shape
    S = (np.abs(np.fft.fft2(np.exp(1j * th))) ** 2).mean(0) / (L * L)
    k = np.fft.fftfreq(L) * 2 * np.pi
    n = np.rint(np.hypot(k[:, None], k[None, :]) / (2 * np.pi / L)).astype(int).ravel()
    m = n <= L // 2
    Sr = np.bincount(n[m], S.ravel()[m], L // 2 + 1) / np.maximum(np.bincount(n[m], None, L // 2 + 1), 1)
    return np.arange(L // 2 + 1) * 2 * np.pi / L, Sr


def ell(kr, Sr):
    m = kr > 0
    return 2 * np.pi * Sr[m].sum() / (kr[m] * Sr[m]).sum()


# ---- pair annihilation ---------------------------------------------------------------------------------------
def pairs(R0, R=None):
    name = DATA / f"pairs_R{R0}.npz"
    if name.exists():
        return dict(np.load(name))
    R = R or (8 if R0 < 80 else 4)                       # R0 = 80 takes ~3e4 sweeps on 480^2: 4 replicas, 8 pairs
    L = 6 * R0
    c = L // 2
    ya, yb = L // 4, 3 * L // 4
    charges = [(ya, c - R0 // 2, 1), (ya, c + R0 // 2, -1), (yb, c - R0 // 2, -1), (yb, c + R0 // 2, 1)]
    th = np.repeat(planted(L, charges), R, 0)
    lattice.seed(R0)
    beta, delta = np.full(R, 1 / T), np.full(R, DELTA)
    t_ann = np.full((R, 2), np.nan)
    t, t0 = 0, time.time()
    every = max(1, R0 ** 2 // 400)
    while np.isnan(t_ann).any() and t < 2000 * R0:
        for _ in range(every):
            lattice.xy_sweep(th, beta, delta)
        t += every
        q = lattice.vortices(th)
        for h, rows in enumerate((slice(0, L // 2), slice(L // 2, L))):
            gone = (np.abs(q[:, rows]).sum(axis=(1, 2)) == 0) & np.isnan(t_ann[:, h])
            t_ann[gone, h] = t
    res = dict(t_ann=t_ann, R0=R0, L=L)
    np.savez(name, **res)
    print(f"    R0 = {R0}, L = {L}: t_ann = {np.nanmean(t_ann):.0f} +/- {np.nanstd(t_ann):.0f} sweeps "
          f"({np.isnan(t_ann).sum()} not annihilated), {time.time() - t0:.0f} s", flush=True)
    return res


def check_pairs():
    rows, d = [], []
    for R0 in (10, 20, 40, 80):
        p = pairs(R0)
        ta = p["t_ann"][np.isfinite(p["t_ann"])]
        d.append((R0, ta.mean(), ta.std(ddof=1) / np.sqrt(len(ta)), len(ta)))
        rows.append(f"R0 = {R0}: {ta.mean():.0f} +/- {d[-1][2]:.0f} ({len(ta)} pairs)")
    d = np.array(d)
    R0, y, e = d[:, 0], d[:, 1], d[:, 2]
    f_log = lambda r, a, lna: a * r ** 2 * np.log(r / np.exp(lna))
    (a, lna), _ = curve_fit(f_log, R0, y, p0=(0.5, 0.0), sigma=e)
    chi_log = (((y - f_log(R0, a, lna)) / e) ** 2).sum() / (len(y) - 2)
    a2 = np.sum(y * R0 ** 2 / e ** 2) / np.sum(R0 ** 4 / e ** 2)
    chi_sq = (((y - a2 * R0 ** 2) / e) ** 2).sum() / (len(y) - 1)
    b = np.polyfit(np.log(R0), np.log(y), 1)[0]
    RES["pairs"] = dict(R0=R0, y=y, e=e, a=a, lna=lna, a2=a2, chi_log=chi_log, chi_sq=chi_sq, b=b)
    ok = chi_log < chi_sq and chi_log < 3
    return ok, ("; ".join(rows) + f"; R0^2 ln(R0/a): a = {np.exp(lna):.2f}, chi^2/dof = {chi_log:.1f}; pure R0^2: "
                f"chi^2/dof = {chi_sq:.1f}; free power law: R0^{b:.2f}")


# ---- coarsening ----------------------------------------------------------------------------------------------
def coarsen(L=256, R=16, t_max=10000):
    name = DATA / "coarsen_L256.npz"
    if name.exists():
        return dict(np.load(name))
    lattice.seed(8)
    th = np.random.default_rng(8).uniform(0, 2 * np.pi, (R, L, L))
    beta, delta = np.full(R, 1 / T), np.full(R, DELTA)
    stops = np.unique(np.round(np.logspace(0, np.log10(t_max), 60)).astype(int))
    out = {"t": [], "nv": [], "charge": [], "ell": [], "Sr": []}
    frames = []
    t, t0 = 0, time.time()
    for st in stops:
        while t < st:
            lattice.xy_sweep(th, beta, delta)
            t += 1
        q = lattice.vortices(th)
        kr, Sr = radial_S(th)
        out["t"].append(t); out["nv"].append((q != 0).mean(axis=(1, 2))); out["charge"].append(q.sum(axis=(1, 2)))
        out["ell"].append(ell(kr, Sr)); out["Sr"].append(Sr)
        frames.append(th[0].astype(np.float32))
    res = {k: np.array(v) for k, v in out.items()}
    res.update(kr=kr, frames=np.array(frames), L=L)
    np.savez_compressed(name, **res)
    print(f"    coarsening L = {L}, {R} replicas, to {t_max} sweeps: {time.time() - t0:.0f} s", flush=True)
    return res


def check_charge():
    c = coarsen()
    RES["c"] = c
    worst = int(np.abs(c["charge"]).max())
    return worst == 0, f"max |total vortex charge| over {c['charge'].size} frames x replicas: {worst}"


def check_density():
    c = RES["c"]
    t, nv = c["t"].astype(float), c["nv"]
    y, e = nv.mean(1), nv.std(1, ddof=1) / np.sqrt(nv.shape[1])
    m = t >= 100
    f_log = lambda t_, A, lt0: A * np.log(t_ / np.exp(lt0)) / t_
    (A, lt0), _ = curve_fit(f_log, t[m], y[m], p0=(0.2, 1.0), sigma=e[m])
    chi_log = (((y[m] - f_log(t[m], A, lt0)) / e[m]) ** 2).sum() / (m.sum() - 2)
    A1 = np.sum(y[m] / t[m] / e[m] ** 2) / np.sum(1 / t[m] ** 2 / e[m] ** 2)
    r1 = (y[m] - A1 / t[m]) / e[m]
    chi_1 = (r1 ** 2).sum() / (m.sum() - 1)
    k = np.polyfit(np.log(t[m]), np.log(y[m]), 1)[0]
    RES["dens"] = dict(t=t, y=y, e=e, A=A, lt0=lt0, A1=A1, chi_log=chi_log, chi_1=chi_1, m=m, k=k)
    trend = np.corrcoef(np.log(t[m]), r1)[0, 1]
    ok = chi_log < chi_1
    return ok, (f"t >= 100: A ln(t/t0)/t gives chi^2/dof = {chi_log:.1f} (t0 = {np.exp(lt0):.1f}); A/t gives {chi_1:.1f}, "
                f"its residuals trend with log t (correlation {trend:+.2f}); a free power law gives t^{k:.3f}")


def check_scaling():
    c = RES["c"]
    kr = c["kr"]
    m = (c["t"] >= 100) & (c["t"] <= 3000)
    grid = np.geomspace(0.5, 5, 20)
    Y = np.array([np.interp(grid, kr[1:] * l, S[1:] / l ** 2) for S, l in zip(c["Sr"][m], c["ell"][m])])
    spread = np.sqrt(np.mean(np.var(np.log(Y), 0)))
    lt = np.log(c["t"][m]); ll = np.log(c["ell"][m])
    n = np.polyfit(lt, ll, 1)[0]
    n_log = np.polyfit(np.log(c["t"][m] / np.log(c["t"][m])), ll, 1)[0]
    RES["spread"] = spread
    return spread < 0.15, (f"S/l^2 vs k l, t = 100-3000: rms spread {spread:.3f}; l ~ t^{n:.3f} (pure power law), "
                           f"l ~ (t/ln t)^{n_log:.3f} (prediction 1/2)")


def figure_and_movie():
    c, D, P = RES["c"], RES["dens"], RES["pairs"]
    L = int(c["L"])
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(2, 4, hspace=0.3, wspace=0.28)
    times = c["t"]
    for j, target in enumerate((10, 100, 1000, 10000)):
        k = int(np.argmin(np.abs(times - target)))
        a = fig.add_subplot(gs[0, j])
        th = c["frames"][k]
        a.imshow(th % (2 * np.pi), cmap="twilight", origin="lower", vmin=0, vmax=2 * np.pi, interpolation="nearest")
        q = lattice.vortices(th[None].astype(float))[0]
        for sgn, col in ((1, "white"), (-1, "black")):
            i, kk = np.nonzero(q == sgn)
            a.scatter(kk + 0.5, i + 0.5, s=6, c=col, edgecolors="0.4", linewidths=0.3)
        a.set(xticks=[], yticks=[], title=f"t = {times[k]}: {int((q != 0).sum())} vortices")
    a = fig.add_subplot(gs[1, :2])
    a.errorbar(D["t"], D["y"], D["e"], fmt="o", ms=3, color="k", label="vortex density (16 replicas)")
    tt = D["t"][D["m"]]
    a.plot(tt, D["A"] * np.log(tt / np.exp(D["lt0"])) / tt, "-", color="C3", label=f"A ln(t/t₀)/t, χ²/dof = {D['chi_log']:.1f}")
    a.plot(tt, D["A1"] / tt, "--", color="C0", label=f"A/t, χ²/dof = {D['chi_1']:.1f}")
    a.set(xscale="log", yscale="log", xlabel="sweeps after the quench to T = 0.3", ylabel="vortices per plaquette",
          title="Vortices annihilate in pairs")
    a.legend(fontsize=8)
    a = fig.add_subplot(gs[1, 2:])
    a.errorbar(P["R0"], P["y"], P["e"], fmt="o", color="k", ms=6, label="annihilation time of a planted pair")
    rr = np.geomspace(8, 100, 100)
    a.plot(rr, P["a"] * rr ** 2 * np.log(rr / np.exp(P["lna"])), "-", color="C3",
           label=f"R₀² ln(R₀/a), χ²/dof = {P['chi_log']:.1f}")
    a.plot(rr, P["a2"] * rr ** 2, "--", color="C0", label=f"R₀², χ²/dof = {P['chi_sq']:.1f}")
    a.set(xscale="log", yscale="log", xlabel="initial separation R₀", ylabel="sweeps to annihilate",
          title="The mechanism: one pair")
    a.legend(fontsize=8)
    fig.savefig(PLOTS / "kz_step8_xy.png", dpi=105, bbox_inches="tight")
    plt.close(fig)
    # movie
    cmap = plt.get_cmap("twilight")
    w = imageio_ffmpeg.write_frames(str(PLOTS / "kz_step8_movie.mp4"), (2 * L, 2 * L), fps=10,
                                    output_params=["-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    w.send(None)
    gif = []
    for k, th in enumerate(c["frames"]):
        rgb = (cmap((th % (2 * np.pi)) / (2 * np.pi))[..., :3] * 255).astype(np.uint8)
        q = lattice.vortices(th[None].astype(float))[0]
        rgb[q == 1] = 255
        rgb[q == -1] = 0
        img = rgb[::-1]
        big = img.repeat(2, 0).repeat(2, 1)
        for _ in range(3 if k in (0, len(c["frames"]) - 1) else 1):
            w.send(np.ascontiguousarray(big))
        gif.append(Image.fromarray(img))
    for _ in range(12):
        w.send(np.ascontiguousarray(big))
    w.close()
    gif[0].save(PLOTS / "kz_step8_movie.gif", save_all=True, append_images=gif[1:] + [gif[-1]] * 12, duration=100, loop=0)


if __name__ == "__main__":
    import contextlib
    import io
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s); sys.__stdout__.flush()
            return buf.write(s)

    DELTA = delta_at(T)
    with contextlib.redirect_stdout(Tee()):
        print(f"step size tuned at T = {T}: delta = {DELTA:.3f} rad (then frozen)")
        run("Defects step 8: XY coarsening and vortex-pair annihilation",
            [check_pairs, check_charge, check_density, check_scaling])
    figure_and_movie()
    (PLOTS / "kz_step8_log.txt").write_text(buf.getvalue())
