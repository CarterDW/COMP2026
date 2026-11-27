"""Defects step 10: global strings in 3D (complex phi^4 on the GPU), and the scaling parameter xi.

    python checks/kz_step10_strings.py       # torch on CUDA; resumable: runs saved to plots/kz_step10_data/

Field as step 9, now in 3D: two real components, V = (lambda/4)(|phi|^2 - v^2)^2, conformal time, a ~ eta (radiation),
phi'' + 2 (1/eta) phi' - lap phi = -lambda (|phi|^2 - v^2) phi.
alpha = 2 with beta = 0 (fixed comoving core): the PRS rule of step 6 (alpha = p_dim + 1 = 2 for strings, which is
also the physical value), and exactly the "fat string" system of Gorghetto, Hardy & Villadoro (JHEP 07 (2018) 151,
arXiv:1806.04677, Sec. 2: m_r ~ 1/a, "equivalent to a theory with a quartic coupling that decreases with time").
They find xi = c1 log + c0 with log = ln(m_r / H), c1 = 0.22 for fat strings (their eq. 13; 0.24 for the 2020
update, arXiv:2007.04990), scaling setting in after log ~ 4-4.5. Here m_r / H = m_r,c eta (radiation era, comoving
radial mass m_r,c = sqrt(2 lambda) v), so log = ln(m_r,c eta), and xi = l_c eta^2 / (4 V_c) in comoving units.
Units v = 1, lambda = 0.5 (m_r,c = 1 per grid spacing), dx = 1, dt = 0.2, float32 for the production run.
Checks:
- The torch kernel matches a numpy version on a 32^3 grid to float64 round-off.
- A straight static string (step 9's radial profile extruded along z, x-y boundary held) stays put (< 0.5 dx in
  100 time units) and its energy per length within R grows as pi v^2 ln R (slope over R = 8-60 within 3%).
- String length from plaquette windings: a planted ring of radius R (20, 40) in the x-y plane pierces
  N = (4/pi) 2 pi R plaquettes (the in-plane lattice factor, the mean of |cos| + |sin|) within 5%. For a network,
  isotropic on average, each unit length pierces 3/2 plaquettes, so l = (2/3) N_pierced. (Calibrated once, stated.)
Production: 512^3, Gaussian random start (rms 0.5 v, correlation 2 dx), eta = 1 ... 256 (half the box).
Signature: 3D renders of the network at three times with the horizon marked; xi against log with the published
slope for comparison.
Outputs: plots/kz_step10_strings.png, plots/kz_step10_log.txt
"""

import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.integrate import solve_bvp

from checks._runner import run

PLOTS = ROOT / "checks" / "plots"
DATA = PLOTS / "kz_step10_data"
DATA.mkdir(exist_ok=True)
DEV = "cuda"
V, LAM, DT = 1.0, 0.5, 0.2
MR = math.sqrt(2 * LAM) * V
RES = {}


def lap_t(f):
    out = -6 * f
    for d in (-1, -2, -3):
        out += torch.roll(f, 1, d) + torch.roll(f, -1, d)
    return out


def step_t(phi, pi, dt, damp):
    m2 = (phi * phi).sum(0, keepdim=True)
    pi.mul_(1 - damp).add_(dt * (lap_t(phi) - LAM * (m2 - V * V) * phi)).div_(1 + damp)
    phi.add_(dt * pi)


def step_np(phi, pi, dt, damp):
    lap = sum(np.roll(phi, s, a) for s in (1, -1) for a in (-1, -2, -3)) - 6 * phi
    m2 = (phi * phi).sum(0, keepdims=True)
    pi = ((1 - damp) * pi + dt * (lap - LAM * (m2 - V * V) * phi)) / (1 + damp)
    return phi + dt * pi, pi


def pierced(theta):
    """Plaquettes with nonzero winding of the angle field, in the three orientations: (n_xy, n_yz, n_zx) counts and
    the boolean maps. theta: (N, N, N) torch tensor, axes (z, y, x)."""
    w = lambda d: torch.remainder(d + math.pi, 2 * math.pi) - math.pi
    def loop(a1, a2):
        t0 = theta
        t1 = torch.roll(theta, -1, a1)
        t2 = torch.roll(t1, -1, a2)
        t3 = torch.roll(theta, -1, a2)
        return torch.round((w(t1 - t0) + w(t2 - t1) + w(t3 - t2) + w(t0 - t3)) / (2 * math.pi)) != 0
    maps = (loop(2, 1), loop(1, 0), loop(0, 2))           # xy, yz, zx plaquettes
    return [int(m.sum()) for m in maps], maps


def profile():
    r = np.linspace(1e-3, 60, 4000)
    lam = LAM * V * V
    sol = solve_bvp(lambda x, y: np.vstack([y[1], -y[1] / x + y[0] / x ** 2 + lam * (y[0] ** 2 - 1) * y[0]]),
                    lambda ya, yb: np.array([ya[0], yb[0] - 1]), r, np.vstack([np.tanh(r / 2), 1 / np.cosh(r / 2) ** 2 / 2]),
                    max_nodes=100000, tol=1e-6)
    return lambda x: np.interp(x, sol.x, sol.y[0], right=1.0)


def check_kernel():
    rng = np.random.default_rng(0)
    phi = rng.normal(0, 0.5, (2, 32, 32, 32)); pi = rng.normal(0, 0.1, (2, 32, 32, 32))
    a, b = phi.copy(), pi.copy()
    tp, tq = torch.tensor(phi, device=DEV), torch.tensor(pi, device=DEV)
    for k in range(30):
        damp = 2 * DT / (2 * (5 + k * DT))
        a, b = step_np(a, b, DT, damp)
        step_t(tp, tq, DT, damp)
    d = max(np.abs(tp.cpu().numpy() - a).max(), np.abs(tq.cpu().numpy() - b).max())
    return d < 1e-12, f"torch vs numpy, 30 damped steps on 32^3 in float64: max difference {d:.1e}"


def check_static_string():
    f = profile()
    N, Nz = 192, 8
    y, x = np.indices((N, N), dtype=float)
    c = N / 2 + 0.5
    r = np.hypot(x - c, y - c); th = np.arctan2(y - c, x - c)
    plane = np.stack([f(r) * np.cos(th), f(r) * np.sin(th)])
    phi0 = np.repeat(plane[:, None], Nz, 1)                          # (2, z, y, x)
    tp = torch.tensor(phi0, device=DEV); tq = torch.zeros_like(tp); fix = tp.clone()
    edge = torch.ones((N, N), dtype=torch.bool, device=DEV); edge[3:-3, 3:-3] = False
    for _ in range(int(100 / DT)):
        step_t(tp, tq, DT, 0.0)
        tp[:, :, edge] = fix[:, :, edge]; tq[:, :, edge] = 0
    ang = torch.atan2(tp[1], tp[0])
    _, maps = pierced(ang)
    xy = maps[0][Nz // 2].cpu().numpy()
    inner = np.zeros_like(xy); inner[8:-8, 8:-8] = xy[8:-8, 8:-8]
    (i, j), = np.argwhere(inner)
    drift = math.hypot(j + 0.5 - c, i + 0.5 - c)
    gx = np.roll(plane, -1, 2) - plane; gy = np.roll(plane, -1, 1) - plane
    e = 0.5 * (gx ** 2 + gy ** 2).sum(0) + LAM / 4 * ((plane ** 2).sum(0) - V * V) ** 2
    Rs = np.geomspace(8, 60, 10)
    E = np.array([e[r < R].sum() for R in Rs])
    slope = np.polyfit(np.log(Rs), E, 1)[0]
    ok = drift < 0.5 and abs(slope / math.pi - 1) < 0.03
    return ok, (f"string moved {drift:.2f} dx in 100 time units; energy per length dE/dlnR over R = 8-60: {slope:.4f} "
                f"vs pi v^2 ({100 * (slope / math.pi - 1):+.1f}%)")


def check_ring():
    f = profile()
    rows, ok = [], True
    for R in (20, 40):
        N = int(3 * R + 40) // 2 * 2
        z, y, x = np.indices((N, N, N), dtype=np.float64)
        c = N / 2 + 0.25
        rho = np.hypot(x - c, y - c)
        dz = z - c
        d = np.hypot(rho - R, dz)
        psi = np.arctan2(dz, rho - R)
        ang = torch.tensor(psi, device=DEV)
        counts, maps = pierced(ang)
        b = 6                                                   # the box surface carries the field's mismatch
        n_in = sum(int(m[b:-b, b:-b, b:-b].sum()) for m in maps)
        ratio = n_in / (2 * math.pi * R) / (4 / math.pi)
        ok &= abs(ratio - 1) < 0.05
        rows.append(f"R = {R}: {n_in} pierced plaquettes = {ratio:.3f} x (4/pi) 2 pi R")
        del ang, maps
    return ok, "; ".join(rows) + ". Network length l = (2/3) x pierced count (isotropic average)."


def network(N=512, eta_end=256.0, seed=0):
    name = DATA / f"net_N{N}.npz"
    if name.exists():
        return dict(np.load(name))
    torch.set_default_dtype(torch.float32)
    t0 = time.time()
    g = torch.Generator(device=DEV).manual_seed(seed)
    k = 2 * math.pi * torch.fft.fftfreq(N, device=DEV)
    filt = torch.exp(-(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2) * 4 / 4)
    phi = torch.empty((2, N, N, N), device=DEV)
    for a in range(2):
        phi[a] = torch.fft.ifftn(torch.fft.fftn(torch.randn((N, N, N), device=DEV, generator=g)) * filt).real
    phi *= 0.5 * V / phi.std()
    pi = torch.zeros_like(phi)
    eta = 1.0
    stops = np.unique(np.concatenate([np.geomspace(4, eta_end, 40), [64, 128, 256]]))
    out_eta, out_n, frames = [], [], {}
    for st in stops:
        while eta < st - 1e-6:
            step_t(phi, pi, DT, 2 * DT / (2 * (eta + DT / 2)))
            eta += DT
        ang = torch.atan2(phi[1], phi[0])
        counts, maps = pierced(ang)
        out_eta.append(eta); out_n.append(sum(counts))
        for f_ in (64, 128, 256):
            if abs(eta - f_) < DT:
                pts = [torch.nonzero(m).cpu().numpy().astype(np.int16) for m in maps]     # the whole box
                frames[f"pts_{f_}"] = np.concatenate(pts)
        del ang, maps
    res = dict(eta=np.array(out_eta), n=np.array(out_n), N=N, **frames)
    np.savez_compressed(name, **res)
    print(f"    {N}^3 to eta = {eta_end}: {time.time() - t0:.0f} s; pierced plaquettes at the end {out_n[-1]}", flush=True)
    del phi, pi
    torch.cuda.empty_cache()
    torch.set_default_dtype(torch.float64)
    return res


def check_network():
    r = network()
    RES["net"] = r
    N = int(r["N"])
    l = (2 / 3) * r["n"]
    xi = l * r["eta"] ** 2 / (4 * N ** 3)
    lg = np.log(MR * r["eta"])
    RES["xi"] = (lg, xi)
    m = lg >= 4.0
    c1, c0 = np.polyfit(lg[m], xi[m], 1)
    RES["fit"] = (c1, c0)
    return True, (f"xi from {xi[lg >= 3].min():.2f} to {xi[-1]:.2f} over log = 3-{lg[-1]:.2f}; fit over log >= 4: "
                  f"xi = {c1:.2f} log + {c0:.2f} (Gorghetto et al., fat strings: slope 0.22; 0.24 in the 2020 update)")


def figure():
    r = RES["net"]
    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.25)
    for j, f_ in enumerate((64, 128, 256)):
        a = fig.add_subplot(gs[0, j], projection="3d")
        p = r[f"pts_{f_}"].astype(float)
        if len(p) > 60000:
            p = p[np.random.default_rng(0).choice(len(p), 60000, replace=False)]
        a.scatter(p[:, 2], p[:, 1], p[:, 0], s=0.3, c=p[:, 0], cmap="plasma", alpha=0.6, linewidths=0)
        u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
        a.plot_wireframe(256 + f_ * np.cos(u) * np.sin(v), 256 + f_ * np.sin(u) * np.sin(v), 256 + f_ * np.cos(v),
                         color="0.35", lw=0.3, alpha=0.5)
        a.set(xlim=(0, 512), ylim=(0, 512), zlim=(0, 512), xticks=[], yticks=[], zticks=[],
              title=f"η = {f_}: the strings in the 512³ box\n(sphere: the horizon, radius η)")
    a = fig.add_subplot(gs[1, :2])
    lg, xi = RES["xi"]
    c1, c0 = RES["fit"]
    a.plot(lg, xi, "o-", color="C3", ms=4, label="this run: 512³, radiation era, fixed comoving core")
    xx = np.linspace(4, lg.max(), 10)
    a.plot(xx, c1 * xx + c0, "k-", lw=1, label=f"fit, log ≥ 4: slope {c1:.2f}")
    a.plot(xx, 0.22 * (xx - xx[0]) + (c1 * xx[0] + c0), "k--", lw=1, label="slope 0.22 (Gorghetto, Hardy & Villadoro 2018)")
    a.axvspan(lg.min(), 4, color="0.93", zorder=0)
    a.set(xlabel="log = ln(m_r / H)", ylabel="ξ: string length per Hubble volume",
          title="Global strings: under one per Hubble volume, slowly climbing with the log")
    a.legend(fontsize=8)
    a2 = fig.add_subplot(gs[1, 2])
    a2.loglog(r["eta"], (2 / 3) * r["n"] / float(r["N"]) ** 3, "o-", ms=3, color="C0")
    ee = np.array([20, 256.0])
    a2.loglog(ee, (2 / 3) * r["n"][np.argmin(np.abs(r["eta"] - 20))] / float(r["N"]) ** 3 * (ee / 20) ** -2, "k--", lw=1,
              label="∝ η⁻² (exact scaling)")
    a2.set(xlabel="conformal time η", ylabel="string length per volume (comoving)", title="String density")
    a2.legend(fontsize=8)
    fig.savefig(PLOTS / "kz_step10_strings.png", dpi=105, bbox_inches="tight")


if __name__ == "__main__":
    import contextlib
    import io
    buf = io.StringIO()
    torch.set_default_dtype(torch.float64)

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s); sys.__stdout__.flush()
            return buf.write(s)

    with contextlib.redirect_stdout(Tee()):
        run("Defects step 10: global strings in 3D", [check_kernel, check_static_string, check_ring, check_network])
    figure()
    (PLOTS / "kz_step10_log.txt").write_text(buf.getvalue())
