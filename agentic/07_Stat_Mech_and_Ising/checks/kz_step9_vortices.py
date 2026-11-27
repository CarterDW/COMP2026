"""Defects step 9: relativistic global vortices in 2D (complex phi^4), flat and expanding, on the GPU.

    python checks/kz_step9_vortices.py        # torch on CUDA; resumable: runs saved to plots/kz_step9_data/

Field: two real components phi_a, L = 1/2 sum (d phi_a)^2 - V, V = (lambda/4)(|phi|^2 - v^2)^2, so a global vortex
phi = v f(r) e^{i theta} has energy pi v^2 ln(R / delta) within R. Equation (conformal time eta, a ~ eta^p):
phi_a'' + alpha (p / eta) phi_a' - lap phi_a = -lambda (|phi|^2 - v^2) phi_a   (beta = 0: fixed comoving core).
alpha: the PRS rule of step 6 keeps a defect's momentum law, d(gamma u)/dt = -(p_dim + 1) H gamma u for a
p_dim-dimensional defect: walls in 3D 3 (Oliveira et al. 2005), walls in 2D 2 (step 6), point vortices in 2D 1,
which is also the physical value (N - 1 = 1). Units v = 1, lambda = 0.25 (core delta = 1/sqrt(lambda) v = 2 dx),
dx = 1, dt = 0.2, leapfrog with the damping term centred, as step 6.
Checks:
- The torch kernel matches a numpy version of the same step on a 32^2 grid to float64 round-off.
- Static vortex: f(r) from the radial equation f'' + f'/r - f/r^2 = lambda v^2 (f^2 - 1) f (scipy solve_bvp),
  placed on a 512^2 grid with the boundary held at the initial field, stays put (centre moves < 0.5 dx in
  200 time units), and its energy within R grows as pi v^2 ln R: slope dE/dlnR over R = 10-100 within 3% of pi.
- Flat space: total energy conserved to second order (halving dt cuts the drift by 3-5x).
- Vortices are counted with the same plaquette-winding code as XY (lattice.vortices on arg phi).
Production: Gaussian random start (rms 0.5 v, correlation 4 dx), 4096^2, eta = 1..2048 (half the box), flat
(alpha = 0) and radiation (p = 1, alpha = 1); vortices per horizon area n_v eta^2 against eta.
Signature: vortices per horizon area vs eta, next to the XY Metropolis vortex density of step 8.
Outputs: plots/kz_step9_vortices.png, plots/kz_step9_log.txt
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

import lattice
from checks._runner import run

PLOTS = ROOT / "checks" / "plots"
DATA = PLOTS / "kz_step9_data"
DATA.mkdir(exist_ok=True)
DEV = "cuda"
V, LAM, DT = 1.0, 0.25, 0.2
RES = {}


def lap_t(f):
    return torch.roll(f, 1, -1) + torch.roll(f, -1, -1) + torch.roll(f, 1, -2) + torch.roll(f, -1, -2) - 4 * f


def step_t(phi, pi, dt, damp):
    """phi, pi: (2, N, N). pi_{n+1/2} = [(1 - damp) pi + dt (lap phi - lambda (|phi|^2 - v^2) phi)] / (1 + damp)."""
    m2 = (phi * phi).sum(0, keepdim=True)
    pi.mul_(1 - damp).add_(dt * (lap_t(phi) - LAM * (m2 - V * V) * phi)).div_(1 + damp)
    phi.add_(dt * pi)


def step_np(phi, pi, dt, damp):
    lap = sum(np.roll(phi, s, a) for s in (1, -1) for a in (-1, -2)) - 4 * phi
    m2 = (phi * phi).sum(0, keepdims=True)
    pi = ((1 - damp) * pi + dt * (lap - LAM * (m2 - V * V) * phi)) / (1 + damp)
    return phi + dt * pi, pi


def energy_t(phi, pi_mid):
    g = sum(((torch.roll(phi, -1, a) - phi) ** 2).sum(0) for a in (-1, -2))
    return float((0.5 * (pi_mid ** 2).sum(0) + 0.5 * g + LAM / 4 * ((phi * phi).sum(0) - V * V) ** 2).sum())


def check_kernel():
    rng = np.random.default_rng(0)
    phi = rng.normal(0, 0.5, (2, 32, 32)); pi = rng.normal(0, 0.1, (2, 32, 32))
    a, b = phi.copy(), pi.copy()
    tp, tq = torch.tensor(phi, device=DEV), torch.tensor(pi, device=DEV)
    for k in range(50):
        damp = 0.3 * DT / (2 * (5 + k * DT))
        a, b = step_np(a, b, DT, damp)
        step_t(tp, tq, DT, damp)
    d = max(np.abs(tp.cpu().numpy() - a).max(), np.abs(tq.cpu().numpy() - b).max())
    return d < 1e-12, f"torch vs numpy, 50 damped steps on 32^2 in float64: max difference {d:.1e}"


def profile():
    r = np.linspace(1e-3, 60, 4000)
    lam = LAM * V * V
    sol = solve_bvp(lambda x, y: np.vstack([y[1], -y[1] / x + y[0] / x ** 2 + lam * (y[0] ** 2 - 1) * y[0]]),
                    lambda ya, yb: np.array([ya[0], yb[0] - 1]), r, np.vstack([np.tanh(r / 2), 1 / np.cosh(r / 2) ** 2 / 2]),
                    max_nodes=100000, tol=1e-6)
    return lambda x: np.interp(x, sol.x, sol.y[0], right=1.0)


def check_static():
    f = profile()
    N = 512
    y, x = np.indices((N, N), dtype=float)
    cx = cy = N / 2 + 0.5                                 # centre on a plaquette
    r = np.hypot(x - cx, y - cy); th = np.arctan2(y - cy, x - cx)
    phi0 = np.stack([V * f(r) * np.cos(th), V * f(r) * np.sin(th)])
    tp = torch.tensor(phi0, device=DEV); tq = torch.zeros_like(tp)
    edge = torch.ones((N, N), dtype=torch.bool, device=DEV); edge[3:-3, 3:-3] = False
    fix = tp.clone()
    for _ in range(int(200 / DT)):
        step_t(tp, tq, DT, 0.0)
        tp[:, edge] = fix[:, edge]; tq[:, edge] = 0
    ph = tp.cpu().numpy()
    q = lattice.vortices(np.arctan2(ph[1], ph[0])[None])[0]
    inner = np.zeros_like(q); inner[8:-8, 8:-8] = q[8:-8, 8:-8]   # the periodic seam carries the field's mismatch
    cand = np.argwhere(inner == 1)
    assert len(cand) == 1 and (inner == -1).sum() == 0, f"interior vortices: {len(cand)} +1, {(inner == -1).sum()} -1"
    (i, j), = cand
    drift = math.hypot(j + 0.5 - cx, i + 0.5 - cy)            # plaquette (i, j) is centred at (j + 1/2, i + 1/2)
    # energy within R for the initial (static) field
    gx = np.roll(phi0, -1, 2) - phi0; gy = np.roll(phi0, -1, 1) - phi0
    e = 0.5 * (gx ** 2 + gy ** 2).sum(0) + LAM / 4 * ((phi0 ** 2).sum(0) - V * V) ** 2
    Rs = np.geomspace(10, 100, 12)
    E = np.array([e[r < R].sum() for R in Rs])
    slope = np.polyfit(np.log(Rs), E, 1)[0]
    RES["static"] = (Rs, E, slope)
    ok = drift < 0.5 and abs(slope / (math.pi * V * V) - 1) < 0.03
    return ok, (f"vortex moved {drift:.2f} dx in 200 time units (boundary held); dE/dlnR over R = 10-100: {slope:.4f} "
                f"vs pi v^2 = {math.pi:.4f} ({100 * (slope / math.pi - 1):+.1f}%)")


def check_flat_energy():
    """Energy sampled at the same physical times (every 2 time units) for both dt, from a correlated start like the
    production runs. (A first version sampled every 10 steps, i.e. at different times for each dt, and from white
    noise, and read a ratio of 7.2; at common times the ratios are 3.4-3.8 for white noise and 3.9-4.0 here.)"""
    drifts = []
    for dt in (0.2, 0.1):
        g = torch.Generator(device="cpu").manual_seed(1)
        phi = (0.5 * torch.randn((2, 256, 256), generator=g, dtype=torch.float64)).to(DEV)
        k_ = 2 * math.pi * torch.fft.fftfreq(256, device=DEV)
        filt = torch.exp(-(k_[:, None] ** 2 + k_[None, :] ** 2) * 16 / 4)
        phi = torch.stack([torch.fft.ifft2(torch.fft.fft2(phi[a]) * filt).real for a in range(2)])
        phi *= 0.5 * V / phi.std()
        pi = torch.zeros_like(phi)
        Es, every = [], int(round(2 / dt))
        for k in range(int(200 / dt)):
            prev = pi.clone()
            step_t(phi, pi, dt, 0.0)
            if k % every == 0:
                Es.append(energy_t(phi - dt * pi, 0.5 * (prev + pi)))
        drifts.append(np.max(np.abs(np.array(Es) / Es[0] - 1)))
    r = drifts[0] / drifts[1]
    return 3 < r < 5, f"max |dE/E| over 200 time units: {drifts[0]:.2e} (dt = 0.2), {drifts[1]:.2e} (dt = 0.1); ratio {r:.2f}"


def network(p, alpha, N=4096, eta_end=2048.0, seed=0):
    name = DATA / f"net_p{p}_a{alpha}_N{N}.npz"
    if name.exists():
        return dict(np.load(name))
    t0 = time.time()
    g = torch.Generator(device=DEV).manual_seed(seed)
    k = 2 * math.pi * torch.fft.fftfreq(N, device=DEV)
    filt = torch.exp(-(k[:, None] ** 2 + k[None, :] ** 2) * 16 / 4)
    phi = torch.stack([torch.fft.ifft2(torch.fft.fft2(torch.randn((N, N), device=DEV, generator=g)) * filt).real
                       for _ in range(2)])
    phi *= 0.5 * V / phi.std()
    pi = torch.zeros_like(phi)
    eta = 1.0
    stops = np.unique(np.concatenate([np.geomspace(2, eta_end, 60), [64, 256, 1024]]))
    out_eta, out_n, frames = [], [], {}
    for st in stops:
        while eta < st - 1e-9:
            step_t(phi, pi, DT, alpha * p * DT / (2 * (eta + DT / 2)))
            eta += DT
        ang = torch.atan2(phi[1], phi[0]).cpu().numpy()
        q = lattice.vortices(ang[None])[0]
        out_eta.append(eta); out_n.append((q != 0).mean())
        for f_ in (64, 256, 1024):
            if abs(eta - f_) < DT:
                frames[f"frame_{f_}"] = ang[:1024, :1024].astype(np.float32)
    res = dict(eta=np.array(out_eta), nv=np.array(out_n), p=p, alpha=alpha, N=N, **frames)
    np.savez_compressed(name, **res)
    print(f"    p = {p}, alpha = {alpha}, {N}^2: {time.time() - t0:.0f} s, n_v(end) = {out_n[-1]:.2e}", flush=True)
    return res


def check_networks():
    rows = []
    for p, alpha in ((0, 0), (1, 1)):
        r = network(p, alpha)
        RES[(p, alpha)] = r
        m = (r["eta"] >= 100) & (r["eta"] <= 1000)
        xi = r["nv"][m] * r["eta"][m] ** 2
        k = np.polyfit(np.log(r["eta"][m]), np.log(r["nv"][m]), 1)[0]
        g = np.polyfit(np.log(r["eta"][m]), xi, 1)[0]
        rows.append(f"{'flat' if p == 0 else 'radiation'}: n_v ~ eta^{k:.2f}; vortices per horizon area n_v eta^2 = "
                    f"{xi.mean():.2f}, slope d(n_v eta^2)/d ln eta = {g:.2f} (eta = 100-1000)")
    return True, "; ".join(rows)


def figure():
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.25)
    r = RES[(1, 1)]
    for j, f_ in enumerate((64, 256, 1024)):
        a = fig.add_subplot(gs[0, j])
        th = r[f"frame_{f_}"].astype(float)
        a.imshow(th % (2 * np.pi), cmap="twilight", origin="lower", vmin=0, vmax=2 * np.pi, interpolation="nearest")
        q = lattice.vortices(th[None])[0]
        for sgn, col in ((1, "white"), (-1, "black")):
            i, k = np.nonzero(q == sgn)
            a.scatter(k + 0.5, i + 0.5, s=7, c=col, edgecolors="0.4", linewidths=0.3)
        a.add_patch(plt.Circle((512, 512), f_, fill=False, color="white", ls="--", lw=1.2))
        a.set(xticks=[], yticks=[], xlim=(0, 1024), ylim=(0, 1024),
              title=f"radiation era, η = {f_} (circle: horizon), 1024² of 4096²")
    a = fig.add_subplot(gs[1, :2])
    for (p, alpha), col, lab in (((1, 1), "C3", "field, radiation era"), ((0, 0), "0.5", "field, flat space")):
        rr = RES[(p, alpha)]
        a.loglog(rr["eta"], rr["nv"] * rr["eta"] ** 2, "-", color=col, lw=2, label=lab + " (n_v η² vs η)")
    try:
        c = np.load(PLOTS / "kz_step8_data" / "coarsen_L256.npz")
        a.loglog(c["t"], c["nv"].mean(1) * c["t"], "s-", ms=3, color="k", lw=1,
                 label="XY Metropolis, T = 0.3 (n_v t vs sweeps): the same vortices, diffusive")
    except FileNotFoundError:
        pass
    a.set(xlabel="conformal time η (field) or sweeps (XY)", ylabel="vortices per horizon area (field) / n_v t (XY)",
          title="Vortices per horizon area keep climbing slowly (field); XY Metropolis for comparison")
    a.legend(fontsize=8)
    a = fig.add_subplot(gs[1, 2])
    Rs, E, slope = RES["static"]
    a.semilogx(Rs, E, "o", color="k", label="energy within R, static vortex")
    a.semilogx(Rs, np.polyval(np.polyfit(np.log(Rs), E, 1), np.log(Rs)), "-", color="C3",
               label=f"slope {slope:.3f} (π v² = {math.pi:.3f})")
    a.set(xlabel="R (grid units)", ylabel="E(<R)", title="A global vortex's log-divergent energy")
    a.legend(fontsize=8)
    fig.savefig(PLOTS / "kz_step9_vortices.png", dpi=105, bbox_inches="tight")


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
        run("Defects step 9: relativistic global vortices in 2D",
            [check_kernel, check_static, check_flat_energy, check_networks])
    figure()
    (PLOTS / "kz_step9_log.txt").write_text(buf.getvalue())
