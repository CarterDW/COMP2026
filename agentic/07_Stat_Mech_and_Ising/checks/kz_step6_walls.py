"""Defects / Kibble-Zurek, step 6: relativistic domain walls in an expanding universe (2D, real phi^4).

    NUMBA_NUM_THREADS=4 python checks/kz_step6_walls.py        # resumable: runs saved to plots/kz_step6_data/

phi'' + alpha (p / eta) phi' - lap phi = -a^beta dV/dphi,  V = (lambda/4)(phi^2 - v^2)^2, conformal time eta,
a ~ eta^p (p = 1 radiation, 2 matter, 0 flat). Press-Ryden-Spergel: beta = 0 (fixed comoving wall width) and
alpha chosen to keep the wall momentum law right. Physically alpha = N - 1 and beta = 2 in N spatial dimensions
(derived from the action); a wall's momentum is damped by N H, so with beta = 0 one needs alpha = N:
alpha = 3 in 3D, as Oliveira, Martins & Avelino (PRD 71, 083509, 2005; hep-ph/0410356, Sec. II, read from the
arXiv HTML) use "to require that the momentum conservation law of the wall evolution in an expanding universe
is maintained", noting that alpha = 2 and 4 gave no significant differences. Here, in 2D, alpha = 2;
alpha = 1 and 3 are also run in the radiation era to show the result doesn't hinge on it.
Units: v = 1, lambda = 0.32, so the wall width delta = sqrt(2/lambda)/v = 2.5 grid spacings (dx = 1), dt = 0.2.
Production (radiation, matter): grid 8192^2, eta from 1 to 1024. Comparisons (flat space, alpha = 1 and 3):
2048^2 to eta = 1024, compared through A eta at eta = 300 only (box-limited later). Leapfrog (second order) with the damping term centred.
Initial conditions: Gaussian random phi (rms 0.5 v, pi = 0) with correlation length xi_hat = 7.9 delta: step 3's
freeze-out length at tau_Q = 1000 (7.9 Ising spacings), taking an Ising spacing as one wall width.
Wall length per area: links whose two ends differ in sign, times pi/4 (the 2D lattice factor of Garagounis &
Hindmarsh 2003), per comoving area. Scaling: A ~ eta^-1, so l = 1/A ~ eta.
Checks:
- Static kink: v tanh(x/delta) stays put (centre moves < 0.1 dx in 2000 steps) and its energy per length is
  sigma = (2 sqrt 2 / 3) sqrt(lambda) v^3 within 1% (lattice correction).
- Flat space: total energy conserved to second order: halving dt cuts the drift by about 4 (3-5). A kink
  boosted to u = 0.6 moves at 0.6 and is Lorentz contracted, gamma = 1.25 from its slope at the centre (2%).
- Scaling: A ~ eta^-b with b = 1 within 0.1 in the radiation and matter eras (Garagounis & Hindmarsh: 0.996,
  0.992 in 2D), fitted over eta = 300-1000 at 8192^2 (wall spacing < box/8 throughout). History: eta = 64-512 at
  2048^2 gave b = 0.76 in every era (with walls starting xi_hat ~ 20 dx apart, A eta is still rising until
  eta ~ 300); eta = 400-1600 at 4096^2 gave 0.85 / 0.88, with only a few domains left in the box by the end
  (box-limited).
- Zel'dovich: t_dom ~ 3 / (32 pi G A sigma) for sigma^(1/3) = 1 MeV, 1 GeV, 1 TeV, with A of order one from
  these 2D runs (order of magnitude only; the radiation-era formula is used past matter-radiation equality
  too, flagged).
Outputs: plots/kz_step6_walls.png (signature: frames with the horizon drawn, and l vs time against Ising),
plots/kz_step6_checks.png, plots/kz_step6_log.txt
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
from numba import njit, prange

from checks._runner import run

PLOTS = ROOT / "checks" / "plots"
DATA = PLOTS / "kz_step6_data"
DATA.mkdir(exist_ok=True)
V, LAM = 1.0, 0.32
DELTA = math.sqrt(2 / LAM) / V
SIGMA = 2 * math.sqrt(2) / 3 * math.sqrt(LAM) * V ** 3
DT = 0.2
XI_HAT = 7.9 * DELTA
RES = {}


@njit(parallel=True, cache=True)
def step(phi, pi, dt, damp, lam=LAM):
    """pi_{n+1/2} = [(1 - damp) pi_{n-1/2} + dt (lap phi - V'(phi))] / (1 + damp); phi += dt pi. damp = alpha p dt / (2 eta)."""
    n, m = phi.shape
    for i in prange(n):
        for j in range(m):
            lap = phi[(i + 1) % n, j] + phi[(i - 1) % n, j] + phi[i, (j + 1) % m] + phi[i, (j - 1) % m] - 4 * phi[i, j]
            f = phi[i, j]
            pi[i, j] = ((1 - damp) * pi[i, j] + dt * (lap - lam * f * (f * f - V * V))) / (1 + damp)
    for i in prange(n):
        for j in range(m):
            phi[i, j] += dt * pi[i, j]


def energy(phi, pi_mid):
    gx = np.roll(phi, -1, 1) - phi
    gy = np.roll(phi, -1, 0) - phi
    return (0.5 * pi_mid ** 2 + 0.5 * (gx ** 2 + gy ** 2) + LAM / 4 * (phi ** 2 - V ** 2) ** 2).sum()


def wall_density(phi):
    s = phi > 0
    n = (s != np.roll(s, -1, 0)).sum() + (s != np.roll(s, -1, 1)).sum()
    return math.pi / 4 * n / phi.size


def grf(N, xi, seed):
    rng = np.random.default_rng(seed)
    k = 2 * np.pi * np.fft.fftfreq(N)
    K2 = k[:, None] ** 2 + k[None, :] ** 2
    f = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * np.exp(-K2 * xi ** 2 / 4)).real
    return 0.5 * V * f / f.std()


def network(p, alpha, N=2048, eta_end=1024.0, seed=0, frames_at=(32, 128, 512, 2048)):
    name = DATA / f"net_p{p}_a{alpha}_N{N}_s{seed}.npz"
    if name.exists():
        return dict(np.load(name))
    t0 = time.time()
    phi = grf(N, XI_HAT, seed)
    pi = np.zeros_like(phi)
    eta = 1.0
    stops = np.unique(np.concatenate([np.geomspace(2, eta_end, 50), frames_at]))
    out_eta, out_A, frames = [], [], {}
    for st in stops:
        while eta < st - 1e-9:
            step(phi, pi, DT, alpha * p * DT / (2 * (eta + DT / 2)))
            eta += DT
        out_eta.append(eta); out_A.append(wall_density(phi))
        if any(abs(eta - f) < DT for f in frames_at):
            frames[f"frame_{int(round(eta))}"] = (phi[::N // 1024, ::N // 1024] > 0).astype(np.int8)   # whole box, 1024 px
    res = dict(eta=np.array(out_eta), A=np.array(out_A), p=p, alpha=alpha, N=N, **frames)
    np.savez(name, **res)
    print(f"    p = {p}, alpha = {alpha}: {time.time() - t0:.0f} s, A(eta_end) = {out_A[-1]:.4f}", flush=True)
    return res


# ---- checks ---------------------------------------------------------------------------------------------
def check_kink():
    N = 256
    x = np.arange(N) - N / 2 + 0.5
    phi = np.tile(V * (np.tanh((x + 64) / DELTA) - np.tanh((x - 64) / DELTA) - 1), (8, 1))   # kink at -64, antikink at +64
    pi = np.zeros_like(phi)
    def centre(f):
        r = f[0]
        j = np.argmax((r[:-1] < 0) & (r[1:] >= 0))
        return j + r[j] / (r[j] - r[j + 1])
    c0 = centre(phi)
    for _ in range(2000):
        step(phi, pi, DT, 0.0)
    drift = abs(centre(phi) - c0)
    # energy per length of one kink: the strip (height 8, periodic) holds a kink and an antikink 25 widths apart
    E = energy(phi, pi) / (2 * 8)
    ok = drift < 0.1 and abs(E / SIGMA - 1) < 0.01
    return ok, f"centre moved {drift:.3f} dx in 2000 steps; energy per length {E:.5f} vs sigma = {SIGMA:.5f} ({100 * (E / SIGMA - 1):+.2f}%)"


def check_flat():
    drifts = []
    for dt in (0.2, 0.1):
        phi = grf(256, 8.0, 1); pi = np.zeros_like(phi)
        # half step for the staggered pi, and energies at integer steps with pi averaged
        E0 = energy(phi, pi)
        n = int(round(200 / dt))
        Es = []
        pi_prev = pi.copy()
        for k in range(n):
            pi_prev[:] = pi
            step(phi, pi, dt, 0.0)
            if k % 10 == 9:
                ph_back = phi - dt * pi                       # phi at the step where pi_prev / pi straddle
                Es.append(energy(ph_back, 0.5 * (pi_prev + pi)))
        drifts.append(np.max(np.abs(np.array(Es) / Es[0] - 1)))
    ratio = drifts[0] / drifts[1]
    # boosted kink, u = 0.6, at the production width (2.5 dx, contracted to 2 dx) and 4x wider: lattice
    # dispersion slows a kink only a couple of grid spacings wide, and the error should fall ~16x with width
    u = 0.6; g = 1 / math.sqrt(1 - u ** 2)
    boost = []
    for wide in (1, 4):
        lam, dlt = LAM / wide ** 2, DELTA * wide
        N = 1024 * wide
        x = np.arange(N) - 200.0 * wide
        phi = np.tile(V * np.tanh(g * x / dlt), (4, 1))
        pi = np.tile(-V * g * u / dlt / np.cosh(np.clip(g * (x + u * DT / 2) / dlt, -300, 300)) ** 2, (4, 1))

        def centre(f):
            r = f[0]
            j = np.argmax((r[:-1] < 0) & (r[1:] >= 0))
            return x[j] + (x[j + 1] - x[j]) * r[j] / (r[j] - r[j + 1]), (r[j + 1] - r[j]) / (x[j + 1] - x[j])
        c0, _ = centre(phi)
        n = int(round(400 * wide / DT))
        for _ in range(n):
            step(phi, pi, DT, 0.0, lam)
        c1, slope = centre(phi)
        boost.append(((c1 - c0) / (n * DT), slope * dlt / V))
    (u1, g1), (u4, g4) = boost
    ok = 3 < ratio < 5 and abs(u4 - u) < 0.005 and abs(g4 / g - 1) < 0.01 and abs(u4 - u) < abs(u1 - u) / 5
    return ok, (f"flat space: max |dE/E| over 200 time units {drifts[0]:.2e} (dt = 0.2), {drifts[1]:.2e} (dt = 0.1), "
                f"ratio {ratio:.2f} (second order: 4); kink boosted to u = 0.6 (gamma 1.25): width 2.5 dx gives speed "
                f"{u1:.4f}, gamma {g1:.3f}; width 10 dx gives {u4:.4f}, {g4:.3f}")


def check_scaling():
    rows, ok = [], True
    for p, alpha in ((1, 2), (2, 2), (0, 0), (1, 1), (1, 3)):
        big = alpha == 2
        r = network(p, alpha, N=8192 if big else 2048, eta_end=1024.0, frames_at=(32, 128, 512, 1024))
        RES[(p, alpha)] = r
        m = (r["eta"] >= 300) & (r["eta"] <= 1000)
        b = -np.polyfit(np.log(r["eta"][m]), np.log(r["A"][m]), 1)[0]
        xi = np.mean(r["A"][m] * r["eta"][m]) if big else float(np.interp(300, r["eta"], r["A"] * r["eta"]))
        RES[("b", p, alpha)] = (b, xi)
        if big:
            ok &= abs(b - 1) < 0.1
        era = {0: "flat", 1: "radiation", 2: "matter"}[p]
        rows.append(f"{era} (alpha = {alpha}, {int(r['N'])}^2): " +
                    (f"A ~ eta^-{b:.3f} over eta = 300-1000, A eta = {xi:.2f}" if big else f"A eta at eta = 300: {xi:.2f}"))
    return ok, "; ".join(rows)


def check_zeldovich():
    """t_dom = 3 / (32 pi G A sigma), G = 1/M_pl^2; temperature from t = 0.301 g*^-1/2 M_pl / T^2."""
    Mpl, hbar = 1.221e19, 6.582e-25                          # GeV, GeV s
    t_eq = 1.6e12                                            # s, matter-radiation equality
    b, xi = RES[("b", 1, 2)]
    # 2D radiation era: wall length per area (physical) = A_c / (a eta) and a eta = 2 t, so A_phys t = xi / 2.
    A = xi / 2
    rows, table = [], []
    for name, s13 in (("1 MeV", 1e-3), ("1 GeV", 1.0), ("1 TeV", 1e3)):
        sig = s13 ** 3
        t_gev = 3 / (32 * math.pi * A * sig / Mpl ** 2)
        t_s = t_gev * hbar
        gs = 3.36 if t_s > 1 else 10.75
        T = math.sqrt(0.301 * Mpl / (math.sqrt(gs) * t_gev))
        flag = " (after equality: order of magnitude only)" if t_s > t_eq else ""
        table.append((name, t_s, T))
        rows.append(f"sigma^1/3 = {name}: t_dom ~ {t_s:.1e} s, T ~ {T * 1e9:.2g} eV{flag}")
    RES["zel"] = (A, table)
    return True, f"A = {A:.2f} (2D radiation-era runs, order one; 3D lattice value ~1, Garagounis & Hindmarsh). " + "; ".join(rows)


def figure():
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1], hspace=0.3)
    r = RES[(1, 2)]
    px = int(r["N"]) / 1024                                     # grid spacings per pixel
    for i, f in enumerate((32, 128, 512, 1024)):
        ax = fig.add_subplot(gs[0, i])
        fr = r[f"frame_{f}"]
        ax.imshow(np.where(fr[..., None] > 0, [232, 176, 74], [59, 111, 182]).astype(np.uint8), origin="lower",
                  interpolation="nearest")
        ax.add_patch(plt.Circle((512, 512), f / px, fill=False, color="white", lw=1.5, ls="--"))
        ax.set(xticks=[], yticks=[], title=f"η = {f}" + (": circle = horizon (radius η)" if i == 0 else ""))
    ax = fig.add_subplot(gs[1, :2])
    for (p, alpha), col, lab in (((1, 2), "C3", "radiation (α = 2)"), ((2, 2), "C0", "matter (α = 2)"),
                                  ((0, 0), "0.5", "flat space"), ((1, 1), "C1", "radiation, α = 1"),
                                  ((1, 3), "C2", "radiation, α = 3")):
        rr = RES[(p, alpha)]
        ax.loglog(rr["eta"], 1 / rr["A"], "-", color=col, lw=2 if alpha == 2 or p == 0 else 1, label=lab)
    try:
        c = np.load(PLOTS / "kz_step4_data" / "coarsen_L512.npz")
        ax.loglog(c["t"], 1 / c["du"] * 2, "s-", color="k", ms=3, lw=1, label="Ising (Glauber, 0.5 T$_c$): 2/Δu vs sweeps")
    except FileNotFoundError:
        pass
    ee = np.array([100, 2000.0])
    ax.loglog(ee, ee / 1.25, "k--", lw=0.8)
    ax.text(2000, 1600, "  ∝ η", fontsize=9)
    ax.loglog(ee, 3 * ee ** 0.5, "k:", lw=0.8)
    ax.text(1000, 3 * 1000 ** 0.5, "  ∝ t$^{1/2}$", fontsize=9)
    ax.set(xlabel="conformal time η (field) or sweeps (Ising)", ylabel="wall spacing (area / wall length)",
           title="Same walls, different dynamics: relativistic walls scale with the horizon")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 2:])
    ax.axis("off")
    A, table = RES["zel"]
    cell = [[n, f"{t:.1e} s", f"{T * 1e9:.2g} eV" if T < 1e-3 else f"{T * 1e3:.2g} MeV"] for n, t, T in table]
    tb = ax.table(cellText=cell, colLabels=["wall tension σ^(1/3)", "walls dominate at t ≈", "temperature then"],
                  loc="center", cellLoc="center")
    tb.scale(1, 2)
    ax.set_title(f"The Zel'dovich problem (A = {A:.2f} from these runs; order of magnitude)\n"
                 "age of the universe 4e17 s, recombination 1e13 s", fontsize=10)
    fig.savefig(PLOTS / "kz_step6_walls.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    import contextlib
    import io
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s); sys.__stdout__.flush()
            return buf.write(s)

    with contextlib.redirect_stdout(Tee()):
        run("Kibble-Zurek step 6: relativistic walls in an expanding universe (2D phi^4, PRS)",
            [check_kink, check_flat, check_scaling, check_zeldovich])
    figure()
    (PLOTS / "kz_step6_log.txt").write_text(buf.getvalue())
