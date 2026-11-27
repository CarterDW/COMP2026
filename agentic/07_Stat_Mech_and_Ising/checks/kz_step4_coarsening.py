"""Defects / Kibble-Zurek, step 4a: coarsening after an instant quench (non-conserved, checkerboard Glauber).

    NUMBA_NUM_THREADS=4 python checks/kz_step4_coarsening.py        # resumable: each stage saved to plots/kz_step4_data/

Random spins (T = infinity) quenched to T = 0.5 T_c at L = 512, 8 replicas, followed to 10^4 sweeps.
- l(t) = 2 pi / <k>_S, the first moment of the radially averaged S(k) over 0 < k <= pi; and 1/Delta u with
  Delta u = u - u_Onsager(0.5 T_c) (excess energy, proportional to the wall length per site).
Checks:
- Shrinking droplet: one circular domain of radius R0 = 20, 40, 80 in a sea of the other sign (L = 4 R0,
  8 replicas) vanishes in a time proportional to R0^2 (fit exponent 2 +- 0.15), and its area falls
  linearly in time (Allen-Cahn).
- l(t) ~ t^(1/2): the exponents from S(k) and from 1/Delta u agree with each other and with 1/2 within 0.05,
  fitted from t = 10 until l = 2 pi / <k> reaches L/8. (The first version fitted t = 30-1000, assuming l(1000)
  < L/10; with this l, which is ~2-3 domain widths, l(1000) is already L/3 and the slope there is 0.43.
  Subtracting the equilibrium S(k) of an ordered lattice at 0.5 T_c doesn't change the slope.) Also reported:
  the fit l = l0 + b t^n with an offset, the usual early-time correction.
- Dynamic scaling: S(k, t)/l^2 against k l for t = 100-1000 collapses (rms of log S on a common k l grid < 0.1).
- Porod: the collapsed tail falls as (k l)^-3 for 1/l << k << 1 (fit over k l = 6-20 with k < 0.6): slope -3 +- 0.3.
- Zero-temperature traps: L = 64, 1000 replicas quenched to T = 0. Convention: Glauber at T = 0 flips a
  spin when Delta E < 0, with probability 1/2 when Delta E = 0, never when Delta E > 0 (the engine at
  beta = 1000). About a third should freeze into stripes instead of reaching the ground state (Spirin,
  Krapivsky & Redner 2001: P(stripe) ~ 1/3 for random sequential updates); within 0.05 of 1/3.
Outputs: plots/kz_step4_coarsening.png, plots/kz_step4_log.txt
"""

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import lattice
from checks._runner import run

PLOTS = ROOT / "checks" / "plots"
DATA = PLOTS / "kz_step4_data"
DATA.mkdir(exist_ok=True)
TC = lattice.T_C
T = 0.5 * TC
U_EQ = float(lattice.onsager_u(T))
RES = {}


def radial_S(s):
    """Replica-mean S(k) in integer shells n = |k| L / 2 pi (n = 0 .. L/2), and the shell wavenumbers."""
    R, L, _ = s.shape
    f = np.fft.fft2(s.astype(np.float32))
    S = (np.abs(f) ** 2).mean(0) / (L * L)
    k = np.fft.fftfreq(L) * 2 * np.pi
    kk = np.hypot(k[:, None], k[None, :])
    n = np.rint(kk / (2 * np.pi / L)).astype(int).ravel()
    m = n <= L // 2
    Sr = np.bincount(n[m], S.ravel()[m], L // 2 + 1) / np.maximum(np.bincount(n[m], None, L // 2 + 1), 1)
    return np.arange(L // 2 + 1) * 2 * np.pi / L, Sr


def ell(kr, Sr):
    m = kr > 0
    return 2 * np.pi * Sr[m].sum() / (kr[m] * Sr[m]).sum()


# ---- droplets -------------------------------------------------------------------------------------------
def droplet(R0, R=8):
    name = DATA / f"droplet_{R0}.npz"
    if name.exists():
        return dict(np.load(name))
    L = 4 * R0
    y, x = np.mgrid[:L, :L]
    disk = (x - L / 2 + 0.5) ** 2 + (y - L / 2 + 0.5) ** 2 < R0 ** 2
    s = np.where(disk, 1, -1).astype(np.int8)[None].repeat(R, 0)
    lattice.seed(R0)
    beta = np.full(R, 1 / T)
    A0 = disk.sum()
    t, ts, As = 0, [0], [np.full(R, A0, float)]
    every = max(1, R0 ** 2 // 200)
    while True:
        for _ in range(every):
            lattice.ising_sweep(s, beta)
        t += every
        A = (s > 0).sum(axis=(1, 2)).astype(float)                 # up spins: the droplet plus thermal flips
        ts.append(t); As.append(A)
        if np.all(A < 0.01 * A0) or t > 50 * R0 ** 2:
            break
    res = dict(t=np.array(ts), A=np.array(As), A0=A0, R0=R0)
    np.savez(name, **res)
    return res


def check_droplet():
    rows, tv = [], []
    for R0 in (20, 40, 80):
        d = droplet(R0)
        RES[f"drop{R0}"] = d
        # vanishing time per replica: first time the up-spin count drops below 2% of the initial area
        tvan = np.array([d["t"][np.argmax(d["A"][:, r] < 0.02 * d["A0"])] for r in range(d["A"].shape[1])])
        tv.append((R0, tvan.mean(), tvan.std(ddof=1) / np.sqrt(len(tvan))))
        m = (d["A"].mean(1) > 0.2 * d["A0"]) & (d["A"].mean(1) < 0.9 * d["A0"])
        c = np.polyfit(d["t"][m], d["A"].mean(1)[m], 2)
        curv = abs(c[0]) * (d["t"][m].max() ** 2) / d["A0"]           # quadratic part relative to A0: ~0 if linear
        rows.append(f"R0 = {R0}: vanishes at t = {tvan.mean():.0f} +/- {tv[-1][2]:.0f} sweeps; area curvature {curv:.3f} A0")
    tv = np.array(tv)
    p, cov = np.polyfit(np.log(tv[:, 0]), np.log(tv[:, 1]), 1, cov="unscaled", w=tv[:, 1] / tv[:, 2])
    RES["droplet_fit"] = p
    ok = abs(p[0] - 2) < 0.15
    return ok, "; ".join(rows) + f"; t_vanish ~ R0^{p[0]:.2f} (Allen-Cahn: 2)"


# ---- coarsening at L = 512 ------------------------------------------------------------------------------
def coarsen(L=512, R=8, t_max=10000):
    name = DATA / "coarsen_L512.npz"
    if name.exists():
        return dict(np.load(name))
    lattice.seed(4)
    s = np.where(np.random.default_rng(4).random((R, L, L)) < 0.5, 1, -1).astype(np.int8)
    beta = np.full(R, 1 / T)
    stops = np.unique(np.round(np.logspace(0, np.log10(t_max), 60)).astype(int))
    out = {"t": [], "Sr": [], "du": [], "ell": []}
    t = 0
    for st in stops:
        while t < st:
            lattice.ising_sweep(s, beta)
            t += 1
        kr, Sr = radial_S(s)
        out["t"].append(t); out["Sr"].append(Sr); out["du"].append(lattice.ising_energy(s).mean() - U_EQ)
        out["ell"].append(ell(kr, Sr))
    res = {k: np.array(v) for k, v in out.items()}
    res["kr"] = kr
    res["L"] = L
    np.savez(name, **res)
    return res


def check_growth():
    c = coarsen()
    RES["c"] = c
    t_hi = c["t"][np.argmax(c["ell"] > 512 / 8)]
    m = (c["t"] >= 10) & (c["t"] <= t_hi)
    RES["window"] = (10, t_hi)
    nS = np.polyfit(np.log(c["t"][m]), np.log(c["ell"][m]), 1)[0]
    nU = np.polyfit(np.log(c["t"][m]), np.log(1 / c["du"][m]), 1)[0]
    from scipy.optimize import curve_fit
    (l0, b, n_off), _ = curve_fit(lambda t, l0, b, n: l0 + b * t ** n, c["t"][m], c["ell"][m], p0=(1, 5, 0.5))
    ok = abs(nS - nU) < 0.05 and abs(nS - 0.5) < 0.05 and abs(nU - 0.5) < 0.05
    return ok, (f"t = 10-{t_hi} (until l = L/8): l from S(k) ~ t^{nS:.3f}, 1/Delta u ~ t^{nU:.3f} (Allen-Cahn 1/2); "
                f"with an offset, l = {l0:.1f} + {b:.2f} t^{n_off:.3f}; l(10^4) = {c['ell'][-1]:.0f} (finite size)")


def check_scaling_porod():
    c = RES["c"]
    kr = c["kr"]
    m = (c["t"] >= 100) & (c["t"] <= 1000)
    grid = np.geomspace(0.5, 5, 20)
    Y = np.array([np.interp(grid, kr[1:] * l, S[1:] / l ** 2) for S, l in zip(c["Sr"][m], c["ell"][m])])
    spread = np.sqrt(np.mean(np.var(np.log(Y), 0)))
    slopes = []
    for S, l in zip(c["Sr"][m], c["ell"][m]):
        x = kr[1:] * l
        sel = (x >= 6) & (x <= 20) & (kr[1:] < 0.6)
        if sel.sum() >= 5:
            slopes.append(np.polyfit(np.log(x[sel]), np.log(S[1:][sel] / l ** 2), 1)[0])
    por = np.mean(slopes)
    RES["porod"] = por
    ok = spread < 0.1 and abs(por + 3) < 0.3
    return ok, (f"scaling collapse t = 100-1000: rms spread of log(S/l^2) on k l = 0.5-5 is {spread:.3f}; "
                f"Porod tail slope over k l = 6-20 (k < 0.6): {por:.2f} (expected -3)")


# ---- zero temperature -----------------------------------------------------------------------------------
def zero_T(L=64, R=1000, t_max=20000, batch=250):
    name = DATA / "zeroT_L64.npz"
    if name.exists():
        return dict(np.load(name))
    final_M, final_E, frozen_at = [], [], []
    for b in range(R // batch):
        lattice.seed(100 + b)
        s = np.where(np.random.default_rng(100 + b).random((batch, L, L)) < 0.5, 1, -1).astype(np.int8)
        beta = np.full(batch, 1000.0)
        E_prev = lattice.ising_energy(s)
        still = np.zeros(batch, int)
        t = 0
        while t < t_max:
            for _ in range(100):
                lattice.ising_sweep(s, beta)
            t += 100
            E = lattice.ising_energy(s)
            still = np.where(E == E_prev, still + 100, 0)
            E_prev = E
            M = np.abs(lattice.ising_mag(s))
            if np.all((M == 1) | (still >= 1000)):
                break
        final_M.append(np.abs(lattice.ising_mag(s))); final_E.append(lattice.ising_energy(s)); frozen_at.append(np.full(batch, t))
        print(f"    T = 0 batch {b}: {t} sweeps", flush=True)
    res = dict(M=np.concatenate(final_M), E=np.concatenate(final_E), t=np.concatenate(frozen_at), L=L)
    np.savez(name, **res)
    return res


def check_zero_T():
    z = zero_T()
    RES["z"] = z
    L = int(z["L"])
    ground = z["M"] == 1
    # a frozen non-ground state on the torus is a set of straight walls: energy per spin -2 + 2 * (2 L n) / L^2
    nwalls = np.rint((z["E"] + 2) * L / 2).astype(int)
    stripe = ~ground & (nwalls > 0) & (nwalls % 2 == 0)
    other = ~ground & ~stripe
    p = stripe.mean()
    e = np.sqrt(p * (1 - p) / len(stripe))
    ok = abs(p - 1 / 3) < 0.05
    return ok, (f"L = {L}, {len(stripe)} replicas: ground state {100 * ground.mean():.1f}%, stripes {100 * p:.1f} +/- {100 * e:.1f}% "
                f"(walls per stripe state: {np.bincount(nwalls[stripe])[2::2].tolist()} for 2, 4, ...), other "
                f"{100 * other.mean():.1f}%; Spirin-Krapivsky-Redner ~ 1/3")


def figure():
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
    for R0, col in ((20, "C0"), (40, "C1"), (80, "C2")):
        d = RES[f"drop{R0}"]
        ax[0].plot(d["t"] / R0 ** 2, d["A"].mean(1) / d["A0"], "-", color=col, label=f"R0 = {R0}")
    ax[0].set(xlabel=r"$t / R_0^2$", ylabel="droplet area / initial area", title="Shrinking droplets: area falls linearly, t ∝ R0²",
              ylim=(0, 1.05))
    ax[0].legend(fontsize=8)
    c = RES["c"]
    ax[1].loglog(c["t"], c["ell"], "o-", ms=3, label=r"$\ell = 2\pi / \langle k \rangle_S$")
    ax[1].loglog(c["t"], 1 / c["du"], "s-", ms=3, label=r"$1/\Delta u$")
    lo, hi = RES["window"]
    tt = np.array([lo, 10 * hi], float)
    k = np.argmin(np.abs(c["t"] - lo))
    ax[1].loglog(tt, c["ell"][k] * (tt / c["t"][k]) ** 0.5, "k--", label=r"$t^{1/2}$")
    ax[1].axvspan(lo, hi, color="0.93", zorder=0)
    ax[1].axhline(512 / 8, color="gray", ls=":", lw=0.8)
    ax[1].set(xlabel="sweeps after the quench to 0.5 T$_c$", ylabel="length", title="Growth law (fit window shaded)")
    ax[1].legend(fontsize=8)
    kr = c["kr"]
    m = (c["t"] >= 100) & (c["t"] <= 3000)
    cols = plt.cm.viridis(np.linspace(0, 0.9, m.sum()))
    for S, l, t, col in zip(c["Sr"][m], c["ell"][m], c["t"][m], cols):
        ax[2].loglog(kr[1:] * l, S[1:] / l ** 2, "-", color=col, lw=1)
    xx = np.array([6, 40.0])
    ax[2].loglog(xx, 0.2 * (xx / 6) ** -3, "k--", label=r"Porod $(k\ell)^{-3}$")
    ax[2].set(xlabel=r"$k\ell$", ylabel=r"$S(k,t)/\ell^2$", title="Dynamic scaling, t = 100–3000", xlim=(0.2, 200))
    ax[2].legend(fontsize=8)
    z = RES["z"]
    L = int(z["L"])
    nwalls = np.rint((z["E"] + 2) * L / 2).astype(int)
    cats = ["ground state", "2 walls", "4 walls", "6+ walls", "other"]
    ground = z["M"] == 1
    vals = [ground.mean(), np.mean(~ground & (nwalls == 2)), np.mean(~ground & (nwalls == 4)),
            np.mean(~ground & (nwalls >= 6) & (nwalls % 2 == 0)), np.mean(~ground & ((nwalls <= 0) | (nwalls % 2 == 1)))]
    ax[3].bar(cats, 100 * np.array(vals), color=["C2", "C1", "C1", "C1", "0.6"])
    ax[3].axhline(100 / 3, color="k", ls=":", lw=1)
    ax[3].text(1.5, 100 / 3 + 1.5, "1/3 (Spirin, Krapivsky & Redner)", fontsize=8)
    ax[3].set(ylabel="% of 1000 quenches", title=f"T = 0, L = {L}: where the quench ends")
    fig.tight_layout()
    fig.savefig(PLOTS / "kz_step4_coarsening.png", dpi=110)


if __name__ == "__main__":
    import contextlib
    import io
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s); sys.__stdout__.flush()
            return buf.write(s)

    with contextlib.redirect_stdout(Tee()):
        run("Kibble-Zurek step 4a: coarsening after an instant quench (checkerboard Glauber)",
            [check_droplet, check_growth, check_scaling_porod, check_zero_T])
    figure()
    (PLOTS / "kz_step4_log.txt").write_text(buf.getvalue())
