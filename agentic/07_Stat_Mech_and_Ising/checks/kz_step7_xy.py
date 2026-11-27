"""Defects step 7: Kibble-Zurek through the Kosterlitz-Thouless transition (2D XY, vortices).

    NUMBA_NUM_THREADS=4 python checks/kz_step7_xy.py        # resumable: ramps saved to plots/kz_step7_data/

Protocol (Defects_Final_Arc.md; the ramp form and tau_Q as in Jelic & Cugliandolo, J. Stat. Mech. P02032 (2011),
arXiv:1012.0417, Sec. 5): T(t) = T_KT (1 - t / tau_Q), T_KT = 0.893, from T_i = 1.5 (equilibrated) to T_f = 0.3,
crossing T_KT at t = 0. The phase-0 engine (lattice.xy_sweep) with a uniform proposal (delta = pi, the paper's
rule), the same at every T. L = 256, 16 replicas, tau_Q = 30 ... 10^4 in half decades.
Vortices: plaquette windings. "Free" vortices have no opposite vortex within 2 plaquettes (the paper's r_c = 2).
The remnant density n_v is counted at the end of the ramp (T = 0.3), where thermal pairs are gone; this is what
the paper fits (its Eq. 29: n_v ~ tau_Q^-1 + [lambda tau_Q / ln(tau_Q / t0)]^-1 ~ ln(tau_Q)/tau_Q for long ramps,
"easily confused with an effective power law", tau_Q^-0.72 in their data). The paper's freeze-out length is
xi_hat^2 ~ tau_Q / ln(tau_Q)^3 at leading log; the remnant density is set by coarsening after it.
Checks:
- A pure power law fitted to n_v(tau_Q) in sliding windows of one decade gives an exponent that drifts (first vs
  last window differ by > 3 sigma), while n_v = A ln(tau_Q / tau_0) / tau_Q fits the whole range (chi^2/dof < 3,
  and better than one power law over the whole range).
- z = 2 for XY Metropolis below T_KT: tau_int of M^2 at T = 0.6 for L = 16, 32, 64 grows as L^z, z = 2 +- 0.2.
- Finite size: the slowest ramp rerun at L = 128 and compared with L = 256 (reported).
Signature figure: n_v vs tau_Q (log-log) with the power-law and log-form fits and residuals; hue-coloured phase
snapshots at the crossing for three tau_Q with vortices marked.
Outputs: plots/kz_step7_xy.png, plots/kz_step7_log.txt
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
from scipy.optimize import curve_fit

import lattice
from checks._runner import run

PLOTS = ROOT / "checks" / "plots"
DATA = PLOTS / "kz_step7_data"
DATA.mkdir(exist_ok=True)
T_KT, T_I, T_F = 0.893, 1.5, 0.3
TQS = np.array([30, 56, 100, 178, 316, 562, 1000, 1778, 3162, 5623, 10000])        # half decades
SNAP = (100, 1000, 10000)
RES = {}


def counts(th):
    """Total and free vortex density per plaquette, per replica."""
    q = lattice.vortices(th)
    tot = (q != 0).mean(axis=(1, 2))
    near = np.zeros(q.shape, bool)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if (dx, dy) != (0, 0) and dx * dx + dy * dy <= 4:
                near |= np.roll(np.roll(q, dx, 1), dy, 2) == -q
    free = ((q != 0) & ~near).mean(axis=(1, 2))
    return tot, free


def ramp(tq, L=256, R=16):
    name = DATA / f"ramp_L{L}_tq{tq}.npz"
    if name.exists():
        return dict(np.load(name))
    t0 = time.time()
    t_start, t_end = int(np.floor(-tq * (T_I / T_KT - 1))), int(np.ceil(tq * (1 - T_F / T_KT)))
    grid = np.unique(np.concatenate([np.linspace(t_start, t_end, 40), [0]]).round().astype(int))
    lattice.seed(700 + tq + L)
    th = np.random.default_rng(700 + tq + L).uniform(0, 2 * np.pi, (R, L, L))
    delta = np.full(R, np.pi)
    beta = np.full(R, 1 / T_I)
    for _ in range(500):
        lattice.xy_sweep(th, beta, delta)
    T_of = lambda t: T_KT * (1 - t / tq)
    out = {"t": [], "tot": [], "free": []}
    snap = None
    t = t_start
    for target in grid:
        while t < target:
            beta[:] = 1 / T_of(t + 0.5)
            lattice.xy_sweep(th, beta, delta)
            t += 1
        a, b = counts(th)
        out["t"].append(t); out["tot"].append(a); out["free"].append(b)
        if t == 0:
            snap = th[0, :128, :128].copy()
    res = {k: np.array(v) for k, v in out.items()}
    res.update(tq=tq, L=L, snap=snap)
    np.savez(name, **res)
    print(f"    tau_Q = {tq}, L = {L}: n_v(end) = {res['tot'][-1].mean():.2e} (free {res['free'][-1].mean():.2e}), "
          f"{time.time() - t0:.0f} s", flush=True)
    return res


def end_density(r, kind="tot"):
    x = r[kind][-1]
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def check_runs():
    for tq in TQS:
        RES[int(tq)] = ramp(int(tq))
    return True, "; ".join(f"{int(tq)}: {end_density(RES[int(tq)])[0]:.2e}" for tq in TQS)


def check_forms():
    tq = TQS.astype(float)
    n = np.array([end_density(RES[int(t)]) for t in TQS])
    y, e = n[:, 0], n[:, 1]
    rows, kappas = [], []
    for i0 in range(len(tq) - 4):                       # five consecutive points = one decade
        m = slice(i0, i0 + 5)
        (k, c), cov = np.polyfit(np.log(tq[m]), np.log(y[m]), 1, w=y[m] / e[m], cov="unscaled")
        kappas.append((tq[i0], -k, np.sqrt(cov[0, 0])))
    k0, k1 = kappas[0], kappas[-1]
    drift = (k0[1] - k1[1]) / np.hypot(k0[2], k1[2])
    logf = lambda t, A, lt0: A * np.log(t / np.exp(lt0)) / t
    (A, lt0), _ = curve_fit(logf, tq, y, p0=(0.1, 1.0), sigma=e)
    chi_log = (((y - logf(tq, A, lt0)) / e) ** 2).sum() / (len(y) - 2)
    (k, c), _ = np.polyfit(np.log(tq), np.log(y), 1, w=y / e, cov="unscaled")
    chi_pow = (((y - np.exp(c) * tq ** k) / e) ** 2).sum() / (len(y) - 2)
    m = tq >= 178                                          # long ramps only: where the paper sees the log correction
    (A2, lt2), _ = curve_fit(logf, tq[m], y[m], p0=(0.2, 2.0), sigma=e[m])
    chi_log2 = (((y[m] - logf(tq[m], A2, lt2)) / e[m]) ** 2).sum() / (m.sum() - 2)
    (k2, c2) = np.polyfit(np.log(tq[m]), np.log(y[m]), 1, w=y[m] / e[m])
    chi_pow2 = (((y[m] - np.exp(c2) * tq[m] ** k2) / e[m]) ** 2).sum() / (m.sum() - 2)
    RES["fits"] = dict(kappas=kappas, A=A, lt0=lt0, k=k, c=c, chi_log=chi_log, chi_pow=chi_pow, y=y, e=e,
                       A2=A2, lt2=lt2, chi_log2=chi_log2)
    ok = abs(drift) > 3 and chi_log < 3 and chi_log < chi_pow
    return ok, ("power-law exponent in one-decade windows: " +
                ", ".join(f"{int(lo)}-{int(10 * lo)}: {kk:.3f} +/- {ek:.3f}" for lo, kk, ek in kappas) +
                f" (first vs last: {drift:.1f} sigma); one power law over all tau_Q: tau_Q^{k:.3f}, chi^2/dof = {chi_pow:.1f}; "
                f"log form A ln(tau_Q/tau_0)/tau_Q: A = {A:.3f}, tau_0 = {np.exp(lt0):.1f}, chi^2/dof = {chi_log:.1f}. "
                f"Info, tau_Q >= 178 only: log form chi^2/dof = {chi_log2:.2f} (A = {A2:.3f}, tau_0 = {np.exp(lt2):.1f}) vs "
                f"power law tau_Q^{k2:.3f} chi^2/dof = {chi_pow2:.2f}")


def check_z():
    rows, taus = [], []
    for L, n in ((16, 40000), (32, 80000), (64, 200000)):
        name = DATA / f"z_L{L}.npz"
        if name.exists():
            m2 = np.load(name)["m2"]
        else:
            R = 16
            lattice.seed(L)
            th = np.zeros((R, L, L))
            beta, delta = np.full(R, 1 / 0.6), np.full(R, np.pi)
            for _ in range(n // 20):
                lattice.xy_sweep(th, beta, delta)
            m2 = np.empty((n, R), np.float32)
            for k in range(n):
                lattice.xy_sweep(th, beta, delta)
                m2[k] = np.abs(np.exp(1j * th).mean(axis=(1, 2))) ** 2
            np.savez(name, m2=m2)
        x = m2 - m2.mean(0)
        f = np.fft.rfft(x, 2 * len(x), axis=0)
        rho = np.fft.irfft(f * np.conj(f), axis=0)[:len(x)].mean(1)
        rho /= rho[0]
        tau = 2 * np.cumsum(rho) - 1
        M = np.argmax(np.arange(len(rho)) >= 5 * tau)
        taus.append((L, tau[M], len(m2) / tau[M]))
        rows.append(f"L = {L}: tau_int = {tau[M]:.0f} sweeps ({len(m2) / tau[M]:.0f} tau)")
    Ls, ts = np.array([t[0] for t in taus], float), np.array([t[1] for t in taus])
    z = np.polyfit(np.log(Ls), np.log(ts), 1)[0]
    RES["z"] = (Ls, ts, z)
    return abs(z - 2) < 0.2, "; ".join(rows) + f"; z = {z:.2f} (2 for XY Metropolis below T_KT)"


def check_finite_size():
    big = ramp(10000, L=128, R=32)
    RES["L128"] = big
    a, ea = end_density(RES[10000]); b, eb = end_density(big)
    return True, f"tau_Q = 10^4: n_v(end) = {a:.2e} +/- {ea:.1e} at L = 256, {b:.2e} +/- {eb:.1e} at L = 128 ({(b - a) / np.hypot(ea, eb):+.1f} sigma)"


def figure():
    F = RES["fits"]
    tq = TQS.astype(float)
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.32, wspace=0.25)
    ax = fig.add_subplot(gs[0, 0:2])
    ax.errorbar(tq, F["y"], F["e"], fmt="o", color="k", ms=5, label="remnant vortex density at T = 0.3")
    tt = np.geomspace(20, 1.5e4, 200)
    ax.plot(tt, F["A"] * np.log(tt / np.exp(F["lt0"])) / tt, "-", color="C3",
            label=f"log form A ln(τ_Q/τ₀)/τ_Q, χ²/dof = {F['chi_log']:.1f}")
    t2 = tt[tt >= 150]
    ax.plot(t2, F["A2"] * np.log(t2 / np.exp(F["lt2"])) / t2, ":", color="C3", lw=2,
            label=f"log form, τ_Q ≥ 178 only, χ²/dof = {F['chi_log2']:.1f}")
    ax.plot(tt, np.exp(F["c"]) * tt ** F["k"], "--", color="C0", label=f"one power law τ_Q^{F['k']:.2f}, χ²/dof = {F['chi_pow']:.1f}")
    if "L128" in RES:
        b, eb = end_density(RES["L128"])
        ax.errorbar([1e4 * 1.08], [b], [eb], fmt="s", color="C1", label="τ_Q = 10⁴ at L = 128")
    ax.set(xscale="log", yscale="log", xlabel="τ_Q (sweeps)", ylabel="vortices per plaquette at the end",
           title="XY Kibble–Zurek: the vortices left behind")
    ax.legend(fontsize=8)
    ins = ax.inset_axes([0.07, 0.08, 0.32, 0.3])
    ins.errorbar([lo * 3.16 for lo, _, _ in F["kappas"]], [k for _, k, _ in F["kappas"]], [e for _, _, e in F["kappas"]],
                 fmt="o-", ms=3, color="C0")
    ins.set_xscale("log"); ins.set_title("power-law exponent, one-decade windows", fontsize=7); ins.tick_params(labelsize=6)
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axhline(0, color="k", lw=0.8)
    ax2.plot(tq, (F["y"] - F["A"] * np.log(tq / np.exp(F["lt0"])) / tq) / F["e"], "o-", color="C3", label="log form")
    ax2.plot(tq, (F["y"] - np.exp(F["c"]) * tq ** F["k"]) / F["e"], "s--", color="C0", label="power law")
    ax2.set(xscale="log", xlabel="τ_Q", ylabel="residual / error", title="Residuals")
    ax2.legend(fontsize=8)
    for j, t in enumerate(SNAP):
        a = fig.add_subplot(gs[1, j])
        th = RES[t]["snap"]
        a.imshow(th % (2 * np.pi), cmap="twilight", origin="lower", vmin=0, vmax=2 * np.pi, interpolation="nearest")
        q = lattice.vortices(th[None])[0]
        for sgn, col in ((1, "white"), (-1, "black")):
            i, k = np.nonzero(q == sgn)
            a.scatter(k + 0.5, i + 0.5, s=9, c=col, edgecolors="0.4", linewidths=0.3)
        a.set(xticks=[], yticks=[], title=f"τ_Q = {t}: at T_KT, {int((q != 0).sum())} vortices in 128×128")
    fig.savefig(PLOTS / "kz_step7_xy.png", dpi=105, bbox_inches="tight")


if __name__ == "__main__":
    import contextlib
    import io
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s); sys.__stdout__.flush()
            return buf.write(s)

    with contextlib.redirect_stdout(Tee()):
        run("Defects step 7: XY Kibble-Zurek through T_KT", [check_runs, check_forms, check_finite_size, check_z])
    figure()
    (PLOTS / "kz_step7_log.txt").write_text(buf.getvalue())
