"""Defects / Kibble-Zurek, step 2: critical slowing down. Measure z with the step-1 engine (Glauber).

    NUMBA_NUM_THREADS=4 python checks/kz_step2_z.py

At T_c the integrated autocorrelation time of M^2 grows as tau_int ~ L^z. The dynamics is the one every
later step uses (checkerboard Glauber), so this z is the z of the Kibble-Zurek exponent nu/(1 + z nu).
- tau_int(L), L = 8..128: the replica-averaged autocorrelation function of M^2 (each replica an independent
  run of >= 100 tau_int), summed with Sokal's window (c = 5, as inference.autocorr_time); errors by jackknife
  over replicas. Fit log tau = z log L + const, with and without L = 8.
Checks:
- Every run is at least 100 tau_int long.
- Binder crossings: U_L = 1 - <M^4> / (3 <M^2>^2) for L = 8, 16, 32, 64 cross at T_c with U* ~ 0.611, and
  collapse onto one curve against (T - T_c) L^(1/nu) / T_c with nu = 1.
- z within 5% of 2.167 (Nightingale & Bloete 2000), at least for the fit without L = 8.
- Away from T_c (1.3 T_c) tau_int stops growing with L.
Outputs: plots/kz_step2_z.png, plots/kz_step2_log.txt, plots/kz_step2_data.npz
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
TC = lattice.T_C
Z_REF, U_STAR = 2.167, 0.611
RUNS_TC = {8: (64, 50_000), 16: (64, 50_000), 32: (32, 100_000), 64: (16, 200_000), 128: (16, 500_000)}
RUNS_HOT = {16: (32, 20_000), 32: (32, 20_000), 64: (16, 20_000)}
BINDER_L = {8: (32, 20_000), 16: (32, 20_000), 32: (32, 40_000), 64: (16, 60_000)}
BINDER_T = TC * (1 + np.linspace(-0.03, 0.03, 9))
DATA = {}


def series(L, T, R, n_meas, n_warm, seed):
    """M per spin after every sweep, (n_meas, R), from a random start."""
    lattice.seed(seed)
    beta = np.full(R, 1 / T)
    s = np.where(np.random.default_rng(seed).random((R, L, L)) < 0.5, 1, -1).astype(np.int8)
    for _ in range(n_warm):
        lattice.ising_sweep(s, beta)
    m = np.empty((n_meas, R), np.float32)
    for k in range(n_meas):
        lattice.ising_sweep(s, beta)
        m[k] = lattice.ising_mag(s)
    return m


def acf(x):
    """Autocorrelation function of each column of x (n, R), normalised per column, (n, R)."""
    x = x - x.mean(0)
    n = len(x)
    f = np.fft.rfft(x, 2 * n, axis=0)
    c = np.fft.irfft(f * np.conj(f), axis=0)[:n]
    return c / c[0]


def tau_from_acf(rho, c=5):
    tau = 2 * np.cumsum(rho) - 1
    M = np.argmax(np.arange(len(rho)) >= c * tau)
    return tau[M]


def tau_int(x):
    """tau_int of the replica-averaged ACF, with a jackknife error over replicas."""
    rho = acf(x.astype(np.float64))
    R = rho.shape[1]
    t = tau_from_acf(rho.mean(1))
    jk = np.array([tau_from_acf(np.delete(rho, r, 1).mean(1)) for r in range(R)])
    return t, np.sqrt((R - 1) / R * ((jk - jk.mean()) ** 2).sum())


def check_tau_at_tc():
    rows, ok = [], True
    res = {}
    for L, (R, n) in RUNS_TC.items():
        t0 = time.time()
        m = series(L, TC, R, n, n_warm=max(2000, n // 20), seed=L)
        t, e = tau_int(m ** 2)
        res[L] = (t, e, n)
        ok &= n / t >= 100
        rows.append(f"L = {L}: tau_int = {t:.1f} +/- {e:.1f} sweeps, run = {n / t:.0f} tau ({time.time() - t0:.0f} s)")
        print("    " + rows[-1], flush=True)
    DATA["tc"] = res
    return ok, "; ".join(rows)


def fit_z(Ls):
    L = np.array(Ls, float)
    t = np.array([DATA["tc"][k][0] for k in Ls])
    e = np.array([DATA["tc"][k][1] for k in Ls])
    w = t / e                                                      # 1 / error of log tau
    A = np.stack([np.log(L), np.ones_like(L)], 1)
    cov = np.linalg.inv(A.T @ (A * w[:, None] ** 2))
    p = cov @ A.T @ (w ** 2 * np.log(t))
    chi2 = (((A @ p - np.log(t)) * w) ** 2).sum()
    return p[0], np.sqrt(cov[0, 0]), p[1], chi2, len(L) - 2


def check_z():
    out, ok = [], False
    DATA["fits"] = {}
    for Ls in (sorted(DATA["tc"]), sorted(DATA["tc"])[1:]):
        z, ez, c, chi2, dof = fit_z(Ls)
        DATA["fits"][tuple(Ls)] = (z, ez, c)
        dev = (z - Z_REF) / Z_REF
        ok |= abs(dev) < 0.05
        out.append(f"L = {Ls[0]}-{Ls[-1]}: z = {z:.3f} +/- {ez:.3f} ({100 * dev:+.1f}% from {Z_REF}; chi^2 = {chi2:.1f} "
                   f"for {dof} dof)")
    return ok, "; ".join(out)


def check_binder():
    U = {}
    for L, (R, n) in BINDER_L.items():
        rows = []
        for k, T in enumerate(BINDER_T):
            m = series(L, T, R, n, n_warm=n // 10, seed=1000 * L + k).astype(np.float64)
            m2, m4 = (m ** 2).mean(0), (m ** 4).mean(0)
            u = 1 - m4.mean() / (3 * m2.mean() ** 2)
            jk = np.array([1 - np.delete(m4, r).mean() / (3 * np.delete(m2, r).mean() ** 2) for r in range(R)])
            rows.append((u, np.sqrt((R - 1) / R * ((jk - jk.mean()) ** 2).sum())))
        U[L] = np.array(rows)
        print(f"    Binder L = {L} done", flush=True)
    DATA["binder"] = U
    # crossings of successive sizes: linear interpolation of the difference
    Ls = sorted(U)
    cross = []
    for a, b in zip(Ls[:-1], Ls[1:]):
        d = U[b][:, 0] - U[a][:, 0]
        k = np.flatnonzero(np.sign(d[:-1]) != np.sign(d[1:]))
        if len(k):
            k = k[0]
            f = d[k] / (d[k] - d[k + 1])
            Tx = BINDER_T[k] + f * (BINDER_T[k + 1] - BINDER_T[k])
            Ux = U[a][k, 0] + f * (U[a][k + 1, 0] - U[a][k, 0])
            cross.append((a, b, Tx, Ux))
    DATA["cross"] = cross
    # collapse: one cubic in x = (T - T_c) L / T_c through every point, chi^2 per dof
    x = np.concatenate([(BINDER_T - TC) / TC * L for L in Ls])
    y = np.concatenate([U[L][:, 0] for L in Ls])
    e = np.concatenate([U[L][:, 1] for L in Ls])
    big = np.concatenate([np.full(len(BINDER_T), L >= 16) for L in Ls])
    p = np.polyfit(x[big], y[big], 3, w=1 / e[big])
    chi2 = (((np.polyval(p, x[big]) - y[big]) / e[big]) ** 2).sum() / (big.sum() - 4)
    DATA["collapse"] = (p, chi2)
    ok = all(abs(Tx / TC - 1) < 0.005 and abs(Ux - U_STAR) < 0.02 for _, b, Tx, Ux in cross if b >= 32) \
        and len(cross) == len(Ls) - 1 and chi2 < 3
    txt = "; ".join(f"L = {a}/{b} cross at T/T_c = {Tx / TC:.4f}, U = {Ux:.3f}" for a, b, Tx, Ux in cross)
    return ok, txt + f" (U* = {U_STAR}); collapse with nu = 1, L >= 16: chi^2/dof = {chi2:.2f}"


def check_hot():
    res = {}
    for L, (R, n) in RUNS_HOT.items():
        m = series(L, 1.3 * TC, R, n, n_warm=1000, seed=7 + L)
        res[L] = tau_int(m ** 2)
    DATA["hot"] = res
    t = np.array([v[0] for v in res.values()])
    ok = t.max() / t.min() < 1.3
    return ok, "at 1.3 T_c: " + ", ".join(f"L = {L}: tau_int = {v[0]:.2f} +/- {v[1]:.2f}" for L, v in res.items())


def figure():
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    Ls = sorted(DATA["tc"])
    t = np.array([DATA["tc"][L][0] for L in Ls]); e = np.array([DATA["tc"][L][1] for L in Ls])
    ax[0].errorbar(Ls, t, e, fmt="o", color="C0", ms=6, label=r"$T_c$")
    LL = np.geomspace(6, 160, 50)
    for (key, (z, ez, c)), st in zip(DATA["fits"].items(), ("-", "--")):
        ax[0].plot(LL, np.exp(c) * LL ** z, st, color="C3", lw=1.2,
                   label=f"fit L = {key[0]}-{key[-1]}: z = {z:.3f} ± {ez:.3f}")
    if "hot" in DATA:
        hL = sorted(DATA["hot"])
        ax[0].errorbar(hL, [DATA["hot"][L][0] for L in hL], [DATA["hot"][L][1] for L in hL], fmt="s", color="C2",
                       label=r"1.3 $T_c$: no growth")
    ax[0].set(xscale="log", yscale="log", xlabel="L", ylabel=r"$\tau_{int}$ of $M^2$ (sweeps)",
              title=f"Critical slowing down (reference z = {Z_REF})")
    ax[0].legend(fontsize=8)
    U = DATA["binder"]
    for L in sorted(U):
        ax[1].errorbar(BINDER_T / TC, U[L][:, 0], U[L][:, 1], fmt="o-", ms=3, label=f"L = {L}")
        ax[2].errorbar((BINDER_T - TC) / TC * L, U[L][:, 0], U[L][:, 1], fmt="o", ms=3, label=f"L = {L}")
    ax[1].axvline(1, color="gray", ls=":")
    ax[1].axhline(U_STAR, color="gray", ls=":")
    ax[1].set(xlabel=r"$T / T_c$", ylabel=r"Binder cumulant $U_L$", title="The curves cross at $T_c$, at $U^* \\approx 0.611$")
    ax[1].legend(fontsize=8)
    p, chi2 = DATA["collapse"]
    xx = np.linspace(*ax[2].get_xlim(), 200)
    ax[2].plot(xx, np.polyval(p, xx), "k-", lw=0.8, label=fr"one curve (cubic), $\chi^2$/dof = {chi2:.2f}")
    ax[2].set(xlabel=r"$(T - T_c)\, L^{1/\nu} / T_c$, $\nu = 1$", ylabel=r"$U_L$", title="Finite-size scaling collapse")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "kz_step2_z.png", dpi=110)


if __name__ == "__main__":
    import contextlib
    import io
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s)
            sys.__stdout__.flush()
            return buf.write(s)

    with contextlib.redirect_stdout(Tee()):
        fails = run("Kibble-Zurek step 2: critical slowing down (checkerboard Glauber)",
                    [check_tau_at_tc, check_z, check_hot, check_binder])
    figure()
    (PLOTS / "kz_step2_log.txt").write_text(buf.getvalue())
    np.savez(PLOTS / "kz_step2_data.npz", tc=np.array([(L, *v) for L, v in DATA["tc"].items()]),
             hot=np.array([(L, *v) for L, v in DATA["hot"].items()]), binder_T=BINDER_T,
             **{f"binder_{L}": v for L, v in DATA["binder"].items()})
