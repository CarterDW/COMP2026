"""Defects / Kibble-Zurek, step 1: the Ising checkerboard engine (lattice.ising_sweep, Glauber acceptance).

    NUMBA_NUM_THREADS=4 python checks/kz_step1_engine.py

Checks:
- Boltzmann, exactly (Glauber at three T, Metropolis at T_c): on a 4 x 4 lattice (2^16 = 65536 states, enumerated), many independent
  replicas each run 60 sweeps from a random start and contribute their final state. The state
  histogram must match exp(-beta E)/Z (chi^2, bins with expected count < 5 pooled). The plan asked for
  3 x 3, but a checkerboard needs even L (with odd L two same-colour sites are neighbours across
  the wrap), so 4 x 4 is the smallest lattice the engine runs on. Power: the same samples tested
  against the distribution at a 3% different temperature must fail.
- Exact energies at L = 64: <u> at T/T_c = 0.8, 0.95, 1.05, 1.3 within 3 sigma of Kaufman's exact
  finite-L value (lattice.kaufman_u, itself checked against 4 x 4 enumeration); Onsager's infinite-L
  value is reported too, and differs from it by 5e-4 at 1.05 T_c, where xi ~ L/6. <|M|> within 3 sigma
  of Yang below T_c (finite-L corrections there are exponentially small); above T_c the infinite-
  lattice value is 0 and a finite lattice gives ~ sqrt(chi / N), so it is not compared.
  Errors from the scatter of 64 independent replica means, cross-checked against the autocorrelation-
  corrected error (inference.autocorr_time, notebook 06) averaged over 8 replicas.
  History: the first run used 16 replicas and compared u with Onsager; it failed at 0.95 T_c (-3.6
  sigma) and 1.05 T_c (-2.8). At 1.05 the gap is the finite-size correction (-1.0 sigma from Kaufman);
  at 0.95 the 16-replica error was half the tau-corrected one, and three 64-replica reruns gave
  -0.6, +1.1, +1.0 sigma: a small-sample error estimate, not an engine bug.
- The notebook's Ising class (notebooks/07, single-spin random-site Metropolis) at L = 16 gives the
  same <u> and <|M|> within 3 sigma at T = 2.0 and 2.6.
- Coarsening rule: after a quench from random spins to 0.5 T_c (L = 256, 8 replicas), the excess wall
  density of the checkerboard engine must fall like that of random-site Metropolis (the textbook single-
  spin dynamics): local log-log slopes over t = 8..256 within 0.08 of each other and of -1/2.
  History: the engine was first written with Metropolis acceptance. It passed every equilibrium check,
  but its quench movie coarsened as t^-0.75: a checkerboard flips all zero-cost spins of a sublattice
  together, deterministically, so kinks run ballistically. Glauber (heat-bath) acceptance fixes it and
  is now the engine's default; Metropolis is kept only for this comparison.
- Benchmark: spin updates per second, used to size steps 2-3.
Outputs: plots/kz_step1_engine.png, plots/kz_step1_log.txt
"""

import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "06_Statistics_and_Monte_Carlo"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange
from scipy import stats

import lattice
from inference import autocorr_time
from checks._runner import run

PLOTS = ROOT / "checks" / "plots"
FIG = {}
LOG = []


def note(s):
    print(s, flush=True)
    LOG.append(s)


# ---- 1. Boltzmann distribution on 4 x 4 ------------------------------------------------------------------

def enumerate_4x4():
    codes = np.arange(2 ** 16)
    s = (((codes[:, None] >> np.arange(16)) & 1) * 2 - 1).reshape(-1, 4, 4).astype(np.int8)
    return lattice.ising_energy(s) * 16, np.abs(s.sum(axis=(1, 2)))


def chi2_pooled(obs, exp):
    big = exp >= 5
    o = np.append(obs[big], obs[~big].sum())
    e = np.append(exp[big], exp[~big].sum())
    if e[-1] < 5:
        o, e = o[:-1], e[:-1]
    chi2 = ((o - e) ** 2 / e).sum()
    return chi2, len(o) - 1, stats.chi2.sf(chi2, len(o) - 1)


def check_kaufman_4x4():
    """The exact finite-L reference used below reproduces brute-force enumeration of all 4 x 4 states."""
    E, _ = enumerate_4x4()
    worst = 0.0
    for T in (1.8, lattice.T_C * 1.001, 3.5):
        w = np.exp(-(E - E.min()) / T)
        worst = max(worst, abs((E * w).sum() / w.sum() / 16 - lattice.kaufman_u(T, 4)))
    return worst < 1e-8, f"max |u_enumerated - u_Kaufman| = {worst:.1e} over T = 1.8, 1.001 T_c, 3.5"


def check_boltzmann_4x4():
    E, _ = enumerate_4x4()
    R, n_sweeps = 1_000_000, 60
    rows, worst = [], 1.0
    for glauber, T in [(True, 1.8), (True, lattice.T_C), (True, 3.5), (False, lattice.T_C)]:
        lattice.seed(11)
        s = np.where(np.random.default_rng(11).random((R, 4, 4)) < 0.5, 1, -1).astype(np.int8)
        beta = np.full(R, 1 / T)
        for _ in range(n_sweeps):
            lattice.ising_sweep(s, beta, glauber)
        code = ((s.reshape(R, 16) > 0) * (1 << np.arange(16))).sum(1)
        obs = np.bincount(code, minlength=2 ** 16).astype(float)

        def expected(t):
            w = np.exp(-(E - E.min()) / t)
            return R * w / w.sum()

        chi2, dof, p = chi2_pooled(obs, expected(T))
        _, _, p_wrong = chi2_pooled(obs, expected(1.03 * T))
        rows.append(f"{'Glauber' if glauber else 'Metropolis'} T = {T:.3f}: chi^2 = {chi2:.0f} for {dof} dof (p = {p:.2f}); vs 1.03 T: p = {p_wrong:.1e}")
        worst = min(worst, p)
        if glauber:
            FIG.setdefault("boltz", []).append((T, obs, expected(T)))
        ok_power = p_wrong < 1e-3
        if not ok_power:
            worst = 0.0
    return worst > 0.001, "; ".join(rows)


# ---- 2. Onsager and Yang at L = 64 -------------------------------------------------------------------------

def simulate(L, T, R, n_warm, n_meas, seed, ordered):
    lattice.seed(seed)
    beta = np.full(R, 1 / T)
    s = np.ones((R, L, L), np.int8) if ordered else \
        np.where(np.random.default_rng(seed).random((R, L, L)) < 0.5, 1, -1).astype(np.int8)
    for _ in range(n_warm):
        lattice.ising_sweep(s, beta)
    u, m = np.empty((n_meas, R)), np.empty((n_meas, R))
    for n in range(n_meas):
        lattice.ising_sweep(s, beta)
        u[n], m[n] = lattice.ising_energy(s), np.abs(lattice.ising_mag(s))
    return u, m


def mean_err(x):
    """Mean and error from the scatter of the R replica means; also the tau-corrected error (tau from 8 replicas)."""
    rm = x.mean(0)
    pick = range(0, x.shape[1], max(1, x.shape[1] // 8))
    tau = np.mean([autocorr_time(x[:, r]) for r in pick])
    e_tau = np.mean(x.std(0)) * np.sqrt(tau / len(x)) / np.sqrt(len(rm))
    return rm.mean(), rm.std(ddof=1) / np.sqrt(len(rm)), e_tau, tau


def check_exact_L64():
    L, R, n_warm, n_meas = 64, 64, 4000, 20000
    rows, ok = [], True
    res = []
    for f in (0.8, 0.95, 1.05, 1.3):
        T = f * lattice.T_C
        u, m = simulate(L, T, R, n_warm, n_meas, seed=int(100 * f), ordered=f < 1)
        U, eU, eU_tau, tauU = mean_err(u)
        M, eM, eM_tau, tauM = mean_err(m)
        uK = lattice.kaufman_u(T, L)
        zu = (U - uK) / eU
        part = (f"T/Tc = {f}: u {U:.5f} +/- {eU:.5f} (Kaufman L = {L}: {uK:.5f}, {zu:+.1f} sigma; Onsager "
                f"{lattice.onsager_u(T):.5f}, {(U - lattice.onsager_u(T)) / eU:+.1f} sigma; tau_int {tauU:.0f})")
        ok &= abs(zu) < 3
        if f < 1:
            zm = (M - lattice.yang_m(T)) / eM
            part += f", |M| {M:.5f} +/- {eM:.5f} (Yang {lattice.yang_m(T):.5f}, {zm:+.1f} sigma; tau_int {tauM:.0f})"
            ok &= abs(zm) < 3
        else:
            part += f", |M| {M:.4f} (finite-L, not compared)"
        ratio = eU / eU_tau
        part += f"; replica/tau error {ratio:.2f}"
        rows.append(part)
        res.append((f, U, eU, M, eM, uK))
    FIG["onsager"] = res
    for r in rows:
        note("    " + r)
    return ok, f"L = {L}, {R} replicas x {n_meas} sweeps per T; worst |z| reported above (all < 3: {ok})"


# ---- 3. The notebook's class at L = 16 ------------------------------------------------------------------

def notebook_ising():
    nb = json.load(open(ROOT.parents[1] / "notebooks" / "07_Stat_Mech_and_Ising.ipynb"))
    ns = {"np": np}
    for k in (4, 5, 9):
        exec("".join(nb["cells"][k]["source"]), ns)
    return ns["Ising"]


def check_notebook_L16():
    Ising = notebook_ising()
    rows, ok = [], True
    for T in (2.0, 2.6):
        sim = Ising(16, 1.0, T, np.random.default_rng(int(10 * T)), start="up")
        for _ in range(500):
            sim.sweep()
        n = 4000
        u, m = np.empty(n), np.empty(n)
        for k in range(n):
            sim.sweep()
            u[k], m[k] = sim.E / sim.N, abs(sim.Mtot) / sim.N
        nb_u, nb_m = u.mean(), m.mean()
        nb_eu = u.std() * np.sqrt(autocorr_time(u) / n)
        nb_em = m.std() * np.sqrt(autocorr_time(m) / n)
        eu_, em_ = simulate(16, T, 64, 2000, 10000, seed=int(10 * T), ordered=True)
        U, eU, _, _ = mean_err(eu_)
        M, eM, _, _ = mean_err(em_)
        zu = (U - nb_u) / np.hypot(eU, nb_eu)
        zm = (M - nb_m) / np.hypot(eM, nb_em)
        ok &= abs(zu) < 3 and abs(zm) < 3
        rows.append(f"T = {T}: u engine {U:.4f} +/- {eU:.4f} vs notebook {nb_u:.4f} +/- {nb_eu:.4f} ({zu:+.1f} sigma); "
                    f"|M| {M:.4f} vs {nb_m:.4f} ({zm:+.1f} sigma)")
    return ok, "; ".join(rows)


# ---- 4. Coarsening: the update rule's dynamics ------------------------------------------------------------

@njit(parallel=True, cache=True)
def random_site_sweep(s, beta):
    """Reference dynamics: L^2 single-spin Metropolis attempts at random sites, per replica (serial in each)."""
    R, L, _ = s.shape
    w4, w8 = np.exp(-4 * beta), np.exp(-8 * beta)
    for r in prange(R):
        for _ in range(L * L):
            i, j = np.random.randint(L), np.random.randint(L)
            x = s[r, i, j] * (s[r, (i + 1) % L, j] + s[r, (i - 1) % L, j] + s[r, i, (j + 1) % L] + s[r, i, (j - 1) % L])
            if x <= 0 or np.random.random() < (w4 if x == 2 else w8):
                s[r, i, j] = -s[r, i, j]


def check_coarsening_rule():
    L, R, T = 256, 8, 0.5 * lattice.T_C
    beta = 1 / T
    rho_eq = (1 + lattice.onsager_u(T) / 2) / 2
    stops = 2 ** np.arange(1, 9)
    curves = {}
    for name in ("checkerboard Glauber", "checkerboard Metropolis", "random-site Metropolis"):
        lattice.seed(3)
        s = np.where(np.random.default_rng(3).random((R, L, L)) < 0.5, 1, -1).astype(np.int8)
        t, row = 0, []
        for st in stops:
            while t < st:
                if name.startswith("random"):
                    random_site_sweep(s, beta)
                else:
                    lattice.ising_sweep(s, np.full(R, beta), name.endswith("Glauber"))
                t += 1
            wx, wy = lattice.ising_walls(s)
            row.append((wx.mean() + wy.mean()) / 2 - rho_eq)
        curves[name] = np.array(row)
    FIG["coarsen"] = (stops, curves)
    slope = {k: np.diff(np.log(v[2:])) / np.diff(np.log(stops[2:])) for k, v in curves.items()}
    g, rs, m = slope["checkerboard Glauber"], slope["random-site Metropolis"], slope["checkerboard Metropolis"]
    ok = np.all(np.abs(g - rs) < 0.08) and np.all(np.abs(g + 0.5) < 0.08)
    return ok, (f"local slopes t = 8..256: Glauber {np.round(g, 2).tolist()}, random-site {np.round(rs, 2).tolist()}; "
                f"checkerboard Metropolis (not used) {np.round(m, 2).tolist()}")


# ---- 5. Benchmark ------------------------------------------------------------------------------------------

def check_benchmark():
    rows, rates = [], {}
    for L, R in ((64, 16), (512, 1), (512, 30)):
        s = np.ones((R, L, L), np.int8)
        beta = np.full(R, 1 / lattice.T_C)
        lattice.ising_sweep(s, beta)
        n = max(5, int(2e9 / (R * L * L) / 10))
        t0 = time.perf_counter()
        for _ in range(n):
            lattice.ising_sweep(s, beta)
        rate = n * R * L * L / (time.perf_counter() - t0)
        rates[(L, R)] = rate
        rows.append(f"L = {L}, R = {R}: {rate / 1e6:.0f} M updates/s")
    FIG["bench"] = rates
    step3 = 30 * 512 ** 2 * 1.5 * (30 + 100 + 300 + 1000 + 3000 + 10000) / rates[(512, 30)]
    rows.append(f"step 3 (L = 512, 30 replicas, tau_Q 30..1e4) would take ~{step3 / 60:.0f} min")
    return rates[(512, 30)] > 5e7, "; ".join(rows)


def figure():
    fig, ax = plt.subplots(1, 5, figsize=(24, 4.4))
    for T, obs, exp in FIG.get("boltz", []):
        ok = exp > 0.5
        ax[0].loglog(exp[ok], obs[ok] + 0.5, ".", ms=2, alpha=0.4, label=f"T = {T:.2f}")
    ax[0].plot([0.5, 3e5], [0.5, 3e5], "k--", lw=0.8)
    ax[0].set(xlabel="expected count, exp(-E/T)/Z", ylabel="observed count (+0.5)",
              title="4 x 4: every one of the 65536 states")
    ax[0].legend(fontsize=8, markerscale=4)
    T = np.linspace(0.6, 1.5, 400) * lattice.T_C
    T = T[np.abs(T - lattice.T_C) > 1e-6]
    ax[2].plot(T / lattice.T_C, lattice.yang_m(T), "k-", lw=1, label="Yang (L = infinity)")
    ax[1].axhspan(-3, 3, color="0.9")
    ax[1].axhline(0, color="k", lw=0.8)
    for n, (f, U, eU, M, eM, uK) in enumerate(FIG.get("onsager", [])):
        ax[1].plot(f - 0.006, (U - uK) / eU, "o", color="C3", ms=7, label="vs Kaufman (exact, L = 64)" if n == 0 else None)
        ax[1].plot(f + 0.006, (U - lattice.onsager_u(f * lattice.T_C)) / eU, "s", mfc="none", color="k", ms=7,
                   label="vs Onsager (L = infinity)" if n == 0 else None)
        ax[2].errorbar(f, M, eM, fmt="o", color="C0" if f < 1 else "C1", ms=5)
    ax[1].set(xlabel="T / T_c", ylabel="(u_measured - u_exact) / error", xlim=(0.7, 1.4),
              title="L = 64 energy: residuals in sigma (gray: 3 sigma)")
    ax[2].set(xlabel="T / T_c", ylabel="<|M|>", title="L = 64 vs Yang (orange: finite-L, above T_c)")
    ax[1].legend(fontsize=8)
    ax[2].legend(fontsize=8)
    if "coarsen" in FIG:
        stops, curves = FIG["coarsen"]
        for (k, v), st in zip(curves.items(), ("o-", "s--", "^:")):
            ax[3].loglog(stops, v, st, ms=4, label=k)
        ax[3].loglog(stops, curves["random-site Metropolis"][2] * (stops / stops[2]) ** -0.5, "k-", lw=0.6,
                     label=r"$\propto t^{-1/2}$")
        ax[3].set(xlabel="sweeps after a quench to 0.5 T_c", ylabel="excess wall density",
                  title="dynamics: checkerboard Metropolis is wrong")
        ax[3].legend(fontsize=8)
    if "bench" in FIG:
        k = list(FIG["bench"])
        ax[4].bar([f"L={L}\nR={R}" for L, R in k], [FIG["bench"][x] / 1e6 for x in k], color="C2")
        ax[4].set(ylabel="million spin updates / s", title="benchmark, Glauber (4 threads)")
    fig.tight_layout()
    fig.savefig(PLOTS / "kz_step1_engine.png", dpi=110)


if __name__ == "__main__":
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fails = run("Kibble-Zurek step 1: the Ising checkerboard engine",
                    [check_kaufman_4x4, check_boltzmann_4x4, check_exact_L64, check_notebook_L16, check_coarsening_rule,
                     check_benchmark])
    out = buf.getvalue()
    print(out)
    figure()
    (PLOTS / "kz_step1_log.txt").write_text(out)
