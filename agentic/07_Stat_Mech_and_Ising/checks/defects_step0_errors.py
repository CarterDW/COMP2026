"""Defects final arc, step 0: are the KT-warmup stiffness error bars right?

    NUMBA_NUM_THREADS=4 python checks/defects_step0_errors.py

The open item (commit 0608377): at T = 1.4, L = 16, Upsilon = 0.0084 +/- 0.0022 (3.8 sigma from zero),
and two runs disagreed by 2.6 sigma. Those errors are the scatter between 16 replicas, which is right
whatever the autocorrelation, PROVIDED the replicas are independent and equilibrated.

Upsilon is linear in per-sweep quantities, so it is the time mean of
    y_t = (1/2N) [(sum_x cos - beta (sum_x sin)^2) + (sum_y cos - beta (sum_y sin)^2)],
and a blocking analysis of y_t gives an error that does not assume anything about the replicas.

Checks:
  streams      parallel draws: no two prange tasks repeat a stream; whether seed() fixes them
  independence replica time series are uncorrelated with each other
  plateau      the blocked error levels off with block size (else the runs are too short)
  agreement    replica-scatter error and blocked error agree (both estimate the same thing)
  repeats      K independent runs at L = 16 scatter as their errors say (chi^2)
  scaling      Upsilon(T = 1.4) falls towards zero with L (L = 16, 32, 64)
Same protocol as kt_step3_transition.py: ordered start, delta tuned for 200 sweeps then frozen,
2000 warmup sweeps, measurement every 2 sweeps; here 40000 measurement sweeps instead of 6000.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange
from scipy import stats

import lattice
from checks._runner import run

PLOTS = pathlib.Path(__file__).resolve().parent / "plots"
T, R, N_WARM, N_MEAS, EVERY = 1.4, 16, 2000, 40000, 2
K16 = 8                                   # independent runs at L = 16
LS = {16: K16, 32: 2, 64: 2}             # L -> number of independent runs
OLD = (0.0084, 0.0022)                    # the KT-warmup value at L = 16
RES = {}


def series(L, s):
    """(n, R) time series of y_t at T for R replicas, ordered start, seed s."""
    lattice.seed(s)
    beta = np.full(R, 1 / T)
    N = L * L
    th = np.zeros((R, L, L))
    delta = lattice.tune_delta(th, beta)
    for _ in range(N_WARM):
        lattice.xy_sweep(th, beta, delta)
    y = []
    for n in range(N_MEAS):
        lattice.xy_sweep(th, beta, delta)
        if n % EVERY:
            continue
        cx, sx, cy, sy = lattice.xy_bond_sums(th)
        y.append(0.5 * ((cx - beta * sx**2) + (cy - beta * sy**2)) / N)
    return np.array(y)


def blocked(y, sizes):
    """Error of the mean of each replica's series (columns of y) for each block size: (len(sizes), R)."""
    out = []
    for b in sizes:
        nb = len(y) // b
        m = y[:nb * b].reshape(nb, b, -1).mean(1)
        out.append(m.std(0, ddof=1) / np.sqrt(nb))
    return np.array(out)


SIZES = 2 ** np.arange(0, int(np.log2(N_MEAS // EVERY // 32)) + 1)


def data(L):
    if L not in RES:
        runs = []
        for k in range(LS[L]):
            y = series(L, 100 * L + k)
            rep = y.mean(0)                                   # per-replica Upsilon
            eb = blocked(y, SIZES)                            # (sizes, R)
            runs.append({"y": y, "mean": rep.mean(), "err_rep": rep.std(ddof=1) / np.sqrt(R),
                         "err_blk": np.sqrt((eb[-3:].mean(0) ** 2).sum()) / R, "eb": eb})
        RES[L] = runs
    return RES[L]


@njit(parallel=True)
def _draws(n_tasks, n_draw):
    out = np.empty((n_tasks, n_draw))
    for k in prange(n_tasks):
        for i in range(n_draw):
            out[k, i] = np.random.random()
    return out


def check_streams():
    """No two parallel tasks draw the same numbers; and whether lattice.seed() makes parallel draws repeatable.

    Repeatability is not required (the engine says so); repeated streams across tasks would be a bug.
    """
    lattice.seed(1)
    a = _draws(256, 8)
    lattice.seed(1)
    b = _draws(256, 8)
    unique = len(np.unique(a.round(15), axis=0)) == len(a)
    same = np.array_equal(a, b)
    return unique, (f"256 tasks x 8 draws: all task streams distinct = {unique}; "
                    f"seed(1) twice gives identical parallel draws = {same}")


def check_independence():
    """Replicas are uncorrelated: the mean off-diagonal correlation of replica block means (blocks of 512
    samples, well beyond tau_int) is zero within 3 standard errors, at every L."""
    out, ok = [], True
    for L in LS:
        r = []
        for run_ in data(L):
            y = run_["y"]
            nb = len(y) // 512
            m = y[:nb * 512].reshape(nb, 512, -1).mean(1)
            c = np.corrcoef(m.T)
            r.append(c[~np.eye(R, dtype=bool)])
        r = np.concatenate(r)
        se = 1 / np.sqrt(nb * len(data(L)))               # independent pairs give rho ~ N(0, 1/nb)
        z = r.mean() / (se / np.sqrt(R * (R - 1) / 2))
        ok &= abs(z) < 3
        out.append(f"L={L}: mean rho = {r.mean():+.4f} ({z:+.1f} sigma)")
    return ok, "; ".join(out)


def tau_int(L):
    """Integrated autocorrelation time in sweeps, from blocked / unblocked error squared."""
    eb = np.mean([run_["eb"] for run_ in data(L)], 0).mean(1)
    return 0.5 * EVERY * (eb[-3:].mean() / eb[0]) ** 2


def check_plateau():
    """The blocked error reaches a plateau: the last three block sizes agree within 15%, at every L."""
    out, ok = [], True
    for L in LS:
        eb = np.mean([run_["eb"] for run_ in data(L)], 0).mean(1)
        spread = eb[-3:].max() / eb[-3:].min() - 1
        ok &= spread < 0.15
        out.append(f"L={L}: last three within {100 * spread:.0f}%, tau_int = {tau_int(L):.1f} sweeps")
    return ok, "; ".join(out)


def check_agreement():
    """Replica-scatter and blocked errors agree. With R = 16 the replica scatter itself is uncertain by
    1/sqrt(2(R-1)) = 18%, so averaged over the runs at each L the ratio should be within 0.75-1.33."""
    out, ok = [], True
    for L in LS:
        ratio = np.mean([run_["err_rep"] / run_["err_blk"] for run_ in data(L)])
        ok &= 0.75 < ratio < 1.33
        out.append(f"L={L}: replica / blocked = {ratio:.2f}")
    return ok, "; ".join(out)


def check_repeats():
    """K16 independent runs at L = 16 scatter consistently with their errors: chi^2 p-value > 0.01."""
    m = np.array([r["mean"] for r in data(16)])
    e = np.array([r["err_rep"] for r in data(16)])
    w = 1 / e**2
    mu = (w * m).sum() / w.sum()
    chi2 = ((m - mu) ** 2 * w).sum()
    p = stats.chi2.sf(chi2, len(m) - 1)
    return p > 0.01, (f"{len(m)} runs: mean {mu:.4f} +/- {1 / np.sqrt(w.sum()):.4f}, chi^2 = {chi2:.1f} for "
                      f"{len(m) - 1} dof (p = {p:.2f}); the old value was {OLD[0]} +/- {OLD[1]}")


def combined(L):
    rs = data(L)
    w = np.array([1 / r["err_blk"] ** 2 for r in rs])
    return (w * np.array([r["mean"] for r in rs])).sum() / w.sum(), 1 / np.sqrt(w.sum())


def check_scaling():
    """Upsilon(1.4) at L = 32 and 64 is zero within 3 sigma (blocked errors); L = 16 is reported, since a
    nonzero value there would be a finite-size effect the plan allows."""
    out, ok = [], True
    for L in LS:
        m, e = combined(L)
        if L > 16:
            ok &= abs(m) < 3 * e
        out.append(f"L={L}: {m:.5f} +/- {e:.5f} ({m / e:+.1f} sigma)")
    return ok, "; ".join(out)


def plot():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    fig.subplots_adjust(wspace=0.3)
    for L, mk in zip(LS, "s^o"):
        eb = np.mean([r["eb"] for r in data(L)], 0).mean(1)
        ax[0].plot(SIZES * EVERY, eb / eb[0], mk + "-", ms=4, label=f"L = {L}, tau_int = {tau_int(L):.1f} sweeps")
        m, e = combined(L)
        ax[1].errorbar(L, m, e, fmt=mk, ms=6, capsize=3, label=f"L = {L}: {m:.4f} +/- {e:.4f}")
    ax[1].errorbar(16 * 0.93, *OLD, fmt="x", color="gray", capsize=3, label="KT warmup (6000 sweeps)")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xscale("log", base=2)
    rs = data(16)
    ax[2].errorbar(np.arange(len(rs)), [r["mean"] for r in rs], [r["err_rep"] for r in rs], fmt="o", capsize=3,
                   label="replica-scatter error")
    ax[2].errorbar(np.arange(len(rs)) + 0.15, [r["mean"] for r in rs], [r["err_blk"] for r in rs], fmt="s",
                   capsize=3, label="blocked error")
    ax[2].axhspan(OLD[0] - OLD[1], OLD[0] + OLD[1], color="gray", alpha=0.25, label="KT-warmup value")
    ax[2].axhline(0, color="k", lw=0.8)
    for a, title, xl, yl in zip(ax, ["blocking: error of the mean vs block size", "T = 1.4: stiffness vs L",
                                     f"{len(rs)} independent runs, L = 16"],
                                ["block size (sweeps)", "L", "run"],
                                ["blocked error / naive error", r"$\Upsilon$ (T = 1.4)", r"$\Upsilon$ (T = 1.4)"]):
        a.set(title=title, xlabel=xl, ylabel=yl)
        a.legend(fontsize=8)
    ax[0].set_xscale("log", base=2)
    fig.savefig(PLOTS / "defects_step0_errors.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    fails = run("Defects step 0: the stiffness error bars", [check_streams, check_independence, check_plateau,
                                                             check_agreement, check_repeats, check_scaling])
    plot()
    sys.exit(fails)
