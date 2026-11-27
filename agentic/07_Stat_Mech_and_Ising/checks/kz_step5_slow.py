"""Defects / Kibble-Zurek, step 5: a slow quench into the ordered phase. What survives?

    NUMBA_NUM_THREADS=4 python checks/kz_step5_slow.py        # resumable: ramps saved to plots/kz_step5_data/

Step 3's ramp continued: T(t) = T_c (1 - t / tau_Q) from 1.5 T_c (t = -tau_Q/2) down to T_f = 0.5 T_c at
t_end = tau_Q/2 (checkerboard Glauber, L = 1024, 4 replicas; tau_Q = 10 ... 10^4). Along the ramp: l = 2 pi/<k>
and the wall density Delta u = u - u_Onsager(T(t)); "what survives" is the value at t_end.
Checks:
- Just after the crossing l follows step 3's KZ scaling (l / tau_Q^0.316 vs t/t_hat collapses for t <~ t_hat),
  and later it grows like step 4's coarsening. The exponent of l_end(tau_Q) sits between 0.316 and 0.5
  (fit over the ramps whose l_end < L/8).
- Two-regime model with no new parameters: freeze-out at t_hat with the KZ wall density
  Delta u(t_hat) = B tau_Q^-0.316 (B from step 3's collapsed Delta u at t = t_hat), then Allen-Cahn growth at
  0.5 T_c, (1/Delta u)^2 = C^2 t (C from step 4): (1/Delta u_end)^2 = (tau_Q^0.316 / B)^2 + C^2 (t_end - t_hat).
  It should predict Delta u_end within a factor 1.5 for every tau_Q. Also compared: Biroli, Cugliandolo &
  Sicilia (PRE 81, 050101, 2010; arXiv:1001.0693, scaling form R = xi_eq(T(t)) f(t / tau_eq(T(t))), checked
  from the arXiv HTML), whose defect number at t ~ tau_Q falls as tau_Q^(-d/z_d) = tau_Q^-1, i.e. wall density
  ~ 1/R ~ tau_Q^-1/2 for slow ramps.
- Finite size: tau_Q = 1000 at L = 512 gives the same Delta u_end within 10%.
- The cosmology lesson: the naive KZ estimate B tau_Q^-0.316 overcounts the surviving walls by a factor that
  grows with tau_Q (reported).
Outputs: plots/kz_step5_slow.png, plots/kz_step5_log.txt
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checks"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import lattice
from checks._runner import run
from kz_step4_coarsening import radial_S, ell

PLOTS = ROOT / "checks" / "plots"
DATA = PLOTS / "kz_step5_data"
DATA.mkdir(exist_ok=True)
TC = lattice.T_C
A = 0.316
TQS = (10, 30, 100, 300, 1000, 3000, 10000)
RES = {}


def u_eq(T):
    T = np.where(np.abs(T - TC) < 1e-6, TC * 1.000001, T)
    return lattice.onsager_u(T)


def ramp(tq, L=1024, R=4):
    name = DATA / f"ramp_L{L}_tq{tq}.npz"
    if name.exists():
        return dict(np.load(name))
    th = tq ** (1 - A)
    t_start, t_end = -tq // 2, tq // 2
    grid = np.unique(np.concatenate([np.linspace(t_start, t_end, 30), np.geomspace(1, t_end, 30),
                                     th * np.linspace(-2, 2, 21)]).round().astype(int))
    grid = grid[(grid >= t_start) & (grid <= t_end)]
    lattice.seed(500 + tq)
    s = np.where(np.random.default_rng(500 + tq).random((R, L, L)) < 0.5, 1, -1).astype(np.int8)
    beta = np.full(R, 1 / (1.5 * TC))
    for _ in range(300):
        lattice.ising_sweep(s, beta)
    T_of = lambda t: TC * (1 - t / tq)
    out = {"t": [], "T": [], "ell": [], "du": []}
    t = t_start
    for target in grid:
        while t < target:
            beta[:] = 1 / T_of(t + 0.5)
            lattice.ising_sweep(s, beta)
            t += 1
        kr, Sr = radial_S(s)
        out["t"].append(t); out["T"].append(T_of(t)); out["ell"].append(ell(kr, Sr))
        out["du"].append(lattice.ising_energy(s).mean() - u_eq(T_of(t)))
    res = {k: np.array(v) for k, v in out.items()}
    res.update(tq=tq, L=L)
    np.savez(name, **res)
    print(f"    tau_Q = {tq}, L = {L}: l_end = {res['ell'][-1]:.1f}, Delta u_end = {res['du'][-1]:.4f}", flush=True)
    return res


def amplitudes():
    """B from step 3 (Delta u * tau_Q^0.316 at t = t_hat, mean over tau_Q = 300-10000); C from step 4."""
    d3 = ROOT / "checks" / "plots" / "kz_step3_data"
    Bs = []
    for tq in (300, 1000, 3000, 10000):
        r = np.load(d3 / f"linear_L512_tq{tq}.npz")
        du = r["u"].mean(1) - u_eq(r["T"])
        Bs.append(np.interp(tq ** (1 - A), r["t"], du) * tq ** A)
    c = np.load(ROOT / "checks" / "plots" / "kz_step4_data" / "coarsen_L512.npz")
    t_hi = c["t"][np.argmax(c["ell"] > 512 / 8)]
    m = (c["t"] >= 10) & (c["t"] <= t_hi)
    C2 = np.mean((1 / c["du"][m]) ** 2 / c["t"][m])
    return np.mean(Bs), np.std(Bs), np.sqrt(C2)


def check_runs():
    for tq in TQS:
        RES[tq] = ramp(tq)
    RES["L512"] = ramp(1000, L=512, R=16)
    return True, "; ".join(f"tau_Q = {tq}: l_end = {RES[tq]['ell'][-1]:.1f}" for tq in TQS)


def check_exponent():
    tq = np.array(TQS, float)
    le = np.array([RES[t]["ell"][-1] for t in TQS])
    du = np.array([RES[t]["du"][-1] for t in TQS])
    ok_fs = le < 1024 / 8
    n_l = np.polyfit(np.log(tq[ok_fs]), np.log(le[ok_fs]), 1)[0]
    n_u = np.polyfit(np.log(tq[ok_fs]), np.log(1 / du[ok_fs]), 1)[0]
    slow = tq >= 300                        # Delta u_end has no finite-size effect (check_finite_size)
    n_slow = np.polyfit(np.log(tq[slow]), np.log(1 / du[slow]), 1)[0] if slow.sum() >= 2 else np.nan
    RES["exp"] = (n_l, n_u, ok_fs)
    ok = 0.316 < n_l < 0.5 and 0.316 < n_u < 0.55
    return ok, (f"over tau_Q = {int(tq[ok_fs].min())}-{int(tq[ok_fs].max())} (l_end < L/8): l_end ~ tau_Q^{n_l:.3f}, "
                f"1/Delta u_end ~ tau_Q^{n_u:.3f}; slow ramps only (tau_Q >= 300): {n_slow:.3f}. KZ 0.316, "
                f"coarsening / Biroli et al. 0.5")


def check_model():
    B, eB, C = amplitudes()
    RES["amp"] = (B, C)
    rows, ok = [], True
    pred = {}
    for tq in TQS:
        th = tq ** (1 - A)
        inv2 = (tq ** A / B) ** 2 + C ** 2 * (tq / 2 - th)
        pred[tq] = 1 / np.sqrt(inv2)
        ratio = RES[tq]["du"][-1] / pred[tq]
        ok &= 1 / 1.5 < ratio < 1.5
        rows.append(f"{tq}: {ratio:.2f}")
    RES["pred"] = pred
    return ok, (f"B = {B:.3f} +/- {eB:.3f} (step 3), C = {C:.3f} (step 4); measured / predicted Delta u_end by tau_Q: "
                + ", ".join(rows))


def check_finite_size():
    a, b = RES[1000]["du"][-1], RES["L512"]["du"][-1]
    return abs(a / b - 1) < 0.1, f"tau_Q = 1000: Delta u_end = {a:.4f} (L = 1024, 4 replicas) vs {b:.4f} (L = 512, 16 replicas)"


def check_lesson():
    B, C = RES["amp"]
    rows = [f"tau_Q = {tq}: naive KZ / actual = {B * tq ** -A / RES[tq]['du'][-1]:.1f}" for tq in TQS]
    r = [B * tq ** -A / RES[tq]["du"][-1] for tq in TQS]
    return r[-1] > r[0], "; ".join(rows)


def figure():
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(TQS)))
    for tq, col in zip(TQS, cols):
        r = RES[tq]
        m = r["t"] > 0
        ax[0].loglog(r["t"][m] / tq ** (1 - A), 1 / (r["du"][m] * tq ** A), "-", color=col, label=f"τ_Q = {tq}")
    xx = np.geomspace(2, 10, 20)
    ax[0].loglog(xx, 1.1 * xx ** 0.5, "k--", lw=1, label=r"$\propto (t/\hat t)^{1/2}$")
    ax[0].axvline(1, color="gray", ls=":")
    ax[0].set(xlabel=r"$t / \hat t$ (time since the crossing)", ylabel=r"$1 / (\Delta u\, \tau_Q^{0.316})$",
              title="Wall spacing: KZ scaling at first, coarsening later")
    ax[0].legend(fontsize=7, ncol=2)
    tq = np.array(TQS, float)
    du = np.array([RES[t]["du"][-1] for t in TQS])
    B, C = RES["amp"]
    n_l, n_u, ok_fs = RES["exp"]
    ax[1].loglog(tq, du, "o", color="C3", ms=7, label="measured, end of ramp (0.5 T$_c$)")
    ax[1].loglog(tq, [RES["pred"][t] for t in TQS], "s-", mfc="none", color="k", label="two-regime model (steps 3 + 4)")
    ax[1].loglog(tq, B * tq ** -A, "--", color="C0", label=r"naive KZ: $B\,\tau_Q^{-0.316}$")
    ax[1].loglog(tq, du[3] * (tq / tq[3]) ** -0.5, ":", color="C2", label=r"$\tau_Q^{-1/2}$ (Biroli et al.)")
    ax[1].loglog([1000], [RES["L512"]["du"][-1]], "x", color="C1", ms=9, label="τ_Q = 1000 at L = 512")
    ax[1].set(xlabel=r"$\tau_Q$", ylabel=r"wall density $\Delta u$ at the end", title="What survives the ramp")
    ax[1].legend(fontsize=8)
    ax[2].semilogx(tq, B * tq ** -A / du, "o-", color="C0")
    ax[2].set(xlabel=r"$\tau_Q$", ylabel="naive KZ walls / walls that survive", title="The cosmology lesson: KZ overcounts",
              ylim=(0, None))
    fig.tight_layout()
    fig.savefig(PLOTS / "kz_step5_slow.png", dpi=110)


if __name__ == "__main__":
    import contextlib
    import io
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s); sys.__stdout__.flush()
            return buf.write(s)

    with contextlib.redirect_stdout(Tee()):
        run("Kibble-Zurek step 5: slow quench into the ordered phase",
            [check_runs, check_exponent, check_model, check_finite_size, check_lesson])
    figure()
    (PLOTS / "kz_step5_log.txt").write_text(buf.getvalue())
