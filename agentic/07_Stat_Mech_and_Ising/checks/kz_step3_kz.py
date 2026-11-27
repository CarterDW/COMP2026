"""Defects / Kibble-Zurek, step 3: domain walls frozen in by a finite cooling rate.

    NUMBA_NUM_THREADS=4 python checks/kz_step3_kz.py       # resumable: each ramp is saved as it finishes

Protocol (Kibble_Zurek_Plan.md): T(t) = T_c (1 - t / tau_Q), equilibrated at T_i = 1.5 T_c (t = -tau_Q/2),
crossing T_c at t = 0, with the step-1 engine (checkerboard Glauber). L = 512, 30 replicas per tau_Q =
30, 100, 300, 1000, 3000, 10000, and 6 replicas at tau_Q = 30000 for the signature snapshots. Along each
ramp: S(k, t) = |FFT s|^2 / N (per replica, radially binned at the lattice's k resolution 2 pi / L up to
64 k_min, coarser beyond), the correlation length xi_2 and the excess energy Delta u = u - u_Onsager(T(t)).
xi_2 is the second-moment length, xi^2 = -d ln S / d k^2 at k -> 0, from a fit of 1/S(k) = (1 + xi^2 k^2)/chi
over 0 < k <= 1/xi (iterated). The plan's two-point formula sqrt(S(0)/S(k_min) - 1) / (2 sin(k_min/2)) is
the same quantity but unusable at L = 512 >> xi: S(0) and S(k_min) differ by (k_min xi)^2 ~ 0.4% while each
mode's |FFT|^2 fluctuates by 100%, so the first run gave noise (zeros and +-40). Errors: jackknife over
replicas.
Kibble-Zurek: xi_hat ~ tau_Q^a with a = nu / (1 + z nu): 0.316 for z = 2.167, 0.320 +/- 0.003 for step 2's
z = 2.121; t_hat ~ tau_Q^(1 - a). Here t_hat = tau_Q^(1 - a) exactly (prefactor 1).
Checks:
- Exponent: the slope of log xi_2(t = 0) vs log tau_Q over the ramps that are neither saturated nor finite-
  size limited (tau_Q = 100 - 3000; xi_hat < L/10 for all of them), within 3 sigma of 0.316 or of 0.320.
- Collapse: xi_2(t)/tau_Q^a against t/tau_Q^(1-a) for t/t_hat in [-2, 1]: the spread between ramps
  (rms of log xi on a common grid) shrinks by at least 3x relative to plotting xi_2 against t / tau_Q.
- Where it fails: fast ramps (tau_Q = 3, 10, added because tau_Q = 30 still sat on the power law) leave
  the power law, since xi can't fall below what the ramp starts from; the slowest ramp rerun at L = 128
  (240 replicas; the first try with 30 had a +-8 error) differs from L = 512 by more than 2 sigma.
- Hubble cooling: T(t) = T_c (t_c / t)^(1/2) with t_c = tau_Q / 2 = 500 has the same slope at T_c as the
  tau_Q = 1000 ramp, so xi_2 at T = T_c must match within 3 sigma.
Outputs: plots/kz_step3_kz.png (signature: four snapshots at t_hat, rescaled by xi_hat, over the collapse),
plots/kz_step3_checks.png, plots/kz_step3_log.txt, plots/kz_step3_data/*.npz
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
from PIL import Image

import lattice
from checks._runner import run

PLOTS = ROOT / "checks" / "plots"
DATA = PLOTS / "kz_step3_data"
DATA.mkdir(exist_ok=True)
TC = lattice.T_C
A_REF, A_STEP2, A_STEP2_ERR = 0.316, 0.320, 0.003
L_BIG = 512
FAST = [(3, 30), (10, 30)]
RAMPS = [(30, 30), (100, 30), (300, 30), (1000, 30), (3000, 30), (10000, 30), (30000, 6)]
SNAP_TQ = (30, 300, 3000, 30000)
UP, DOWN = np.array([232, 176, 74]) / 255, np.array([59, 111, 182]) / 255
NFINE, NBINS = 64, 64


def t_hat(tq):
    return tq ** (1 - A_REF)


def kgrid(L):
    kx = np.fft.fftfreq(L) * 2 * np.pi
    ky = np.fft.rfftfreq(L) * 2 * np.pi
    k = np.hypot(kx[:, None], ky[None, :])
    w = np.where(ky[None, :] == 0, 1.0, 2.0) * np.ones_like(k)               # rfft half-plane weights
    km = 2 * np.pi / L
    fine = np.rint(k / km).astype(int)                                       # shell n: |k| ~ n k_min
    edges = np.linspace(0, np.pi, NBINS + 1)
    coarse = np.clip(np.digitize(k, edges) - 1, 0, NBINS - 1)
    return k, w, fine, coarse


def measure(s, T):
    """Per replica: S(0), fine shells S(n k_min) for n = 1..NFINE, u; and the replica-mean coarse radial S(k)."""
    R, L, _ = s.shape
    f = np.fft.rfft2(s.astype(np.float32))
    S = (np.abs(f) ** 2) / (L * L)
    k, w, fine, coarse = kgrid(L)
    m = (fine >= 1) & (fine <= NFINE)
    idx, ww = fine[m] - 1, w[m]
    with np.errstate(invalid="ignore"):                                    # shells past k = pi sqrt(2) are empty at small L
        Sf = np.stack([np.bincount(idx, S[r][m] * ww, NFINE) for r in range(R)]) / np.bincount(idx, ww, NFINE)
    Sm = S.mean(0).ravel()
    rad = np.bincount(coarse.ravel(), Sm * w.ravel(), NBINS) / np.maximum(np.bincount(coarse.ravel(), w.ravel(), NBINS), 1)
    return S[:, 0, 0], Sf, lattice.ising_energy(s), rad


def oz_xi(Sb, L):
    """xi from 1/S(k) = (1 + xi^2 k^2) / chi over shells 1 <= n <= max(4, 1/(xi k_min)); Sb (..., NFINE). nan if no fit."""
    km = 2 * np.pi / L
    _, w, fine, _ = kgrid(L)
    nmodes = np.bincount(fine.ravel(), w.ravel(), NFINE + 1)[1:]
    k2 = (km * np.arange(1, NFINE + 1)) ** 2
    Sb = np.atleast_2d(Sb)
    out = np.full(len(Sb), np.nan)
    for i, S in enumerate(Sb):
        nmax = 12
        for _ in range(6):
            sel = slice(0, int(np.clip(nmax, 4, NFINE)))
            y, x, wt = 1 / S[sel], k2[sel], nmodes[sel]
            A = np.stack([np.ones_like(x), x], 1)
            a, b = np.linalg.lstsq(A * np.sqrt(wt)[:, None], y * np.sqrt(wt), rcond=None)[0]
            if a <= 0 or b <= 0:
                out[i] = np.nan
                break
            out[i] = np.sqrt(b / a)
            nmax = 1 / (out[i] * km)
    return out


def xi2(S0, Sf, L):
    """xi_2 (OZ fit on the replica mean) with a jackknife error over replicas. Sf: (..., R, NFINE)."""
    R = Sf.shape[-2]
    shp = Sf.shape[:-2]
    F = Sf.reshape(-1, R, NFINE)
    x = oz_xi(F.mean(1), L)
    jk = np.stack([oz_xi(np.delete(F, r, 1).mean(1), L) for r in range(R)], -1)
    err = np.sqrt((R - 1) / R * np.nansum((jk - np.nanmean(jk, -1, keepdims=True)) ** 2, -1))
    return x.reshape(shp), err.reshape(shp)


def ramp(tq, R, L=L_BIG, kind="linear", seed=0, snap_at=None):
    """One cooling protocol; returns a dict of arrays (saved to DATA). t = 0 is the crossing of T_c."""
    name = DATA / f"{kind}_L{L}_tq{tq}.npz"
    if name.exists():
        return dict(np.load(name))
    t0 = time.time()
    th = t_hat(tq)
    if kind == "linear":
        t_start, t_end = -tq // 2, int(np.ceil(min(tq / 2, 3 * th)))
        T_of = lambda t: TC * (1 - t / tq)
    else:                                          # Hubble: T = T_c sqrt(t_c / t'), t' = t + t_c
        tc = tq / 2
        t_start, t_end = int(np.floor(tc / 2.25 - tc)), int(np.ceil(3 * th))
        T_of = lambda t: TC * np.sqrt(tc / (t + tc))
    grid = np.unique(np.concatenate([np.linspace(t_start, t_end, 40), th * np.linspace(-3, 3, 41)]).round().astype(int))
    grid = grid[(grid >= t_start) & (grid <= t_end)]
    lattice.seed(seed + tq)
    s = np.where(np.random.default_rng(seed + tq).random((R, L, L)) < 0.5, 1, -1).astype(np.int8)
    beta = np.full(R, 1 / T_of(t_start))
    for _ in range(300):                           # equilibrate at T_i (tau ~ 10 sweeps at 1.5 T_c)
        lattice.ising_sweep(s, beta)
    out = {k: [] for k in ("t", "T", "S0", "Sk", "u", "rad")}
    snap = None
    t = t_start
    for target in grid:
        while t < target:
            beta[:] = 1 / T_of(t + 0.5)            # temperature at the middle of the sweep
            lattice.ising_sweep(s, beta)
            t += 1
        S0, Sk, u, rad = measure(s, T_of(t))
        for k_, v in zip(out, (t, T_of(t), S0, Sk, u, rad)):
            out[k_].append(v)
        if snap_at is not None and snap is None and t >= snap_at:
            snap = s[0].copy()
    res = {k: np.array(v) for k, v in out.items()}
    res.update(tq=tq, L=L, R=R, t_hat=th, secs=time.time() - t0)
    if snap is not None:
        res["snap"] = snap
    np.savez(name, **res)
    print(f"    {kind} L = {L}, tau_Q = {tq}, R = {R}: {len(grid)} measurements, {time.time() - t0:.0f} s", flush=True)
    return res


def at_crossing(r):
    k = int(np.argmin(np.abs(r["t"])))
    return xi2(r["S0"][k], r["Sk"][k], int(r["L"]))


RES = {}


def check_runs():
    for tq, R in RAMPS:
        RES[tq] = ramp(tq, R, snap_at=t_hat(tq) if tq in SNAP_TQ else None)
    for tq, R in FAST:
        RES[tq] = ramp(tq, R)
    RES["L128"] = ramp(10000, 240, L=128)
    RES["hubble"] = ramp(1000, 30, kind="hubble")
    rows = [f"tau_Q = {tq}: xi_2(0) = {at_crossing(RES[tq])[0]:.2f} +/- {at_crossing(RES[tq])[1]:.2f}" for tq, _ in RAMPS]
    return True, "; ".join(rows)


def check_exponent():
    tq = np.array([t for t, _ in RAMPS if 100 <= t <= 3000], float)
    x = np.array([at_crossing(RES[int(t)]) for t in tq])
    w = x[:, 0] / x[:, 1]
    A = np.stack([np.log(tq), np.ones_like(tq)], 1)
    cov = np.linalg.inv(A.T @ (A * w[:, None] ** 2))
    p = cov @ A.T @ (w ** 2 * np.log(x[:, 0]))
    a, ea = p[0], np.sqrt(cov[0, 0])
    RES["fit"] = (a, ea, p[1])
    ok = abs(a - A_REF) < 3 * ea or abs(a - A_STEP2) < 3 * np.hypot(ea, A_STEP2_ERR)
    big = max(at_crossing(RES[int(t)])[0] for t in tq)
    return ok, (f"a = {a:.3f} +/- {ea:.3f} from tau_Q = 100-3000 (largest xi_hat {big:.1f} = L/{L_BIG / big:.0f}); "
                f"expected {A_REF} (z = 2.167) or {A_STEP2} +/- {A_STEP2_ERR} (step 2's z)")


def common_spread(xs, ys, lo, hi):
    grid = np.linspace(lo, hi, 25)
    Y = np.array([np.interp(grid, x, y, left=np.nan, right=np.nan) for x, y in zip(xs, ys)])
    return np.sqrt(np.nanmean(np.nanvar(np.log(Y), 0)))


def check_collapse():
    tqs = [t for t, _ in RAMPS if 100 <= t <= 10000]
    xs, ys, xu = [], [], []
    for tq in tqs:
        r = RES[tq]
        x, _ = xi2(r["S0"], r["Sk"], L_BIG)
        m = (r["t"] / t_hat(tq) >= -2) & (r["t"] / t_hat(tq) <= 1)
        xs.append(r["t"][m] / t_hat(tq)); ys.append(x[m] / tq ** A_REF); xu.append((r["t"][m] / tq, x[m]))
    after = common_spread(xs, ys, -2, 1)
    # before: xi_2 against t / tau_Q (the same temperature), unscaled, on the overlap of the ranges
    lo = max(x[0].min() for x in xu); hi = min(x[0].max() for x in xu)
    before = common_spread([x for x, _ in xu], [y for _, y in xu], lo, hi)
    ok = after < before / 3
    return ok, (f"rms spread of log xi_2 between tau_Q = 100-10000: {before:.3f} against T alone, {after:.3f} after "
                f"rescaling by tau_Q^{A_REF} and t / tau_Q^{1 - A_REF:.3f} (t/t_hat in [-2, 1])")


def check_failures():
    a, ea, c = RES["fit"]
    pred = lambda tq: np.exp(c) * tq ** a
    parts, sat = [], []
    for tq in (3, 10, 30):
        x, e = at_crossing(RES[tq])
        sat.append((x - pred(tq)) / e)
        parts.append(f"tau_Q = {tq}: xi_2(0) = {x:.2f} +/- {e:.2f} vs power law {pred(tq):.2f} ({sat[-1]:+.1f} sigma)")
    x128, e128 = at_crossing(RES["L128"])
    x512, e512 = at_crossing(RES[10000])
    fs = (x128 - x512) / np.hypot(e512, e128)
    ok = abs(sat[0]) > 2 and abs(fs) > 2
    return ok, ("; ".join(parts) + f"; tau_Q = 10000: L = 512 gives {x512:.2f} +/- {e512:.2f}, L = 128 (240 replicas) "
                f"{x128:.2f} +/- {e128:.2f} ({fs:+.1f} sigma; xi_hat = L/{128 / x512:.1f})")


def check_hubble():
    xh, eh = at_crossing(RES["hubble"])
    xl, el = at_crossing(RES[1000])
    z = (xh - xl) / np.hypot(eh, el)
    return abs(z) < 3, (f"xi_2 at T_c: Hubble cooling {xh:.2f} +/- {eh:.2f}, linear ramp tau_Q = 1000 {xl:.2f} +/- {el:.2f} "
                        f"({z:+.1f} sigma)")


def render(s):
    return np.where((s > 0)[..., None], UP, DOWN)


def figures():
    a, ea, c = RES["fit"]
    # signature figure: snapshots at t_hat, windows of the same size in units of xi_hat, over the collapse
    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.28, wspace=0.08)
    xh = {tq: at_crossing(RES[tq])[0] for tq in SNAP_TQ}
    win = {tq: int(round(L_BIG * xh[tq] / xh[30000])) for tq in SNAP_TQ}
    npx = int(np.clip(win[SNAP_TQ[0]], 16, L_BIG))           # every window shown on the smallest one's grid
    for i, tq in enumerate(SNAP_TQ):
        ax = fig.add_subplot(gs[0, i])
        w = int(np.clip(win[tq], 16, L_BIG))
        block = np.array(Image.fromarray(RES[tq]["snap"][:w, :w].astype(np.float32)).resize((npx, npx), Image.BOX))
        ax.imshow(render(np.where(block >= 0, 1, -1)), origin="lower", interpolation="nearest")
        ax.set(xticks=[], yticks=[], title=f"τ_Q = {tq}: {w} spins = {w / xh[tq]:.0f} ξ̂\nξ̂ = {xh[tq]:.1f}, t̂ = {t_hat(tq):.0f} sweeps")
    ax = fig.add_subplot(gs[1, :2])
    ax2 = fig.add_subplot(gs[1, 2:])
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(RAMPS)))
    for (tq, _), col in zip(RAMPS, cols):
        r = RES[tq]
        x, e = xi2(r["S0"], r["Sk"], L_BIG)
        m = r["t"] / tq >= -0.5
        ax.plot(r["t"][m] / tq, x[m], "-", color=col, lw=1.4, label=f"τ_Q = {tq}")
        ax2.plot(r["t"] / t_hat(tq), x / tq ** A_REF, "-", color=col, lw=1.4, label=f"τ_Q = {tq}")
    ax.set(yscale="log", xlabel=r"$t / \tau_Q$  (= 1 − T/T$_c$)", ylabel=r"$\xi_2$ (lattice spacings)",
           title="Correlation length along the ramp", xlim=(-0.5, 0.3))
    ax.axvline(0, color="gray", ls=":")
    ax.legend(fontsize=8, ncol=2)
    ax2.set(yscale="log", xlabel=r"$t / \hat t$,   $\hat t = \tau_Q^{0.684}$", ylabel=r"$\xi_2 / \tau_Q^{0.316}$",
            title=f"Kibble–Zurek collapse (fit at the crossing: a = {a:.3f} ± {ea:.3f})", xlim=(-3, 3))
    ax2.axvline(0, color="gray", ls=":")
    ax2.legend(fontsize=8, ncol=2)
    fig.suptitle("Kibble–Zurek: walls frozen in at the crossing. Top: one replica at the freeze-out time t̂ for four "
                 "cooling rates, each window 16 ξ̂ wide\nand block-averaged to the same 43 x 43 grid (majority spin), "
                 "so the patterns are compared on the scale ξ̂.", fontsize=11)
    fig.savefig(PLOTS / "kz_step3_kz.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    # checks figure: exponent, failures, Hubble
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    tq = np.array(sorted([t for t, _ in RAMPS + FAST]), float)
    X = np.array([at_crossing(RES[int(t)]) for t in tq])
    ax[0].errorbar(tq, X[:, 0], X[:, 1], fmt="o", color="C0", label="L = 512")
    x128 = at_crossing(RES["L128"])
    ax[0].errorbar([10000], [x128[0]], [x128[1]], fmt="s", color="C3", label="L = 128 (finite size)")
    tt = np.geomspace(2, 4e4, 50)
    ax[0].plot(tt, np.exp(c) * tt ** a, "k-", lw=1, label=f"fit τ_Q = 100–3000: a = {a:.3f} ± {ea:.3f}")
    ax[0].plot(tt, np.exp(c) * tt ** a * 0 + np.exp(c) * 1000 ** a * (tt / 1000) ** A_REF, "k:", lw=1, label="a = 0.316")
    ax[0].axhline(L_BIG / 10, color="gray", ls="--", lw=0.8)
    ax[0].text(3, L_BIG / 10 * 1.05, "L/10 (L = 512)", fontsize=8, color="gray")
    ax[0].set(xscale="log", yscale="log", xlabel=r"$\tau_Q$ (sweeps)", ylabel=r"$\xi_2$ at the crossing",
              title=r"Freeze-out length $\hat\xi \propto \tau_Q^{a}$")
    ax[0].legend(fontsize=8)
    for key, lab, col in ((1000, "linear, τ_Q = 1000", "C0"), ("hubble", "Hubble, T ∝ t$^{-1/2}$, t$_c$ = 500", "C1")):
        r = RES[key]
        x, e = xi2(r["S0"], r["Sk"], L_BIG)
        ax[1].errorbar(r["t"], x, e, fmt="-", color=col, lw=1.2, label=lab)
    ax[1].axvline(0, color="gray", ls=":")
    ax[1].set(yscale="log", xlabel="t (crossing at 0)", ylabel=r"$\xi_2$", title="Only the slope at T$_c$ matters",
              xlim=(-300, 100))  # below T_c the OZ form no longer holds
    ax[1].legend(fontsize=8)
    for tq_, col in ((300, "C0"), (3000, "C2"), (10000, "C3")):
        r = RES[tq_]
        u_eq = lattice.onsager_u(np.where(np.abs(r["T"] - TC) < 1e-6, TC * 1.000001, r["T"]))
        du = r["u"].mean(1) - u_eq
        ax[2].plot(r["t"] / t_hat(tq_), du * tq_ ** A_REF, "-", color=col, label=f"τ_Q = {tq_}")
    ax[2].set(xlabel=r"$t / \hat t$", ylabel=r"$\Delta u \cdot \tau_Q^{0.316}$", xlim=(-3, 3),
              title="Excess energy (∝ wall length per site), rescaled")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "kz_step3_checks.png", dpi=110)


if __name__ == "__main__":
    import contextlib
    import io
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s); sys.__stdout__.flush()
            return buf.write(s)

    with contextlib.redirect_stdout(Tee()):
        run("Kibble-Zurek step 3: the crossing (checkerboard Glauber, L = 512)",
            [check_runs, check_exponent, check_collapse, check_failures, check_hubble])
    figures()
    (PLOTS / "kz_step3_log.txt").write_text(buf.getvalue())
