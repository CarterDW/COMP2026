"""Defects step 4b (new): conserved dynamics. Kawasaki exchanges vs Glauber flips after the same quench.

    NUMBA_NUM_THREADS=4 python checks/kz_step4_kawasaki.py        # resumable: runs saved to plots/kz_step4_data/

Engine: lattice.kawasaki_sweep, spin exchanges on 16 classes of non-touching bonds, Glauber acceptance
(the same rule as the spin-flip engine). One sweep offers every bond (2 L^2 attempts).
Quench: random spins with M = 0 exactly to T = 0.7 T_c. Colder, coarsening is still far from its asymptote
after 2e4 sweeps (local exponent 0.23 at 0.5 T_c vs 0.26 at 0.7 T_c on L = 128, both still rising).
Checks:
- Magnetization is conserved exactly in every sweep (L = 64, 1000 sweeps, 3 temperatures).
- Exact: on 4 x 4, the histogram of the 12870 states with M = 0 matches exp(-E/T)/Z restricted to M = 0
  (3e5 replicas x 1000 sweeps from random M = 0 starts, chi^2 with bins of expected count < 5 pooled).
  The first version used 100 sweeps and failed at T = 2 (p ~ 0): at fixed M = 0 the low-energy band states
  are slow to reach. A convergence test gave p = 0.000, 0.82, 0.70, 0.22 after 100, 300, 1000, 3000 sweeps.
- Canonical vs fixed M = 0 at 1.5 T_c: <u> from Kawasaki and from Glauber differ by a finite-size amount
  that shrinks with L (L = 32 and 64), or is zero within 3 sigma at both.
- Lifshitz-Slyozov: l(t) at L = 256, 8 replicas, to 10^5 sweeps. The effective exponent d ln l / d ln t
  against 1/l extrapolates to 1/3 at 1/l -> 0 (Huse 1986), within 0.05.
Signature: Glauber and Kawasaki quench movies side by side at the same sweep counts, and both l(t) on one
log-log plot with slopes 1/2 and 1/3.
Outputs: plots/kz_step4_kawasaki.png, plots/kz_step4_sidebyside.{mp4,gif,png}, plots/kz_step4b_log.txt
"""

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checks"))

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import stats

import lattice
from checks._runner import run
from kz_quench_movie import render, labelled
from kz_step4_coarsening import radial_S, ell

PLOTS = ROOT / "checks" / "plots"
DATA = PLOTS / "kz_step4_data"
DATA.mkdir(exist_ok=True)
TC = lattice.T_C
TK = 0.7 * TC
RES = {}
RNG = np.random.default_rng(7)


def kaw(s, beta):
    return lattice.kawasaki_sweep(s, beta, RNG.permutation(16).astype(np.int64))


def m0_start(R, L, seed):
    rng = np.random.default_rng(seed)
    base = np.repeat(np.array([1, -1], np.int8), L * L // 2)
    return np.stack([rng.permutation(base).reshape(L, L) for _ in range(R)])


def check_conservation():
    worst = 0
    for f in (0.5, 1.0, 2.0):
        lattice.seed(1)
        s = np.where(np.random.default_rng(1).random((8, 64, 64)) < 0.5, 1, -1).astype(np.int8)
        M0 = s.sum(axis=(1, 2))
        for _ in range(1000):
            kaw(s, np.full(8, 1 / (f * TC)))
            worst = max(worst, int(np.abs(s.sum(axis=(1, 2)) - M0).max()))
    return worst == 0, f"max |M(t) - M(0)| over 1000 sweeps x 8 replicas at T/T_c = 0.5, 1, 2: {worst}"


def check_exact_4x4():
    codes = np.arange(2 ** 16)
    bits = (codes[:, None] >> np.arange(16)) & 1
    codes = codes[bits.sum(1) == 8]
    st = ((((codes[:, None] >> np.arange(16)) & 1) * 2 - 1).reshape(-1, 4, 4)).astype(np.int8)
    E = lattice.ising_energy(st) * 16
    lookup = -np.ones(2 ** 16, int)
    lookup[codes] = np.arange(len(codes))
    rows, worst = [], 1.0
    for T in (2.0, 3.5):
        R = 300_000
        lattice.seed(3)
        s = m0_start(R, 4, 3)
        b = np.full(R, 1 / T)
        for _ in range(1000):
            kaw(s, b)
        c = ((s.reshape(R, 16) > 0) * (1 << np.arange(16))).sum(1)
        obs = np.bincount(lookup[c], minlength=len(codes)).astype(float)
        w = np.exp(-(E - E.min()) / T)
        exp = R * w / w.sum()
        big = exp >= 5
        o = np.append(obs[big], obs[~big].sum()); e = np.append(exp[big], exp[~big].sum())
        chi2 = ((o - e) ** 2 / e).sum()
        p = stats.chi2.sf(chi2, len(o) - 1)
        worst = min(worst, p)
        rows.append(f"T = {T}: chi^2 = {chi2:.0f} for {len(o) - 1} dof (p = {p:.2f})")
    return worst > 0.001, f"{len(codes)} states with M = 0; " + "; ".join(rows)


def check_canonical():
    T = 1.5 * TC
    rows, d = [], {}
    for L, R, n in ((32, 64, 20000), (64, 32, 20000)):
        out = {}
        for name in ("Kawasaki", "Glauber"):
            lattice.seed(L)
            s = m0_start(R, L, L)
            b = np.full(R, 1 / T)
            for _ in range(1000):
                kaw(s, b) if name == "Kawasaki" else lattice.ising_sweep(s, b)
            u = np.empty((n // 10, R))
            for k in range(n // 10):
                for _ in range(10):
                    kaw(s, b) if name == "Kawasaki" else lattice.ising_sweep(s, b)
                u[k] = lattice.ising_energy(s)
            rm = u.mean(0)
            out[name] = (rm.mean(), rm.std(ddof=1) / np.sqrt(R))
        du = out["Kawasaki"][0] - out["Glauber"][0]
        e = np.hypot(out["Kawasaki"][1], out["Glauber"][1])
        d[L] = (du, e)
        rows.append(f"L = {L}: u(M = 0) = {out['Kawasaki'][0]:.5f}, u(canonical) = {out['Glauber'][0]:.5f}, "
                    f"difference {du:+.5f} +/- {e:.5f}")
    ok = (abs(d[32][0]) < 3 * d[32][1] and abs(d[64][0]) < 3 * d[64][1]) or abs(d[64][0]) < abs(d[32][0]) / 2
    return ok, "T = 1.5 T_c: " + "; ".join(rows) + f"; ratio L=64/L=32 {d[64][0] / d[32][0]:.2f} (1/N scaling: 0.25)"


def coarsen_kaw(L=256, R=8, t_max=100000):
    name = DATA / "kawasaki_L256.npz"
    if name.exists():
        return dict(np.load(name))
    lattice.seed(11)
    s = m0_start(R, L, 11)
    b = np.full(R, 1 / TK)
    stops = np.unique(np.round(np.logspace(0, np.log10(t_max), 70)).astype(int))
    out = {"t": [], "ell": [], "Sr": []}
    t, t0 = 0, time.time()
    for st in stops:
        while t < st:
            kaw(s, b)
            t += 1
        kr, Sr = radial_S(s)
        out["t"].append(t); out["ell"].append(ell(kr, Sr)); out["Sr"].append(Sr)
    print(f"    Kawasaki L = {L} to {t_max} sweeps: {time.time() - t0:.0f} s", flush=True)
    res = {k: np.array(v) for k, v in out.items()}
    res["kr"] = kr
    np.savez(name, **res)
    return res


def coarsen_glauber(L=256, R=8, t_max=10000):
    name = DATA / "glauber_L256_07.npz"
    if name.exists():
        return dict(np.load(name))
    lattice.seed(12)
    s = m0_start(R, L, 12)
    b = np.full(R, 1 / TK)
    stops = np.unique(np.round(np.logspace(0, np.log10(t_max), 50)).astype(int))
    out = {"t": [], "ell": []}
    t = 0
    for st in stops:
        while t < st:
            lattice.ising_sweep(s, b)
            t += 1
        kr, Sr = radial_S(s)
        out["t"].append(t); out["ell"].append(ell(kr, Sr))
    res = {k: np.array(v) for k, v in out.items()}
    np.savez(name, **res)
    return res


def check_huse():
    k = coarsen_kaw()
    g = coarsen_glauber()
    RES["k"], RES["g"] = k, g
    t, l = k["t"].astype(float), k["ell"]
    # effective exponent from a running log-log fit over a factor ~3 in t
    lt, ll = np.log(t), np.log(l)
    n_eff, l_mid = [], []
    for i in range(len(t)):
        m = (lt >= lt[i] - 0.55) & (lt <= lt[i] + 0.55)
        if t[i] >= 100 and m.sum() >= 5 and lt[i] + 0.55 <= lt[-1]:
            n_eff.append(np.polyfit(lt[m], ll[m], 1)[0]); l_mid.append(np.exp(ll[m].mean()))
    n_eff, x = np.array(n_eff), 1 / np.array(l_mid)
    late = x <= np.quantile(x, 0.6)                                       # the larger-l part
    p = np.polyfit(x[late], n_eff[late], 1)
    RES["huse"] = (x, n_eff, p, late)
    tg = g["t"][np.argmax(g["ell"] > 256 / 8)]
    mg = (g["t"] >= 10) & (g["t"] <= tg)
    ng = np.polyfit(np.log(g["t"][mg]), np.log(g["ell"][mg]), 1)[0]
    ok = abs(p[1] - 1 / 3) < 0.05
    return ok, (f"Kawasaki at 0.7 T_c, L = 256: l(10^5) = {l[-1]:.1f}; effective exponent {n_eff[-1]:.3f} at l = "
                f"{l_mid[-1]:.1f}; Huse extrapolation n_eff = {p[1]:.3f} {p[0]:+.2f}/l -> {p[1]:.3f} at 1/l = 0 "
                f"(Lifshitz-Slyozov 1/3). Glauber at 0.7 T_c, same L: l ~ t^{ng:.3f} (t = 10-{tg}, until l = L/8)")


def movie(L=256, t_max=10000):
    lattice.seed(21)
    s0 = m0_start(1, L, 21)
    sg, sk = s0.copy(), s0.copy()
    b = np.full(1, 1 / TK)
    stops = np.unique(np.round(np.logspace(0, np.log10(t_max), 60)).astype(int))
    snap_at = {int(stops[np.argmin(np.abs(stops - x))]) for x in (10, 100, 1000, 10000)}   # nearest frames
    w = imageio_ffmpeg.write_frames(str(PLOTS / "kz_step4_sidebyside.mp4"), (4 * L + 16, 2 * L), fps=10, quality=None,
                                    output_params=["-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    w.send(None)
    gif, stills = [], {}
    t = 0
    gap2, gap1 = np.full((2 * L, 16, 3), 255, np.uint8), np.full((L, 8, 3), 255, np.uint8)

    def frame(scale, gap):
        a = np.asarray(labelled(render(sg[0], scale), f"Glauber (flips), t = {t}"))
        c = np.asarray(labelled(render(sk[0], scale), f"Kawasaki (exchanges), t = {t}"))
        return np.ascontiguousarray(np.concatenate([a, gap, c], 1))

    for st in [0] + list(stops):
        while t < st:
            lattice.ising_sweep(sg, b)
            kaw(sk, b)
            t += 1
        f2 = frame(2, gap2)
        for _ in range(3 if st in (0, stops[-1]) else 1):
            w.send(f2)
        gif.append(Image.fromarray(frame(1, gap1)))
        if t in snap_at:
            stills[t] = (sg[0].copy(), sk[0].copy())
    for _ in range(15):
        w.send(f2)
    w.close()
    gif[0].save(PLOTS / "kz_step4_sidebyside.gif", save_all=True, append_images=gif[1:] + [gif[-1]] * 15, duration=100, loop=0)
    fig, ax = plt.subplots(2, 4, figsize=(15, 8))
    for j, tt in enumerate(sorted(stills)):
        for i, (lab, sp) in enumerate(zip(("Glauber: magnetization free", "Kawasaki: magnetization conserved"), stills[tt])):
            ax[i, j].imshow(render(sp, 2), origin="lower", interpolation="nearest")
            ax[i, j].set(xticks=[], yticks=[])
            ax[i, j].set_title(f"t = {tt} sweeps" if i == 0 else "", fontsize=10)
            if j == 0:
                ax[i, j].set_ylabel(lab, fontsize=10)
    fig.suptitle(f"The same random start (M = 0) quenched to 0.7 T_c, L = {L}: walls move freely (top) or only by "
                 f"carrying spins along them (bottom)", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOTS / "kz_step4_sidebyside.png", dpi=100)
    plt.close(fig)


def figure():
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    k, g = RES["k"], RES["g"]
    ax[0].loglog(g["t"], g["ell"], "o-", ms=3, color="C0", label="Glauber (non-conserved)")
    ax[0].loglog(k["t"], k["ell"], "s-", ms=3, color="C3", label="Kawasaki (conserved)")
    for tt, l0, n, col in ((np.array([30, 3000.0]), None, 0.5, "C0"), (np.array([1000, 1e5]), None, 1 / 3, "C3")):
        src = g if col == "C0" else k
        i = np.argmin(np.abs(src["t"] - tt[0]))
        ax[0].loglog(tt, 0.8 * src["ell"][i] * (tt / tt[0]) ** n, "--", color="k", lw=1)
        ax[0].text(tt[1], 0.8 * src["ell"][i] * (tt[1] / tt[0]) ** n, f"  t^{'1/2' if n == 0.5 else '1/3'}", fontsize=9)
    ax[0].set(xlabel="sweeps after the quench to 0.7 T$_c$", ylabel=r"$\ell = 2\pi/\langle k\rangle$", title="Two growth laws")
    ax[0].legend(fontsize=8)
    x, n_eff, p, late = RES["huse"]
    ax[1].plot(x, n_eff, "o", color="C3", ms=4, label="Kawasaki, local slope over a factor 3 in t")
    xx = np.linspace(0, x.max(), 50)
    ax[1].plot(xx, np.polyval(p, xx), "k--", lw=1, label=f"linear in 1/ℓ (larger ℓ): → {p[1]:.3f}")
    ax[1].axhline(1 / 3, color="gray", ls=":", label="1/3 (Lifshitz–Slyozov)")
    ax[1].set(xlabel=r"$1/\ell$", ylabel=r"effective exponent $d\ln\ell/d\ln t$", xlim=(0, None),
              title="The slow approach to 1/3 (as Huse 1986)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "kz_step4_kawasaki.png", dpi=110)


if __name__ == "__main__":
    import contextlib
    import io
    buf = io.StringIO()

    class Tee(io.StringIO):
        def write(self, s):
            sys.__stdout__.write(s); sys.__stdout__.flush()
            return buf.write(s)

    with contextlib.redirect_stdout(Tee()):
        run("Defects step 4b: conserved dynamics (Kawasaki)",
            [check_conservation, check_exact_4x4, check_canonical, check_huse])
    figure()
    movie()
    (PLOTS / "kz_step4b_log.txt").write_text(buf.getvalue())
