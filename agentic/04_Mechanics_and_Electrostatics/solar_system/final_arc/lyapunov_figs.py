"""Final arc, step 7: the Lyapunov fan, from the finished runs of lyapunov.py (no new compute; frozen 2026-12-03).

Run from anywhere:  python path/to/lyapunov_figs.py  ->  final_arc/plots/lyapunov_fan.png, final_arc/lyapunov_log.txt

Runs: the reference and Earth shifted by delta = 1e-14 ... 1e-10 AU reached 50 Myr; delta = 1e-9 ... 1e-6 stopped at
~41 Myr (they saturate within a few Myr anyway); the dt/2 pair (ref_half, d1e-10_half) stopped at ~20.6 Myr.

Two separations:
- d_pos: Earth's heliocentric position difference [AU]. Dominated by the along-track phase, which shear makes grow
  linearly in time; it measures how well we can say where Earth is.
- d_sec: the root-sum-square difference of the inner planets' eccentricity vectors (Mercury to Mars). This is where
  the inner Solar System's chaos lives (Laskar 1989), so the Lyapunov exponent is fitted here, on 1 Myr bins (RMS
  within each bin, to average over the secular oscillations).
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from nbody.units import G
from nbody.plotstyle import BLUE, ORANGE, INK, MUTED, GRID, SEQUENTIAL, style, save

HERE = Path(__file__).parent
D, PLOTS = HERE / "data" / "lyapunov", HERE / "plots"
SMALL = ["d1e-14", "d1e-13", "d1e-12", "d1e-11", "d1e-10"]
LARGE = ["d1e-09", "d1e-08", "d1e-07", "d1e-06"]
INNER = [0, 1, 2, 3]
EARTH = 2
HORIZON_AU = 1e-3            # "we no longer know where Earth is to 150,000 km"
FIT = (10.0, 50.0)           # Myr: past the shear-dominated start, to the end of the runs
lines = []


def log(s=""):
    print(s)
    lines.append(s)


def load(name):
    f = D / f"{name}.npz"
    if f.exists():
        d = np.load(f)
        return d["t"] / 1e6, d["Q"], d["v"], float(d["delta"])
    d = np.load(D / f"{name}_checkpoint.npz")
    return d["ts"] / 1e6, d["Qs"], d["vs"], float(d["delta"])


ref_t, ref_Q, ref_v, _ = load("ref")
m = np.load(D / "ref.npz")["m"]


def evec(Q, v):
    mu = G * (1.0 + m)[None, :, None]
    h = np.cross(Q, v)
    return np.cross(v, h) / mu - Q / np.linalg.norm(Q, axis=2, keepdims=True)


def separations(name, ref=("ref",)):
    t, Q, v, delta = load(name)
    rt, rQ, rv, _ = (ref_t, ref_Q, ref_v, None) if ref == ("ref",) else load(ref[0])
    n = min(len(t), len(rt))
    assert np.allclose(t[:n], rt[:n]), f"{name}: sample times differ from its reference"
    d_pos = np.linalg.norm(Q[:n, EARTH] - rQ[:n, EARTH], axis=1)
    de = np.linalg.norm(evec(Q[:n], v[:n])[:, INNER] - evec(rQ[:n], rv[:n])[:, INNER], axis=2)
    return t[:n], d_pos, np.sqrt((de ** 2).sum(1)), delta


def binned(t, y, width=1.0):
    edges = np.arange(0, t[-1] + 1e-9, width)
    k = np.digitize(t, edges) - 1
    tc = edges[:-1] + width / 2
    rms = np.array([np.sqrt(np.mean(y[k == i] ** 2)) if np.any(k == i) else np.nan for i in range(len(tc))])
    return tc, rms


def fit_rate(tc, y, lo, hi):
    """Slope of ln y vs t over [lo, hi] Myr, and the rms scatter about the line (in e-folds)."""
    w = (tc >= lo) & (tc <= hi) & np.isfinite(y) & (y > 0)
    p = np.polyfit(tc[w], np.log(y[w]), 1)
    return p[0], np.std(np.log(y[w]) - np.polyval(p, tc[w]))


runs = {name: separations(name) for name in SMALL + LARGE}

# ------------------------------------------------------------------ check 1: does the separation depend on delta?
log("=== Check 1: below delta ~ 1e-10 AU, is the separation set by delta or by round-off? ===")
for T in (0.01, 1.0, 10.0, 50.0):
    vals = []
    for name in SMALL:
        t, dp, ds, delta = runs[name]
        k = np.argmin(np.abs(t - T))
        vals.append(ds[max(k - 50, 0):k + 1].max())
    log(f"t = {T:5.2f} Myr: d_sec for delta = 1e-14 ... 1e-10 AU: " + ", ".join(f"{v:.1e}" for v in vals)
        + f"   (spread {max(vals) / min(vals):.0f}x for a 1e4x range of delta)")
log("If the separation followed delta, the 1e-14 and 1e-10 runs would differ by 1e4 at every time.")

# ------------------------------------------------------------------ the growth rate on the common curve
log(f"\n=== Growth rate of d_sec, fitted over {FIT[0]:g}-{FIT[1]:g} Myr on 1 Myr RMS bins ===")
rates = []
for name in SMALL:
    t, dp, ds, delta = runs[name]
    tc, y = binned(t, ds)
    lam, scat = fit_rate(tc, y, *FIT)
    rates.append(lam)
    # a power law t^p for comparison: is it exponential at all?
    w = (tc >= FIT[0]) & (tc <= FIT[1])
    pp = np.polyfit(np.log(tc[w]), np.log(y[w]), 1)
    scat_p = np.std(np.log(y[w]) - np.polyval(pp, np.log(tc[w])))
    log(f"{name}: lambda = {lam:.3f} /Myr (1/lambda = {1/lam:5.1f} Myr), rms about the exponential {scat:.2f} e-folds; "
        f"power law t^{pp[0]:.1f}: rms {scat_p:.2f}")
lam_mean = np.mean(rates)
log(f"mean over the five: 1/lambda = {1/lam_mean:.1f} Myr (spread {1/max(rates):.1f}-{1/min(rates):.1f}); "
    "Laskar (1989) ~5 Myr, Sussman & Wisdom (1992) ~4 Myr")

# ------------------------------------------------------------------ check 3: dt/2 pair
log("\n=== Check 3: the dt/2 pair (delta = 1e-10), same window for both, 5-20 Myr ===")
t_h, dp_h, ds_h, _ = separations("d1e-10_half", ref=("ref_half",))
t_f, dp_f, ds_f, _ = runs["d1e-10"]
lam_h, _ = fit_rate(*binned(t_h, ds_h), 5, 20)
lam_f, _ = fit_rate(*binned(t_f, ds_f), 5, 20)
log(f"dt = 0.01 yr: 1/lambda = {1/lam_f:.1f} Myr; dt = 0.005 yr: 1/lambda = {1/lam_h:.1f} Myr "
    f"(ratio {lam_h / lam_f:.2f}; the plan expects ~1)")

# ------------------------------------------------------------------ predictability horizon
log(f"\n=== Predictability horizon: first time Earth's position error exceeds {HORIZON_AU:g} AU ===")
hor = {}
for name in SMALL + LARGE:
    t, dp, ds, delta = runs[name]
    above = np.flatnonzero(dp > HORIZON_AU)
    hor[delta] = t[above[0]] if above.size else np.nan
    log(f"delta = {delta:.0e} AU: {hor[delta]:8.3f} Myr" if above.size else f"delta = {delta:.0e} AU: not within {t[-1]:.0f} Myr")

# ------------------------------------------------------------------ figure
fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), width_ratios=[1.15, 1.15, 0.9])
names = SMALL + LARGE
colors = {n: SEQUENTIAL(0.15 + 0.85 * i / (len(names) - 1)) for i, n in enumerate(names)}
for name in names:
    t, dp, ds, delta = runs[name]
    tc, yp = binned(t, dp, 0.25)
    axs[0].semilogy(tc, yp, color=colors[name], lw=1.6, label=f"δ = {delta:.0e} AU")
    tc, ys = binned(t, ds)
    axs[1].semilogy(tc, ys, color=colors[name], lw=1.6)
tline = np.linspace(FIT[0], FIT[1], 50)
t0, y0 = binned(*runs["d1e-12"][:1], runs["d1e-12"][2])
anchor = np.interp(FIT[0], t0, y0)
axs[1].semilogy(tline, anchor * np.exp(lam_mean * (tline - FIT[0])), color=ORANGE, lw=2.2, ls="--",
                label=f"fit: 1/λ = {1/lam_mean:.0f} Myr")
axs[1].semilogy(tline, anchor * np.exp((tline - FIT[0]) / 5.0), color=INK, lw=1.4, ls=":",
                label="1/λ = 5 Myr (Laskar 1989)")
axs[0].axhline(HORIZON_AU, color=MUTED, lw=0.9, ls="--")
axs[0].text(0.5, HORIZON_AU * 1.3, "horizon: 0.001 AU", color=MUTED, fontsize=8)
axs[0].set_title("Where is Earth? Position difference of two copies", loc="left", color=INK, fontsize=10)
axs[0].set_ylabel("|ΔEarth position| [AU]  (RMS in 0.25 Myr bins)")
axs[1].set_title("The chaos: inner planets' eccentricity vectors", loc="left", color=INK, fontsize=10)
axs[1].set_ylabel("Δe, Mercury to Mars combined  (RMS in 1 Myr bins)")
axs[1].text(25, anchor * 0.25, "δ ≤ 1e-10 AU: one curve,\nset by round-off, not by δ", color=MUTED, fontsize=8.5)
for ax in axs[:2]:
    ax.set_xlabel("time [Myr]")
    style(ax)
axs[0].legend(frameon=False, fontsize=7, ncol=2, loc="lower right")
axs[1].legend(frameon=False, fontsize=8, loc="upper left")

ds_ = np.array(sorted(hor)); hs = np.array([hor[x] for x in ds_])
axs[2].semilogx(ds_, hs, "o-", color=BLUE, ms=7, mec="white", mew=1.2, lw=1.6, label="measured")
big = ds_ >= 1e-9
c_lin = np.median(hs[big] * ds_[big])
xx = np.geomspace(1e-14, 1e-6, 50)
axs[2].semilogx(xx, np.minimum(c_lin / xx, 60), color=MUTED, lw=1.2, ls="--", label="shear only: t ∝ 1/δ")
x_ref = 1e-9
axs[2].semilogx(xx, hor[x_ref] + 5.0 * np.log(x_ref / xx), color=INK, lw=1.2, ls=":",
                label="chaos, 1/λ = 5 Myr: +11.5 Myr per decade")
axs[2].axvspan(5e-15, 3e-10, color=GRID, alpha=0.6, lw=0)
axs[2].text(1.2e-14, 35, "round-off sets\nthe horizon here", color=MUTED, fontsize=8)
axs[2].set_xlim(5e-15, 2e-6)
axs[2].set_ylim(-1, 55)
axs[2].set_xlabel("initial shift of Earth δ [AU]")
axs[2].set_ylabel(f"time until Earth's position is off by {HORIZON_AU:g} AU [Myr]")
axs[2].set_title("Predictability horizon", loc="left", color=INK, fontsize=10)
style(axs[2])
axs[2].legend(frameon=False, fontsize=8, loc="upper right")
fig.suptitle("Step 7: two copies of the Solar System, one with Earth shifted by δ (8 planets + GR, dt = 0.01 yr)",
             color=INK, fontsize=11)
PLOTS.mkdir(exist_ok=True)
save(fig, PLOTS, "lyapunov_fan.png")
(HERE / "lyapunov_log.txt").write_text("\n".join(lines) + "\n")

# ------------------------------------------------------------------ the talk version: one panel, in km, the 15 m nudge highlighted
AU_KM = 1.495978707e8
fig, ax = plt.subplots(figsize=(13, 5.4))
for name, lw, label in (("d1e-06", 1.6, "Earth nudged by 150 km"), ("d1e-08", 1.6, "nudged by 1.5 km"),
                        ("d1e-10", 3.2, "nudged by 15 m")):
    t, dp, ds, delta = runs[name]
    tc, yp = binned(t, dp, 0.25)
    ax.semilogy(tc, yp * AU_KM, color=ORANGE if name == "d1e-10" else colors[name], lw=lw, label=label)
ax.axhline(HORIZON_AU * AU_KM, color=INK, lw=1.2, ls="--")
ax.text(46, HORIZON_AU * AU_KM * 1.35, "150,000 km", color=INK, fontsize=12, ha="right")
t15 = hor[1e-10]
ax.plot([t15], [HORIZON_AU * AU_KM], "o", color=ORANGE, ms=11, mec="white", mew=1.5, zorder=5)
ax.annotate(f"15 m becomes 150,000 km\nafter {t15:.0f} million years", (t15, HORIZON_AU * AU_KM),
            xytext=(t15 + 6, HORIZON_AU * AU_KM * 0.02), fontsize=12.5, color=INK,
            arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
ax.set_xlabel("time [million years]", fontsize=12.5)
ax.set_ylabel("how far apart the two Earths are [km]", fontsize=12.5)
ax.set_xlim(0, 50)
ax.tick_params(labelsize=11)
style(ax)
ax.legend(frameon=False, fontsize=12, loc="lower right")
save(fig, PLOTS, "lyapunov_talk.png")
