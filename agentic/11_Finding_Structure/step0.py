"""Step 0: synthetic light curves, their checks, and the planted PySR formula.

Outputs in results/:
    step0_gallery.png   raw (one season) and folded light curves for each kind
    step0_window.png    the spectral window of the cadence
    step0_log.txt       check results
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightcurves as lc

OUT = "results/"
COLORS = {"cepheid": "#2a78d6", "rrab": "#eb6834", "rrc": "#1baf7a",
          "eclipsing": "#eda100", "noise": "#52514e"}
LABELS = {"cepheid": "Cepheid (F mode)", "rrab": "RR Lyrae ab", "rrc": "RR Lyrae c",
          "eclipsing": "Eclipsing binary", "noise": "No variability"}
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
log = open(OUT + "step0_log.txt", "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log.write(s + "\n")


plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- check 1: cadence
rng = np.random.default_rng(0)
t = lc.cadence(rng)
say(f"cadence: {t.size} epochs over {(t[-1] - t[0]) / 365.25:.2f} yr")
f = np.linspace(0.0005, 3.0, 60000)                    # cycles / day
W = np.abs(np.exp(2j * np.pi * np.outer(f, t - t.mean())).sum(1)) ** 2 / t.size**2
for f0, name in [(1.0, "1 / day"), (1 / 365.25, "1 / year"), (2.0, "2 / day")]:
    i = np.argmin(np.abs(f - f0))
    j = slice(max(i - 40, 0), i + 40)
    say(f"  window peak near {name}: {W[j].max():.2f}")
w_off = W[(f > 0.3) & (f < 0.7)].max()
say(f"  window max between 0.3 and 0.7 / day: {w_off:.3f}")

# ---------------------------------------------------------------- check 2: Fourier pulls
say("\nFourier refit at the true period, 300 realizations per kind, sigma = 0.02:")
ok = True
for kind in ["cepheid", "rrab", "rrc", "sinusoid"]:
    P, amps, phases = lc.template(kind)
    pA, pphi, wA, chi2 = [], [], [], []
    for s in range(300):
        star = lc.make(kind, np.random.default_rng(1000 + s))
        fit = lc.fourier_fit(star["t"], star["mag"], star["err"], P, len(amps))
        # Amplitudes and phases are Gaussian only at high S/N. At low S/N,
        # A = hypot(a, b) is biased high (the Rice bias), so test strong harmonics
        # and report the weak ones separately.
        strong = amps / fit["dA"] > 5
        zA = (fit["amps"] - amps) / fit["dA"]
        pA.append(zA[strong])
        wA.append(zA[~strong])
        dphi = (fit["phases"] - phases + np.pi) % (2 * np.pi) - np.pi
        pphi.append((dphi / fit["dphi"])[strong])
        chi2.append(fit["chi2"])
    pA, pphi, wA = np.concatenate(pA), np.concatenate(pphi), np.concatenate(wA)
    good = (abs(pA.mean()) < 0.1 and 0.9 < pA.std() < 1.1
            and abs(pphi.mean()) < 0.1 and 0.9 < pphi.std() < 1.1)
    ok &= good
    weak = f"weak-harmonic amp pulls {wA.mean():+.2f} (n={wA.size})" if wA.size else ""
    say(f"  {kind:9s} amp pulls {pA.mean():+.3f} +- {pA.std():.3f}   "
        f"phase pulls {pphi.mean():+.3f} +- {pphi.std():.3f}   "
        f"chi2/dof {np.mean(chi2):.3f}   {'PASS' if good else 'FAIL'}   {weak}")
say("Fourier check:", "PASS" if ok else "FAIL")

# ---------------------------------------------------------------- gallery
kinds = ["cepheid", "rrab", "rrc", "eclipsing", "noise"]
fig, axes = plt.subplots(len(kinds), 2, figsize=(11, 11),
                         gridspec_kw=dict(width_ratios=[1.6, 1]))
for row, kind in enumerate(kinds):
    star = lc.make(kind, np.random.default_rng(7 + row))
    c = COLORS[kind]
    ax = axes[row, 0]
    season = star["t"] < lc.T0 + lc.SEASON
    ax.plot(star["t"][season] - lc.T0, star["mag"][season], "o", ms=3.5, color=c,
            mec=SURF, mew=0.5)
    ax.set_ylabel("I (mag)")
    if kind == "noise":                    # same span as the variables, so flat looks flat
        ax.set_ylim(16.65, 17.35)
    ax.invert_yaxis()
    ax.set_title(f"{LABELS[kind]}: first season, {season.sum()} epochs",
                 loc="left", fontsize=10, color=INK)
    ax = axes[row, 1]
    if kind == "noise":
        ax.text(0.5, 0.5, "no period to fold on", ha="center", va="center",
                transform=ax.transAxes, color=INK2)
        ax.set_yticks([])
        ax.set_xticks([])
        continue
    P = star["P"]
    phi = (star["t"] - lc.T0) / P % 1
    grid = np.linspace(0, 2, 600)
    model = (lc.eclipsing(grid % 1) if kind == "eclipsing"
             else lc.fourier(grid % 1, star["m0"], star["amps"], star["phases"]))
    for off in (0, 1):
        ax.plot(phi + off, star["mag"], "o", ms=2.5, color=c, alpha=0.55, mew=0)
    ax.plot(grid, model, color=INK, lw=1.5)
    ax.invert_yaxis()
    ax.set_title(f"folded at P = {P:g} d", loc="left", fontsize=10, color=INK)
axes[-1, 0].set_xlabel("HJD − 2452000 (days)")
axes[-2, 1].set_xlabel("phase (two cycles shown)")
fig.suptitle("Synthetic light curves with OGLE-like sampling (σ = 0.02 mag)",
             x=0.02, ha="left", fontsize=13)
fig.tight_layout()
fig.savefig(OUT + "step0_gallery.png", dpi=150)

fig, ax = plt.subplots(figsize=(10, 3.2))
ax.plot(f, W, color=COLORS["cepheid"], lw=1)
ax.set_xlabel("frequency (cycles / day)")
ax.set_ylabel("window power")
ax.set_title("Spectral window of the cadence: peaks at 1/day and 2/day make the "
             "daily aliases", loc="left", fontsize=10)
fig.tight_layout()
fig.savefig(OUT + "step0_window.png", dpi=150)

# ---------------------------------------------------------------- check 3: planted PySR
from pysr import PySRRegressor

rng = np.random.default_rng(3)
x = 10 ** rng.uniform(0, 2, 200)
y = 2.5 * np.log10(x) + 1 + rng.normal(0, 0.01, x.size)
model = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["log10"],
                      niterations=40, maxsize=12, deterministic=True,
                      parallelism="serial", random_state=0, progress=False,
                      verbosity=0, output_directory=OUT + "pysr", run_id="step0_planted")
model.fit(x.reshape(-1, 1), y)
say("\nPySR hall of fame (planted y = 2.5 log10 x + 1):")
say(model.equations_[["complexity", "loss", "equation"]].to_string(index=False))
best = model.sympy()
xg = np.logspace(0, 2, 50)
err = np.max(np.abs(model.predict(xg.reshape(-1, 1)) - (2.5 * np.log10(xg) + 1)))
say(f"chosen: {best}   max |error| on the grid: {err:.4f}   "
    f"{'PASS' if err < 0.01 else 'FAIL'}")
log.close()
