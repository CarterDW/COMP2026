"""An explainer figure: what folding a light curve does. Writes results/fold_explainer.png."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightcurves as lc

INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
CYC = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
P, amps, phases = lc.template("cepheid")
rng = np.random.default_rng(4)
fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))

# (a) a few cycles, observed every few hours, each cycle its own color
t = np.sort(rng.uniform(0, 4 * P, 160))
m = lc.fourier(t / P % 1, 17.0, amps, phases) + rng.normal(0, 0.02, t.size)
cyc = (t // P).astype(int)
a = ax[0, 0]
for k in range(4):
    s = cyc == k
    a.plot(t[s], m[s], "o", ms=4, color=CYC[k], mec=SURF, mew=0.5, label=f"cycle {k + 1}")
    a.axvline(k * P, color=INK2, lw=0.7, ls=":")
a.invert_yaxis()
a.set_xlabel("time (days)")
a.set_ylabel("I (mag)")
a.set_title(f"(a) Four cycles of a P = {P} d Cepheid, cut every {P} days",
            loc="left", fontsize=10)
a.legend(frameon=False, fontsize=8, ncol=4, loc="lower left")

# (b) the same points, each cycle slid back onto the first
a = ax[0, 1]
for k in range(4):
    s = cyc == k
    a.plot(t[s] - k * P, m[s], "o", ms=4, color=CYC[k], mec=SURF, mew=0.5)
a.invert_yaxis()
a.set_xlabel(f"time since the start of its cycle (days, 0 to {P}); divide by P for the phase")
a.set_title("(b) Folded: slide every cycle back to the start. They stack into one curve",
            loc="left", fontsize=10)

# (c) and (d): the survey's real problem, one point a night for eight years
star = lc.make("cepheid", np.random.default_rng(7), sigma=0.02)
tt, mm = star["t"] - lc.T0, star["mag"]
a = ax[1, 0]
a.plot(tt, mm, "o", ms=2.5, color=INK2, alpha=0.6, mew=0)
a.invert_yaxis()
a.set_xlabel("time (days)")
a.set_ylabel("I (mag)")
a.set_title(f"(c) What the survey gets: {tt.size} points over 8 years, about one a night",
            loc="left", fontsize=10)
a = ax[1, 1]
for Ptry, col, lab in [(P, CYC[0], f"right period, {P} d"),
                       (P * 1.01, CYC[1], f"1% wrong, {P * 1.01:.3f} d")]:
    a.plot(tt / Ptry % 1, mm, "o", ms=2.5, color=col, alpha=0.6, mew=0, label=lab)
a.invert_yaxis()
a.set_xlabel("phase")
a.set_title("(d) Folded at the right period: a curve. 1% off: noise",
            loc="left", fontsize=10)
a.legend(frameon=False, fontsize=8, loc="lower left", markerscale=2)
fig.tight_layout()
fig.savefig("results/fold_explainer.png", dpi=150)
