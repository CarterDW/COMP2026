"""An explainer figure: where the loop comes from. Writes results/loop_explainer.png.

The 2D version is used here because it can be drawn: x = brightness now, y = brightness
a quarter cycle later. loops.py uses the 3D version, with lags of a third and two
thirds of a cycle, built the same way.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import lightcurves as lc
import loops

INK, INK2, SURF, BLUE, ORANGE = "#0b0b0b", "#52514e", "#fcfcfb", "#2a78d6", "#eb6834"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})


def lag_pairs(m, lag):
    return m, np.roll(m, -lag)


fig, ax = plt.subplots(2, 3, figsize=(14, 8.6))

# (a) one cycle of a sine wave, 8 moments numbered
n = 8
ph = np.arange(n) / n
m = 0.3 * np.cos(2 * np.pi * ph)
a = ax[0, 0]
g = np.linspace(0, 1, 300)
a.plot(g, 0.3 * np.cos(2 * np.pi * g), color=INK2, lw=1)
for i in range(n):
    a.plot(ph[i], m[i], "o", ms=16, color=BLUE, mec=SURF, mew=1.5)
    a.text(ph[i], m[i], str(i + 1), color=SURF, ha="center", va="center", fontsize=9,
           fontweight="bold")
a.annotate("", xy=(ph[2], m[2] - 0.05), xytext=(ph[0], m[0] - 0.05),
           arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.5))
a.text(0.12, 0.16, "a quarter cycle later", color=ORANGE, fontsize=9)
a.set_xlabel("phase (fraction of the cycle)")
a.set_ylabel("brightness (relative)")
a.set_title("(a) One cycle of the folded light curve,\n8 moments numbered", loc="left",
            fontsize=10)

# (b) each moment becomes a point (brightness now, brightness a quarter cycle later)
a = ax[0, 1]
x, y = lag_pairs(m, n // 4)
a.plot(np.append(x, x[0]), np.append(y, y[0]), color=BLUE, lw=1, alpha=0.5)
for i in range(n):
    a.plot(x[i], y[i], "o", ms=16, color=BLUE, mec=SURF, mew=1.5)
    a.text(x[i], y[i], str(i + 1), color=SURF, ha="center", va="center", fontsize=9,
           fontweight="bold")
a.set_aspect("equal")
a.set_xlim(-0.42, 0.42)
a.set_ylim(-0.42, 0.42)
a.set_xlabel("brightness now")
a.set_ylabel("brightness a quarter cycle later")
a.set_title("(b) Moment k becomes the point (k's brightness, brightness\n"
            "two moments later). Going round the cycle goes round a loop", loc="left",
            fontsize=10)

# (c) growing discs: the hole survives a long time
a = ax[0, 2]
dense = 0.3 * np.cos(2 * np.pi * np.arange(48) / 48)
xd, yd = lag_pairs(dense, 12)
# Disc picture (the Cech complex): the ring closes when neighbouring discs touch,
# at radius half the spacing, and the hole is gone when the discs cover the middle,
# at radius R = 0.3. The code uses the Rips complex, notebook 11's close cousin, whose
# numbers differ by a constant factor.
r_close = np.hypot(xd[1] - xd[0], yd[1] - yd[0]) / 2
R = 0.3
for r, col, alpha in [(R, ORANGE, 0.06), (r_close, BLUE, 0.35)]:
    for xi, yi in zip(xd, yd):
        a.add_patch(Circle((xi, yi), r, color=col, alpha=alpha, lw=0))
a.plot(xd, yd, "o", ms=3, color=INK)
a.set_aspect("equal")
a.set_xlim(-0.65, 0.65)
a.set_ylim(-0.65, 0.65)
a.set_xlabel("brightness now")
a.set_title(f"(c) Grow a disc around every point.\nBlue, radius {r_close:.2f}: discs touch, ring closes.\n"
            f"Orange, radius {R:.2f}: middle covered, hole gone.\nA hole that lasts this long is real",
            loc="left", fontsize=10)

# (d)-(f): a real-shaped Cepheid at the right and a wrong period, 48 bin means
star = lc.make("cepheid", np.random.default_rng(77), sigma=0.05)
sb = loops.sigma_bin(star["t"], star["err"])
for col, (P, name) in enumerate([(star["P"], "right period"),
                                 (star["P"] / (1 + 0.0137 * star["P"]), "wrong period")]):
    mb, _ = loops.bin_means(star["t"], star["mag"], P)
    x, y = lag_pairs(mb, 12)
    d = loops.h1(np.column_stack([x, y]))
    pers = (d[:, 1] - d[:, 0]).max() if len(d) else 0.0
    a = ax[1, col]
    a.plot(np.append(x, x[0]), np.append(y, y[0]), color=BLUE, lw=1, alpha=0.4)
    a.plot(x, y, "o", ms=5, color=BLUE, mec=SURF, mew=0.6)
    a.set_aspect("equal")
    a.set_xlim(-0.42, 0.42)
    a.set_ylim(-0.42, 0.42)
    a.set_xlabel("brightness now")
    a.set_ylabel("brightness a quarter cycle later")
    a.set_title(f"({'de'[col]}) A Cepheid folded at the {name}: 48 bin means.\n"
                f"Biggest hole lasts {pers:.3f} mag = {pers / sb:.0f}× the noise",
                loc="left", fontsize=10)

a = ax[1, 2]
a.axis("off")
a.text(0.0, 0.95,
       "What the loop is\n\n"
       "• It is not in the sky or in the star. It's a picture of\n"
       "  the star's repeating cycle, drawn as brightness now\n"
       "  against brightness a bit later (a phase portrait).\n\n"
       "• A repeating signal comes back to where it started,\n"
       "  so its points close into a loop with a hole (b, d).\n\n"
       "• At a wrong period the folded cycle washes out to\n"
       "  noise, so the points pile up near the mean (e).\n"
       "  No hole.\n\n"
       "• Persistent homology measures how big and how\n"
       "  robust the hole is (c). That number is the\n"
       "  period score: try every period, keep the biggest.\n\n"
       "• The real code uses 3D (now, ⅓ later, ⅔ later),\n"
       "  built the same way.",
       va="top", fontsize=10, color=INK, transform=a.transAxes)
fig.tight_layout()
fig.savefig("results/loop_explainer.png", dpi=150)
