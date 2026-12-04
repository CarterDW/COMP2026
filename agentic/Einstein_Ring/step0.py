"""Step 0 figure: a real galaxy behind an SIE lens, at three source positions.

Usage: python step0.py [sdss_objid]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from lens import lens_image, critical_and_caustic, grid

GZ = "/home/carterw/COMP2026/notebooks/GalaxyZoo"
OBJID = sys.argv[1] if len(sys.argv) > 1 else "587731186205065344"

LENS = dict(theta_E=1.2, q=0.8, phi=np.deg2rad(30), x0=0.0, y0=0.0)
SRC_WIDTH = 0.7                                   # arcsec across the 120-pixel stamp
OFFSETS = [(0.42, 0.24), (0.2, 0.1), (0.0, 0.0)]  # source-centre positions (arcsec)
TITLES = ["arc + counter-image", "broken ring", "Einstein ring"]
N_IMG, IMG_SCALE = 250, 0.02                      # 5 arcsec field


def load_source(objid):
    """SDSS colour cutout, sky subtracted, tapered to zero at the stamp edge."""
    a = np.asarray(Image.open(f"{GZ}/{objid}.jpg"), float) / 255
    border = np.concatenate([a[:5].reshape(-1, 3), a[-5:].reshape(-1, 3)])
    a = np.clip(a - np.median(border, axis=0), 0, None)
    x, y = grid(a.shape[0], 1.0)
    r = np.hypot(x, y) / (a.shape[0] / 2)
    taper = np.clip((1 - r) / 0.25, 0, 1) ** 2   # 1 inside 0.75 of the radius, 0 at the edge
    return a * taper[..., None]


def show(ax, im, half, title, vmax):
    """One brightness scale for every panel: lensing conserves surface brightness."""
    ax.imshow(np.clip(im / vmax, 0, 1), origin="lower",
              extent=[-half, half, -half, half])
    ax.set_title(title, color="w", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])


src = load_source(OBJID)
s_scale = SRC_WIDTH / src.shape[0]
crit, caus = critical_and_caustic(LENS)

vmax = src.max()
fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), facecolor="k")
half_s = 0.75
ax = axes[0]
ax.set_facecolor("k")
show(ax, src, SRC_WIDTH / 2, "source plane (no lens)", vmax)
for c in caus:
    ax.plot(c[:, 0], c[:, 1], color="c", lw=1)
for (bx, by), t in zip(OFFSETS, TITLES):
    ax.plot(bx, by, "+", color="y", ms=10, mew=1.5)
    ax.annotate(t, (bx, by), color="y", fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set_xlim(-half_s, half_s); ax.set_ylim(-half_s, half_s)

half_i = N_IMG * IMG_SCALE / 2
for ax, off, t in zip(axes[1:], OFFSETS, TITLES):
    im = lens_image(src, s_scale, N_IMG, IMG_SCALE, LENS, sub=3, src_center=off)
    show(ax, im, half_i, f"{t}: source at ({off[0]:.2f}″, {off[1]:.2f}″)", vmax)
    for c in crit:
        ax.plot(c[:, 0], c[:, 1], "--", color="c", lw=0.6, alpha=0.6)
    ax.set_xlim(-half_i, half_i); ax.set_ylim(-half_i, half_i)

fig.text(0.5, 0.01, f"SIE lens: θ_E = {LENS['theta_E']}″, q = {LENS['q']}, "
         f"PA = 30°.  Cyan: caustic (source plane) and critical curve (image plane).  "
         f"Source: SDSS {OBJID}, stamp {SRC_WIDTH}″ across; image field 5″.",
         color="0.8", ha="center", fontsize=9)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig(f"results/step0_rings_{OBJID}.png", dpi=130, facecolor="k")
print(f"wrote results/step0_rings_{OBJID}.png")
