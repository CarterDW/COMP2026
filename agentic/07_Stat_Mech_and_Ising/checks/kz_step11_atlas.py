"""Defects step 11: the defect atlas and the growth-law plot (the project's main figures).

    NUMBA_NUM_THREADS=4 python checks/kz_step11_atlas.py

Atlas: rows are the symmetry (Z2 walls, U(1) vortices), columns the dynamics (lattice Metropolis/Glauber,
lattice Kawasaki, relativistic field in flat space, relativistic field in an expanding universe). Each cell shows a
snapshot at matched coarsening length: a window 8 typical spacings wide (walls: area per wall length; vortices:
1 / sqrt(vortex density)), resampled to one 256 x 256 grid, so the cells are compared on the scale of their own
defects, the same idea as step 3's freeze-out row. Lattice Z2 snapshots are new (512^2 at 0.7 T_c: Glauber at
t = 300, Kawasaki at t = 10^4) and get a 3 x 3 majority filter so thermal flips don't count as walls; the others are
frames saved by steps 6, 8 and 9. The U(1) Kawasaki cell is marked "not applicable": the project has no
conserved-current XY dynamics. Each cell carries its defect card (numbers from steps 3-10).
Growth laws: every model's coarsening length against time, each rescaled to pass through (1, 1) where it first
reaches 3x its initial value, with the predicted laws through the same point: t^1/2 (Allen-Cahn), t^1/3
(Lifshitz-Slyozov), (t / ln t)^1/2 (XY), and eta (scaling in an expanding universe).
Outputs: plots/kz_step11_atlas.png, plots/kz_step11_growth.png, plots/atlas_cells/<cell>.png (for the website)
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

import lattice

PLOTS = ROOT / "checks" / "plots"
DATA = PLOTS / "kz_step11_data"
DATA.mkdir(exist_ok=True)
CELLS = PLOTS / "atlas_cells"
CELLS.mkdir(exist_ok=True)
UP, DOWN = np.array([232, 176, 74], np.uint8), np.array([59, 111, 182], np.uint8)
TC = lattice.T_C
PX = 256

CARDS = {
    "z2_lattice": ("Z₂ · lattice (Glauber)", "freeze-out ξ̂ ∝ τ_Q^0.316 ± 0.019\ngrowth ℓ ∝ t^½ (measured 0.46)\nslow cooling: walls ∝ τ_Q^−0.47\nwalls shrink and coarsen away"),
    "z2_kawasaki": ("Z₂ · lattice (Kawasaki)", "magnetization conserved\ngrowth ℓ ∝ t^⅓ (Huse extrapolation 0.318)\nan alloy separating, not a cosmology\nslowest coarsening in the atlas"),
    "z2_flat": ("Z₂ · relativistic, flat", "starts from the KZ pattern of step 3\nwalls move at near light speed\nno expansion: no horizon to compare\n(reference for the next cell)"),
    "z2_expanding": ("Z₂ · relativistic, expanding", "growth ℓ ∝ η^0.87–0.90 (scaling: η)\n≈ 1.3 walls per horizon\nZel'dovich: 1 TeV walls dominate at ~1 h\nverdict: fatal unless the vacua are biased"),
    "u1_lattice": ("U(1) · lattice (XY Metropolis)", "freeze-out: n_v ∝ ln τ_Q / τ_Q (long ramps)\ngrowth ℓ ∝ (t / ln t)^½ (measured 0.43)\nn_v ∝ ln t / t; pair t ∝ R² ln R\nvortices annihilate in pairs"),
    "u1_kawasaki": ("U(1) · Kawasaki", "not applicable:\nno conserved-current XY dynamics\nin this project"),
    "u1_flat": ("U(1) · relativistic, flat", "global vortices, energy π v² ln R\nvortices per horizon area keep rising\n(1.1 per unit of ln η)\n(reference for the next cell)"),
    "u1_expanding": ("U(1) · relativistic, expanding", "2D: vortices per horizon 1 → 2.5 (0.58 per ln η)\n3D strings: ξ = 0.18 log (published 0.22)\nscaling up to a slowly growing log\nverdict: the axion-string question"),
}
ORDER = [["z2_lattice", "z2_kawasaki", "z2_flat", "z2_expanding"], ["u1_lattice", "u1_kawasaki", "u1_flat", "u1_expanding"]]


def lattice_snapshots():
    name = DATA / "z2_lattice_snaps.npz"
    if name.exists():
        return dict(np.load(name))
    L, T = 512, 0.7 * TC
    rng = np.random.default_rng(11)
    base = np.repeat(np.array([1, -1], np.int8), L * L // 2)
    s0 = rng.permutation(base).reshape(1, L, L)
    b = np.full(1, 1 / T)
    lattice.seed(11)
    g = s0.copy()
    for _ in range(300):
        lattice.ising_sweep(g, b)
    k = s0.copy()
    for _ in range(10000):
        lattice.kawasaki_sweep(k, b, rng.permutation(16).astype(np.int64))
    out = dict(glauber=g[0], kawasaki=k[0])
    np.savez(name, **out)
    return out


def majority(s):
    return np.where(ndimage.uniform_filter(s.astype(float), 3, mode="wrap") >= 0, 1, -1)


def wall_spacing(s):
    """Area per wall length on a binary map (link counting), in grid units."""
    n = (s != np.roll(s, -1, 0)).sum() + (s != np.roll(s, -1, 1)).sum()
    return s.size / max(n, 1)


def wall_cell(s, scale=1.0):
    """Crop 8 spacings (in grid units of the frame; scale = grid units per frame pixel) and render walls."""
    sp = wall_spacing(s)
    w = int(min(s.shape[0], round(8 * sp)))
    crop = s[:w, :w].astype(np.float32)
    # resample the sign map to the cell grid first (nearest up, box-average + sign down), then draw 1 px walls
    m = np.asarray(Image.fromarray(crop).resize((PX, PX), Image.NEAREST if w < PX else Image.BOX))
    m = np.where(m >= 0, 1, -1)
    img = np.where((m > 0)[..., None], UP, DOWN)
    wall = (m != np.roll(m, -1, 0)) | (m != np.roll(m, -1, 1))
    wall[-1, :] = wall[:, -1] = False
    img[wall] = 0
    return img, sp * scale, w * scale


def vortex_cell(theta):
    q = lattice.vortices(theta[None].astype(float))[0]
    n = max((q != 0).mean(), 1e-12)
    sp = 1 / np.sqrt(n)
    w = int(min(theta.shape[0], round(8 * sp)))
    crop = theta[:w, :w]
    rgb = (plt.get_cmap("twilight")((crop % (2 * np.pi)) / (2 * np.pi))[..., :3] * 255).astype(np.uint8)
    im = np.asarray(Image.fromarray(rgb).resize((PX, PX), Image.NEAREST if w < PX else Image.BOX)).copy()
    qc = q[:w, :w]
    for sgn, col in ((1, 255), (-1, 0)):
        for i, j in np.argwhere(qc == sgn):
            y, x = int((i + 0.5) / w * PX), int((j + 0.5) / w * PX)
            im[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = col
    return im, sp, w


def build_cells():
    snaps = lattice_snapshots()
    cells = {}
    cells["z2_lattice"] = wall_cell(majority(snaps["glauber"]))
    cells["z2_kawasaki"] = wall_cell(majority(snaps["kawasaki"]))
    flat = np.load(PLOTS / "kz_step6_data" / "net_p0_a0_N2048_s0.npz")
    cells["z2_flat"] = wall_cell(np.where(flat["frame_64"] > 0, 1, -1))
    rad = np.load(PLOTS / "kz_step6_data" / "net_p1_a2_N8192_s0.npz")
    cells["z2_expanding"] = wall_cell(np.where(rad["frame_128"] > 0, 1, -1), scale=8.0)
    xy = np.load(PLOTS / "kz_step8_data" / "coarsen_L256.npz")
    k = int(np.argmin(np.abs(xy["t"] - 300)))
    cells["u1_lattice"] = vortex_cell(xy["frames"][k])
    v0 = np.load(PLOTS / "kz_step9_data" / "net_p0_a0_N4096.npz")
    cells["u1_flat"] = vortex_cell(v0["frame_64"])
    v1 = np.load(PLOTS / "kz_step9_data" / "net_p1_a1_N4096.npz")
    cells["u1_expanding"] = vortex_cell(v1["frame_64"])
    for key, (img, sp, w) in cells.items():
        Image.fromarray(img).save(CELLS / f"{key}.png")
    na = np.full((PX, PX, 3), 238, np.uint8)
    na[::16, :] = 225; na[:, ::16] = 225
    Image.fromarray(na).save(CELLS / "u1_kawasaki.png")
    cells["u1_kawasaki"] = (na, None, None)
    return cells


def atlas(cells):
    fig, axs = plt.subplots(2, 4, figsize=(18, 12.5))
    fig.subplots_adjust(0.03, 0.09, 0.99, 0.91, 0.06, 0.5)
    for r, row in enumerate(ORDER):
        for c, key in enumerate(row):
            a = axs[r, c]
            img, sp, w = cells[key]
            a.imshow(img, interpolation="nearest")
            a.set(xticks=[], yticks=[])
            title, card = CARDS[key]
            sub = f"\nwindow {w:.0f} = 8 spacings" if w else ""
            a.set_title(title + sub, fontsize=10.5)
            a.text(0, -0.04, card, transform=a.transAxes, va="top", ha="left", fontsize=8.6, family="DejaVu Sans")
    fig.text(0.005, 0.73, "Z₂: domain walls", rotation=90, fontsize=13, va="center", weight="bold")
    fig.text(0.005, 0.30, "U(1): vortices", rotation=90, fontsize=13, va="center", weight="bold")
    fig.suptitle("The defect atlas. Columns: the dynamics; rows: the symmetry. Each snapshot is 8 of its own typical "
                 "spacings wide, so the cells are compared at matched coarsening length.\nSymmetry picks the defect, "
                 "the dynamics picks the growth law, and the cooling rate only sets the starting point.", fontsize=12)
    fig.savefig(PLOTS / "kz_step11_atlas.png", dpi=100)
    plt.close(fig)


def growth():
    curves = []
    c = np.load(PLOTS / "kz_step4_data" / "coarsen_L512.npz")
    curves.append(("Z₂ lattice, Glauber (0.5 T_c)", c["t"], c["ell"], "C0", "-"))
    c = np.load(PLOTS / "kz_step4_data" / "kawasaki_L256.npz")
    curves.append(("Z₂ lattice, Kawasaki (0.7 T_c)", c["t"], c["ell"], "C2", "-"))
    c = np.load(PLOTS / "kz_step8_data" / "coarsen_L256.npz")
    curves.append(("U(1) lattice, XY Metropolis (T = 0.3)", c["t"], 1 / np.sqrt(c["nv"].mean(1)), "C4", "-"))
    for f, lab, col, ls in (("net_p1_a2_N8192_s0", "Z₂ field, radiation era", "C3", "--"),
                            ("net_p2_a2_N8192_s0", "Z₂ field, matter era", "C1", "--")):
        c = np.load(PLOTS / "kz_step6_data" / f"{f}.npz")
        curves.append((lab, c["eta"], 1 / c["A"], col, ls))
    c = np.load(PLOTS / "kz_step9_data" / "net_p1_a1_N4096.npz")
    m = c["nv"] > 0
    curves.append(("U(1) field, radiation era (2D)", c["eta"][m], 1 / np.sqrt(c["nv"][m]), "C5", "--"))
    c = np.load(PLOTS / "kz_step10_data" / "net_N512.npz")
    curves.append(("U(1) strings, radiation era (3D)", c["eta"], 1 / np.sqrt((2 / 3) * c["n"] / 512.0 ** 3), "C6", "--"))
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    tstar_xy = None
    for lab, t, l, col, ls in curves:
        t, l = np.asarray(t, float), np.asarray(l, float)
        k = int(np.argmax(l >= 3 * l[0]))
        if l[k] < 3 * l[0]:
            k = len(l) // 2
        x, y = t / t[k], l / l[k]
        m = x >= 0.3
        ax.loglog(x[m], y[m], ls, color=col, lw=2, label=lab)
        if "XY" in lab:
            tstar_xy = t[k]
    xx = np.geomspace(0.5, 300, 100)
    ax.loglog(xx, xx ** 0.5, "k:", lw=1.2)
    ax.text(300, 300 ** 0.5, " t^½", fontsize=10, va="center")
    ax.loglog(xx, xx ** (1 / 3), "k:", lw=1.2)
    ax.text(300, 300 ** (1 / 3), " t^⅓", fontsize=10, va="center")
    if tstar_xy:
        y = np.sqrt((xx * tstar_xy / np.log(xx * tstar_xy)) / (tstar_xy / np.log(tstar_xy)))
        ax.loglog(xx, y, ":", color="C4", lw=1.2)
        ax.text(300, y[-1] * 0.85, " (t / ln t)^½", fontsize=10, va="center", color="C4")
    xe = np.geomspace(0.5, 40, 50)
    ax.loglog(xe, xe, "k--", lw=1)
    ax.text(40, 40, " η (scaling)", fontsize=10, va="center")
    ax.set(xlabel="time / time at which the length tripled", ylabel="coarsening length (same rescaling)",
           title="Every model's growth law on one plot: the dynamics sets the exponent", xlim=(0.3, 3000))
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(PLOTS / "kz_step11_growth.png", dpi=115)


if __name__ == "__main__":
    cells = build_cells()
    for k, (img, sp, w) in cells.items():
        if sp:
            print(f"{k}: spacing {sp:.1f} grid units, window {w:.0f}")
    atlas(cells)
    growth()
