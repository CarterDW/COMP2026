"""Step 1b: do longer flights make the sink boundary fractal?

Step 1 found alpha = 1 (smooth boundaries) at T_max = 4 on a [-1.2, 1.2]^2 course. Here the
4-planet course from step 1 is rerun on the slow strip (v0 in [0.3, 0.6], all theta) with:
  A  T_max = 4,  box 1.2   (the game as it is; baseline)
  B  T_max = 20, box 1.2   (longer flights only)
  C  T_max = 20, box 3.0   (longer flights and room to swing out and come back)

Plots:  results/step1b_longflight.png  landscape and x100 zoom for C; local slope alpha(eps) for A, B, C;
                                       survival P(t > T) of slow-strip shots for B and C
Log:    results/step1b_log.txt
"""
import math, time
import numpy as np
import torch
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.colors import to_rgb
import golf as g

OUT = "results/"
F64 = torch.float64
log_lines = []


def log(s=""):
    print(s, flush=True)
    log_lines.append(s)


C_SUNK, C_PLANET, INK, INK2 = "#eb6834", "#3d3b35", "#0b0b0b", "#52514e"
VAR_COL = {"A": "#2a78d6", "B": "#1baf7a", "C": "#eb6834"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
CMAP = plt.get_cmap("Blues_r")

pl = np.array([(-0.25, 0.1, 0.10), (0.15, -0.2, 0.12), (0.35, 0.3, 0.07), (-0.1, -0.55, 0.08)])
C4 = dict(hole=np.array([[0.8, -0.1]]), pos=pl[None, :, :2].copy(), mass=pl[None, :, 2],
          radius=g.planet_radius(pl[None, :, 2]), N=4)
VARIANTS = {"A": dict(t_max=4.0, box=1.2, label="A: T_max 4, box 1.2 (current game)"),
            "B": dict(t_max=20.0, box=1.2, label="B: T_max 20, box 1.2"),
            "C": dict(t_max=20.0, box=3.0, label="C: T_max 20, box 3.0")}
TH_RANGE, V_FULL, V_SLOW = (-math.pi, math.pi), (0.3, 3.0), (0.3, 0.6)
NPIX = 512


def run(th, v, t_max, box, batch=2**20):
    th = np.asarray(th, float).ravel(); v = np.asarray(v, float).ravel()
    oc = np.empty(th.size, np.int8); dm = np.empty(th.size); te = np.empty(th.size)
    for i in range(0, th.size, batch):
        r = g.simulate(C4, th[i:i + batch], v[i:i + batch], dtype=F64, t_max=t_max, box=box)
        oc[i:i + batch] = r["outcome"].cpu().numpy()
        dm[i:i + batch] = r["dmin"].cpu().numpy()
        te[i:i + batch] = r["t_event"].cpu().numpy()
    return oc, dm, te


def grid(th_r, v_r, t_max, box, n=NPIX):
    ths = np.linspace(*th_r, n, endpoint=False) + (th_r[1] - th_r[0]) / (2 * n)
    vs = np.linspace(*v_r, n, endpoint=False) + (v_r[1] - v_r[0]) / (2 * n)
    TH, V = np.meshgrid(ths, vs)
    oc, dm, _ = run(TH, V, t_max, box)
    return oc.reshape(n, n), dm.reshape(n, n)


def rgb_image(oc, dm, box):
    lmax = math.log10(2 * box / g.R_HOLE)
    x = np.clip(np.log10(np.maximum(dm, 1e-12) / g.R_HOLE), 0, lmax) / lmax
    img = CMAP(0.08 + 0.92 * x)[..., :3]
    img[oc == g.SUNK] = to_rgb(C_SUNK)
    img[oc == g.CRASH] = to_rgb(C_PLANET)
    return img


def zoom_target(oc, margin=24):
    sunk = oc == g.SUNK
    edge = sunk & ~ndimage.binary_erosion(sunk, structure=np.ones((3, 3)))
    edge[:margin] = edge[-margin:] = False; edge[:, :margin] = edge[:, -margin:] = False
    o = oc.astype(int)
    ch = (np.diff(o, axis=0, prepend=o[:1]) != 0).astype(float) + (np.diff(o, axis=1, prepend=o[:, :1]) != 0)
    busy = ndimage.uniform_filter(ch, size=21)
    return np.unravel_index(np.argmax(np.where(edge, busy, -1)), oc.shape)


# ------------------------------------------------------------------ uncertainty exponent + survival
EPS = np.logspace(-8, -3, 11)
NPAIR = 500_000
MINC = 30
rng = np.random.default_rng(11)
u = np.stack([rng.uniform(0, 1, NPAIR),
              rng.uniform(0, (V_SLOW[1] - V_SLOW[0]) / (V_FULL[1] - V_FULL[0]), NPAIR)], 1)
phi = rng.uniform(0, 2 * math.pi, NPAIR)
dirn = np.stack([np.cos(phi), np.sin(phi)], 1)
to_shot = lambda w: (TH_RANGE[0] + (TH_RANGE[1] - TH_RANGE[0]) * w[:, 0],
                     V_FULL[0] + (V_FULL[1] - V_FULL[0]) * w[:, 1])
res = {}
for key, var in VARIANTS.items():
    t0 = time.time()
    oc0, _, te0 = run(*to_shot(u), var["t_max"], var["box"])
    nd = np.zeros(len(EPS), int)
    for j, e in enumerate(EPS):
        w = u + e * dirn
        bad = (w < 0).any(1) | (w > 1).any(1)
        w[bad] = u[bad] - e * dirn[bad]
        o, _, _ = run(*to_shot(w), var["t_max"], var["box"])
        nd[j] = (o != oc0).sum()
    res[key] = dict(nd=nd, f=nd / NPAIR, oc=oc0, te=te0)
    ok = nd >= MINC
    loc = [f"{math.sqrt(EPS[j]*EPS[j+1]):.0e}:{np.log10(nd[j+1]/nd[j])/np.log10(EPS[j+1]/EPS[j]):.2f}"
           for j in range(len(EPS) - 1) if ok[j] and ok[j + 1]]
    frac = {g.OUTCOME_NAMES[k]: round(100 * float(np.mean(oc0 == k)), 2) for k in range(4)}
    log(f"{var['label']}: {NPAIR*(len(EPS)+1):,} shots in {time.time()-t0:.0f} s; slow-strip outcomes (%) {frac}")
    log("   counts:       " + ", ".join(f"{e:.0e}:{n}" for e, n in zip(EPS, nd)))
    log("   local slopes: " + ", ".join(loc))
    sel = ok & (EPS <= 1e-5)
    if sel.sum() >= 3:
        a = np.polyfit(np.log10(EPS[sel]), np.log10(res[key]["f"][sel]), 1)[0]
        log(f"   alpha fit over eps <= 1e-5 with >= {MINC} pairs: {a:.3f} -> boundary dimension {2-a:.3f}")

# survival: fraction of slow-strip shots still flying at time t (events of any kind end a flight)
for key in ("B", "C"):
    te = res[key]["te"]
    tt = np.linspace(0, VARIANTS[key]["t_max"], 401)
    P = np.array([(te > t).mean() for t in tt])
    res[key]["P"] = (tt, P)
    m = (tt > 6) & (P > 1e-4) & (tt < VARIANTS[key]["t_max"] - 0.5)
    if m.sum() > 5:
        k_exp = -np.polyfit(tt[m], np.log(P[m]), 1)[0]
        k_pow = -np.polyfit(np.log(tt[m]), np.log(P[m]), 1)[0]
        r_exp = np.std(np.log(P[m]) - np.polyval(np.polyfit(tt[m], np.log(P[m]), 1), tt[m]))
        r_pow = np.std(np.log(P[m]) - np.polyval(np.polyfit(np.log(tt[m]), np.log(P[m]), 1), np.log(tt[m])))
        log(f"survival {key}, t in (6, {VARIANTS[key]['t_max']-0.5:.1f}): exponential rate {k_exp:.3f} "
            f"(rms log resid {r_exp:.3f}) vs power law slope {k_pow:.2f} (rms {r_pow:.3f}); "
            f"still flying at T_max: {100*P[-1]:.3f}%")

# ------------------------------------------------------------------ landscape + zoom for C
t0 = time.time()
ocL, dmL = grid(TH_RANGE, V_SLOW, 20.0, 3.0)
iy, ix = zoom_target(ocL)
ths = np.linspace(*TH_RANGE, NPIX, endpoint=False) + (TH_RANGE[1] - TH_RANGE[0]) / (2 * NPIX)
vs = np.linspace(*V_SLOW, NPIX, endpoint=False) + (V_SLOW[1] - V_SLOW[0]) / (2 * NPIX)
wt, wv = (TH_RANGE[1] - TH_RANGE[0]) / 100, (V_SLOW[1] - V_SLOW[0]) / 100
zth, zv = (ths[ix] - wt / 2, ths[ix] + wt / 2), (vs[iy] - wv / 2, vs[iy] + wv / 2)
ocZ, dmZ = grid(zth, zv, 20.0, 3.0)
log(f"\nlandscape + zoom for C: {time.time()-t0:.0f} s; zoom at theta {math.degrees(ths[ix]):.3f} deg, "
    f"v0 {vs[iy]:.5f}; outcomes in zoom: {sorted(g.OUTCOME_NAMES[k] for k in np.unique(ocZ))}; "
    f"sunk {100*np.mean(ocL==g.SUNK):.2f}% of the slow strip")

fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
a = axs[0, 0]
a.imshow(rgb_image(ocL, dmL, 3.0), origin="lower", aspect="auto", interpolation="nearest",
         extent=[-180, 180, *V_SLOW])
a.add_patch(Rectangle((math.degrees(zth[0]), zv[0]), math.degrees(wt), wv, fill=False, ec="white", lw=1.6))
a.add_patch(Rectangle((math.degrees(zth[0]), zv[0]), math.degrees(wt), wv, fill=False, ec=INK, lw=0.6))
a.set_title("C: slow strip, T_max 20, box 3.0", color=INK, loc="left")
a.set_xlabel("θ (deg)"); a.set_ylabel("v₀"); a.set_xticks(np.arange(-180, 181, 45))
a = axs[0, 1]
a.imshow(rgb_image(ocZ, dmZ, 3.0), origin="lower", aspect="auto", interpolation="nearest",
         extent=[math.degrees(zth[0]), math.degrees(zth[1]), *zv])
a.set_title("C: zoom ×100 on the densest sink boundary", color=INK, loc="left")
a.set_xlabel("θ (deg)"); a.set_ylabel("v₀")
a.ticklabel_format(useOffset=False)

a = axs[1, 0]
for key, var in VARIANTS.items():
    nd = res[key]["nd"]; f = res[key]["f"]
    j = np.flatnonzero((nd[:-1] >= MINC) & (nd[1:] >= MINC))
    em = np.sqrt(EPS[j] * EPS[j + 1])
    sl = np.log10(f[j + 1] / f[j]) / np.log10(EPS[j + 1] / EPS[j])
    err = np.sqrt(1 / nd[j] + 1 / nd[j + 1]) / np.log(EPS[j + 1] / EPS[j])
    a.errorbar(em, sl, yerr=err, fmt="o-", color=VAR_COL[key], ms=6, lw=1.8, capsize=2, mec="white",
               mew=1, label=var["label"])
a.axhline(1, color=INK2, ls="--", lw=1)
a.text(1.2e-8, 1.02, "α = 1: smooth boundary", color=INK2, fontsize=8, va="bottom")
a.set_xscale("log"); a.set_ylim(0, 1.4); a.set_xlim(5e-9, 1.5e-3)
a.set_xlabel("pair separation ε (fraction of the full (θ, v₀) box)")
a.set_ylabel("local slope  d log f / d log ε")
a.set_title("Uncertainty exponent, 4-planet slow strip", color=INK, loc="left")
a.grid(True, color="#e4e3df", lw=0.6); a.legend(frameon=False, fontsize=9, loc="lower left")

a = axs[1, 1]
for key in ("B", "C"):
    tt, P = res[key]["P"]
    a.semilogy(tt, np.maximum(P, 1e-7), color=VAR_COL[key], lw=2, label=VARIANTS[key]["label"])
a.axvline(4, color=INK2, ls=":", lw=1)
a.text(4.2, 0.5, "current T_max = 4", color=INK2, fontsize=8)
a.set_xlabel("time t"); a.set_ylabel("fraction of shots still flying")
a.set_title("Survival of slow-strip shots", color=INK, loc="left")
a.grid(True, color="#e4e3df", lw=0.6); a.legend(frameon=False, fontsize=9)
fig.suptitle("Do longer flights make the sink boundary fractal? (4-planet course from step 1)", color=INK)
fig.savefig(OUT + "step1b_longflight.png", dpi=140)
plt.close(fig)
open(OUT + "step1b_log.txt", "w").write("\n".join(log_lines) + "\n")
