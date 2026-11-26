"""Step 3, plot 3 and the prediction check: robust basin or sliver?

    python step3_basins.py [--tier 1|2]

For every held-out 1-2 planet course that both the policy's mean shot and CMA-ES sink (step 2's first
sinking CMA-ES shot), measure the width of the sunk basin around each shot: perturb the shot by eps in
(theta, log v0) -- the policy's own action space -- in 64 random directions. f(eps) is the fraction of
perturbed shots that don't sink, and the width is the largest eps (counting up from 1e-4 on a log grid)
before f first reaches 10%.
Prediction (plan, step 3): the policy's shots sit in wider basins than CMA-ES's, because a policy that
samples around its mean pays for slivers and an optimizer that stops at the first sink doesn't. The
policy's spread sigma is reported next to the widths: a policy whose sigma is far below its basin widths
no longer pays that cost.
Policies: tier 1, the three wide (3 x 512) seeds; tier 2, the t2_ runs.
Outputs: results/step3_basins_tier<t>.png (maps for three courses + width scatter), step3_basins_tier<t>_log.txt
"""
import sys, os, math, argparse
import numpy as np
import torch
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--tier", type=int, default=1, choices=[1, 2])
cli = ap.parse_args()
sys.argv = [sys.argv[0], "--tier", str(cli.tier)]           # step3's argparse sees only the tier
import step3 as s3
import golf as g
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

OUT = "results/"
TIER = cli.tier
RUNS = ["floor_wide", "wide_s1", "wide_s2"] if TIER == 1 else \
    sorted(f[:-7] for f in os.listdir(s3.CKPT) if f.startswith("t2_") and f.endswith("_100.pt"))
EPS = np.logspace(-4, math.log10(0.3), 70)
N_DIR, F_MAX = 64, 0.10
lines = []


def log(x=""):
    print(x, flush=True); lines.append(x)


def load(run):
    ck = torch.load(s3.CKPT + f"{run}_100.pt", weights_only=False)
    a = ck["args"]
    pol = s3.Policy(h=a["width"], depth=a["depth"], sig_min=tuple(a["sig_min"])).to(s3.DEV)
    pol.load_state_dict(ck["model"])
    return pol.eval()


def widths(cidx, th, logv, seed=0):
    """Basin width around shot k on course cidx[k] (all shots sink at eps = 0)."""
    rng = np.random.default_rng(seed)
    n = len(cidx)
    phi = rng.uniform(0, 2 * math.pi, (n, len(EPS), N_DIR))
    T = th[:, None, None] + EPS[None, :, None] * np.cos(phi)
    LV = logv[:, None, None] + EPS[None, :, None] * np.sin(phi)
    idx = np.broadcast_to(cidx[:, None, None], T.shape).ravel()
    oc, _, _ = g.run_shots(s3.TEST, idx, T.ravel(), np.exp(LV.ravel()), t_max=s3.t_max())
    f = (oc != g.SUNK).reshape(n, len(EPS), N_DIR).mean(2)          # (n, n_eps)
    bad = f >= F_MAX
    first_bad = np.where(bad.any(1), bad.argmax(1), len(EPS))
    w = np.where(first_bad > 0, EPS[np.maximum(first_bad - 1, 0)], 0.0)
    return w, f


o2 = np.load(OUT + f"step2_tier{TIER}.npz")
sel_n = np.isin(s3.TEST_N, (1, 2))
cma_ok = sel_n & np.isfinite(o2["cma_first"])
cma_th, cma_v = o2["cma_shot"][:, 0], o2["cma_shot"][:, 1]
log(f"tier {TIER} (T_max = {s3.t_max():g}); 1-2 planet test courses: {sel_n.sum()}, sunk by CMA-ES: {cma_ok.sum()}")

res = {}
for run in RUNS:
    pol = load(run)
    with torch.no_grad():
        mu, sig, _ = pol(s3.observe(s3.TEST))
    th, v = s3.to_shot(mu)
    th, v, sig = th.cpu().numpy(), v.cpu().numpy(), sig.cpu().numpy()
    oc, _, _ = g.run_shots(s3.TEST, np.arange(len(th)), th, v, t_max=s3.t_max())
    both = np.flatnonzero(cma_ok & (oc == g.SUNK))
    w_pol, f_pol = widths(both, th[both], np.log(v[both]), seed=1)
    w_cma, f_cma = widths(both, cma_th[both], np.log(cma_v[both]), seed=2)
    wins = np.mean(w_pol > w_cma); ties = np.mean(w_pol == w_cma)
    p = stats.wilcoxon(np.log(w_pol + 1e-6), np.log(w_cma + 1e-6), alternative="greater").pvalue
    res[run] = dict(both=both, th=th, v=v, sig=sig, w_pol=w_pol, w_cma=w_cma)
    log(f"{run}: {len(both)} courses sunk by both; median basin width policy {np.median(w_pol):.4f}, "
        f"CMA-ES {np.median(w_cma):.4f} (ratio of medians {np.median(w_pol) / np.median(w_cma):.1f}); policy wider on "
        f"{100 * wins:.0f}%, equal on {100 * ties:.0f}% (Wilcoxon one-sided p = {p:.1e}); "
        f"policy sigma (theta, log v0) median {np.median(sig[both, 0]):.4f}, {np.median(sig[both, 1]):.4f}")
    log(f"    width below the policy's own sigma_theta: policy {100 * np.mean(w_pol < sig[both, 0]):.0f}% of courses, "
        f"CMA-ES {100 * np.mean(w_cma < sig[both, 0]):.0f}%")
    for N in (1, 2):
        m = s3.TEST_N[both] == N
        log(f"    N = {N}: n = {m.sum()}, median width policy {np.median(w_pol[m]):.4f}, CMA-ES {np.median(w_cma[m]):.4f}")
pred = all(np.median(r["w_pol"]) > np.median(r["w_cma"]) for r in res.values())
log(f"prediction (policy basins wider than CMA-ES's, every run): {'HOLDS' if pred else 'FAILS'}")

# ---- figure: three courses (full map, zoom on each shot) and the width scatter ----------------------------
best = max(res, key=lambda k: len(res[k]["both"]))
r = res[best]
show = [int(r["both"][np.flatnonzero(s3.TEST_N[r["both"]] == N)[0]]) for N in (1, 2)] + \
       [int(r["both"][np.flatnonzero(s3.TEST_N[r["both"]] == 2)[1]])]
SKY, SUNK, CRASH = np.array([0.16, 0.33, 0.62]), np.array([0.95, 0.62, 0.15]), np.array([0.22, 0.22, 0.22])


def outcome_map(i, th_ax, lv_ax):
    TH, LV = np.meshgrid(th_ax, lv_ax)
    oc, dm, _ = g.run_shots(s3.TEST, np.full(TH.size, i), TH.ravel(), np.exp(LV.ravel()), t_max=s3.t_max())
    oc, dm = oc.reshape(TH.shape), dm.reshape(TH.shape)
    shade = np.clip(1 - dm / 0.5, 0.15, 1)[..., None]
    img = SKY * shade
    img[oc == g.CRASH] = CRASH
    img[oc == g.SUNK] = SUNK
    return img


fig = plt.figure(figsize=(17, 13))
gs = fig.add_gridspec(3, 4, width_ratios=[1.25, 1, 1, 1.35], wspace=0.28, hspace=0.32)
ZOOM = 0.06
for row, i in enumerate(show):
    pth, plv = r["th"][i], math.log(r["v"][i])
    cth, clv = cma_th[i], math.log(cma_v[i])
    sth, slv = r["sig"][i]
    k = int(np.flatnonzero(r["both"] == i)[0])
    ax = fig.add_subplot(gs[row, 0])
    th_ax = np.linspace(-math.pi, math.pi, 400); lv_ax = np.linspace(*s3.LOGV, 300)
    ax.imshow(outcome_map(i, th_ax, lv_ax), origin="lower", aspect="auto",
              extent=[th_ax[0], th_ax[-1], lv_ax[0], lv_ax[-1]], interpolation="nearest")
    ax.plot(pth, plv, "o", mfc="none", mec="white", ms=9, mew=1.6, label="policy mean shot")
    ax.plot(cth, clv, "x", color="#ff4fa0", ms=9, mew=2, label="CMA-ES first sink")
    ax.set(xlabel=r"launch angle $\theta$ (rad)", ylabel=r"log $v_0$",
           title=f"course {i}, {s3.TEST_N[i]} planet{'s' * int(s3.TEST_N[i] > 1)}: every shot")
    if row == 0:
        ax.legend(fontsize=8, loc="upper right", framealpha=0.85)
    for col, (x0, y0, name, w) in enumerate([(pth, plv, "policy", r["w_pol"][k]), (cth, clv, "CMA-ES", r["w_cma"][k])]):
        ax = fig.add_subplot(gs[row, 1 + col])
        th_ax = np.linspace(x0 - ZOOM, x0 + ZOOM, 241); lv_ax = np.linspace(y0 - ZOOM, y0 + ZOOM, 241)
        ax.imshow(outcome_map(i, th_ax, lv_ax), origin="lower", aspect="equal",
                  extent=[th_ax[0], th_ax[-1], lv_ax[0], lv_ax[-1]], interpolation="nearest")
        ax.add_patch(plt.Circle((x0, y0), max(w, 1e-4), fill=False, color="white", ls="--", lw=1.2))
        if name == "policy":
            ax.add_patch(Ellipse((x0, y0), 2 * sth, 2 * slv, fill=False, color="white", lw=1.6))
            ax.plot(x0, y0, "o", mfc="none", mec="white", ms=6)
        else:
            ax.plot(x0, y0, "x", color="#ff4fa0", ms=8, mew=2)
        ax.set(xlabel=r"$\theta$", title=f"{name}: basin width " + (f"{w:.4f}" if w > 0 else "< 1e-4"))
        ax.tick_params(labelsize=7)
ax = fig.add_subplot(gs[:, 3])
cols = ["#6250d6", "#eda100", "#7a5a2e", "#2a78d6", "#1baf7a"]
for (run, rr), c in zip(res.items(), cols):
    ax.scatter(np.maximum(rr["w_cma"], 5e-5), np.maximum(rr["w_pol"], 5e-5), s=9, alpha=0.5, color=c,
               label=f"{run}: policy wider on {100 * np.mean(rr['w_pol'] > rr['w_cma']):.0f}%")
ax.plot([5e-5, 0.5], [5e-5, 0.5], "k--", lw=0.8)
ax.axhline(np.median(r["sig"][r["both"], 0]), color="gray", ls=":", lw=1, label=r"policy $\sigma_\theta$ (median)")
ax.set(xscale="log", yscale="log", xlim=(4e-5, 0.06), ylim=(4e-5, 0.06), xlabel="CMA-ES shot: basin width", ylabel="policy shot: basin width",
       title="Basin width around each method's shot,\nsame course (1-2 planets, both sink)")
ax.legend(fontsize=8, loc="lower right")
fig.suptitle(f"Robust basin or sliver? Tier {TIER} (T_max = {s3.t_max():g}). Gold: sinks; charcoal: crashes; blue: misses "
             f"(brighter = closer).\nZooms are ±{ZOOM} around each shot. Dashed circle: the basin width (perturbations of that "
             f"size fail < 10% of the time); solid ellipse: the policy's 1σ spread.", fontsize=11)
fig.savefig(OUT + f"step3_basins_tier{TIER}.png", dpi=110, bbox_inches="tight")
open(OUT + f"step3_basins_tier{TIER}_log.txt", "w").write("\n".join(lines) + "\n")
