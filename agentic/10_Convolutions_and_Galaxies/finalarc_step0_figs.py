"""Final arc, step 0 figures and log: the star strip and the ladder.

Usage: python finalarc_step0_figs.py SOURCE
  SOURCE = unstable: step-0 training (models.train, 15 epochs), results/finalarc_step0_runs10.npz;
           writes finalarc_step0_ladder_unstable.png and finalarc_step0_log.txt
  SOURCE = a finalarc_stable.py recipe (e.g. cosine_d4): results/finalarc_stable_runs.npz;
           writes finalarc_step0_ladder.png and finalarc_step0_stable_log.txt
Both also write results/finalarc_step0_strip.png (independent of training).
Caveat: JPEG pixels are stretched, not linear, and chroma subsampling writes color into
shape; the radial profiles below are unstretched (linear) channel means.
"""
import csv
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import forward as fw
import step3 as s3

BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
SRC = sys.argv[1]
res = dict(np.load(fw.OUT / "finalarc_step0_runs10.npz"))          # test labels, size cut, unstable runs
if SRC == "unstable":
    P = {k: res[f"p{k}_step3"] for k in range(12)} | {"real": res["p_real_trained"]}
    TRAINING = "step-0 training (models.train, 15 epochs)"
    LADDER, LOG = "finalarc_step0_ladder_unstable.png", "finalarc_step0_log.txt"
else:
    st = np.load(fw.OUT / "finalarc_stable_runs.npz")
    P = {k: st[f"p{k}_{SRC}"] for k in range(12)} | {"real": st[f"preal_{SRC}"]}
    TRAINING = f"stable training '{SRC}' (finalarc_stable.py: 10% sim validation split, cosine LR, best epoch, D4 aug)"
    LADDER, LOG = "finalarc_step0_ladder.png", "finalarc_step0_stable_log.txt"
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def acc(p, sel, truth):
    """Accuracy per seed (rows of p) over the selected test images; truth = 1 for stars."""
    return ((np.atleast_2d(p)[:, sel] > 0.5) == truth[sel]).mean(1)


def profile(v, rmax=30):
    """Sky-subtracted channel-mean linear flux in 1 px rings about the light centroid."""
    g = s3.linear(v).mean(-1)
    g = g - np.median(g[s3.R > 50])
    cy, cx = np.unravel_index(np.argmax(g[50:70, 50:70]), (20, 20))
    cy, cx = cy + 50, cx + 50
    w = np.clip(g[cy - 3:cy + 4, cx - 3:cx + 4], 0, None)
    yy, xx = np.mgrid[-3:4, -3:4]
    cy, cx = cy + (w * yy).sum() / w.sum(), cx + (w * xx).sum() / w.sum()
    r = np.hypot(*(np.mgrid[:120, :120] - np.array([cy, cx])[:, None, None]))
    edges = np.arange(rmax + 1)
    return edges[:-1] + 0.5, np.array([g[(r >= a) & (r < a + 1)].mean() for a in edges[:-1]])


# ---- the ladder table ---------------------------------------------------------------------
EPS = 1e-6                                    # P clipped to [EPS, 1 - EPS] in the log-loss


def logloss(p, sel, truth):
    """Mean cross-entropy (nats) per seed over the selected images."""
    q = np.clip(np.atleast_2d(p)[:, sel], EPS, 1 - EPS)
    return -np.where(truth[sel] == 1, np.log(q), np.log(1 - q)).mean(1)


def pstar(p, sel, truth):
    return np.atleast_2d(p)[:, sel].mean(1)


METRICS = {"accuracy": (acc, 100, "%"), "log-loss": (logloss, 1, " nats"), "mean P(star)": (pstar, 1, "")}
kt, Ft = res["kt"], res["Ft"]
real = kt == 2
med = np.median(Ft[real])
subsets = {"all": real, "bright": real & (Ft >= med), "faint": real & (Ft < med), "galaxies": kt == 0}
truth = (kt > 0).astype(int)
n_seeds = len(P[11])
say(f"[training] {TRAINING}")
say(f"[test] step 3's test set: {real.sum()} real stars, median ln F {med:.2f} splits bright/faint "
    f"({subsets['bright'].sum()}/{subsets['faint'].sum()}), {subsets['galaxies'].sum()} galaxies; "
    f"{n_seeds} seeds per rung (0-{n_seeds - 1}); log-loss clips P to [{EPS:g}, 1 - {EPS:g}]")
say("[order] brightness matching moved to rung 1 (user's decision); rungs 6 and 11 are the configs of "
    "the recorded 73.5% (ff5790a) and 82.3% (7d8af91)")
p_cut = (res["r2_test"] < res["t_cut"]).astype(float)
ceil = {m: {k: f(P["real"], s, truth) for k, s in subsets.items()} for m, (f, _, _) in METRICS.items()}
floor = {k: acc(p_cut, s, truth)[0] for k, s in subsets.items()}
for m, (f, sc, unit) in METRICS.items():
    say(f"[ceiling] CNN trained on real stars, {m}: " + ", ".join(
        f"{k} {sc * v.mean():.3g} +/- {sc * v.std(ddof=1):.2g}{unit}" for k, v in ceil[m].items()))
say(f"[floor] size cut r_rms < {res['t_cut']:.2f} px: " + ", ".join(
    f"{k} {100 * v:.1f}%" for k, v in floor.items()) + "  (step 3: 79.5%)")
table = {m: {} for m in METRICS}
for m, (f, sc, unit) in METRICS.items():
    say(f"[ladder] {m}, mean +/- seed std ({n_seeds} seeds); real stars all / bright / faint, then test galaxies")
    for k in range(12):
        table[m][k] = {name: f(P[k], sel, truth) for name, sel in subsets.items()}
        say(f"[ladder] {m:12s} {k:2d} {fw.RUNG_NAMES[k]:26s} " + "  ".join(
            f"{sc * v.mean():6.3g} +/- {sc * v.std(ddof=1):5.2g}" for v in table[m][k].values()))
say("[ladder] accuracy per seed, all real stars:")
for k in range(12):
    say(f"[ladder]   rung {k:2d}: " + " ".join(f"{100 * a:.1f}" for a in table["accuracy"][k]["all"]))
clip_real = res["kt_clip"] == 2
for k in (6, 8, 11) if SRC == "unstable" else ():
    a = acc(res[f"p{k}_ff5790a"], clip_real, (res["kt_clip"] > 0).astype(int))
    say(f"[ff5790a test set, per-channel clip] rung {k:2d}: {100 * a.mean():.1f} +/- {100 * a.std(ddof=1):.1f}%")
bar = 2 * table["accuracy"][11]["all"].std(ddof=1)
say(f"[bar] 2 x seed std of the full model's real-star accuracy: {100 * bar:.1f} points")

# ---- the ladder figure --------------------------------------------------------------------
TITLES = {"all": "all real stars", "bright": "bright real stars", "faint": "faint real stars",
          "galaxies": "test galaxies (DR16): the other side"}
fig, axes = plt.subplots(3, 4, figsize=(19, 13), sharex=True, sharey="row", constrained_layout=True)
x = np.arange(12)
for row, (m, (f, sc, unit)) in enumerate(METRICS.items()):
    for ax, name in zip(axes[row], subsets):
        v = np.array([table[m][k][name] for k in x])
        c = sc * ceil[m][name].mean()
        ax.axhline(c, color=MUTED, lw=1, ls="--")
        ax.annotate(f"trained on real stars {c:.3g}{unit}", (0.01, c), xycoords=("axes fraction", "data"),
                    xytext=(0, 3), textcoords="offset points", fontsize=8, color=MUTED)
        if m == "accuracy":
            ax.axhline(100 * floor[name], color=MUTED, lw=1, ls=":")
            ax.annotate(f"size cut {100 * floor[name]:.1f}%", (0.01, 100 * floor[name]),
                        xycoords=("axes fraction", "data"), xytext=(0, -11), textcoords="offset points",
                        fontsize=8, color=MUTED)
        ax.errorbar(x, sc * v.mean(1), sc * v.std(1, ddof=1), fmt="o-", color=BLUE, ms=6, lw=2, capsize=3,
                    label=f"sim-trained CNN, mean +/- seed std ({n_seeds} seeds)")
        if m == "accuracy" and name == "all":
            ax.plot([6, 11], [73.5, 82.3], "D", mfc="none", mec=ORANGE, ms=9, mew=1.5,
                    label="recorded in commits (1 seed)")
            ax.legend(loc="lower right", fontsize=8)
        if row == 0:
            ax.set_title(TITLES[name], fontsize=11)
        ax.grid(axis="y", color="0.9", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[row, 0].set_ylabel({"accuracy": "test accuracy (%)", "log-loss": "log-loss (nats, lower is better)",
                             "mean P(star)": "mean P(star)\n(stars: want 1, galaxies: want 0)"}[m])
axes[1, 0].set_yscale("log")
axes[1, 0].set_ylim(1e-3, 40)                 # rungs 0-1 galaxies sit below: P(star) ~ 1e-7
for ax in axes[-1]:
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k} {n}" for k, n in enumerate(fw.RUNG_NAMES)], rotation=60, ha="right", fontsize=8)
fig.suptitle(f"The sim-to-real ladder, {TRAINING}: each rung adds one ingredient to the simulated "
             "stars (bright/faint split at the median flux of the test stars)", fontsize=10)
fig.savefig(fw.OUT / LADDER, dpi=130)

# ---- the star strip -----------------------------------------------------------------------
rows = list(csv.DictReader(open(s3.SD / "stars" / "index.csv")))
mag = np.array([float(r["psfMag_r"]) for r in rows])
j = int(np.argmin(np.abs(mag - 16.0)))
real_v = np.asarray(Image.open(s3.SD / "stars" / f"{rows[j]['name']}.jpg"))
F = s3.total_flux(s3.linear(real_v))
sky_names = np.load(fw.OUT / "step3_sky_usable.npy")
_, sky = s3.load_dir("sky", sky_names[:1])
FWHM, TEMP = float(np.median(s3.FWHM_REAL)), 5800.0
say(f"[strip] real star {rows[j]['name']} (r = {mag[j]:.2f}, {rows[j]['subclass']}), ln F = {np.log(F):.2f}; "
    f"sim stars at the same F, FWHM {FWHM:.2f} px, {TEMP:.0f} K, one sky frame, same phase seed")
imgs = [fw.render_star(fw.rung(k), F, FWHM, TEMP, sky[0])[0] for k in range(12)] + [real_v]
titles = [f"{k}\n{n}" for k, n in enumerate(fw.RUNG_NAMES)] + [f"real SDSS star\nr = {mag[j]:.1f}"]
for k in (1, 6):
    titles[k] += "\n(galaxy side: star\nunchanged)"
rp, prof_real = profile(real_v)
fig, axes = plt.subplots(2, 13, figsize=(22, 5.2), gridspec_kw={"height_ratios": [1, 0.8]},
                         constrained_layout=True)
for c, (v, t) in enumerate(zip(imgs, titles)):
    axes[0, c].imshow(v[35:85, 35:85])
    axes[0, c].set_title(t, fontsize=7.5)
    axes[0, c].set_xticks([])
    axes[0, c].set_yticks([])
    rr, pr = profile(v)
    ax = axes[1, c]
    ax.semilogy(rp, np.clip(prof_real, 1e-3, None), color=MUTED, lw=1, ls="--")
    ax.semilogy(rr, np.clip(pr, 1e-3, None), color=BLUE if c < 12 else INK, lw=1.8)
    ax.set_ylim(1e-3, 3 * prof_real.max())
    ax.set_xlabel("r (px)", fontsize=7)
    ax.tick_params(labelsize=6)
    if c:
        ax.set_yticklabels([])
    s = np.flatnonzero((rr > 4) & (rr < 15))
    say(f"[strip] rung {c:2d}: ln(sim/real) of the ring flux, core r < 3 px {np.log(pr[:3].sum() / prof_real[:3].sum()):+.2f}, "
        f"wings 4-15 px {np.log(np.clip(pr[s], 1e-3, None).sum() / prof_real[s].sum()):+.2f}" if c < 12 else
        f"[strip] col 12 is the real star")
axes[1, 0].set_ylabel("linear flux per px\n(sky-subtracted)", fontsize=7)
fig.suptitle("One star at each rung (same flux as the real star at the right); dashed: the real "
             "star's profile. Top: stretched JPEG view (stretched, not linear)", fontsize=10)
fig.savefig(fw.OUT / "finalarc_step0_strip.png", dpi=140)

for line in (fw.OUT / "finalarc_step0_repro_log.txt").read_text().splitlines():   # finalarc_step0_repro.py
    say("[repro] " + line)
say(f"[memory] peak RSS of the ladder run {(res if SRC == 'unstable' else st)['peak_rss_gb']:.2f} GB")
(fw.OUT / LOG).write_text("\n".join(log) + "\n")
