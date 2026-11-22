"""Final arc, step 3: tables and figures from results/finalarc_step3_runs.npz.
Usage: python finalarc_step3_figs.py CACHE -> results/finalarc_step3_redshift_strip.png,
results/finalarc_step3_before_after.png, results/finalarc_step3_size_ratio.png,
results/finalarc_step3_log.txt (includes finalarc_step3_build_log.txt).
Gray rows are the color-blind control: every image reduced to its channel mean, train and
test (the K-correction, ignored here, changes colors, not sizes).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import finalarc_attr as fa
import forward as fw
import step3 as s3

torch.set_num_threads(4)
cache = Path(sys.argv[1])
OUT = fw.OUT
BLUE, ORANGE, MUTED = "#2a78d6", "#eb6834", "#52514e"
res = np.load(OUT / "finalarc_step3_runs.npz")
r10 = np.load(OUT / "finalarc_step0_runs10.npz")
ev = np.load(cache / "evalsets.npz")
rt = np.load(cache / "test_redshift.npz")
kt, Ft = r10["kt"], r10["Ft"]
tf, rf = ev["type_field"], ev["r_field"]
ysim = np.load(cache / "test_sim_rung11.npz")["y"]
TAGS = {"rung11": "before (step 2 full model)", "z": "old after (+ redshifted galaxies)",
        "zA": "fixed after (stars redshifted too)", "zB": "fix (b): bank extra PSF",
        "zAB": "fixes (a)+(b)", "base_gray": "gray, before", "z_gray": "gray, old after", "zA_gray": "gray, fixed after"}
log = list((OUT / "finalarc_step3_build_log.txt").read_text().splitlines())
for line in log:
    print(line)


def say(s):
    print(s, flush=True)
    log.append(s)


def acc(p, sel, star):
    return 100 * ((p[:, sel] > 0.5) == star).mean(1)


real = kt == 2
med = np.median(Ft[real])
RBINS = [(14, 18), (18, 19), (19, 20), (20, 21)]


def columns(t):
    p3, q, f, z, sm = (res[f"p_{t}_{n}"] for n in ("step3", "qso", "field", "redshift", "sim"))
    c = {"real stars": acc(p3, real, True), "bright": acc(p3, real & (Ft >= med), True),
         "faint": acc(p3, real & (Ft < med), True), "test gals": acc(p3, kt == 0, False),
         "quasars": acc(q, np.ones(q.shape[1], bool), True), "7a stars": acc(f, tf == 6, True)}
    for lo, hi in RBINS:
        c[f"7a gal {lo}-{hi}"] = acc(f, (tf == 3) & (rf >= lo) & (rf < hi), False)
    c["redshifted"] = acc(z, np.ones(z.shape[1], bool), False)
    c["sim"] = 100 * ((sm > 0.5) == ysim).mean(1)
    return c


table = {t: columns(t) for t in TAGS if f"p_{t}_step3" in res.files}
cols = list(table["rung11"])
say(f"[sets] step-7a catalog galaxies per r bin: " + ", ".join(
    f"{lo}-{hi}: {np.sum((tf == 3) & (rf >= lo) & (rf < hi))}" for lo, hi in RBINS) + f"; catalog stars {np.sum(tf == 6)}")
say("[table] accuracy %, mean +/- seed std (10 seeds); '7a gal' = step-7a catalog galaxies called galaxy, "
    "'redshifted' = redshifted test galaxies called galaxy")
for c in cols:
    say(f"[table] {c:14s} " + "  ".join(f"{TAGS[t]:>30s}: {v[c].mean():5.1f} +/- {v[c].std(ddof=1):4.1f}"
                                        for t, v in table.items()))
for t in [t for t in ("z", "zA", "zB", "zAB") if t in table]:
    d = table[t]["real stars"].mean() - table["rung11"]["real stars"].mean()
    say(f"[stars] real-star accuracy, {TAGS[t]} - before: {d:+.1f} points (step-1 bar 6.7)")

# ---- accuracy vs intrinsic half-light radius / PSF FWHM ---------------------------------------------
t_cut = float(r10["t_cut"])
r2 = np.array([s3.second_moment_radius(v) for v in rt["X"]])
EDGES = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2, 3, 6]
ratio = rt["ratio"]
mids, rows = [], []
say(f"[ratio] redshifted test galaxies called galaxy, by intrinsic half-light radius / PSF FWHM (3.5 px); "
    f"size cut r_rms > {t_cut:.2f} px (step 3's, fit on the full model's training set)")
for lo, hi in zip(EDGES[:-1], EDGES[1:]):
    sel = (ratio >= lo) & (ratio < hi)
    if sel.sum() < 10:
        continue
    vals = {t: acc(res[f"p_{t}_redshift"], sel, False) for t in ("rung11", "z", "zA", "zB", "zAB")
            if f"p_{t}_redshift" in res.files}
    cut = 100 * np.mean(r2[sel] >= t_cut)
    mids.append(np.median(ratio[sel]))
    rows.append((vals["rung11"], vals["z"], cut, vals["zA"]))
    say(f"[ratio] {lo:4.2f}-{hi:4.2f} (n = {sel.sum():3d}): CNN before {vals['rung11'].mean():5.1f}, old after "
        f"{vals['z'].mean():5.1f} +/- {vals['z'].std(ddof=1):.1f}, fixed after {vals['zA'].mean():5.1f} +/- "
        f"{vals['zA'].std(ddof=1):.1f}, size cut {cut:5.1f}" + "".join(
            f", {TAGS[t]} {vals[t].mean():5.1f}" for t in ("zB", "zAB") if t in vals))
fig, ax = plt.subplots(figsize=(6.5, 4.4), constrained_layout=True)
ax.errorbar(mids, [r[0].mean() for r in rows], [r[0].std(ddof=1) for r in rows], fmt="s--", color=MUTED,
            capsize=3, label="CNN before (step 2 full model)")
ax.errorbar(mids, [r[1].mean() for r in rows], [r[1].std(ddof=1) for r in rows], fmt="o:", color="0.6",
            capsize=3, label="CNN old after (stars not redshifted)")
ax.errorbar(mids, [r[3].mean() for r in rows], [r[3].std(ddof=1) for r in rows], fmt="o-", color=BLUE,
            capsize=3, label="CNN fixed after (stars redshifted too)")
ax.plot(mids, [r[2] for r in rows], "^-", color=ORANGE, label=f"size cut (r_rms > {t_cut:.2f} px)")
ax.axvline(1, color="0.7", lw=1, ls=":")
ax.set_xscale("log")
ax.set_xlabel("intrinsic half-light radius / PSF FWHM")
ax.set_ylabel("redshifted test galaxies called galaxy (%)")
ax.set_ylim(0, 101)
ax.legend(fontsize=8)
ax.set_title("The physical limit: galaxies smaller than the PSF look like stars", fontsize=10)
fig.savefig(OUT / "finalarc_step3_size_ratio.png", dpi=140)

# ---- before / after vs r ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
x = [(lo + hi) / 2 for lo, hi in RBINS]
for t, c, mk in [("rung11", MUTED, "s--"), ("z", "0.6", "o:"), ("zA", BLUE, "o-"), ("zA_gray", ORANGE, "o-.")]:
    if t in table:
        v = np.array([table[t][f"7a gal {lo}-{hi}"] for lo, hi in RBINS])
        ax.errorbar(x, v.mean(1), v.std(1, ddof=1), fmt=mk, color=c, capsize=3, label=f"galaxies: {TAGS[t]}")
for t, c in [("rung11", MUTED), ("z", "0.6"), ("zA", BLUE)]:
    v = table[t]["7a stars"]
    ax.axhline(v.mean(), color=c, lw=1, ls="-." if t == "rung11" else "-")
    ax.text(14.1, v.mean() + 1, f"catalog stars called star, {TAGS[t].split(' (')[0]}: {v.mean():.0f}%", fontsize=7,
            color=c)
ax.plot([18.5, 19.5, 20.5], [42, 4, 1], "D", mfc="none", mec="k", label="step 7a (step-5 classifier)")
ax.set_xlabel("SDSS model magnitude r")
ax.set_ylabel("step-7a catalog galaxies called galaxy (%)")
ax.set_ylim(0, 101)
ax.legend(fontsize=7, loc="lower left")
ax.set_title("Real faint galaxies in the step-7a fields, before and after adding redshifted galaxies", fontsize=9)
fig.savefig(OUT / "finalarc_step3_before_after.png", dpi=140)

# ---- the redshift strip ---------------------------------------------------------------------------------
st = np.load(cache / "strip.npz")
P = {}
STRIP = ("rung11", "z", "zA")
for t in STRIP:
    ps = []
    for seed in range(10):
        net, m, s = fa.load_net(cache, t, seed)
        ps.append(1 - fa.prob(net, fa.to_x(st["X"], m, s), 1).cpu().numpy())
    P[t] = np.mean(ps, 0)
fig, axes = plt.subplots(len(STRIP), len(st["z"]), figsize=(2.3 * len(st["z"]), 8), constrained_layout=True)
for r, t in enumerate(STRIP):
    for c, (v, z, rm) in enumerate(zip(st["X"], st["z"], st["r"])):
        axes[r, c].imshow(v)
        axes[r, c].set_title(f"z = {z:.2f}, r = {rm:.1f}\nP(galaxy) = {P[t][c]:.2f}\ncalled: "
                             f"{'galaxy' if P[t][c] > 0.5 else 'star'}", fontsize=8)
        axes[r, c].set_xticks([])
        axes[r, c].set_yticks([])
    axes[r, 0].set_ylabel(f"spiral, redshifted\n{TAGS[t]}", fontsize=8)
fig.suptitle(f"One Galaxy Zoo spiral (z0 = {float(st['z0']):.3f}) artificially redshifted; P(galaxy) is the 10-seed "
             "mean.\nJPEG pixels are stretched, not linear; no K-correction (colors are not shifted).", fontsize=9)
fig.savefig(OUT / "finalarc_step3_redshift_strip.png", dpi=130)
say("[strip] P(galaxy) by z, before / old after / fixed after: " + ", ".join(
    f"z {z:.2f}: {a:.2f}/{b:.2f}/{c:.2f}" for z, a, b, c in zip(st["z"], P["rung11"], P["z"], P["zA"])))
(OUT / "finalarc_step3_log.txt").write_text("\n".join(log) + "\n")
