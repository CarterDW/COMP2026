"""Final arc, step 4: the step-3 point-source test on the catalog-color networks (a thin
variant of finalarc_step3_pointsource.py; its outputs are not touched). Networks: the step-1
full model (rung11) and step-3 (a)+(b) (zAB), blackbody star colors, and their catalog-color
retrainings catB and catA (weights in results/catcolors_nets/). Added: a point-source set of
catalog-colored stars (red ones included) through the same pipeline, the size-ratio table,
and the treatment of compact red objects (split by core color). Evaluation only.

Original description:

Is the step-3 CNN's ability to call sub-PSF redshifted galaxies "galaxy" a leftover
signature of the redshifting pipeline, or real resolving power? TRUE point sources go
through the same pipeline as the redshifted test galaxies, paired one to one with them (the
step-3 test loop is replayed: same z0, z, so the same shrink s and dimming):
  sim, Moffat   a full-model simulated star at the paired galaxy's original flux, on a
                real test sky frame, stretched + JPEG'd like a cutout, then redshifted with
                the Moffat extra PSF (as the test galaxies);
  sim, bank     the same with the bank extra PSF (the fix-(b) kernel);
  real, Moffat  a real star from step 3's real-star TRAINING split (never the test stars),
                faded to the galaxy's original flux when brighter (dimming only, never
                amplified; fainter stars keep their own flux), then redshifted (Moffat).
References: the unprocessed simulated and real test stars of step 3.
Rule, stated before looking: processed point sources called galaxy at a rate comparable
to the sub-PSF galaxies (> ~30%) = the pipeline leaves a signature (shortcut); if they stay
>~90% star while sub-PSF galaxies are ~91% galaxy, the network resolves them (then the
galaxy-call rate for sub-PSF galaxies should fall for faint objects).
Usage: python finalarc_step4_catcolors_pointsource.py CACHE ->
results/finalarc_step4_catcolors_pointsource.png, results/finalarc_step4_catcolors_pointsource_log.txt
"""
import csv
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import forward as fw
import models
import redshift as rz
import step3 as s3

torch.set_num_threads(4)
R_LO, R_HI = 17.5, 21.5
cache = Path(sys.argv[1])
OUT = fw.OUT
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


_, d = fw.splits(star_images=True, galaxies="dr16")
imgs, sky = d["dr16"], d["sky_te"]
phot = {r["dr7objid"]: r for r in csv.DictReader(open(s3.SD / "galaxy_photometry.csv"))}
z0 = np.array([float(phot[i]["z"]) if i in phot and phot[i]["z"] else np.nan for i in s3.ids])
r0 = np.array([float(phot[i]["modelMag_r"]) if i in phot else np.nan for i in s3.ids])
ok = np.isfinite(z0) & (z0 > 0.005) & np.isfinite(r0) & (r0 < R_HI - 1)
te = d["gal_te"][ok[d["gal_te"]]]
T = np.load(cache / "test_redshift.npz")
rs_tr = d["rs_tr"]
sflux = np.array([s3.total_flux(s3.linear(v)) for v in rs_tr])

rng, rng_p, rng_c = np.random.default_rng(6), np.random.default_rng(66), np.random.default_rng(77)
CAT = replace(fw.FULL, star_colors="catalog")
sets = {"sim, Moffat": [], "sim, bank": [], "real, Moffat": [], "sim catalog, Moffat": []}
flux_ratio = []
n = 0
for i in te:
    F0 = s3.total_flux(s3.linear(imgs[i]))
    for _ in range(2):
        rt = rng.uniform(max(R_LO, r0[i] + 0.05), R_HI)          # replay of the test loop
        z = rz.z_for_dm(z0[i], rt - r0[i])
        j = rng.integers(len(sky))
        if n < 3:
            assert np.array_equal(s3.finish(rz.redshift(imgs[i], z0[i], z, sky[j])[0]), T["X"][n]), \
                "the replay must reproduce the redshifted test galaxies"
        star = fw.star_light(fw.FULL, rng_p, s3.FWHM_REAL[rng_p.integers(len(s3.FWHM_REAL))], F0,
                             fw.star_color(fw.FULL, rng_p))
        pre = fw.finish(s3.linear(sky[rng_p.integers(len(sky))]) + star, fw.FULL)
        jj = rng_p.integers(len(sky))
        for name, ex in [("sim, Moffat", "moffat"), ("sim, bank", "bank")]:
            sets[name].append(s3.finish(rz.redshift(pre, z0[i], z, sky[jj], extra=ex)[0]))
        brighter = np.flatnonzero(sflux >= F0)
        k = rng_p.choice(brighter) if len(brighter) else int(np.argmax(sflux))
        f = min(1.0, F0 / sflux[k])
        flux_ratio.append(f * sflux[k] / F0)
        pre_r = s3.finish(s3.fade(rs_tr[k], f, sky[rng_p.integers(len(sky))]))
        sets["real, Moffat"].append(s3.finish(rz.redshift(pre_r, z0[i], z, sky[jj])[0]))
        star_c = fw.star_light(CAT, rng_c, s3.FWHM_REAL[rng_c.integers(len(s3.FWHM_REAL))], F0, fw.star_color(CAT, rng_c))
        pre_c = fw.finish(s3.linear(sky[rng_c.integers(len(sky))]) + star_c, CAT)
        sets["sim catalog, Moffat"].append(s3.finish(rz.redshift(pre_c, z0[i], z, sky[jj])[0]))
        n += 1
sets = {k: np.stack(v) for k, v in sets.items()}
flux_ratio = np.array(flux_ratio)
del d
say(f"[sets] {n} point sources per set, each paired with a redshifted test galaxy (same z0, z, s); real "
    f"stars from step 3's training split, flux / paired galaxy's flux: median {np.median(flux_ratio):.2f}, "
    f"{100 * np.mean(flux_ratio < 0.99):.0f}% fainter than their galaxy (no amplification)")

Xt = np.load(cache / "test_step3.npz")["Xt"]
kt = np.load(OUT / "finalarc_step0_runs10.npz")["kt"]
evals = dict(sets, **{"unprocessed sim stars": Xt[kt == 1], "unprocessed real test stars": Xt[kt == 2],
                      "redshifted galaxies": T["X"]})
TAGS = {"rung11": "full, blackbody", "catB": "full, catalog", "zAB": "(a)+(b), blackbody", "catA": "(a)+(b), catalog"}


def pgal(tag):
    """P(galaxy), (10 seeds, n) per evaluation set."""
    out = {k: [] for k in evals}
    for seed in range(10):
        ck = torch.load((OUT / "catcolors_nets" if tag.startswith("cat") else cache / "nets") / f"{tag}_seed{seed}.pt",
                        weights_only=False)
        net = models.cnn()
        net.load_state_dict(ck["state"])
        net.to(models.DEVICE).eval()
        gray = ck.get("gray", False)
        for k, X in evals.items():
            ps = []
            with torch.no_grad():
                for a in range(0, len(X), 500):
                    x = torch.from_numpy(X[a:a + 500]).to(models.DEVICE).permute(0, 3, 1, 2).float()
                    if gray:
                        x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
                    ps.append(torch.softmax(net((x / 255.0 - ck["mean"]) / ck["std"]), 1)[:, 0].cpu().numpy())
            out[k].append(np.concatenate(ps))
    return {k: np.array(v) for k, v in out.items()}


P = {t: pgal(t) for t in TAGS}
s, ratio, rmag = T["s"], T["ratio"], T["r"]
sub = ratio < 0.5
say("[called galaxy] fraction with P(galaxy) > 0.5, % (mean +/- seed std over 10 networks); 'sub-PSF galaxies' = "
    "redshifted test galaxies with intrinsic half-light radius / PSF FWHM < 0.5")
cols = ["redshifted galaxies", "sub-PSF galaxies", "sim, Moffat", "sim catalog, Moffat", "sim, bank", "real, Moffat",
        "unprocessed sim stars", "unprocessed real test stars"]
say(f"[called galaxy] {'':14s}" + "".join(f"{c:>24s}" for c in cols))
for t, name in TAGS.items():
    vals = []
    for c in cols:
        p = P[t]["redshifted galaxies"][:, sub] if c == "sub-PSF galaxies" else P[t][c]
        a = 100 * (p > 0.5).mean(1)
        vals.append(f"{a.mean():15.1f} +/- {a.std(ddof=1):4.1f}")
    say(f"[called galaxy] {name:14s}" + "".join(f"{v:>24s}" for v in vals))

S_EDGES = [0.0, 0.3, 0.45, 0.6, 1.0]
say("[by s] called galaxy %, by shrink s of the pair: redshifted galaxies | sim point sources (Moffat) | "
    "real point sources (Moffat); mean over 10 networks")
for t in ("rung11", "catB", "zAB", "catA"):
    row = []
    for lo, hi in zip(S_EDGES[:-1], S_EDGES[1:]):
        sel = (s >= lo) & (s < hi)
        g, p1, p2 = (100 * (P[t][k][:, sel] > 0.5).mean() for k in ("redshifted galaxies", "sim, Moffat", "real, Moffat"))
        row.append(f"s {lo:.2f}-{hi:.2f} (n {sel.sum()}): {g:5.1f} | {p1:5.1f} | {p2:5.1f}")
    say(f"[by s] {TAGS[t]:14s} " + ";  ".join(row))

R_EDGES = [17.5, 18.5, 19.5, 20.5, 21.5]
say("[by r] S/N check, called galaxy %: sub-PSF redshifted galaxies | their paired sim point sources (Moffat), "
    "by target r")
for t in ("zAB", "catA"):
    row = []
    for lo, hi in zip(R_EDGES[:-1], R_EDGES[1:]):
        sel = (rmag >= lo) & (rmag < hi) & sub
        g, p1 = (100 * (P[t][k][:, sel] > 0.5).mean() for k in ("redshifted galaxies", "sim, Moffat"))
        row.append(f"r {lo}-{hi} (n {sel.sum()}): {g:5.1f} | {p1:5.1f}")
    say(f"[by r] {TAGS[t]:14s} " + ";  ".join(row))

# ---- are the sub-PSF galaxies measurably larger than point sources at the same r? -------------------
rr_g = np.array([s3.second_moment_radius(v) for v in T["X"]])
rr_p = np.array([s3.second_moment_radius(v) for v in sets["sim, Moffat"]])
say("[size] second-moment radius (px, step 3's size statistic) after the pipeline, by target r: median of "
    "sub-PSF galaxies | median of their paired sim point sources | % of sub-PSF galaxies above the 95th "
    "percentile of ALL paired point sources in that r bin")
for lo, hi in zip(R_EDGES[:-1], R_EDGES[1:]):
    sel = (rmag >= lo) & (rmag < hi)
    if (sel & sub).sum() < 5:
        continue
    thr = np.percentile(rr_p[sel], 95)
    say(f"[size] r {lo}-{hi}: {np.median(rr_g[sel & sub]):.2f} | {np.median(rr_p[sel & sub]):.2f} | "
        f"{100 * np.mean(rr_g[sel & sub] > thr):.0f}% (n {(sel & sub).sum()})")

# ---- size ratio, and compact red objects ----------------------------------------------------------
EDGES_R = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 3, 6]
say("[ratio] redshifted test galaxies called galaxy % by intrinsic half-light radius / PSF FWHM (10-seed mean)")
for lo, hi in zip(EDGES_R[:-1], EDGES_R[1:]):
    sel = (ratio >= lo) & (ratio < hi)
    say(f"[ratio] {lo:4.2f}-{hi:4.2f} (n {sel.sum():3d}): " + ", ".join(
        f"{TAGS[t]} {100 * (P[t]['redshifted galaxies'][:, sel] > 0.5).mean():5.1f}" for t in TAGS))


def core_color(X):
    return np.array([np.log(np.clip(s3.linear(w)[55:65, 55:65].sum((0, 1)), 1e-3, None)) @ [1, 0, -1] for w in X])


cg, cp = core_color(T["X"]), core_color(sets["sim catalog, Moffat"])
red_cut = 0.6
say(f"[red] core ln(i/g) > {red_cut} = 'red' (about the field-star median). Called galaxy %: sub-PSF redshifted "
    f"galaxies red | blue; catalog-colored point sources (Moffat pipeline) red | blue")
for t in TAGS:
    gr, gb = sub & (cg > red_cut), sub & (cg <= red_cut)
    pr_, pb_ = cp > red_cut, cp <= red_cut
    say(f"[red] {TAGS[t]:20s}: galaxies {100 * (P[t]['redshifted galaxies'][:, gr] > 0.5).mean():5.1f} (n {gr.sum()}) | "
        f"{100 * (P[t]['redshifted galaxies'][:, gb] > 0.5).mean():5.1f} (n {gb.sum()}); point sources "
        f"{100 * (P[t]['sim catalog, Moffat'][:, pr_] > 0.5).mean():5.1f} (n {pr_.sum()}) | "
        f"{100 * (P[t]['sim catalog, Moffat'][:, pb_] > 0.5).mean():5.1f} (n {pb_.sum()})")

# ---- figure -------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
ax = axes[0]
show = ["sub-PSF galaxies", "sim, Moffat", "sim catalog, Moffat", "real, Moffat", "unprocessed real test stars"]
colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#52514e"]
w = 0.16
tags = ["rung11", "catB", "zAB", "catA"]
for k, (c, col) in enumerate(zip(show, colors)):
    m, e = [], []
    for t in tags:
        p = P[t]["redshifted galaxies"][:, sub] if c == "sub-PSF galaxies" else P[t][c]
        a = 100 * (p > 0.5).mean(1)
        m.append(a.mean())
        e.append(a.std(ddof=1))
    ax.bar(np.arange(len(tags)) + (k - 2) * w, m, w, yerr=e, color=col, capsize=2, label=c)
ax.axhline(30, color="0.6", lw=1, ls=":")
ax.set_xticks(range(len(tags)))
ax.set_xticklabels([TAGS[t] for t in tags], fontsize=8)
ax.set_ylabel("called galaxy, P(galaxy) > 0.5 (%)")
ax.set_title("True point sources through the redshifting pipeline vs sub-PSF galaxies\n(dotted: the 30% rule)",
             fontsize=9)
ax.legend(fontsize=7)
ax = axes[1]
mid = [(lo + hi) / 2 for lo, hi in zip(R_EDGES[:-1], R_EDGES[1:])]
for t, c in [("zAB", "#52514e"), ("catA", "#2a78d6")]:
    for k, ls in [("redshifted galaxies", "-"), ("sim, Moffat", "--")]:
        v = [100 * (P[t][k][:, (rmag >= lo) & (rmag < hi) & sub] > 0.5).mean() for lo, hi in zip(R_EDGES[:-1], R_EDGES[1:])]
        ax.plot(mid, v, "o" + ls, color=c, label=f"{TAGS[t]}: {'sub-PSF galaxies' if ls == '-' else 'paired point sources'}")
ax.set_xlabel("target r magnitude")
ax.set_ylabel("called galaxy (%)")
ax.set_ylim(0, 101)
ax.set_title("S/N check: resolving power should fade for faint objects", fontsize=9)
ax.legend(fontsize=7)
fig.savefig(OUT / "finalarc_step4_catcolors_pointsource.png", dpi=140)
(OUT / "finalarc_step4_catcolors_pointsource_log.txt").write_text("\n".join(log) + "\n")
