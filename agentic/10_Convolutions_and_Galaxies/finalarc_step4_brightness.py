"""Final arc, step 4: do the 112 field catalog stars fail because they are brighter / nearer
saturation than the brightness-matched training stars? Evaluation only: step-3 network
(fixes (a)+(b), zAB) and step-1 full model (rung11), 10 seeds each; "% called star" is
the mean over seeds of the per-seed rate.

Field-star windows: 120 px crops centred on the detection peak (finalarc_step1_evalsets.py
construction). Fading as for step 3's test stars (step3.fade: linear flux, light scaled by
f about the window's own sky level, real sky noise restored from a real sky frame, then
stretch + JPEG):
  (i)  to a target flux drawn from the step-3 test stars' faded-flux distribution (the
       training distribution: both are faded-galaxy fluxes); stars already fainter keep f = 1;
  (ii) to fixed fractions f = 1, 0.5, 0.25, 0.1, 0.05 of their own flux.
Saturation, from the raw window's core (r < 5 px) brightest channel: clipped (>= 254; the
stretch clips at 255), near (230-253), unsaturated (< 230). Fading cannot restore a clipped
core (the flat top and the lost flux stay), so clipped stars are reported separately.
Rule, stated before looking: faded field stars within ~10 points of the test set's
accuracy at matched flux = brightness/saturation is the cause.
Usage: python finalarc_step4_brightness.py CACHE -> results/finalarc_step4_brightness.png,
results/finalarc_step4_brightness_log.txt
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

import finalarc_attr as fa
import finalarc_step1_evalsets as ev
import forward as fw
import sims
import step3 as s3

torch.set_num_threads(4)
cache = Path(sys.argv[1])
OUT = fw.OUT
TAGS = {"zAB": "step-3 network (a)+(b)", "rung11": "step-1 full model"}
NETS = {t: [fa.load_net(cache, t, s) for s in range(10)] for t in TAGS}
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def pstar(tag, X):
    """(10 seeds, n) P(star)."""
    return np.array([np.concatenate([fa.prob(net, fa.to_x(X[i:i + 300], m, s), 1).cpu().numpy()
                                     for i in range(0, len(X), 300)]) for net, m, s in NETS[tag]])


def rate(p, sel=None):
    a = (p if sel is None else p[:, sel]) > 0.5
    return 100 * a.mean(1).mean(), 100 * a.mean(1).std(ddof=1)


# ---- field stars: raw windows --------------------------------------------------------------------
rows = list(csv.DictReader(open(s3.SD / "fields" / "index.csv")))
cat = {}
for r in csv.DictReader(open(s3.SD / "fields" / "catalog.csv")):
    cat.setdefault(r["field"], []).append(r)
raw, rmag = [], []
for r in rows:
    objs = cat.get(r["name"], [])
    if not objs:
        continue
    v = ev.jpg(s3.SD / "fields" / f"{r['name']}.jpg")
    cy, cx = ev.to_pixels(np.array([float(o["ra"]) for o in objs]), np.array([float(o["dec"]) for o in objs]),
                          float(r["ra"]), float(r["dec"]))
    lab, n = ndimage.label(sims.detected_sources(v))
    g = ndimage.gaussian_filter(v.astype(float).mean(-1), 1.0)
    for y, x in ndimage.maximum_position(g, lab, range(1, n + 1)):
        y, x = int(y), int(x)
        if not (ev.H <= y < ev.N_F - ev.H and ev.H <= x < ev.N_F - ev.H) or np.hypot(y - 179.5, x - 179.5) < 15:
            continue
        dist = np.hypot(cy - y, cx - x)
        j = int(np.argmin(dist))
        if dist[j] < 3 and objs[j]["type"] == "6":
            raw.append(v[y - 60:y + 60, x - 60:x + 60])
            rmag.append(float(objs[j]["modelMag_r"]))
raw, rmag = np.stack(raw), np.array(rmag)
assert len(raw) == 112, "the 112 matched catalog stars of step 1"
F0 = np.array([s3.total_flux(s3.linear(w)) for w in raw])
peak = raw[:, 55:65, 55:65].max(axis=(1, 2, 3))
sat = np.where(peak >= 254, "clipped", np.where(peak >= 230, "near", "unsaturated"))
sky_names = np.load(OUT / "step3_sky_usable.npy")
_, sky = s3.load_dir("sky", sky_names[-200:])
say(f"[data] 112 field catalog stars: ln F median {np.median(np.log(F0)):.2f} (5-95%: {np.percentile(np.log(F0), 5):.2f}-"
    f"{np.percentile(np.log(F0), 95):.2f}); core peak: clipped {np.sum(sat == 'clipped')}, near {np.sum(sat == 'near')}, "
    f"unsaturated {np.sum(sat == 'unsaturated')}")

# ---- the test set (reference) ---------------------------------------------------------------------
Xt = np.load(cache / "test_step3.npz")["Xt"]
r10 = np.load(OUT / "finalarc_step0_runs10.npz")
kt, Ft = r10["kt"], r10["Ft"]
Xr, Fr = Xt[kt == 2], Ft[kt == 2]
peak_r = Xr[:, 55:65, 55:65].max(axis=(1, 2, 3))
say(f"[data] step-3 real test stars: ln F median {np.median(Fr):.2f} (5-95%: {np.percentile(Fr, 5):.2f}-"
    f"{np.percentile(Fr, 95):.2f}); core peak clipped {np.sum(peak_r >= 254)}, near {np.sum((peak_r >= 230) & (peak_r < 254))}")
P_test = {t: pstar(t, Xr) for t in TAGS}

# ---- fading ---------------------------------------------------------------------------------------
rng = np.random.default_rng(4)
F_target = np.exp(rng.choice(Fr, len(raw)))
f_i = np.minimum(1.0, F_target / F0)
X_i = np.stack([s3.finish(s3.fade(w, f, sky[rng.integers(len(sky))])) for w, f in zip(raw, f_i)])
lnF_i = np.log(f_i * F0)
FS = [1.0, 0.5, 0.25, 0.1, 0.05]
X_ii = {f: np.stack([s3.finish(s3.fade(w, f, sky[rng.integers(len(sky))])) for w in raw]) for f in FS}
X_unf = np.stack([ev.window(w) for w in raw])                     # the step-4 windows (re-JPEG'd, unfaded)
P = {t: {"unfaded": pstar(t, X_unf), "faded to training": pstar(t, X_i), **{f: pstar(t, X_ii[f]) for f in FS}}
     for t in TAGS}
say(f"[fade i] targets from the test stars' flux distribution: {100 * np.mean(f_i < 1):.0f}% of the field stars faded "
    f"(median f {np.median(f_i):.3f}), the rest already fainter than their target")

say("[called star] % (mean +/- seed std over 10 seeds)")
for t in TAGS:
    say(f"[called star] {TAGS[t]:24s}: unfaded {rate(P[t]['unfaded'])[0]:.1f} +/- {rate(P[t]['unfaded'])[1]:.1f}; "
        f"faded to the training distribution {rate(P[t]['faded to training'])[0]:.1f} +/- {rate(P[t]['faded to training'])[1]:.1f}; "
        f"real test stars {rate(P_test[t])[0]:.1f} +/- {rate(P_test[t])[1]:.1f}")
    say(f"[called star] {TAGS[t]:24s}: sweep f " + ", ".join(f"{f}: {rate(P[t][f])[0]:.1f}" for f in FS))

# matched flux: field stars faded to the training distribution vs test stars, in bins of ln F
EDGES = np.percentile(Fr, [0, 25, 50, 75, 90, 100])
say("[matched flux] % called star by ln F bin (test-star quartiles, then the top decile): faded field stars (i) | "
    "real test stars; step-3 network")
for lo, hi in zip(EDGES[:-1], EDGES[1:]):
    sf, st = (lnF_i >= lo) & (lnF_i <= hi), (Fr >= lo) & (Fr <= hi)
    say(f"[matched flux] ln F {lo:5.2f}-{hi:5.2f}: field {rate(P['zAB']['faded to training'], sf)[0] if sf.any() else np.nan:5.1f} "
        f"(n {sf.sum():3d}) | test {rate(P_test['zAB'], st)[0]:5.1f} (n {st.sum()})")
top = Fr >= np.percentile(Fr, 90)
say(f"[control] real test stars, top flux decile (ln F >= {np.percentile(Fr, 90):.2f}): {rate(P_test['zAB'], top)[0]:.1f}%, "
    f"the rest {rate(P_test['zAB'], ~top)[0]:.1f}% (step-3 network); test stars with clipped cores: "
    f"{rate(P_test['zAB'], peak_r >= 254)[0]:.1f}% (n {np.sum(peak_r >= 254)})")

say("[saturation] field stars % called star by core-peak group (step-3 network): unfaded | faded to training | f = 0.1")
for gname in ("unsaturated", "near", "clipped"):
    sel = sat == gname
    say(f"[saturation] {gname:11s} (n {sel.sum():3d}): {rate(P['zAB']['unfaded'], sel)[0]:5.1f} | "
        f"{rate(P['zAB']['faded to training'], sel)[0]:5.1f} | {rate(P['zAB'][0.1], sel)[0]:5.1f}")

# ---- what still differs (faded field stars vs test stars at the same flux) -------------------------------
mid = (Fr >= EDGES[1]) & (Fr <= EDGES[3])
mf = (lnF_i >= EDGES[1]) & (lnF_i <= EDGES[3]) & (sat != "clipped")
stat = lambda X: (np.median([s3.second_moment_radius(w) for w in X]),
                  np.median([np.log(np.clip(s3.linear(w)[55:65, 55:65].sum((0, 1)), 1e-3, None)) @ [1, 0, -1] for w in X]),
                  np.median([sims.detected_sources(w).sum() for w in X]))
a, b = stat(X_i[mf]), stat(Xr[mid])
say(f"[differs] at the same (middle-half) flux, faded unclipped field stars (n {mf.sum()}) vs test stars: size "
    f"{a[0]:.2f} vs {b[0]:.2f} px; core ln(i/g) {a[1]:.2f} vs {b[1]:.2f}; detected-source pixels {a[2]:.0f} vs {b[2]:.0f}")

# ---- figure ---------------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
ax = axes[0]
for t, c in [("zAB", "#2a78d6"), ("rung11", "#52514e")]:
    m = [rate(P[t][f])[0] for f in FS]
    e = [rate(P[t][f])[1] for f in FS]
    ax.errorbar(FS, m, e, fmt="o-", color=c, capsize=3, label=f"field stars, {TAGS[t]}")
    ax.axhline(rate(P_test[t])[0], color=c, ls=":", lw=1)
ax.set_xscale("log")
ax.set_xlabel("fade factor f (of each star's own flux)")
ax.set_ylabel("% called star")
ax.set_ylim(0, 101)
ax.legend(fontsize=8)
ax.set_title("Fading the field stars (dotted: real test stars)", fontsize=9)
ax = axes[1]
mids = 0.5 * (EDGES[:-1] + EDGES[1:])
ax.plot(mids, [rate(P_test["zAB"], (Fr >= lo) & (Fr <= hi))[0] for lo, hi in zip(EDGES[:-1], EDGES[1:])], "s-",
        color="#52514e", label="real test stars")
vals = [rate(P["zAB"]["faded to training"], (lnF_i >= lo) & (lnF_i <= hi))[0] if ((lnF_i >= lo) & (lnF_i <= hi)).any()
        else np.nan for lo, hi in zip(EDGES[:-1], EDGES[1:])]
ax.plot(mids, vals, "o-", color="#2a78d6", label="field stars faded to the training distribution")
ax.set_xlabel("ln F (linear flux, r < 20 px)")
ax.set_ylabel("% called star (step-3 network)")
ax.set_ylim(0, 101)
ax.legend(fontsize=8)
ax.set_title("At matched flux", fontsize=9)
ax = axes[2]
groups = ["unsaturated", "near", "clipped"]
for k, (key, c) in enumerate([("unfaded", "#eb6834"), ("faded to training", "#2a78d6"), (0.1, "#1baf7a")]):
    ax.bar(np.arange(3) + (k - 1) * 0.27, [rate(P["zAB"][key], sat == g_)[0] for g_ in groups], 0.27, color=c,
           label=f"{key if key != 0.1 else 'f = 0.1'}")
ax.set_xticks(range(3))
ax.set_xticklabels([f"{g_} (n {np.sum(sat == g_)})" for g_ in groups], fontsize=8)
ax.set_ylabel("% called star (step-3 network)")
ax.set_ylim(0, 101)
ax.legend(fontsize=8)
ax.set_title("By core saturation (clipped cores stay clipped when faded)", fontsize=9)
fig.suptitle("Do the field stars fail because they are bright? (JPEG pixels are stretched, not linear)", fontsize=10)
fig.savefig(OUT / "finalarc_step4_brightness.png", dpi=130)
(OUT / "finalarc_step4_brightness_log.txt").write_text("\n".join(log) + "\n")
