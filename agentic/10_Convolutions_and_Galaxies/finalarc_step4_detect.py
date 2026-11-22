"""Final arc, step 4a: detect, then classify, on the 300 real SDSS fields (360 x 360 px).

Detection and catalog matching follow finalarc_step1_evalsets.py (the independent rebuild
of step 7a; step7a.py is not used): every 5-sigma source at least 60 px from the edge gets
the 120 px window centred on it (stretch + JPEG round trip as every image); the nearest
SDSS catalog object within 3 px labels it (type 6 star, 3 galaxy); the central Galaxy Zoo
galaxy (< 15 px from the centre) is excluded from the statistics.
Classifiers: "after" = the step-3 network, fixes (a)+(b) (zAB), P(star) averaged over its
10 seeds; "before" = the step-1 full model (rung11), likewise. Both are two-class
(star/galaxy), so detections with no catalog object (noise, artifacts, objects fainter than
the catalog) are reported separately with what they are called.
Usage: python finalarc_step4_detect.py CACHE -> CACHE/fields_all.npz,
results/finalarc_step4_fields.png, results/finalarc_step4_detect_log.txt
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

import finalarc_attr as fa
import finalarc_step1_evalsets as ev
import forward as fw
import sims
import step3 as s3

torch.set_num_threads(4)
cache = Path(sys.argv[1])
OUT = fw.OUT
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


rows = list(csv.DictReader(open(s3.SD / "fields" / "index.csv")))
cat = {}
for r in csv.DictReader(open(s3.SD / "fields" / "catalog.csv")):
    cat.setdefault(r["field"], []).append(r)
W, meta, fields = [], [], {}
for r in rows:
    v = ev.jpg(s3.SD / "fields" / f"{r['name']}.jpg")
    objs = cat.get(r["name"], [])
    if objs:
        cy, cx = ev.to_pixels(np.array([float(o["ra"]) for o in objs]), np.array([float(o["dec"]) for o in objs]),
                              float(r["ra"]), float(r["dec"]))
    lab, n = ndimage.label(sims.detected_sources(v))
    g = ndimage.gaussian_filter(v.astype(float).mean(-1), 1.0)
    for y, x in ndimage.maximum_position(g, lab, range(1, n + 1)):
        y, x = int(y), int(x)
        if not (ev.H <= y < ev.N_F - ev.H and ev.H <= x < ev.N_F - ev.H):
            continue
        dist = np.hypot(cy - y, cx - x) if objs else np.array([np.inf])
        j = int(np.argmin(dist))
        typ = int(objs[j]["type"]) if dist[j] < 3 else -1
        W.append(ev.window(v[y - ev.H:y + ev.H, x - ev.H:x + ev.H]))
        meta.append((len(fields), y, x, typ, float(objs[j]["modelMag_r"]) if dist[j] < 3 else np.nan,
                     np.hypot(y - (ev.N_F - 1) / 2, x - (ev.N_F - 1) / 2) < 15))
    fields[r["name"]] = v
W, meta = np.stack(W), np.array(meta, dtype=float)
fid, yy, xx, typ, rmag, central = meta.T
central = central.astype(bool)
assert np.sum((typ == 6) & ~central) == 112 and np.sum((typ == 3) & ~central) == 217, \
    "the matched catalog objects must be the step-1 evaluation set (112 stars, 217 galaxies)"


def mean_p(tag):
    out = []
    for seed in range(10):
        net, m, s = fa.load_net(cache, tag, seed)
        out.append(np.concatenate([fa.prob(net, fa.to_x(W[i:i + 500], m, s), 1).cpu().numpy() for i in range(0, len(W), 500)]))
    return np.mean(out, 0), np.array(out)


P = {"before": mean_p("rung11"), "after": mean_p("zAB")}
np.savez(cache / "fields_all.npz", W=W, meta=meta, p_before=P["before"][1], p_after=P["after"][1])
use = ~central
say(f"[detect] {len(W)} detections in {len(rows)} fields; matched to a catalog star {np.sum((typ == 6) & use)}, "
    f"galaxy {np.sum((typ == 3) & use)}, other catalog type {np.sum(~np.isin(typ, (-1, 3, 6)) & use)}, no catalog "
    f"object within 3 px {np.sum((typ == -1) & use)} (central Galaxy Zoo galaxies excluded: {central.sum()})")
BINS = [(14, 18), (18, 19), (19, 20), (20, 21), (21, 23)]
say("[classify] catalog objects called correctly, % (10-seed-mean P; in brackets: mean +/- std of the single-seed "
    "rates), before (step-1 full model) -> after (step-3 network, fixes (a)+(b))")
for t, name in [(6, "stars"), (3, "galaxies")]:
    for lo, hi in BINS:
        sel = (typ == t) & use & (rmag >= lo) & (rmag < hi)
        if not sel.any():
            continue
        txt = []
        for k in ("before", "after"):
            pm, ps = P[k]
            ok_m = (pm[sel] > 0.5) if t == 6 else (pm[sel] < 0.5)
            ok_s = (ps[:, sel] > 0.5) if t == 6 else (ps[:, sel] < 0.5)
            txt.append(f"{100 * ok_m.mean():5.1f} ({100 * ok_s.mean(1).mean():.1f} +/- {100 * ok_s.mean(1).std(ddof=1):.1f})")
        say(f"[classify] catalog {name:8s} r {lo}-{hi} (n = {sel.sum():3d}): " + " -> ".join(txt))
dc = np.hypot(yy - (ev.N_F - 1) / 2, xx - (ev.N_F - 1) / 2)
for lo, hi in [(15, 45), (45, 75), (75, 200)]:
    sel = (typ == 6) & use & (dc >= lo) & (dc < hi)
    say(f"[neighbor] catalog stars {lo}-{hi} px from the field centre (the Galaxy Zoo galaxy; < ~60 px puts it inside "
        f"the 120 px window), n = {sel.sum()}: called star before {100 * np.mean(P['before'][0][sel] > 0.5):.0f}%, "
        f"after {100 * np.mean(P['after'][0][sel] > 0.5):.0f}%")
for k in ("before", "after"):
    pm = P[k][0]
    say(f"[neither] {k:6s}: the {np.sum((typ == -1) & use)} detections with no catalog object are called star "
        f"{100 * np.mean(pm[(typ == -1) & use] > 0.5):.0f}%, galaxy {100 * np.mean(pm[(typ == -1) & use] <= 0.5):.0f}% "
        f"(a two-class network has no 'neither'); central Galaxy Zoo galaxies called galaxy "
        f"{100 * np.mean(pm[central] < 0.5):.0f}%")

# ---- the fields figure -----------------------------------------------------------------------------
GAL, STAR = "#eb6834", "#2a78d6"
names = list(fields)
counts = np.bincount(fid.astype(int), minlength=len(names))
pick = [k for k in np.argsort(-counts) if np.sum((fid == k) & (typ >= 0)) >= 4][:4]
pm = P["after"][0]
fig, axes = plt.subplots(2, 2, figsize=(13, 13.5), constrained_layout=True)
for ax, k in zip(axes.flat, pick):
    ax.imshow(fields[names[k]])
    for j in np.flatnonzero(fid == k):
        p = pm[j]
        c = STAR if p > 0.5 else GAL
        ax.add_patch(plt.Rectangle((xx[j] - 10, yy[j] - 10), 20, 20, fill=False, color=c, lw=1.2))
        lab = f"P(star) = {p:.2f}" if p > 0.5 else f"P(galaxy) = {1 - p:.2f}"
        ref = {6: "SDSS: star", 3: "SDSS: galaxy", -1: "no SDSS object"}.get(int(typ[j]), "SDSS: other")
        ax.text(xx[j] + 12, yy[j] - 3, f"{lab}\ncalled: {'star' if p > 0.5 else 'galaxy'}\n{ref}", color=c, fontsize=6.5)
    ax.add_patch(plt.Rectangle((ev.H, ev.H), ev.N_F - 2 * ev.H, ev.N_F - 2 * ev.H, fill=False, ls=":", color="0.6", lw=0.8))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"SDSS field {names[k]} (72\")", fontsize=9)
fig.suptitle("Detect, then classify: every 5-sigma source in four real fields, boxed in its class color (blue star, "
             "orange galaxy) with the step-3 network's P(class),\n10-seed mean; dotted: sources inside have a full "
             "120 px window. JPEG pixels are stretched, not linear.", fontsize=10)
fig.savefig(OUT / "finalarc_step4_fields.png", dpi=110)
(OUT / "finalarc_step4_detect_log.txt").write_text("\n".join(log) + "\n")
