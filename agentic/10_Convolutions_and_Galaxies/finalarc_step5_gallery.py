"""Final arc, step 5b: rank only detections that are the main object in their own window, sort the top 50
by eye, and draw "The strangest things in 300 SDSS fields".

Why the filter: a 120 px window around a faint detection often holds a brighter object off-center. The
network scores the whole window, so in the unfiltered Mahalanobis ranking (finalarc_step5_anomalies.py)
most of the top 50 are faint detections next to a bright, very red neighbor; the training images always
had their object in the center. A detection is "dominant" when the peak of the smoothed window
(Gaussian, 1 px) within 4 px of the center is at least the peak anywhere 12 px or more from it.
Labels: results/finalarc_step5_labels.csv holds the by-eye category of each of the top 50 dominant
detections for every score (sorted by looking at the contact sheets this script writes).
Usage: python finalarc_step5_gallery.py CACHE -> results/finalarc_step5_gallery.png,
results/finalarc_step5_top_<score>_dominant.png, results/finalarc_step5_gallery_log.txt
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

cache = Path(sys.argv[1])
OUT = Path(__file__).parent / "results"
SCORES = ["msp", "energy", "mahalanobis"]
N_TOP = 50
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


d = np.load(OUT / "finalarc_step5_scores.npz")
W = np.load(cache / "fields_all.npz")["W"]
meta, names, thr = d["meta"], d["names"], dict(zip(SCORES, d["thr"]))
fid, yy, xx, typ, rmag, central = meta.T
central = central.astype(bool)
p_star = d["p_star_field"]

gy, gx = np.mgrid[:120, :120]
r = np.hypot(gy - 59.5, gx - 59.5)
dom = np.empty(len(W), bool)
for j in range(len(W)):
    g = ndimage.gaussian_filter(W[j].astype(float).mean(-1), 1.0)
    dom[j] = g[r < 4].max() >= g[r >= 12].max()
say(f"[dominant] {dom.sum()} of {len(W)} detections are the brightest thing in their own window")
groups = {"real catalog stars": (typ == 6) & ~central, "real catalog galaxies": (typ == 3) & ~central,
          "central Galaxy Zoo galaxies": central, "no catalog object within 3 px": (typ == -1) & ~central}
for k in SCORES:
    parts = [f"{g} {100 * np.mean(d[f'{k}_field'][sel & dom] > thr[k]):.1f}% (n = {np.sum(sel & dom)})"
             for g, sel in groups.items()]
    say(f"[flagged, dominant] {k:11s}: all {100 * np.mean(d[f'{k}_field'][dom] > thr[k]):.1f}%; " + "; ".join(parts))

top = {k: np.array([j for j in d[f"rank_{k}"] if dom[j]][:N_TOP]) for k in SCORES}
for a in range(3):
    for b in range(a + 1, 3):
        say(f"[overlap, dominant] top {N_TOP}: {SCORES[a]} and {SCORES[b]} share "
            f"{len(np.intersect1d(top[SCORES[a]], top[SCORES[b]]))}")
lab = {}
for row in csv.DictReader(open(OUT / "finalarc_step5_labels.csv")):
    lab.setdefault(row["score"], {})[int(row["detection"])] = row["category"]
for k in SCORES:
    assert set(lab[k]) == set(top[k]), f"{k}: the labels must cover exactly the top {N_TOP} dominant detections"
    c = Counter(lab[k].values())
    say(f"[by eye] {k:11s} top {N_TOP}: " + ", ".join(f"{n} {cat}" for cat, n in c.most_common()) +
        f"; called star {np.sum(p_star[top[k]] > 0.5)}, "
        f"galaxy {np.sum(p_star[top[k]] <= 0.5)}")

REF = {6: "SDSS star", 3: "SDSS galaxy", -1: "no SDSS object"}


def two_lines(j):
    p = p_star[j]
    return f"P(star) = {p:.2f}\ncalled: star" if p > 0.5 else f"P(galaxy) = {1 - p:.2f}\ncalled: galaxy"


for k in ("mahalanobis", "msp"):
    fig, axes = plt.subplots(5, 10, figsize=(20, 12), constrained_layout=True)
    for i, (ax, j) in enumerate(zip(axes.flat, top[k])):
        ax.imshow(W[j])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"#{i + 1} [{j}] {lab[k][j]}\n{two_lines(j)}", fontsize=6.5)
    fig.suptitle(f"Top {N_TOP} by {k} among detections that dominate their own window, with the category each "
                 f"was sorted into by eye. JPEG pixels are stretched, not linear.", fontsize=11)
    fig.savefig(OUT / f"finalarc_step5_top_{k}_dominant.png", dpi=90)
    plt.close(fig)

# ---- the signature gallery -------------------------------------------------------------------------------
ROWS = [("Moving objects and trails", "mahalanobis", [976, 1161, 744],
         ["asteroid: separate r (green),\ni (red) and g (blue) images", "moving object? r image\nelongated, i image offset",
          "satellite trail in i,\nacross a galaxy"]),
        ("Bright stars: saturated, color-shifted cores", "mahalanobis", [920, 99, 800, 1209, 1000, 66], None),
        ("Large, edge-on or diffuse galaxies", "mahalanobis", [1706, 1112, 1835, 366, 178, 1255], None),
        ("Neighbors, pairs and superpositions", "mahalanobis", [1349, 709, 1088, 668, 1432, 803], None),
        ("Faint sources at the detection limit (the top of max-softmax and energy)", "msp",
         [1696, 942, 1574, 1324, 1717, 661], None)]
C = 60 - 36, 60 + 36                                       # central 72 px = 14.4"
fig, axes = plt.subplots(len(ROWS), 6, figsize=(15, 3.05 * len(ROWS)), constrained_layout=True)
for (title, k, js, notes), row in zip(ROWS, axes):
    for i, ax in enumerate(row):
        ax.set_xticks([])
        ax.set_yticks([])
        if i >= len(js):
            ax.axis("off")
            continue
        j = js[i]
        assert j in lab[k], f"{j} is not in the {k} top {N_TOP}"
        ax.imshow(W[j][C[0]:C[1], C[0]:C[1]], interpolation="nearest")
        rank = int(np.flatnonzero(top[k] == j)[0]) + 1
        ax.set_title(two_lines(j) + f"\n{k} rank {rank}, {REF.get(int(typ[j]), 'SDSS other')}", fontsize=8)
        if notes:
            ax.set_xlabel(notes[i], fontsize=8)
    row[0].set_ylabel(title.replace(": ", ":\n").replace(" (", "\n("), fontsize=9)
fig.suptitle("The strangest things in 300 SDSS fields: the final classifier's (catA) top-ranked detections, grouped "
             "by what they turned out to be.\nTitles: the network's call; rank among detections that dominate their "
             "window. 14\" crops. JPEG pixels are stretched, not linear.", fontsize=10)
fig.savefig(OUT / "finalarc_step5_gallery.png", dpi=110)
(OUT / "finalarc_step5_gallery_log.txt").write_text("\n".join(log) + "\n")
