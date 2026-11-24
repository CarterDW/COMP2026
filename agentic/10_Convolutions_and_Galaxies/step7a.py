"""Step 7a: several objects per image, by detect-then-classify.

Fields: 360 x 360 SDSS cutouts (72") around Galaxy Zoo galaxies. Every 5-sigma source at
least 60 px from the edge gets a real 120 x 120 window centred on it (no padding), which
the step-5 classifier (galaxy, star, cosmic ray, trail, empty sky) labels.
Reference: SDSS's photometric type (3 galaxy, 6 star) of the nearest catalog object within
3 px; it is itself a size cut, reliable for bright objects. The central Galaxy Zoo galaxy
(possibly a training galaxy) is excluded from the statistics.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

import data
import models
import sims
import step3 as s3

OUT = Path(__file__).parent / "results"
SD = data.NB / "data" / "sdss_week10" / "fields"
N, H, SCALE = 360, 60, 0.20
CLASSES = ["galaxy", "star", "cosmic ray", "trail", "empty sky"]
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def sources(v):
    """Detected sources: (y, x) of the brightest smoothed pixel of each 5-sigma component."""
    det = sims.detected_sources(v)
    lab, n = ndimage.label(det)
    g = ndimage.gaussian_filter(v.astype(float).mean(-1), 1.0)
    peaks = ndimage.maximum_position(g, lab, range(1, n + 1))
    return [(int(y), int(x)) for y, x in peaks]


# The SkyServer cutouts put the requested position at (y, x) = (179.5 + 1.5, 179.5 - 0.5):
# measured from 520 bright detections (scatter 0.3 px); it is also why the "centred" stars of
# step 3 sat ~2 px off centre.
OFFSET = (1.5, -0.5)


def to_pixels(ra, dec, ra0, dec0):
    """North up, east left: x falls as RA grows; y (row) falls as dec grows."""
    x = (N - 1) / 2 + OFFSET[1] - (ra - ra0) * np.cos(np.deg2rad(dec0)) * 3600 / SCALE
    y = (N - 1) / 2 + OFFSET[0] - (dec - dec0) * 3600 / SCALE
    return y, x


if __name__ == "__main__":
    rows = list(csv.DictReader(open(SD / "index.csv")))
    cat = {}
    for r in csv.DictReader(open(SD / "catalog.csv")):
        cat.setdefault(r["field"], []).append(r)
    ck = torch.load(OUT / "step5_classifier.pt", weights_only=False)
    net = models.cnn(n_out=ck["n_cls"])
    net.load_state_dict(ck["state"])
    net.to(models.DEVICE).eval()

    det_rows, fields = [], {}
    for r in rows:
        v = np.asarray(Image.open(SD / f"{r['name']}.jpg"))
        fields[r["name"]] = v
        ra0, dec0 = float(r["ra"]), float(r["dec"])
        objs = cat.get(r["name"], [])
        cy, cx = (np.array([to_pixels(float(o["ra"]), float(o["dec"]), ra0, dec0)[k] for o in objs])
                  for k in (0, 1))
        for y, x in sources(v):
            if not (H <= y < N - H and H <= x < N - H):
                continue
            win = s3.finish(s3.linear(v[y - H:y + H, x - H:x + H]))
            d = np.hypot(cy - y, cx - x) if len(objs) else np.array([np.inf])
            j = int(np.argmin(d))
            det_rows.append({"field": r["name"], "y": y, "x": x, "win": win, "dist": d[j],
                             "type": int(objs[j]["type"]) if d[j] < 3 else -1,
                             "rmag": float(objs[j]["modelMag_r"]) if d[j] < 3 else np.nan,
                             "central": np.hypot(y - (N - 1) / 2, x - (N - 1) / 2) < 15})
    W = np.stack([d["win"] for d in det_rows])
    x = (torch.tensor(W, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 - ck["mean"]) / ck["std"]
    with torch.no_grad():
        P = torch.cat([torch.softmax(net(x[i:i + 500].to(models.DEVICE)), 1).cpu()
                       for i in range(0, len(x), 500)]).numpy()
    pred = P.argmax(1)
    dist = np.array([d["dist"] for d in det_rows])
    typ = np.array([d["type"] for d in det_rows])
    rmag = np.array([d["rmag"] for d in det_rows])
    central = np.array([d["central"] for d in det_rows])
    say(f"[detect] {len(det_rows)} sources in {len(rows)} fields ({len(det_rows) / len(rows):.1f} per field); "
        f"{np.mean(dist < 3) * 100:.0f}% match an SDSS catalog object within 3 px "
        f"(median offset {np.median(dist[dist < 3]):.2f} px)")
    say("[classify] all detections called: " + ", ".join(f"{c} {100 * np.mean(pred == k):.0f}%"
                                                         for k, c in enumerate(CLASSES)))

    # ---- agreement with SDSS's photometric type (central galaxies excluded) --------------------
    use = (typ >= 0) & ~central
    sdss_star = typ[use] == 6
    ours_star = pred[use] == 1
    ours_gal = pred[use] == 0
    bins = [(14, 18), (18, 19), (19, 20), (20, 21)]
    agree_by = []
    for lo, hi in bins:
        sel = (rmag[use] >= lo) & (rmag[use] < hi)
        a_s = np.mean(ours_star[sel & sdss_star]) if (sel & sdss_star).any() else np.nan
        a_g = np.mean(ours_gal[sel & ~sdss_star]) if (sel & ~sdss_star).any() else np.nan
        agree_by.append((lo, hi, a_s, a_g, (sel & sdss_star).sum(), (sel & ~sdss_star).sum()))
        say(f"[vs SDSS] r = {lo}-{hi}: SDSS stars we call star {100 * a_s:.0f}% (n = {(sel & sdss_star).sum()}), "
            f"SDSS galaxies we call galaxy {100 * a_g:.0f}% (n = {(sel & ~sdss_star).sum()})")
    other = ~(ours_star | ours_gal)
    say(f"[vs SDSS] matched non-central sources called neither galaxy nor star: {100 * other.mean():.1f}% "
        f"(" + ", ".join(f"{CLASSES[k]} {np.sum(pred[use] == k)}" for k in (2, 3, 4)) + ")")
    say(f"[central] the central Galaxy Zoo galaxies are called galaxy {100 * np.mean(pred[central] == 0):.0f}% "
        f"(n = {central.sum()}; possibly training galaxies)")
    matched = dist < 3
    say("[noise] detections with NO catalog object (r < 21) within 3 px: " + ", ".join(
        f"{c} {100 * np.mean(pred[~matched] == k):.0f}%" for k, c in enumerate(CLASSES)) + f" (n = {(~matched).sum()})")
    say("[noise] detections WITH a catalog object: " + ", ".join(
        f"{c} {100 * np.mean(pred[matched] == k):.0f}%" for k, c in enumerate(CLASSES)) + f" (n = {matched.sum()})")
    kept = (pred == 0) | (pred == 1)
    purity_raw, purity_kept = np.mean(matched), np.mean(matched[kept])
    say(f"[noise] fraction of detections that are catalog objects: all {100 * purity_raw:.0f}%, "
        f"after dropping those called empty sky / trail / cosmic ray {100 * purity_kept:.0f}% "
        f"(keeps {100 * np.mean(matched[kept].sum() / matched.sum()):.0f}% of the catalog matches)")

    # ---- figures ----------------------------------------------------------------------------------
    show = [r["name"] for r in rows if sum(d["field"] == r["name"] for d in det_rows) >= 5][:4]
    fig, axes = plt.subplots(2, 2, figsize=(13, 13), constrained_layout=True)
    colors = {0: "#ffcc33", 1: "#66ddff", 2: "#ff66cc", 3: "#99ff66", 4: "#ffffff"}
    for ax, name in zip(axes.flat, show):
        ax.imshow(fields[name])
        for k, d in enumerate(det_rows):
            if d["field"] != name:
                continue
            c = colors[pred[k]]
            ax.add_patch(plt.Circle((d["x"], d["y"]), 9, fill=False, color=c, lw=1.2))
            ax.text(d["x"] + 11, d["y"] - 4, f"{CLASSES[pred[k]]} {P[k, pred[k]]:.2f}", color=c, fontsize=7.5)
        ax.add_patch(plt.Rectangle((H, H), N - 2 * H, N - 2 * H, fill=False, ls=":", color="0.6", lw=0.8))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=9)
    fig.suptitle("Detect, then classify: every source in four 72\" SDSS fields, labelled with the step-5 "
                 "classifier's call and probability\n(dotted box: sources inside it have a full 120 px window)")
    fig.savefig(OUT / "step7a_fields.png", dpi=110)

    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    mids = [(lo + hi) / 2 for lo, hi, *_ in agree_by]
    ax.plot(mids, [100 * a[2] for a in agree_by], "o-", label="SDSS stars called star")
    ax.plot(mids, [100 * a[3] for a in agree_by], "s-", label="SDSS galaxies called galaxy")
    ax.set_xlabel("SDSS model magnitude r")
    ax.set_ylabel("agreement with SDSS type (%)")
    ax.set_ylim(0, 101)
    ax.legend()
    ax.set_title("Neighbours in the fields (central galaxies excluded)")
    fig.savefig(OUT / "step7a_agreement.png", dpi=140)
    (OUT / "step7a_log.txt").write_text("\n".join(log) + "\n")

    # ---- checks -------------------------------------------------------------------------------------
    assert np.median(dist[dist < 3]) < 1.0, "detections should sit on catalog positions (pixel mapping)"
    assert np.mean(pred[~matched] == 4) > 3 * np.mean(pred[matched] == 4), \
        "unmatched (noise) detections should be called empty sky far more often than real objects"
    assert purity_kept > purity_raw + 0.2, "the classifier should clean the detection list"
    bright = agree_by[0]
    assert bright[2] > 0.85 and bright[3] > 0.85, "for bright objects (r < 18) we should agree with SDSS's type"
    print("PASS: detections match catalog positions, empty-sky class rejects noise detections, bright objects "
          "agree with SDSS. (Faint galaxies called stars: a training-set gap, reported above.)")
