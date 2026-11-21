"""Real evaluation sets for the step-1 removal test, beyond step 3's real stars.

quasars: the step-6 field-matched quasars (every quasar in quasars*/ whose objid is the
  partner of a stars_matched star, r = 17-20), full 120 px DR16 cutouts. Point sources,
  so "star" is the right call.
field stars / galaxies: the step-7a construction, rebuilt here without importing or
  touching step7a.py: in each 360 px field, every 5-sigma detection (sims.detected_sources,
  brightest smoothed pixel of each component) at least 60 px from the edge gets the 120 px
  window centred on it; it is labelled by the nearest SDSS catalog object within 3 px
  (type 6 star, 3 galaxy); the central Galaxy Zoo galaxy (within 15 px of the centre) is
  excluded. Same pixel mapping as step 7a (cutout centre offset (1.5, -0.5) px).
Every window goes through the same linear -> stretch -> JPEG round trip as the training
images (step3.finish). Usage: python finalarc_step1_evalsets.py CACHE -> CACHE/evalsets.npz
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import sims
import step3 as s3

N_F, H, SCALE, OFFSET = 360, 60, 0.20, (1.5, -0.5)


def jpg(path):
    return np.asarray(Image.open(path))


def window(v):
    return s3.finish(s3.linear(v))


def quasars():
    srows = list(csv.DictReader(open(s3.SD / "stars_matched" / "index.csv")))
    by_id = {}
    for folder in ["quasars", "quasars_hiz", "quasars_hiz2"]:
        for r in csv.DictReader(open(s3.SD / folder / "index.csv")):
            by_id[r["objid"]] = (folder, r)
    pairs = [by_id[s["partner"]] for s in srows if s["partner"] in by_id]
    X = np.stack([window(jpg(s3.SD / f / f"{r['name']}.jpg")) for f, r in pairs])
    return X, np.array([float(r["psfMag_r"]) for _, r in pairs]), np.array([float(r["z"]) for _, r in pairs])


def to_pixels(ra, dec, ra0, dec0):
    x = (N_F - 1) / 2 + OFFSET[1] - (ra - ra0) * np.cos(np.deg2rad(dec0)) * 3600 / SCALE
    y = (N_F - 1) / 2 + OFFSET[0] - (dec - dec0) * 3600 / SCALE
    return y, x


def field_objects():
    rows = list(csv.DictReader(open(s3.SD / "fields" / "index.csv")))
    cat = {}
    for r in csv.DictReader(open(s3.SD / "fields" / "catalog.csv")):
        cat.setdefault(r["field"], []).append(r)
    X, typ, rmag = [], [], []
    for r in rows:
        v = jpg(s3.SD / "fields" / f"{r['name']}.jpg")
        objs = cat.get(r["name"], [])
        if not objs:
            continue
        cy, cx = to_pixels(np.array([float(o["ra"]) for o in objs]), np.array([float(o["dec"]) for o in objs]),
                           float(r["ra"]), float(r["dec"]))
        det = sims.detected_sources(v)
        lab, n = ndimage.label(det)
        g = ndimage.gaussian_filter(v.astype(float).mean(-1), 1.0)
        for y, x in ndimage.maximum_position(g, lab, range(1, n + 1)):
            y, x = int(y), int(x)
            if not (H <= y < N_F - H and H <= x < N_F - H) or np.hypot(y - (N_F - 1) / 2, x - (N_F - 1) / 2) < 15:
                continue
            d = np.hypot(cy - y, cx - x)
            j = int(np.argmin(d))
            if d[j] < 3 and objs[j]["type"] in ("3", "6"):
                X.append(window(v[y - H:y + H, x - H:x + H]))
                typ.append(int(objs[j]["type"]))
                rmag.append(float(objs[j]["modelMag_r"]))
    return np.stack(X), np.array(typ), np.array(rmag)


if __name__ == "__main__":
    out = Path(sys.argv[1]) / "evalsets.npz"
    Xq, rq, zq = quasars()
    Xf, tf, rf = field_objects()
    print(f"[quasars] {len(Xq)}, r median {np.median(rq):.2f}, z median {np.median(zq):.2f}")
    for t, name in [(6, "stars"), (3, "galaxies")]:
        print(f"[fields] catalog {name}: {np.sum(tf == t)} (r median {np.median(rf[tf == t]):.2f})")
    np.savez(out, X_qso=Xq, r_qso=rq, z_qso=zq, X_field=Xf, type_field=tf, r_field=rf)
    assert np.sum(tf == 6) == 112, "step 7a matched 41 + 21 + 20 + 30 = 112 catalog stars (r 14-21)"
