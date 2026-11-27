"""Final arc, step 6: data for the interactive field browser (portfolio sky-classifier/fields/).

    python finalarc_step6_browser_export.py CACHE -> results/browser/fields.json

Every one of the 1859 detections in the 300 real SDSS fields (finalarc_step4_detect.py), with what the final
classifier (catA, 10-seed mean) says about it (finalarc_step5_anomalies.py):
- position (y, x) in the 360 x 360 field JPEG, which the page crops its 120 px stamp from (the network's window);
- P(star), P(galaxy) = 1 - P(star);
- the three out-of-distribution scores (1 - max softmax, energy, Mahalanobis), each with its percentile among the
  1859 detections and whether it passes the threshold that flags 5% of simulated known objects;
- the SDSS catalog match within 3 px (star, galaxy, none) and its r magnitude; whether it is the central Galaxy Zoo
  galaxy; whether it dominates its own window (finalarc_step5_gallery.py's filter);
- the by-eye category if it is in a top-50 anomaly list (results/finalarc_step5_labels.csv).
The field JPEGs themselves are copied by the portfolio's tools/sync_figures.sh.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

import step3 as s3

cache = Path(sys.argv[1])
OUT = Path(__file__).parent / "results"
(OUT / "browser").mkdir(exist_ok=True)
d = np.load(OUT / "finalarc_step5_scores.npz")
W = np.load(cache / "fields_all.npz")["W"]
meta = d["meta"]
fid, yy, xx, typ, rmag, central = meta.T
SC = ["msp", "energy", "mahalanobis"]
thr = dict(zip(SC, d["thr"]))
gy, gx = np.mgrid[:120, :120]
r = np.hypot(gy - 59.5, gx - 59.5)
dom = np.array([ndimage.gaussian_filter(w.astype(float).mean(-1), 1.0)[r < 4].max() >=
                ndimage.gaussian_filter(w.astype(float).mean(-1), 1.0)[r >= 12].max() for w in W])
labels = {}
for row in csv.DictReader(open(OUT / "finalarc_step5_labels.csv")):
    labels.setdefault(int(row["detection"]), (row["category"], row["score"], int(row["rank"])))
rows = list(csv.DictReader(open(s3.SD / "fields" / "index.csv")))
pct = {k: stats.rankdata(d[f"{k}_field"]) / len(fid) * 100 for k in SC}
REF = {6: "star", 3: "galaxy", -1: "none"}
dets = []
for j in range(len(fid)):
    lab = labels.get(j)
    dets.append(dict(
        id=j, f=int(fid[j]), y=int(yy[j]), x=int(xx[j]), p=round(float(d["p_star_field"][j]), 4),
        s={k: [round(float(d[f"{k}_field"][j]), 4), round(float(pct[k][j]), 1), bool(d[f"{k}_field"][j] > thr[k])] for k in SC},
        sdss=REF.get(int(typ[j]), "other"), r=None if np.isnan(rmag[j]) else round(float(rmag[j]), 2),
        gz=bool(central[j]), dom=bool(dom[j]),
        note=None if lab is None else f"{lab[0]} (#{lab[2]} by {lab[1]})"))
strange = [int(j) for j in d["rank_mahalanobis"] if dom[j]][:40]
out = dict(fields=[dict(name=rw["name"], ra=float(rw["ra"]), dec=float(rw["dec"])) for rw in rows],
           thr={k: round(float(v), 4) for k, v in thr.items()}, dets=dets, strange=strange,
           network="catA (final classifier), mean of 10 seeds")
json.dump(out, open(OUT / "browser" / "fields.json", "w"), separators=(",", ":"))
print(f"{len(rows)} fields, {len(dets)} detections ({int(dom.sum())} dominant), {len(labels)} labelled; "
      f"{(OUT / 'browser' / 'fields.json').stat().st_size / 1e3:.0f} kB")
