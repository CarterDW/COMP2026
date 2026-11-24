"""Download real SDSS cutouts in exactly the Galaxy Zoo format (120 x 120, 0.20"/px,
SkyServer DR16 color JPGs, same quantization tables).

  stars/  spectroscopically confirmed stars (SpecObj class STAR, PhotoObj type 6),
          500 per 1-mag bin in psfMag_r from 14 to 20
  sky/    positions 3-6 arcmin from Galaxy Zoo galaxies (inside the imaging footprint)

Writes to notebooks/data/sdss_week10/ (gitignored) with a CSV of what was fetched.
"""
import csv
import io
import sys
import time
import urllib.parse
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import data

BASE = "https://skyserver.sdss.org/dr16/SkyServerWS"
OUT = data.NB / "data" / "sdss_week10"
SCALE, SIZE = 0.20, 120


def sql(q):
    url = f"{BASE}/SearchTools/SqlSearch?" + urllib.parse.urlencode({"cmd": q, "format": "csv"})
    lines = urllib.request.urlopen(url, timeout=120).read().decode().strip().splitlines()
    head = lines[1].split(",")
    return [dict(zip(head, l.split(","))) for l in lines[2:]]


def cutout(ra, dec, size=SIZE):
    """JPEG bytes, or None where the server answers 404: no imaging at that position
    (just off the survey footprint). Any other error is retried, then raised."""
    url = f"{BASE}/ImgCutout/getjpeg?" + urllib.parse.urlencode(
        {"ra": ra, "dec": dec, "scale": f"{SCALE:.2f}", "width": size, "height": size})
    for attempt in range(3):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (attempt + 1))
        except OSError:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"cutout failed 3 times at {ra}, {dec}")


def fetch_all(rows, folder, size=SIZE):
    folder.mkdir(parents=True, exist_ok=True)

    def one(r):
        path = folder / f"{r['name']}.jpg"
        if path.exists():
            return True
        jpg = cutout(r["ra"], r["dec"], size)
        time.sleep(0.05)
        if jpg is None:
            return False
        path.write_bytes(jpg)
        return True

    with ThreadPoolExecutor(4) as pool:
        got = []
        for k, ok in enumerate(pool.map(one, rows)):
            got.append(ok)
            if k % 500 == 0:
                print(f"  {folder.name}: {k} / {len(rows)}", flush=True)
    kept = [r for r, ok in zip(rows, got) if ok]
    print(f"  {folder.name}: {len(kept)} fetched, {len(rows) - len(kept)} positions had no imaging (404)")
    with open(folder / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(kept)


def star_rows():
    rows = []
    for m in range(14, 20):
        q = (f"select top 500 p.objid, p.ra, p.dec, p.psfMag_g, p.psfMag_r, p.psfMag_i, s.subclass "
             f"from SpecObj s join PhotoObj p on s.bestobjid = p.objid "
             f"where s.class = 'STAR' and p.type = 6 and p.clean = 1 "
             f"and p.psfMag_r between {m} and {m + 1} and (p.objid % 7) = 3")
        got = sql(q)
        print(f"stars {m}-{m + 1}: {len(got)}", flush=True)
        rows += [{"name": f"star_{r['objid']}", **r} for r in got]
    return rows


def sky_rows(n, seed=0):
    images, labels, ids = data.load()
    rng = np.random.default_rng(seed)
    pick = rng.choice(ids, n, replace=False)
    pos = {}
    for k in range(0, n, 50):                          # dr7 -> dr16 positions; 50 per query
        chunk = ",".join(pick[k:k + 50])                # keeps the GET URL short (400 gave 404)
        for r in sql(f"select d.dr7objid, p.ra, p.dec from PhotoObjDR7 d join PhotoObj p "
                     f"on d.dr8objid = p.objid where d.dr7objid in ({chunk})"):
            pos[r["dr7objid"]] = (float(r["ra"]), float(r["dec"]))
    rows = []
    for k, i in enumerate(pick):
        if i not in pos:
            continue
        ra, dec = pos[i]
        sep, ang = rng.uniform(3, 6) / 60, rng.uniform(0, 2 * np.pi)
        rows.append({"name": f"sky_{k:05d}", "ra": ra + sep * np.cos(ang) / np.cos(np.deg2rad(dec)),
                     "dec": dec + sep * np.sin(ang), "near_gz": i})
    return rows


def galaxy_rows():
    """Every Galaxy Zoo galaxy, at its DR16 position: the same objects as the notebook's
    (DR7-era) JPGs, re-made by today's pipeline like the stars and sky. Named by DR7 id."""
    images, labels, ids = data.load()
    rows = []
    for k in range(0, len(ids), 50):
        chunk = ",".join(ids[k:k + 50])
        for r in sql(f"select d.dr7objid, p.ra, p.dec from PhotoObjDR7 d join PhotoObj p "
                     f"on d.dr8objid = p.objid where d.dr7objid in ({chunk})"):
            rows.append({"name": f"gal_{r['dr7objid']}", "ra": r["ra"], "dec": r["dec"],
                         "dr7objid": r["dr7objid"]})
    print(f"galaxies: {len(rows)} of {len(ids)} have a DR16 match", flush=True)
    return rows


def quasar_rows():
    """Spectroscopic quasars that look like point sources (type 6), 500 per 1-mag bin in
    psfMag_r from 17 to 20, the same bins as the stars."""
    rows = []
    for m in range(17, 20):
        q = (f"select top 500 p.objid, p.ra, p.dec, p.psfMag_u, p.psfMag_g, p.psfMag_r, p.psfMag_i, s.z "
             f"from SpecObj s join PhotoObj p on s.bestobjid = p.objid "
             f"where s.class = 'QSO' and p.type = 6 and p.clean = 1 and s.zWarning = 0 "
             f"and p.psfMag_r between {m} and {m + 1} and (p.objid % 7) = 3")
        got = sql(q)
        print(f"quasars {m}-{m + 1}: {len(got)}", flush=True)
        rows += [{"name": f"qso_{r['objid']}", **r} for r in got]
    return rows


def quasar_hiz_rows():
    """500 point-source quasars at z = 2-3.5 (r = 17-20), where quasar colors cross the
    stellar locus; the main query's catalog order left almost none there."""
    q = ("select top 500 p.objid, p.ra, p.dec, p.psfMag_u, p.psfMag_g, p.psfMag_r, p.psfMag_i, s.z "
         "from SpecObj s join PhotoObj p on s.bestobjid = p.objid "
         "where s.class = 'QSO' and p.type = 6 and p.clean = 1 and s.zWarning = 0 "
         "and s.z between 2.0 and 3.5 and p.psfMag_r between 17 and 20 and (p.objid % 3) = 1")
    rows = [{"name": f"qso_{r['objid']}", **r} for r in sql(q)]
    print(f"high-z quasars: {len(rows)}", flush=True)
    return rows


def quasar_hiz2_rows():
    """Quasars at z = 2.6-3.4, where their g/r/i colors cross the stellar locus."""
    q = ("select top 500 p.objid, p.ra, p.dec, p.psfMag_u, p.psfMag_g, p.psfMag_r, p.psfMag_i, s.z "
         "from SpecObj s join PhotoObj p on s.bestobjid = p.objid "
         "where s.class = 'QSO' and p.type = 6 and p.clean = 1 and s.zWarning = 0 "
         "and s.z between 2.6 and 3.4 and p.psfMag_r between 17 and 20")
    rows = [{"name": f"qso_{r['objid']}", **r} for r in sql(q)]
    print(f"z = 2.6-3.4 quasars: {len(rows)}", flush=True)
    return rows


def matched_star_rows(qso_rows):
    """For each quasar, a point source (type 6, clean) from the SAME imaging field (same
    seeing) within 0.3 mag in psfMag_r. Photometric, not spectroscopic: at r < 20 a few
    percent of point sources are themselves quasars."""
    qso_ids = {r["objid"] for r in qso_rows}
    fields = {}
    for k in range(0, len(qso_rows), 50):
        chunk = ",".join(r["objid"] for r in qso_rows[k:k + 50])
        for r in sql(f"select objid, run, camcol, field from PhotoObj where objid in ({chunk})"):
            fields[r["objid"]] = (r["run"], r["camcol"], r["field"])
    keys = sorted({fields[r["objid"]] for r in qso_rows if r["objid"] in fields})
    cands = {}
    for k in range(0, len(keys), 20):
        cond = " or ".join(f"(run = {a} and camcol = {b} and field = {c})" for a, b, c in keys[k:k + 20])
        for r in sql("select objid, ra, dec, run, camcol, field, psfMag_u, psfMag_g, psfMag_r, psfMag_i "
                     f"from PhotoObj where type = 6 and clean = 1 and psfMag_r between 16.7 and 20.3 and ({cond})"):
            cands.setdefault((r["run"], r["camcol"], r["field"]), []).append(r)
    used, rows = set(), []
    for q in qso_rows:
        f = fields.get(q["objid"])
        pool = [c for c in cands.get(f, []) if c["objid"] not in qso_ids and c["objid"] not in used]
        if not pool:
            continue
        best = min(pool, key=lambda c: abs(float(c["psfMag_r"]) - float(q["psfMag_r"])))
        if abs(float(best["psfMag_r"]) - float(q["psfMag_r"])) > 0.3:
            continue
        used.add(best["objid"])
        rows.append({"name": f"mstar_{best['objid']}", "partner": q["objid"], **best})
    print(f"field-matched stars: {len(rows)} for {len(qso_rows)} quasars ({len(keys)} fields)", flush=True)
    return rows


def star_u_band():
    """psfMag_u for the downloaded stars (for the catalog UV-excess baseline only)."""
    rows = list(csv.DictReader(open(OUT / "stars" / "index.csv")))
    out = []
    for k in range(0, len(rows), 50):
        chunk = ",".join(r["objid"] for r in rows[k:k + 50])
        out += sql(f"select objid, psfMag_u from PhotoObj where objid in ({chunk})")
    with open(OUT / "stars" / "u_band.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["objid", "psfMag_u"])
        w.writeheader()
        w.writerows(out)
    print(f"star u band: {len(out)} of {len(rows)}")


def galaxy_photometry():
    """SDSS model magnitudes (u, g, r) and spectroscopic redshift for every Galaxy Zoo
    galaxy, keyed by DR7 id. Catalog numbers only, no images."""
    images, labels, ids = data.load()
    rows = []
    for k in range(0, len(ids), 50):
        chunk = ",".join(ids[k:k + 50])
        rows += sql(f"select d.dr7objid, p.modelMag_u, p.modelMag_g, p.modelMag_r, s.z "
                    f"from PhotoObjDR7 d join PhotoObj p on d.dr8objid = p.objid "
                    f"left join SpecObj s on s.bestobjid = p.objid "
                    f"where d.dr7objid in ({chunk})")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "galaxy_photometry.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"galaxy photometry: {len(rows)} rows for {len(ids)} galaxies")


FIELD = 360                                          # px; 72" at 0.20"/px


def field_rows(n=300, seed=0):
    """Large cutouts centred on random Galaxy Zoo galaxies (DR16 positions)."""
    gal = list(csv.DictReader(open(OUT / "galaxies" / "index.csv")))
    pick = np.random.default_rng(seed).choice(len(gal), n, replace=False)
    return [{"name": f"field_{k:03d}", "ra": gal[i]["ra"], "dec": gal[i]["dec"]} for k, i in enumerate(pick)]


def field_catalog(rows, rmax=21.0):
    """SDSS objects (r < rmax) inside each field, with the photometric star/galaxy type."""
    half = (FIELD / 2 + 10) * SCALE / 3600                 # degrees, a 10 px margin
    out = []
    for r in rows:
        ra, dec = float(r["ra"]), float(r["dec"])
        dra = half / np.cos(np.deg2rad(dec))
        got = sql(f"select objid, ra, dec, type, psfMag_r, modelMag_r from PhotoObj "
                  f"where ra between {ra - dra} and {ra + dra} and dec between {dec - half} and {dec + half} "
                  f"and mode = 1 and modelMag_r < {rmax}")
        out += [{"field": r["name"], **g} for g in got]
        time.sleep(0.05)
    with open(OUT / "fields" / "catalog.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"field catalog: {len(out)} objects in {len(rows)} fields")


if __name__ == "__main__":
    what = sys.argv[1:] or ["stars", "sky"]
    if "fields" in what:
        rows = field_rows()
        fetch_all(rows, OUT / "fields", size=FIELD)
        field_catalog(list(csv.DictReader(open(OUT / "fields" / "index.csv"))))
    if "photometry" in what:
        galaxy_photometry()
    if "quasars" in what:
        fetch_all(quasar_rows(), OUT / "quasars")
        star_u_band()
    if "quasars_hiz" in what:
        fetch_all(quasar_hiz_rows(), OUT / "quasars_hiz")
    if "matched" in what:
        fetch_all(quasar_hiz2_rows(), OUT / "quasars_hiz2")
        qso = []
        for folder in ["quasars", "quasars_hiz", "quasars_hiz2"]:
            qso += list(csv.DictReader(open(OUT / folder / "index.csv")))
        fetch_all(matched_star_rows(qso), OUT / "stars_matched")
    if "galaxies" in what:
        fetch_all(galaxy_rows(), OUT / "galaxies")
    if "stars" in what:
        fetch_all(star_rows(), OUT / "stars")
    if "sky" in what:
        fetch_all(sky_rows(4000), OUT / "sky")
    print("done")
