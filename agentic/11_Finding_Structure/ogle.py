"""Readers for the OGLE-III Catalog of Variable Stars, and the clipped Leavitt-law fit.

Catalog files are fixed-width (byte ranges from each catalog's README). A missing
value is written as "-". It's read as NaN, and the caller decides what to drop.
"""

import numpy as np

# cepF.dat / cep1O.dat / cep2O.dat, from lmc/cep/README (1-based, inclusive bytes)
CEP_COLS = {"id": (1, 17), "I": (20, 25), "V": (27, 32), "P": (34, 44), "dP": (46, 54),
            "T0": (57, 66), "A_I": (69, 73), "R21": (76, 80), "phi21": (82, 86),
            "R31": (89, 93), "phi31": (95, 99)}


def read_cep(path):
    lines = open(path).read().splitlines()
    out = {}
    for name, (a, b) in CEP_COLS.items():
        vals = [ln[a - 1:b].strip() for ln in lines]
        out[name] = (np.array(vals) if name == "id"
                     else np.array([np.nan if v == "-" else float(v) for v in vals]))
    return out


def clipped_line(x, y, nsig=3.0, max_iter=50):
    """Least-squares y = a + b x, refit after dropping > nsig residuals until stable.

    Returns (a, b, number kept, rms of the kept residuals).
    """
    keep = np.ones(x.size, bool)
    for _ in range(max_iter):
        b, a = np.polyfit(x[keep], y[keep], 1)
        r = y - (a + b * x)
        s = r[keep].std()
        new = np.abs(r) < nsig * s
        if (new == keep).all():
            return a, b, keep.sum(), s
        keep = new
    raise RuntimeError(f"clipping did not converge in {max_iter} iterations")


# ---------------------------------------------------------------- class files and light curves
# Every class file (cepF.dat, RRab.dat, t2cep.dat, ecl.dat, ...) starts with
# ID, mean I, mean V, period. Multi-mode files (cepF1O.dat, RRd.dat, ...) repeat the
# block from the period on for each extra mode, every 8 fields. Fields are
# whitespace-separated, with "-" for a missing value, so every line has the same count.

# (directory, class file, class label, number of periods on each line)
CLASSES = [
    ("lmc_cep", "cepF.dat", "CEP F", 1), ("lmc_cep", "cep1O.dat", "CEP 1O", 1),
    ("lmc_cep", "cep2O.dat", "CEP 2O", 1), ("lmc_cep", "cepF1O.dat", "CEP F/1O", 2),
    ("lmc_cep", "cep1O2O.dat", "CEP 1O/2O", 2), ("lmc_cep", "cep1O3O.dat", "CEP 1O/3O", 2),
    ("lmc_cep", "cepF1O2O.dat", "CEP F/1O/2O", 3), ("lmc_cep", "cep1O2O3O.dat", "CEP 1O/2O/3O", 3),
    ("lmc_t2cep", "t2cep.dat", "T2CEP", 1),
    ("lmc_acep", "acepF.dat", "ACEP F", 1), ("lmc_acep", "acep1O.dat", "ACEP 1O", 1),
    ("lmc_rrlyr", "RRab.dat", "RRab", 1), ("lmc_rrlyr", "RRc.dat", "RRc", 1),
    ("lmc_rrlyr", "RRd.dat", "RRd", 2),
    ("lmc_ecl", "ecl.dat", "ECL", 1),
]
ROOT = "data/ogle/"


def num(tok):
    return np.nan if tok == "-" else float(tok)


def read_class(directory, fname, label, nper):
    """Rows of one class file: dicts with id, class, dir, I, V and the periods."""
    rows = []
    for line in open(ROOT + directory + "/" + fname):
        f = line.split()
        expect = 11 + 8 * (nper - 1) if directory != "lmc_ecl" else 10
        if len(f) != expect:
            raise ValueError(f"{fname}: {len(f)} fields, expected {expect}: {line!r}")
        rows.append(dict(id=f[0], cls=label, dir=directory, I=num(f[1]), V=num(f[2]),
                         periods=[float(f[3 + 8 * k]) for k in range(nper)]))
    return rows


def read_all():
    return [r for c in CLASSES for r in read_class(*c)]


def light_curve(row, band="I"):
    """(t, mag, err) for a catalog row; t is HJD - 2450000."""
    d = np.loadtxt(f"{ROOT}{row['dir']}/phot/{band}/{row['id']}.dat")
    if d.ndim != 2 or d.shape[1] != 3:
        raise ValueError(f"{row['id']}: light curve has shape {d.shape}")
    return d[:, 0], d[:, 1], d[:, 2]
