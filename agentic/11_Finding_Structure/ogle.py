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
