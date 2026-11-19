"""Merger genealogy of a run: who absorbed whom, every body's fate, and where each survivor's material started.

Mergers are perfect, so every body's mass is the sum of the initial masses of the bodies it absorbed (its "parcels").
The merger log rows are (t, survivor, absorbed, m_survivor, m_absorbed, energy lost). A body that dies without being
absorbed was removed: it hit the star (r < 0.2 AU) or was ejected (r > 100 AU).
"""
import numpy as np
from nbody.orbits import orbital_elements
from nbody.units import G
from nbody.viscous_disk import SNOW_LINE, Z_ROCK, Z_ICE

ICE_OUTSIDE = 1 - Z_ROCK / Z_ICE        # ice mass fraction of solids that start beyond the snow line (0.76)
ALIVE, STAR, EJECTED = 0, 1, 2
R_STAR_HIT, R_EJECT = 0.2, 100.0        # AU; the removal radii of rung6_terrestrial/run_terrestrial.py


def roots(n, log):
    """parent[k]: the body that absorbed k (k if none); t_absorbed[k]; root[k]: the body holding k's mass at the end."""
    parent, t_absorbed = np.arange(n), np.full(n, np.inf)
    for t, keep, gone in log[:, :3]:
        keep, gone = int(keep), int(gone)
        assert parent[gone] == gone, f"body {gone} absorbed twice"
        assert t_absorbed[keep] == np.inf, f"body {keep} absorbs after being absorbed"
        parent[gone], t_absorbed[gone] = keep, t
    root = np.arange(n)
    for k in range(n):
        while parent[root[k]] != root[k]:
            root[k] = parent[root[k]]
    return root, parent, t_absorbed


def fates(d, root):
    """Fate of every root body: ALIVE at the end, or removed into the STAR or EJECTED.

    The run removes bodies at snapshot instants (r < R_STAR_HIT or r > R_EJECT) and leaves a removed body's position
    frozen afterwards, so the first snapshot after its death records exactly where it was removed.
    """
    alive = d["alive"]
    fate = np.full(alive.shape[1], -1)
    for k in np.unique(root):
        if alive[-1, k]:
            fate[k] = ALIVE
            continue
        r = np.linalg.norm(d["x"][np.flatnonzero(alive[:, k])[-1] + 1, k])
        assert r < R_STAR_HIT or r > R_EJECT, f"body {k} died at r = {r:.2f} AU without a merger"
        fate[k] = STAR if r < R_STAR_HIT else EJECTED
    return fate


def load(path):
    """A run's snapshots with mu = G M_star added, as a dict of arrays."""
    d = dict(np.load(path))
    d["mu"] = G * float(d["M_star"])
    return d


def genealogy(d):
    """Everything about where mass went in one run.

    Returns a dict with per-body arrays (index = body):
      a0, m0      initial semi-major axis and mass
      root        the body holding this body's mass at the end
      t_absorbed  when it was absorbed (inf if never)
      fate        for root bodies: ALIVE, STAR or EJECTED
      m_final     for root bodies: summed parcel mass
      f_outside   for root bodies: mass fraction that started beyond the snow line
    """
    n = d["m"].shape[1]
    a0, _, _ = orbital_elements(d["x"][0], d["u"][0], d["mu"])
    m0 = d["m"][0]
    root, parent, t_absorbed = roots(n, d["log"])
    fate = fates(d, root)
    m_final = np.bincount(root, weights=m0, minlength=n)
    outside = np.bincount(root, weights=m0 * (a0 > SNOW_LINE), minlength=n)
    f_outside = np.divide(outside, m_final, out=np.zeros(n), where=m_final > 0)
    return dict(a0=a0, m0=m0, root=root, parent=parent, t_absorbed=t_absorbed, fate=fate, m_final=m_final,
                f_outside=f_outside)


def tracks(d):
    """Semi-major axis of every body at every snapshot (nan where dead or unbound), shape (n_snap, n)."""
    n_snap, n = d["m"].shape
    a, _, _ = orbital_elements(d["x"].reshape(-1, 3), d["u"].reshape(-1, 3), d["mu"])
    a = a.reshape(n_snap, n)
    return np.where(d["alive"] & (a > 0), a, np.nan)
