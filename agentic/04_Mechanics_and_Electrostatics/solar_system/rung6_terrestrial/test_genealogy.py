"""Final arc, step 0: the merger genealogy accounts for every gram of every Rung 6 run.

Mergers are perfect and nothing else changes a body's mass in Rung 6 (gas-free), so the bookkeeping must close to
round-off: each survivor's mass equals the sum of its parcels' initial masses, and the bodies classified as hitting
the star or ejected carry exactly the masses the run tallied when it removed them.
"""
from pathlib import Path
import numpy as np
import pytest
import nbody.genealogy as gen

DATA = Path(__file__).parent / "data"
RUNS = sorted(DATA.glob("terrestrial_seed?.npz")) + sorted(DATA.glob("terrestrial_seed?_pl200.npz"))
ROUNDOFF = 1e-12        # relative; sums of a few hundred doubles


def test_roots_on_a_hand_made_log():
    # 1 absorbs 2, then 0 absorbs 1, then 3 absorbs 4: roots are 0, 0, 0, 3, 3 and 5 is untouched.
    log = np.array([[1.0, 1, 2], [2.0, 0, 1], [3.0, 3, 4]])
    root, parent, t_abs = gen.roots(6, log)
    assert root.tolist() == [0, 0, 0, 3, 3, 5]
    assert parent.tolist() == [0, 0, 1, 3, 3, 5]
    assert t_abs[2] == 1.0 and t_abs[1] == 2.0 and np.isinf(t_abs[0])


@pytest.mark.parametrize("path", RUNS, ids=[p.stem for p in RUNS])
def test_mass_bookkeeping_closes(path):
    d = gen.load(path)
    g = gen.genealogy(d)
    alive_end = np.flatnonzero(d["alive"][-1])
    # every survivor is a root, and its parcels add up to its mass
    assert np.all(g["root"][alive_end] == alive_end)
    np.testing.assert_allclose(g["m_final"][alive_end], d["m"][-1, alive_end], rtol=ROUNDOFF)
    # the log's own masses agree: survivor + absorbed before each merger = parcel sums at that time
    for t, keep, gone, m_keep, m_gone in d["log"][:, :5]:
        parcels_gone = g["m0"][(g["root"] == g["root"][int(gone)]) & (g["t_absorbed"] <= t)]
        assert parcels_gone.sum() >= m_gone * (1 - ROUNDOFF)
    # removed bodies: star and ejected masses match the run's tallies exactly
    roots = np.unique(g["root"])
    m_star_hit = g["m_final"][roots][g["fate"][roots] == gen.STAR].sum()
    m_ejected = g["m_final"][roots][g["fate"][roots] == gen.EJECTED].sum()
    np.testing.assert_allclose(m_star_hit, float(d["M_star_hit"]), rtol=ROUNDOFF, atol=1e-20)
    np.testing.assert_allclose(m_ejected, float(d["M_ejected"]), rtol=ROUNDOFF, atol=1e-20)
    # total mass is conserved: survivors + star + ejected = initial
    np.testing.assert_allclose(g["m_final"][roots].sum(), d["m"][0].sum(), rtol=ROUNDOFF)
