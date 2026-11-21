"""hybrid.step_nested: the symplectic replacement for the interpolated pericenter substeps (2026-11-21).

The Rung 6 pericenter tests (rung6_terrestrial/test_terrestrial.py) are rerun with the new step, plus: bit-for-bit
equality with the standard step when nothing needs substeps, and the secular energy drift of a plunging planetesimal.
Run single-threaded (NUMBA_NUM_THREADS=1) while production runs are going: the parallel force loops otherwise wait on
an oversubscribed CPU.
"""
import sys
from pathlib import Path
import numpy as np
import pytest
import nbody.hybrid as hy
from nbody.orbits import orbital_elements
from nbody.units import M_EARTH, M_JUPITER

sys.path.insert(0, str(Path(__file__).parent.parent / "rung6_terrestrial"))
import test_terrestrial as T                                                    # noqa: E402

MU, M_STAR, DT = T.MU, T.M_STAR, T.DT


def nested(*args):
    return hy.step_nested(*args, 0.0)


def plunging_system():
    """Seed 4's failure case: a planetesimal (a = 2.24 AU, q = 0.062 AU) crossing an embryo at 0.62 AU, plus the giant."""
    a, q = 2.24, 0.062
    e = 1 - q / a
    x = np.array([[q, 0, 0], [0.62, 0, 0], [6.1, 0, 0]])
    u = np.array([[0, np.sqrt(MU * (1 + e) / q), 0], [0, np.sqrt(MU / 0.62), 0], [0, np.sqrt(MU / 6.1), 0]])
    return x, u, np.array([0.0119 * M_EARTH, 0.4 * M_EARTH, 2.5 * M_JUPITER])


def history(stepper, refine, years, x, u, m, big):
    """Body 0's semi-major axis every ~1 yr and the energy error every 200 steps, with dt = DT / refine."""
    dt = DT / refine
    n = len(m)
    Q, v = hy.from_heliocentric(x, u, m, M_STAR)
    alive = np.ones(n, bool)
    R, comp, log = np.full(n, 1e-9), np.column_stack([m, np.zeros((n, 3))]), np.zeros((4, 6))
    rc = hy.critical_radii(Q, v, m, alive, MU, DT)
    acc = hy.far_accelerations(Q, m, alive, big, rc)
    E0 = hy.total_energy(Q, v, m, alive, big, MU, M_STAR)
    a_hist, t_E, dE = [], [], []
    for k in range(int(years / DT) * refine):
        stepper(Q, v, m, R, alive, big, comp, rc, MU, M_STAR, dt, log, 0, 0.0, acc)
        if k % (23 * refine) == 0:
            xh, uh = hy.to_heliocentric(Q, v, m, M_STAR)
            a_hist.append(orbital_elements(xh[:1], uh[:1], MU)[0][0])
        if k % 200 == 0:
            t_E.append(k * dt)
            dE.append(hy.total_energy(Q, v, m, alive, big, MU, M_STAR) / E0 - 1)
    return np.array(a_hist), np.array(t_E), np.array(dE)


def test_without_fast_pericenters_the_step_is_bit_for_bit_the_standard_one():
    x = np.array([[1.0, 0, 0], [1.5, 0.1, 0], [6.1, 0, 0]])
    u = np.array([[0, np.sqrt(MU / 1.0), 0], [0, np.sqrt(MU / 1.5), 0.01], [0, np.sqrt(MU / 6.1), 0]])
    m = np.array([0.1 * M_EARTH, 0.2 * M_EARTH, 2.5 * M_JUPITER])
    big = np.ones(3, bool)
    out = []
    for stepper in (T.resolving, nested):
        Q, v = hy.from_heliocentric(x, u, m, M_STAR)
        alive, R, comp, log = np.ones(3, bool), np.full(3, 1e-9), np.column_stack([m, np.zeros((3, 3))]), np.zeros((4, 6))
        rc = hy.critical_radii(Q, v, m, alive, MU, DT)
        acc = hy.far_accelerations(Q, m, alive, big, rc)
        for k in range(500):
            assert hy.pericenter_substeps(Q, v, alive, MU, DT).max() == 1
            stepper(Q, v, m, R, alive, big, comp, rc, MU, M_STAR, DT, log, 0, 0.0, acc)
        out.append((Q.copy(), v.copy()))
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1])


@pytest.mark.parametrize("a, q, refine", [(1.5, 0.2, 16), (2.5, 0.3, 16), (1.136, 0.093, 64)])
def test_substeps_match_a_fine_timestep_reference(a, q, refine):
    """Same bar as Rung 6's test for the old substeps: the eccentric embryo's a(t) within 2e-3 of a dt/refine run."""
    reference = T.embryo_a_history(T.plain, refine, a, q)
    resolved = T.embryo_a_history(nested, 1, a, q)
    assert np.abs(resolved - reference).max() / a < 2e-3


def test_plunging_planetesimal_keeps_its_orbit_and_energy_does_not_drift():
    """Rung 6's bar (a within 1.5e-2 of a dt/64 reference, |dE/E| < 1e-6 over 200 yr), and over 3000 yr the secular
    drift (linear fit) is below the old scheme's: measured -9.9e-8 per kyr (nested) vs -2.5e-7 (old) vs -2.7e-6
    (plain, unresolved pericenters)."""
    x, u, m = plunging_system()
    big = np.array([False, True, True])
    reference, _, _ = history(T.plain, 64, 200.0, x, u, m, big)
    resolved, _, dE = history(nested, 1, 200.0, x, u, m, big)
    assert np.abs(resolved - reference).max() / 2.24 < 1.5e-2
    assert np.abs(dE).max() < 1e-6
    _, t_new, dE_new = history(nested, 1, 3000.0, x, u, m, big)
    _, t_old, dE_old = history(T.resolving, 1, 3000.0, x, u, m, big)
    drift_new, drift_old = np.polyfit(t_new, dE_new, 1)[0], np.polyfit(t_old, dE_old, 1)[0]
    assert abs(drift_new) < 0.5 * abs(drift_old)
