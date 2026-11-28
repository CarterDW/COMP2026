"""Step 7 checks that make a shared reference run valid (bitwise determinism, exact chunking) and the shift correct."""
import numpy as np
import nbody.solar_system as ss
import lyapunov as ly


def test_runs_are_bitwise_deterministic():
    """Shadows are compared with one shared reference run, so identical inputs must give identical bits."""
    gr = ss.gr_coefficient()
    Q1, v1, m = ly.initial(0.0)
    Q2, v2, _ = ly.initial(0.0)
    ss.integrate(Q1, v1, m, 1.0, 0.01, 20000, 20000, gr)
    ss.integrate(Q2, v2, m, 1.0, 0.01, 20000, 20000, gr)
    assert np.array_equal(Q1, Q2) and np.array_equal(v1, v2)


def test_chunked_integration_equals_one_call():
    """Checkpointed runs advance in chunks; a run resumed from a checkpoint must match an uninterrupted one exactly."""
    gr = ss.gr_coefficient()
    Qa, va, m = ly.initial(1e-10)
    Qb, vb, _ = ly.initial(1e-10)
    ss.integrate(Qa, va, m, 1.0, 0.01, 30000, 30000, gr)
    for _ in range(3):
        ss.integrate(Qb, vb, m, 1.0, 0.01, 10000, 10000, gr)
    assert np.array_equal(Qa, Qb) and np.array_equal(va, vb)


def test_shift_moves_only_earth_x_by_delta():
    """The shadow differs from the reference by delta in Earth's heliocentric x and nowhere else."""
    Q0, v0, _ = ly.initial(0.0)
    Q1, v1, _ = ly.initial(1e-8)
    dQ = Q1 - Q0
    assert abs(dQ[ly.EARTH, 0] - 1e-8) < 4e-16           # x + delta rounds at machine precision of an O(1 AU) number
    dQ[ly.EARTH, 0] = 0.0
    assert np.all(dQ == 0) and np.array_equal(v0, v1)


def test_run_names_parse():
    assert ly.parse("ref") == (0.0, 0.01)
    assert ly.parse("d1e-14") == (1e-14, 0.01)
    assert ly.parse("d1e-10_half") == (1e-10, 0.005)
