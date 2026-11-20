"""Final arc, step 4b: collision outcomes inside the hybrid integrator (hybrid.step_fragmenting).

Staged two-body collisions near 1 AU, aimed so that the impact speed and impact parameter at contact are chosen:
the regime must be the one nbody.collisions predicts, mass/momentum/center of mass must survive the collision to
round-off, the energy budget must close, and a slow merger must be bit-for-bit the perfect-merger step.
"""
import numpy as np
import pytest
import nbody.collisions as col
import nbody.hybrid as hy
from nbody.units import G, M_EARTH

M_STAR, MU = 1.0, G * 1.0
DT = 0.0432                          # the Rung 6 step
M_FRAG = 0.012 * M_EARTH             # Rung 6's planetesimal mass
N_SPARE = 200


def staged(gamma, v_over_esc, b, M_t=0.5 * M_EARTH, d0_radii=10.0):
    """Target at 1 AU on a circular orbit and a projectile aimed at it. Returns the state arrays and v_imp."""
    M_p = gamma * M_t
    R_t, R_p = col.radius(M_t), col.radius(M_p)
    s = R_t + R_p
    v_imp = v_over_esc * col.escape_speed(M_t, M_p)
    d0 = d0_radii * s
    v0 = np.sqrt(v_imp**2 - 2 * G * (M_t + M_p) * (1 / s - 1 / d0))          # energy conservation, two-body
    y0 = b * s * v_imp / v0                                                     # angular momentum conservation
    rel_x, rel_v = np.array([-np.sqrt(d0**2 - y0**2), y0, 0.0]), np.array([v0, 0.0, 0.0])
    vc = np.sqrt(MU)
    xh = np.array([[1.0, 0, 0], [1.0, 0, 0]])
    uh = np.array([[0, vc, 0], [0, vc, 0]])
    xh[1] += rel_x                     # the relative motion is along x and y, perpendicular to the orbit's velocity
    uh[1] += rel_v                     # only in y; fine for a collision that completes in a small fraction of a step
    n = 2 + N_SPARE
    x_all, u_all = np.zeros((n, 3)), np.zeros((n, 3))
    x_all[:2], u_all[:2] = xh, uh
    m = np.zeros(n)
    m[:2] = [M_t, M_p]
    R = np.zeros(n)
    R[:2] = [R_t, R_p]
    alive = np.zeros(n, bool)
    alive[:2] = True
    big = np.zeros(n, bool)
    big[:2] = True
    comp = np.zeros((n, 4))
    comp[:, 0] = m
    Q, v = hy.from_heliocentric(x_all, u_all, m, M_STAR)
    rc = hy.critical_radii(Q, v, m, alive, MU, DT)
    return dict(Q=Q, v=v, m=m, R=R, alive=alive, big=big, comp=comp, rc=rc), v_imp


def run(state, n_steps, fragmenting):
    s = {k: np.array(val) for k, val in state.items()}
    log = np.zeros((50, hy.LOG_COLS_FRAG if fragmenting else 6))
    n_log = 0
    E0 = hy.total_energy(s["Q"], s["v"], s["m"], s["alive"], s["big"], MU, M_STAR)
    acc = hy.far_accelerations(s["Q"], s["m"], s["alive"], s["big"], s["rc"])
    for k in range(n_steps):
        before = n_log
        args = (s["Q"], s["v"], s["m"], s["R"], s["alive"], s["big"], s["comp"], s["rc"], MU, M_STAR, DT, log, n_log,
                k * DT, acc)
        n_log = hy.step_fragmenting(*args, M_FRAG) if fragmenting else hy.step_resolving_pericenters(*args)
        if n_log > before:
            s["rc"][:] = hy.critical_radii(s["Q"], s["v"], s["m"], s["alive"], MU, DT)
            acc[:] = hy.far_accelerations(s["Q"], s["m"], s["alive"], s["big"], s["rc"])
    E = hy.total_energy(s["Q"], s["v"], s["m"], s["alive"], s["big"], MU, M_STAR)
    s["budget"] = (E + log[:n_log, 5].sum()) / E0 - 1
    return s, log[:n_log]


@pytest.mark.parametrize("gamma, v_over_esc, b", [(1.0, 4.0, 0.1), (0.3, 3.0, 0.3), (0.3, 1.6, 0.85),
                                                  (0.05, 5.0, 0.0), (1.0, 1.8, 0.2)])
def test_collide_conserves_mass_momentum_and_center_of_mass(gamma, v_over_esc, b):
    st, _ = staged(gamma, v_over_esc, b, d0_radii=0.999)            # already touching: call _collide directly
    Q, v, m = st["Q"], st["v"], st["m"]
    M0, P0, X0 = m.sum(), (m[:, None] * v).sum(0), (m[:, None] * Q).sum(0)
    log = np.zeros((2, hy.LOG_COLS_FRAG))
    hy._collide(0, 1, Q, v, m, st["R"], st["alive"], st["big"], st["comp"], st["rc"], MU, M_STAR, log, 0, 0.0, M_FRAG)
    live = st["alive"]
    assert m[live].sum() == pytest.approx(M0, rel=1e-14)
    np.testing.assert_allclose((m[live, None] * v[live]).sum(0), P0, rtol=1e-12, atol=1e-12 * np.abs(P0).max())
    np.testing.assert_allclose((m[live, None] * Q[live]).sum(0), X0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(st["comp"][live].sum(), M0, rtol=1e-12)          # composition follows the mass
    assert int(log[0, 8]) == (live.sum() - (2 if st["alive"][1] else 1))       # logged fragment count


def test_slow_head_on_merges_exactly_like_the_perfect_merger_step():
    st, _ = staged(0.3, 1.0, 0.0)
    old, log_old = run(st, 20, fragmenting=False)
    new, log_new = run(st, 20, fragmenting=True)
    assert len(log_new) == 1 and log_new[0, 6] == col.MERGE
    for key in ["Q", "v", "m", "R", "alive"]:
        assert np.array_equal(old[key], new[key]), key
    assert np.array_equal(log_old[:, :6], log_new[:, :6])


@pytest.mark.parametrize("gamma, v_over_esc, b, expected", [(1.0, 4.0, 0.1, col.SUPERCAT), (0.3, 2.6, 0.2, col.EROSION),
                                                            (0.3, 1.6, 0.85, col.HIT_AND_RUN),
                                                            (0.3, 1.5, 0.2, col.PARTIAL)])
def test_staged_collisions_land_in_the_predicted_regime_and_budget_closes(gamma, v_over_esc, b, expected):
    st, v_imp = staged(gamma, v_over_esc, b)
    pred = col.outcome(st["m"][0], st["m"][1], v_imp, b)
    assert pred["regime"] == expected                                    # the aim is right
    out, log = run(st, 200, fragmenting=True)
    assert log[0, 6] == expected
    # The outcome is the model's at the speed and angle measured at contact, which are within a few percent of the
    # aim: contact is detected at the end of a Runge-Kutta substep, slightly inside R_t + R_p.
    actual = col.outcome(st["m"][0], st["m"][1], log[0, 11], log[0, 12])
    M_lr_actual = actual["M_lr"]
    assert actual["regime"] == log[0, 6]
    assert log[0, 11] == pytest.approx(v_imp, rel=0.05)
    assert log[0, 12] == pytest.approx(b, abs=0.05)
    # The budget closes at the integrator's own level: no worse than the same pair flying past without touching
    # (b = 1.02), which leaves a few 1e-6 from the encounter alone. Fragmenting collisions measured 1e-8 to 7e-8.
    flyby, flyby_log = run(staged(gamma, v_over_esc, 1.02)[0], 200, fragmenting=True)
    assert len(flyby_log) == 0
    assert abs(out["budget"]) < max(abs(flyby["budget"]), 1e-7)
    n_f = int(log[0, 8])
    frags = np.arange(int(log[0, 7]), int(log[0, 7]) + n_f) if n_f else np.array([], int)
    assert np.all(out["m"][frags] > 0) and not np.any(out["big"][frags])         # fragments are planetesimals
    if expected == col.HIT_AND_RUN:
        assert out["alive"][0] and out["alive"][1]                       # both bodies survive
        assert out["m"][0] == st["m"][0]                                 # the target is untouched
        d = np.linalg.norm(out["Q"][1] - out["Q"][0])
        assert d > 100 * (st["R"][0] + st["R"][1])                       # and they have separated
    else:
        assert log[0, 9] == pytest.approx(M_lr_actual, rel=1e-12) or n_f == 0
        if n_f:
            d = np.linalg.norm(out["Q"][frags] - out["Q"][0], axis=1)
            assert np.all(d > 50 * st["R"][0])                           # fragments escape the remnant


def test_running_out_of_slots_raises():
    st, _ = staged(1.0, 4.0, 0.1)
    for k in ["Q", "v", "m", "R", "alive", "big", "comp", "rc"]:
        st[k] = st[k][:4]                                                # only two spare slots
    log = np.zeros((2, hy.LOG_COLS_FRAG))
    st2, _ = staged(1.0, 4.0, 0.1, d0_radii=0.999)
    for k in ["Q", "v", "m", "R", "alive", "big", "comp", "rc"]:
        st2[k] = np.array(st2[k][:4])
    with pytest.raises(RuntimeError):
        hy._collide(0, 1, st2["Q"], st2["v"], st2["m"], st2["R"], st2["alive"], st2["big"], st2["comp"], st2["rc"],
                    MU, M_STAR, log, 0, 0.0, M_FRAG)
