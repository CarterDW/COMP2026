"""Final arc, step 4: the Leinhardt & Stewart (2012) collision model against the paper's own numbers and limits."""
from pathlib import Path
import numpy as np
import pytest
import nbody.collisions as col
from nbody.units import M_EARTH

ROOT = Path(__file__).parent.parent


def test_interacting_fraction_matches_ls12_table1():
    # LS12 Table 1 (equal densities, so r/R = gamma^(1/3)): gamma = 1, b = 0.35 -> 0.72; gamma = 0.25, b = 0.35 -> 0.93;
    # gamma = 1, b = 0.70 -> 0.22. Table values have two digits.
    for gamma, b, expected in [(1, 0.35, 0.72), (0.25, 0.35, 0.93), (1, 0.70, 0.22)]:
        R, r = 1.0, gamma ** (1 / 3)
        R, r = max(R, r), min(R, r)
        assert col.interacting_fraction(r, (R + r) * (1 - b)) == pytest.approx(expected, abs=0.006)


def test_half_overlap_at_b_crit_and_full_overlap_head_on():
    R, r = 1.0, 0.5
    b_crit = R / (R + r)
    assert col.interacting_fraction(r, (R + r) * (1 - b_crit)) == pytest.approx(0.5, rel=1e-12)
    assert col.interacting_fraction(r, (R + r)) == 1.0


def test_qg_from_cstar_reproduces_ls12():
    # eq 29, q_g = (1/8)(32 pi c*/5)^(3 mu-bar/2): LS12 quote 0.85-1.0 for c* = 1.9, mu-bar = 0.36
    q_g = 0.125 * (32 * np.pi * 1.9 / 5) ** (1.5 * 0.36)
    assert q_g == pytest.approx(0.894, abs=0.001)


def test_universal_law_continuity_and_half_mass_at_threshold():
    M = 1.0
    assert col.largest_remnant(1.8, 1.0, M) == pytest.approx(0.1, rel=1e-12)
    assert col.largest_remnant(1.8 * (1 - 1e-12), 1.0, M) == pytest.approx(0.1, rel=1e-9)
    assert col.largest_remnant(1.0, 1.0, M) == pytest.approx(0.5, rel=1e-12)        # Q_R = Q*: half the mass


def test_regimes_and_mass_conservation():
    M_t, M_p = 0.5 * M_EARTH, 0.1 * M_EARTH
    v_esc = col.escape_speed(M_t, M_p)
    v = np.linspace(0.5, 8, 300) * v_esc
    for b in [0.0, 0.3, 0.6, 0.9]:
        out = col.outcome(M_t, M_p, v, b)
        np.testing.assert_allclose(out["M_lr"] + out["M_proj"] + out["debris"], M_t + M_p, rtol=1e-12)
        assert np.all(out["debris"] >= -1e-12 * (M_t + M_p))
        assert np.all(out["regime"][v < 0.99 * v_esc] == col.MERGE)                    # slow contact merges
        assert np.all(np.diff(out["regime"]) >= 0)                                   # outcomes worsen with speed
        assert np.all(np.diff(out["M_lr"]) <= 1e-12 * M_t)                           # largest remnant never grows
        partial = out["regime"] == col.PARTIAL
        assert np.all((out["M_lr"][partial] >= M_t) & (out["M_lr"][partial] <= M_t + M_p))
        eroded = out["regime"] == col.EROSION
        assert np.all(out["M_lr"][eroded] < M_t * (1 + 1e-12))
        hr = out["regime"] == col.HIT_AND_RUN
        assert b > out["b_crit"].max() or not hr.any()                               # hit-and-run only when grazing


def test_boundaries_in_units_of_v_esc_do_not_depend_on_size():
    # gravity regime: Q* ~ R^2 ~ v_esc^2, so the same mass ratio at any size gives the same map
    for gamma in [1.0, 0.1, 0.01]:
        ratios = []
        for M_t in [0.01 * M_EARTH, 0.1 * M_EARTH, 1.0 * M_EARTH]:
            out = col.outcome(M_t, gamma * M_t, 1.0, 0.5)
            v_esc = col.escape_speed(M_t, gamma * M_t)
            ratios.append([out["v_merge"] / v_esc, out["v_erosion"] / v_esc, out["v_supercat"] / v_esc])
        ratios = np.array(ratios)
        np.testing.assert_allclose(ratios, np.tile(ratios[0], (3, 1)), rtol=1e-10)


def test_rung6_impact_speeds_are_at_least_escape_speed():
    # Reconstructed from each perfect merger's logged energy loss; bodies fall in from afar, so v >= v_esc (to the
    # few-percent level: the merger is detected a little inside contact, where the potential is deeper)
    for path in sorted((ROOT / "rung6_terrestrial" / "data").glob("terrestrial_seed*.npz")):
        d = np.load(path)
        giant = d["m"].shape[1] - 1
        log = d["log"][d["log"][:, 1] != giant]
        v = col.impact_speed_from_energy_loss(log[:, 3], log[:, 4], log[:, 5])
        v_esc = col.escape_speed(np.maximum(log[:, 3], log[:, 4]), np.minimum(log[:, 3], log[:, 4]))
        assert np.all(v / v_esc > 0.97), f"{path.stem}: min v/v_esc = {np.min(v / v_esc):.3f}"
