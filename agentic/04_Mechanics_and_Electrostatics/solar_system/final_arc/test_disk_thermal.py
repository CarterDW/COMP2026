"""Final arc, step 1: the accretion-heated disk (nbody.disk_thermal)."""
import sys
from pathlib import Path
import numpy as np
import pytest
import nbody.disk_thermal as th
from nbody.units import AU_M, MSUN_KG

sys.path.insert(0, str(Path(__file__).parent.parent / "rung5_planet_formation"))
from initial_disk import planet_forming_disk, ALPHA          # noqa: E402

DISK = planet_forming_disk()
HIST = th.AccretionHistory(DISK)
M_STAR, R_STAR = DISK.M_star, float(HIST.R[-1])        # the Rung 4b star: 0.816 Msun, 0.0029 AU
r = np.geomspace(0.05, 30, 400)


def test_opacity_units():
    """kappa = 1 cm^2/g times Sigma = 1 g/cm^2 (= 10 kg/m^2) is optical depth 1."""
    sigma_1 = 10.0 * AU_M**2 / MSUN_KG
    assert th.CM2_PER_G * sigma_1 == pytest.approx(1.0, rel=1e-14)


def test_no_accretion_gives_the_passive_law_exactly():
    T, _ = th.midplane_temperature(r, M_STAR, 0.0, R_STAR, ALPHA)
    assert np.array_equal(T, th.passive(r))


def test_effective_temperature_slope_is_minus_three_quarters_far_out():
    """T_eff ~ r^(-3/4) (1 - sqrt(R*/r))^(1/4); at 100-200 AU the bracket changes the slope by < 1e-3."""
    Te = th.effective_temperature4(np.array([100.0, 200.0]), M_STAR, 1e-7, R_STAR) ** 0.25
    assert np.log(Te[1] / Te[0]) / np.log(2) == pytest.approx(-0.75, abs=1e-3)


@pytest.mark.parametrize("mdot", [1e-8, 1e-6, 1e-4])
def test_solution_satisfies_the_midplane_law(mdot):
    """Off the thermostat the residual vanishes to bisection precision; on it T = T_DUST and the residual changes
    sign across it (dusty side too hot, dust-free side too cold)."""
    T, Sigma = th.midplane_temperature(r, M_STAR, mdot, R_STAR, ALPHA)
    Te4 = th.effective_temperature4(r, M_STAR, mdot, R_STAR)
    lhs = T**4 - th.passive(r) ** 4
    rhs = 3 / 16 * th.opacity(T) * th.CM2_PER_G * Sigma * Te4
    on = np.isclose(T, th.T_DUST, rtol=1e-12)
    np.testing.assert_allclose(lhs[~on], rhs[~on], rtol=1e-9)
    for k in np.flatnonzero(on):
        dusty = th.surface_density(r[k], T[k], M_STAR, mdot, R_STAR, ALPHA) * th.KAPPA_DUST * th.CM2_PER_G * 3 / 16 * Te4[k]
        assert lhs[k] < dusty and lhs[k] > rhs[k]
    if mdot == 1e-4:
        assert on.any()                               # the infall peak drives the inner disk to the thermostat


def test_steady_sigma_matches_the_rung5_disk_inside_10_au():
    """With the Rung 5 disk's own Mdot and the passive T in nu, the steady Sigma is the similarity solution's inner
    disk: Sigma_LBP / Sigma_steady = exp(-R/R_1 T) (1 + corrections of order R/R_1), < 5% at 10 AU for R_1 = 258 AU."""
    t = 1e6
    rr = np.geomspace(0.1, 10, 50)
    steady = th.surface_density(rr, th.passive(rr), M_STAR, DISK.accretion_rate(t), 0.0, ALPHA)
    np.testing.assert_allclose(steady, DISK.sigma(rr, t), rtol=0.05)


def test_accretion_rate_is_continuous_where_the_pieces_join():
    """The record's last point to the analytic tail, and the tail to the disk: no jump larger than one step's
    exponential decay (dt / tau < 1e-3)."""
    for t in [HIST.t_end]:
        a, b = HIST.rate(t * (1 - 1e-9)), HIST.rate(t * (1 + 1e-9))
        assert b == pytest.approx(a, rel=1e-3)
    late = np.geomspace(3e5, 3e6, 50)
    np.testing.assert_allclose(HIST.rate(late), HIST.disk_rate(late), rtol=1e-6)   # the tail has died away


def test_toomre_cap_binds_only_during_infall():
    """Sigma never exceeds the Q = 1 value; the Rung 5 disk (1 Myr) is stable everywhere, so the cap is inactive."""
    from nbody.units import G, K_OVER_MH
    from nbody.viscous_disk import MU_GAS
    for tk, binds in [(1.5e4, True), (1e6, False)]:
        T, Sigma = th.midplane_temperature(r, HIST.star_mass(tk), HIST.rate(tk), HIST.star_radius(tk), ALPHA)
        omega = np.sqrt(G * HIST.star_mass(tk) / r**3)
        Q = np.sqrt(K_OVER_MH / MU_GAS * T) * omega / (np.pi * G * Sigma)
        assert np.all(Q >= th.Q_MIN * (1 - 1e-12))
        assert np.any(np.isclose(Q, th.Q_MIN, rtol=1e-9)) == binds
