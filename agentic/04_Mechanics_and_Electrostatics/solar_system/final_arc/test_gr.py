"""Final arc, step 6: the Solar System integrator and its GR term (nbody.solar_system)."""
import numpy as np
import pytest
import nbody.solar_system as ss
import nbody.hybrid as hy
from nbody.units import G, C_LIGHT, AU_M, YEAR_S
from nbody.planets import A, PERIOD_DAYS


def mercury_rate(planets, gr, years, dt=0.01, every=10, massless=False):
    """Linear-fit rate of Mercury's longitude of perihelion, arcsec/century."""
    x, u, m = ss.initial_state(planets)
    if massless:
        m = m * 0.0
    Q, v = hy.from_heliocentric(x, u, m, 1.0)
    Qs, vs = ss.integrate(Q, v, m, 1.0, dt, int(round(years / dt)), every, gr)
    uh = vs + (m[None, :, None] * vs).sum(1)[:, None, :]           # heliocentric = barycentric - v_star
    w = np.unwrap(ss.longitude_of_perihelion(Qs[:, 0], uh[:, 0], G * (1 + m[0])))
    return np.polyfit(np.arange(len(w)) * dt * every, w, 1)[0] * ss.ARCSEC_PER_CENTURY


def test_light_speed_and_elements():
    assert C_LIGHT * AU_M / YEAR_S == pytest.approx(299792458.0, rel=1e-15)
    np.testing.assert_array_equal(ss.ELEMENTS[:, 0], A)
    x, u, m = ss.initial_state()
    r, v2 = np.linalg.norm(x, axis=1), np.sum(u**2, axis=1)
    a = 1 / (2 / r - v2 / (G * (1 + m)))                          # vis-viva recovers the table's a
    np.testing.assert_allclose(a, A, rtol=1e-12)


def test_kepler_orbit_alone_does_not_precess():
    """A massless Mercury without GR is a pure Kepler drift: zero precession up to round-off (1e-6 arcsec/cy)."""
    assert abs(mercury_rate([0], 0.0, 1000, massless=True)) < 1e-6


def test_gr_advance_of_an_isolated_mercury_is_the_analytic_value():
    """6 pi G M / (c^2 a (1 - e^2)) per orbit = 42.98 arcsec/century. The potential reproduces it to first order in
    G M / (c^2 a) ~ 3e-8; the fit's error from the GR term's own periodic wobble is < 1e-4 over 1000 yr."""
    a, e = ss.ELEMENTS[0, :2]
    per_orbit = 6 * np.pi * G / (C_LIGHT**2 * a * (1 - e**2))
    expected = per_orbit / (2 * np.pi * np.sqrt(a**3 / G)) * ss.ARCSEC_PER_CENTURY
    assert expected == pytest.approx(42.98, abs=0.005)
    assert mercury_rate([0], ss.gr_coefficient(), 1000, massless=True) == pytest.approx(expected, rel=1e-4)


def test_gr_adds_43_arcsec_per_century_in_the_full_solar_system():
    """With all eight planets, GR's share is still ~42.98: Mercury's elements drift secularly, which changes the GR
    rate by ~0.1% per 1000 yr (measured: 42.94 over 1000 yr), hence 0.3%."""
    newton = mercury_rate(list(range(8)), 0.0, 1000)
    gr = mercury_rate(list(range(8)), ss.gr_coefficient(), 1000)
    assert gr - newton == pytest.approx(42.98, rel=3e-3)


def test_energy_is_conserved_with_and_without_gr():
    """Over 1000 yr (1e5 steps) the Wisdom-Holman energy error stays at the 1e-8 level of the splitting
    (Mercury, dt = P/24). The GR potential is only ~4e-10 of the energy, so this checks the integrator, not the term
    (that is the precession tests' job)."""
    x, u, m = ss.initial_state()
    for gr in [0.0, ss.gr_coefficient()]:
        Q, v = hy.from_heliocentric(x, u, m, 1.0)
        E0 = ss.energy(Q, v, m, 1.0, gr)
        Qs, vs = ss.integrate(Q, v, m, 1.0, 0.01, 100000, 1000, gr)
        dE = np.array([ss.energy(Qs[k], vs[k], m, 1.0, gr) for k in range(len(Qs))]) / E0 - 1
        assert np.abs(dE).max() < 5e-8
