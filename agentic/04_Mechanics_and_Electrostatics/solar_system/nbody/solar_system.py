"""The real Solar System: J2000 initial conditions and a Wisdom-Holman integrator with an optional GR term
(final arc step 6, Rung 7a).

Elements: Standish, "Keplerian Elements for Approximate Positions of the Major Planets" (JPL), Table 1 (valid
1800-2050), J2000 mean ecliptic and equinox; the Earth row is the Earth-Moon barycenter. The semi-major axes are
those of nbody/planets.py.

Integrator: democratic heliocentric Wisdom-Holman, the splitting of nbody/hybrid.py without close encounters:
kick(dt/2) jump(dt/2) Kepler-drift(dt) jump(dt/2) kick(dt/2), the kick holding the planet-planet forces.

GR: the leading post-Newtonian perihelion advance from the potential (Nobili & Roxburgh 1986)
    Phi_GR(r) = -3 (G M_star)^2 / (c^2 r^2)  per unit mass,  a = -6 (G M_star)^2 r_vec / (c^2 r^4),
which depends on heliocentric position only, so it goes into the kick and keeps the map symplectic. Over an orbit
it advances the pericenter by 6 pi G M / (c^2 a (1 - e^2)), the GR value; it does not reproduce GR's other
(non-secular) effects on the orbit, which do not matter here.
"""
import numpy as np
from numba import njit
from nbody.units import G, C_LIGHT
from nbody.kepler import kepler_drift
from nbody.planets import NAMES, MASS

#                a (AU)       e           I (deg)       L (deg)        varpi (deg)    Omega (deg)
ELEMENTS = np.array([
    [0.38709927, 0.20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593],
    [0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255],
    [1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0],
    [1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891],
    [5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909],
    [9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448],
    [19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503],
    [30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574]])
ARCSEC_PER_CENTURY = np.degrees(1) * 3600 * 100      # rad/yr -> arcsec/century


def elements_to_state(a, e, inc, L, varpi, Omega, mu):
    """Heliocentric position and velocity from J2000 mean elements (angles in degrees)."""
    inc, L, varpi, Omega = np.radians([inc, L, varpi, Omega])
    M = (L - varpi + np.pi) % (2 * np.pi) - np.pi
    E = M
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    assert abs(E - e * np.sin(E) - M) < 1e-14
    x_orb = a * np.array([np.cos(E) - e, np.sqrt(1 - e**2) * np.sin(E), 0.0])
    n = np.sqrt(mu / a**3)
    u_orb = a * n / (1 - e * np.cos(E)) * np.array([-np.sin(E), np.sqrt(1 - e**2) * np.cos(E), 0.0])
    w = varpi - Omega
    cO, sO, cw, sw, ci, si = np.cos(Omega), np.sin(Omega), np.cos(w), np.sin(w), np.cos(inc), np.sin(inc)
    rot = np.array([[cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
                    [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
                    [sw * si, cw * si, ci]])
    return rot @ x_orb, rot @ u_orb


def initial_state(planets=range(8), M_star=1.0):
    """Heliocentric x, u and masses of the chosen planets at J2000."""
    idx = list(planets)
    m = MASS[idx]
    xu = [elements_to_state(*ELEMENTS[k], G * (M_star + MASS[k])) for k in idx]
    return np.array([p[0] for p in xu]), np.array([p[1] for p in xu]), m


def longitude_of_perihelion(x, u, mu):
    """varpi = Omega + omega (rad) of heliocentric states x, u of shape (..., 3)."""
    h = np.cross(x, u)
    e_vec = np.cross(u, h) / mu - x / np.linalg.norm(x, axis=-1, keepdims=True)
    node = np.stack([-h[..., 1], h[..., 0], np.zeros(h.shape[:-1])], axis=-1)     # z-hat x h
    Omega = np.arctan2(node[..., 1], node[..., 0])
    cos_w = np.sum(node * e_vec, -1) / (np.linalg.norm(node, axis=-1) * np.linalg.norm(e_vec, axis=-1))
    omega = np.arccos(np.clip(cos_w, -1, 1))
    omega = np.where(e_vec[..., 2] < 0, 2 * np.pi - omega, omega)
    return Omega + omega


@njit
def _kick(Q, v, m, dt, gr):
    n = len(m)
    for i in range(n):
        for j in range(i + 1, n):
            d = Q[j] - Q[i]
            r2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2
            f = G / (r2 * np.sqrt(r2))
            v[i] += dt * f * m[j] * d
            v[j] -= dt * f * m[i] * d
        if gr > 0.0:                                      # gr = 6 (G M_star)^2 / c^2
            r2 = Q[i, 0] ** 2 + Q[i, 1] ** 2 + Q[i, 2] ** 2
            v[i] -= dt * gr / (r2 * r2) * Q[i]


@njit
def integrate(Q, v, m, M_star, dt, n_steps, every, gr):
    """n_steps Wisdom-Holman steps in democratic heliocentric coordinates (Q, barycentric v); returns snapshots of
    (Q, v) every `every` steps, the first being the initial state. gr = 6 (G M_star)^2 / c^2, or 0 for Newton."""
    mu = G * M_star
    n_out = n_steps // every + 1
    Qs, vs = np.empty((n_out, len(m), 3)), np.empty((n_out, len(m), 3))
    Qs[0], vs[0] = Q, v
    for s in range(1, n_steps + 1):
        _kick(Q, v, m, 0.5 * dt, gr)
        p = np.zeros(3)
        for i in range(len(m)):
            p += m[i] * v[i]
        for i in range(len(m)):
            Q[i] += 0.5 * dt * p / M_star
            Q[i], v[i] = kepler_drift(Q[i], v[i], mu, dt)
        p[:] = 0.0                                        # the drift changes the momenta: the second jump uses p after it
        for i in range(len(m)):
            p += m[i] * v[i]
        for i in range(len(m)):
            Q[i] += 0.5 * dt * p / M_star
        _kick(Q, v, m, 0.5 * dt, gr)
        if s % every == 0:
            Qs[s // every], vs[s // every] = Q, v
    return Qs, vs


def gr_coefficient(M_star=1.0):
    return 6 * (G * M_star) ** 2 / C_LIGHT**2


def energy(Q, v, m, M_star, gr):
    """Barycentric energy in DH variables (the Hamiltonian the map conserves), with the GR potential
    -gr / (2 r^2) per unit mass (Phi_GR = -3 (G M)^2 / (c^2 r^2) = -(gr / 2) / r^2)."""
    p = (m[:, None] * v).sum(0)
    r = np.linalg.norm(Q, axis=1)
    E = 0.5 * np.sum(m * np.sum(v**2, 1)) + 0.5 * p @ p / M_star - np.sum(G * M_star * m / r)
    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            E -= G * m[i] * m[j] / np.linalg.norm(Q[i] - Q[j])
    return E - np.sum(m * 0.5 * gr / r**2)
