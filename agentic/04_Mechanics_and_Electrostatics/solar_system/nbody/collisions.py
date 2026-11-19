"""Collision outcomes for gravity-dominated bodies: Leinhardt & Stewart (2012, ApJ 745, 79; "LS12"), the model
Chambers (2013, Icarus 224, 43) put into an N-body code. Equation numbers below are LS12's.

Given target mass M_t >= projectile mass M_p, impact speed v and impact parameter b = sin(theta):
  1. v below the escape speed of target + interacting projectile mass (eq 53)          -> perfect merger
  2. otherwise the largest remnant follows the universal law (eq 5) or, beyond Q_R = 1.8 Q'*_RD,
     the super-catastrophic law (eq 44), with the catastrophic-disruption threshold Q'*_RD from
     eqs 28 (equal masses, head-on), 23 (mass ratio) and 15 (impact angle)
  3. regimes: v > v_supercat (eq 44 onset)                -> super-catastrophic disruption
              v > v_erosion (largest remnant < target)    -> erosion
              grazing (b > b_crit, eq 6), below erosion   -> hit-and-run (target intact)
              otherwise                                   -> partial accretion
Our choices where LS12 is not explicit: alpha (eq 11) is clamped to 1 for l >= 2r; the projectile's fate in
hit-and-run comes from the reverse impact (target's interacting mass onto the projectile) with the head-on threshold
(eq 52), and its remnant is min(M_p, largest remnant of that impact).

Constants for planet-size, strengthless bodies (LS12 Sec. III): c* = 1.9, mu-bar = 0.36, eta = -1.5. Radii use our
bodies' bulk density (3 g/cm^3, as in Rungs 5-6); R_C1 uses LS12's reference density rho1 = 1 g/cm^3.
In the gravity regime Q*_RD ~ R_C1^2 ~ v_esc^2, so every boundary in units of v_esc is independent of body size.
"""
import numpy as np
from nbody.units import G, AU_M, MSUN_KG

RHO1 = 1000 * AU_M**3 / MSUN_KG          # LS12 reference density, kg/m^3 -> Msun/AU^3
RHO_BULK = 3000 * AU_M**3 / MSUN_KG      # our bodies' density
C_STAR, MU_BAR, ETA = 1.9, 0.36, -1.5
MERGE, PARTIAL, HIT_AND_RUN, EROSION, SUPERCAT = range(5)
NAMES = ["perfect merger", "partial accretion", "hit-and-run", "erosion", "super-catastrophic"]


def radius(m, rho=RHO_BULK):
    return (3 * m / (4 * np.pi * rho)) ** (1 / 3)


def interacting_fraction(r_self, l):
    """Fraction of a sphere of radius r_self inside a slab of depth l from its leading edge (eq 11), at most 1."""
    l = np.minimum(l, 2 * r_self)
    return (3 * r_self * l**2 - l**3) / (4 * r_self**3)


def q_star_equal(M_tot):
    """Q*_RD for equal masses, head-on (eq 28)."""
    return C_STAR * 0.8 * np.pi * RHO1 * G * radius(M_tot, RHO1) ** 2


def mass_ratio_factor(gamma):
    """Q*_RD(gamma) / Q*_RD(gamma = 1) (eq 23)."""
    return (0.25 * (gamma + 1) ** 2 / gamma) ** (2 / (3 * MU_BAR) - 1)


def largest_remnant(Q_R, Q_star, M_tot):
    """Universal law (eq 5) below Q_R = 1.8 Q*, super-catastrophic power law (eq 44) above; continuous at 1.8."""
    x = Q_R / Q_star
    return M_tot * np.where(x < 1.8, 1 - 0.5 * x, 0.1 / 1.8**ETA * np.maximum(x, 1.8) ** ETA)


def escape_speed(M_t, M_p):
    """Mutual surface escape speed sqrt(2 G M_tot / (R_t + R_p)), the unit for impact speeds."""
    return np.sqrt(2 * G * (M_t + M_p) / (radius(M_t) + radius(M_p)))


def outcome(M_t, M_p, v, b):
    """Regime and remnant masses for target M_t >= projectile M_p (arrays broadcast).

    Returns dict: regime, M_lr (largest remnant), M_proj (projectile remnant in hit-and-run, else 0),
    debris = M_tot - M_lr - M_proj, and the thresholds v_merge, v_erosion, v_supercat, b_crit.
    """
    M_t, M_p, v, b = np.broadcast_arrays(*(np.asarray(z, float) for z in (M_t, M_p, v, b)))
    assert np.all(M_t >= M_p), "target must be the heavier body"
    M_tot, gamma = M_t + M_p, M_p / M_t
    mu = M_t * M_p / M_tot
    R, r = radius(M_t), radius(M_p)
    l = (R + r) * (1 - b)
    alpha = interacting_fraction(r, l)
    mu_alpha = alpha * M_p * M_t / (alpha * M_p + M_t)                               # eq 12
    Q_star = (mu / mu_alpha) ** (2 - 1.5 * MU_BAR) * q_star_equal(M_tot) * mass_ratio_factor(gamma)   # eqs 15, 23
    v_star = np.sqrt(2 * Q_star * M_tot / mu)                                        # eq 16
    M_prime = M_t + alpha * M_p
    v_merge = np.sqrt(2 * G * M_prime / radius(M_prime))                             # eq 53
    v_erosion = np.sqrt(2 * gamma / (gamma + 1)) * v_star                            # M_lr = M_t in eq 5
    v_supercat = np.sqrt(1.8) * v_star                                               # M_lr = 0.1 M_tot
    b_crit = R / (R + r)                                                             # eq 6
    Q_R = 0.5 * mu * v**2 / M_tot                                                    # eq 1
    M_lr = largest_remnant(Q_R, Q_star, M_tot)

    # Hit-and-run: the target's interacting mass hits the projectile (reverse impact, eqs 48-52, head-on).
    M_int = interacting_fraction(R, l) * M_t
    M_tot_r = M_int + M_p
    Q_star_r = q_star_equal(M_tot_r) * mass_ratio_factor(M_int / M_p)
    Q_R_r = 0.5 * (M_int * M_p / M_tot_r) * v**2 / M_tot_r
    M_proj_hr = np.minimum(M_p, largest_remnant(Q_R_r, Q_star_r, M_tot_r))

    grazing = b > b_crit
    regime = np.select([v < v_merge, v >= v_supercat, v >= v_erosion, grazing],
                       [MERGE, SUPERCAT, EROSION, HIT_AND_RUN], PARTIAL)
    M_lr = np.where(regime == MERGE, M_tot, np.where(regime == HIT_AND_RUN, M_t, M_lr))
    M_proj = np.where(regime == HIT_AND_RUN, M_proj_hr, 0.0)
    return dict(regime=regime, M_lr=M_lr, M_proj=M_proj, debris=M_tot - M_lr - M_proj, v_merge=v_merge,
                v_erosion=v_erosion, v_supercat=v_supercat, b_crit=b_crit, alpha=alpha, Q_star=Q_star)


def impact_speed_from_energy_loss(m1, m2, dE):
    """Impact speed of a perfect merger at contact, from the orbital energy it removed.

    Merging at the center of mass removes the relative kinetic energy and adds back the pair's potential:
    dE = (1/2) mu v^2 - G m1 m2 / (R1 + R2), up to terms of order (R1 + R2) / r_star ~ 1e-5. Radii use RHO_BULK, as in
    the runs (volumes add on merging, so this holds after earlier mergers too).
    """
    mu = m1 * m2 / (m1 + m2)
    return np.sqrt(2 * (dE + G * m1 * m2 / (radius(m1) + radius(m2))) / mu)
