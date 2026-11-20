"""Accretion-heated disk temperature (final arc, step 1).

The Rung 5-6 disk uses the passive law T_irr = 280 K (r/AU)^(-1/2). Gas spiralling onto the star also releases
gravitational energy. For a steady viscous disk (Pringle 1981):

    sigma_SB T_eff^4 = (3 G M Mdot / 8 pi r^3) (1 - sqrt(R_star / r))
    T^4 = (3/4)(tau/2) T_eff^4 + T_irr^4,   tau = kappa Sigma / 2          (midplane under an optically thick layer)
    Sigma = Mdot (1 - sqrt(R_star / r)) / (3 pi nu),   nu = alpha c_s(T)^2 / Omega

Choices (stated, with their consequences in final_arc/plots/disk_thermal.png):
  * Sigma is the steady-disk value, solved together with T (nu depends on T through c_s^2, so a hotter disk is less
    dense and less opaque). It applies inside the disk's scale radius R_1 = 258 AU, i.e. everywhere we look.
    With Mdot = the Rung 5 disk's own rate it reproduces that disk's Sigma inside ~10 AU to a few percent.
  * During the infall (Mdot ~ 1e-5 - 1e-4 Msun/yr) the steady Sigma with alpha = 1e-3 would put tens of Msun inside
    10 AU. Sigma is capped at Toomre Q = 1 instead: the disk is then gravito-turbulent and the instability, not
    alpha, carries the mass. The cap is inactive in the late (Rung 5) disk.
  * Opacity: dust, KAPPA_DUST = 3 cm^2/g (Bell & Lin 1994's metal-grain regime near 1000 K), destroyed above
    T_DUST = 1500 K, where KAPPA_GAS = 0.01 cm^2/g. The jump makes 1500 K a thermostat: where the dusty solution
    would be hotter, the midplane sits at 1500 K. The silicate line (1000 K) is below the thermostat, so it moves
    with KAPPA_DUST (shown: 1, 3, 10) but not with the dust-destruction choice.
  * Mdot(t) = the star's accretion history (Rung 4b: simulation + fitted exponential tail, tau = 12 kyr, continued
    analytically past the end of the record) + the Rung 5 viscous disk's accretion_rate, its clock started when the
    sink forms. The sum is continuous; the overlap double-counts at most 6e-9 Msun/yr during the 1e-5 Msun/yr infall.
"""
from pathlib import Path
import numpy as np
from nbody.units import G, SIGMA_SB, K_OVER_MH, AU_M, MSUN_KG
from nbody.viscous_disk import MU_GAS, T_1AU

CM2_PER_G = 0.1 * MSUN_KG / AU_M**2                  # 1 cm^2/g = 0.1 m^2/kg, in AU^2/Msun
KAPPA_DUST, KAPPA_GAS, T_DUST = 3.0, 0.01, 1500.0    # cm^2/g, cm^2/g, K
T_SILICATE, T_SNOW = 1000.0, 170.0
Q_MIN = 1.0                                          # Toomre Q at which the disk self-regulates
STAR = Path(__file__).parent.parent / "rung4b_ignition" / "star_history.npz"


def passive(r):
    return T_1AU / np.sqrt(r)


def effective_temperature4(r, M_star, mdot, R_star):
    """T_eff^4 of a steady viscous disk; zero inside R_star."""
    r = np.asarray(r, float)
    return np.where(r > R_star, 3 * G * M_star * mdot / (8 * np.pi * SIGMA_SB * r**3) * (1 - np.sqrt(R_star / np.maximum(r, R_star))), 0.0)


def opacity(T, kappa_dust=KAPPA_DUST):
    """cm^2/g: dust below T_DUST, gas above."""
    return np.where(T < T_DUST, kappa_dust, KAPPA_GAS)


def surface_density(r, T, M_star, mdot, R_star, alpha):
    """Steady viscous disk, Sigma = Mdot (1 - sqrt(R_star/r)) / (3 pi alpha c_s^2 / Omega), capped at the Toomre
    Q = Q_MIN value c_s Omega / (pi G Q_MIN): a denser disk is gravitationally unstable and the instability carries
    the excess inward (gravito-turbulence; Gammie 2001)."""
    omega = np.sqrt(G * M_star / r**3)
    cs2 = K_OVER_MH / MU_GAS * T
    steady = mdot * (1 - np.sqrt(R_star / np.maximum(r, R_star))) / (3 * np.pi * alpha * cs2 / omega)
    return np.minimum(steady, np.sqrt(cs2) * omega / (np.pi * G * Q_MIN))


def midplane_temperature(r, M_star, mdot, R_star, alpha, kappa_dust=KAPPA_DUST):
    """Solve T^4 - T_irr^4 - (3/16) kappa(T) Sigma(T) T_eff^4 = 0 for T by bisection (60 halvings: machine
    precision). The residual rises with T except at the dust-destruction jump, where it jumps up; a root there is the
    thermostat, T = T_DUST. Returns (T, Sigma)."""
    r = np.asarray(r, float)
    Te4 = effective_temperature4(r, M_star, mdot, R_star)
    Ti = passive(r)

    def residual(T):
        Sigma = surface_density(r, T, M_star, mdot, R_star, alpha)
        return T**4 - Ti**4 - 3 / 16 * opacity(T, kappa_dust) * CM2_PER_G * Sigma * Te4

    lo, hi = Ti.copy(), np.full_like(r, 1e5)
    assert np.all(residual(hi) > 0), "upper bracket too low"
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        up = residual(mid) > 0
        hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)
    T = np.where(Te4 > 0, hi, Ti)                     # no accretion: the passive law exactly
    return T, surface_density(r, T, M_star, mdot, R_star, alpha)


class AccretionHistory:
    """Mdot(t) and R_star(t), t in years since the start of the collapse (Rung 4b's clock)."""

    def __init__(self, disk):
        s = np.load(STAR)
        self.t, self.mdot, self.R = s["t"], s["mdot"], s["R"]
        self.disk = disk
        self.t_form = self.t[0]
        live = np.flatnonzero(self.mdot > 0)
        k1, k2 = live[-2], live[-1]                     # the exponential tail's last two points
        self.t_end, self.mdot_end = self.t[k2], self.mdot[k2]
        self.tau = (self.t[k2] - self.t[k1]) / np.log(self.mdot[k1] / self.mdot[k2])

    def star_rate(self, t):
        t = np.asarray(t, float)
        inside = np.interp(t, self.t, self.mdot)
        tail = self.mdot_end * np.exp(-(t - self.t_end) / self.tau)
        return np.where(t <= self.t_end, inside, tail) * (t >= self.t_form)

    def disk_rate(self, t):
        return self.disk.accretion_rate(np.maximum(np.asarray(t, float) - self.t_form, 0.0)) * (np.asarray(t) >= self.t_form)

    def rate(self, t):
        return self.star_rate(t) + self.disk_rate(t)

    def star_radius(self, t):
        return np.interp(t, self.t, self.R)

    def star_mass(self, t):
        return np.interp(t, self.t, np.load(STAR)["M"])


def line_radius(r, T, T_line):
    """Outermost radius where T falls through T_line (r ascending); nan if T < T_line everywhere."""
    above = T >= T_line
    if not above.any():
        return np.nan
    k = np.flatnonzero(above)[-1]
    if k == len(r) - 1:
        return r[-1]
    return np.interp(T_line, [T[k + 1], T[k]], [r[k + 1], r[k]])        # log-linear enough on a fine grid
