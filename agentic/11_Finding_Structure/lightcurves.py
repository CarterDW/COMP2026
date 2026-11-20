"""Synthetic light curves with OGLE-like sampling, and Fourier fits.

Magnitudes: brighter is smaller. A Fourier light curve is

    m(t) = m0 + sum_k A_k cos(2 pi k phi + phi_k),    phi = ((t - t0) / P) mod 1.

Cepheids and RRab stars brighten fast and fade slowly. The series -sum sin(k x)/k
is a sawtooth that drops fast (brightens) and rises slowly (fades), and
-sin(x) = cos(x + pi/2), so those templates use phi_k = +pi/2 with damped A_k.
"""

import numpy as np

T0 = 2452000.0          # HJD at the start of the synthetic survey
YEARS = 8               # OGLE-III ran 2001-2009
P_NIGHT = 0.25          # chance a given night has an I-band point
SEASON = 270            # nights per year the field is observable

KINDS = {
    #            period (d)  A1 (mag)  harmonic ratio r   harmonics
    "cepheid":  dict(P=5.37,  A1=0.30, r=0.50, n=6),
    "rrab":     dict(P=0.573, A1=0.28, r=0.60, n=8),
    "rrc":      dict(P=0.318, A1=0.22, r=0.12, n=3),
    "sinusoid": dict(P=1.913, A1=0.20, r=0.00, n=1),
}


def cadence(rng):
    """Observation times (HJD), about one point per clear night, with seasonal gaps.

    Points cluster near local midnight with +-2.5 h of scatter. That spread is
    what keeps the 1-day alias from being exact.
    """
    nights = np.concatenate([y * 365.25 + np.arange(SEASON) for y in range(YEARS)])
    nights = nights[rng.random(nights.size) < P_NIGHT]
    return np.sort(T0 + nights + rng.normal(0, 2.5 / 24, nights.size))


def template(kind):
    """(P, amps, phases) for a Fourier kind. A_k = A1 r^(k-1) / k, phi_k = pi/2."""
    p = KINDS[kind]
    k = np.arange(1, p["n"] + 1)
    amps = p["A1"] * p["r"] ** (k - 1) / k
    phases = np.full(p["n"], np.pi / 2)
    if p["n"] == 1:
        phases[:] = 0.0
    return p["P"], amps, phases


def fourier(phi, m0, amps, phases):
    k = np.arange(1, len(amps) + 1)[:, None]
    return m0 + np.sum(amps[:, None] * np.cos(2 * np.pi * k * phi + phases[:, None]), axis=0)


def eclipsing(phi, m0=17.0, d1=0.60, d2=0.25, w=0.035):
    """Detached binary: Gaussian dips of depth d1 at phase 0 and d2 at phase 0.5."""
    def dip(c):
        x = (phi - c + 0.5) % 1 - 0.5
        return np.exp(-0.5 * (x / w) ** 2)
    return m0 + d1 * dip(0.0) + d2 * dip(0.5)


P_ECL = 2.734


def make(kind, rng, sigma=0.02, m0=17.0, P_scale=1.0, phase0=0.0):
    """One synthetic star: dict with t, mag, err, the true period and the noiseless model.

    P_scale multiplies the template period and phase0 shifts the phase, so a
    population of stars of one kind need not share a period or an epoch.
    """
    t = cadence(rng)
    err = np.full(t.size, sigma)
    if kind == "eclipsing":
        P = P_ECL * P_scale
        truth = eclipsing(((t - T0) / P + phase0) % 1, m0)
        amps = phases = None
    elif kind == "noise":
        P, truth, amps, phases = np.nan, np.full(t.size, m0), None, None
    else:
        P, amps, phases = template(kind)
        P = P * P_scale
        truth = fourier(((t - T0) / P + phase0) % 1, m0, amps, phases)
    mag = truth + rng.normal(0, sigma, t.size)
    return dict(kind=kind, t=t, mag=mag, err=err, P=P, truth=truth,
                m0=m0, amps=amps, phases=phases)


def fourier_fit(t, mag, err, P, n):
    """Weighted least-squares Fourier fit of order n at period P.

    Returns m0, amps, phases, their 1-sigma errors (amplitudes and phases by
    linear propagation from the (a_k, b_k) covariance), and chi^2 / dof.
    Model: m0 + sum a_k cos(2 pi k phi) + b_k sin(2 pi k phi),
    so A_k = hypot(a_k, b_k), phi_k = atan2(-b_k, a_k).
    """
    phi = (t - T0) / P % 1
    k = np.arange(1, n + 1)
    X = np.column_stack([np.ones_like(phi)]
                        + [f(2 * np.pi * kk * phi) for kk in k for f in (np.cos, np.sin)])
    w = 1 / err
    coef, *_ = np.linalg.lstsq(X * w[:, None], mag * w, rcond=None)
    cov = np.linalg.inv((X * w[:, None] ** 2).T @ X)
    a, b = coef[1::2], coef[2::2]
    amps, phases = np.hypot(a, b), np.arctan2(-b, a)

    # Jacobians of A = hypot(a, b) and phi = atan2(-b, a) with respect to (a, b).
    va, vb = np.diag(cov)[1::2], np.diag(cov)[2::2]
    cab = np.array([cov[1 + 2 * i, 2 + 2 * i] for i in range(n)])
    dA = np.sqrt((a**2 * va + b**2 * vb + 2 * a * b * cab)) / amps
    dphi = np.sqrt((b**2 * va + a**2 * vb - 2 * a * b * cab)) / amps**2

    chi2 = np.sum(((mag - X @ coef) * w) ** 2) / (t.size - X.shape[1])
    return dict(m0=coef[0], amps=amps, phases=phases, dA=dA, dphi=dphi, chi2=chi2)
