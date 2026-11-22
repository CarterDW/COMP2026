"""Artificial redshifting of DR16 galaxy cutouts (final arc, step 3).

A galaxy at its own redshift z0 is moved to z > z0 (flat LCDM with the week-6 cosmology,
Om = 0.31; distance ratios do not depend on h):
  - shrink by s = D_A(z0) / D_A(z) about the centre, integrating each new pixel over the
    1/s x 1/s old pixels it covers (box prefilter, then bilinear sampling);
  - dim the surface brightness by ((1 + z0) / (1 + z))^4, so the flux scales as
    s^2 ((1 + z0)/(1 + z))^4 = (D_L(z0) / D_L(z))^2;
  - convolve with the PSF the shrunk image lacks: a Moffat (beta 3.5, the step-3 DR16 fit)
    with FWHM^2 = FWHM_PSF^2 - (s FWHM_PSF)^2, FWHM_PSF = 3.5 px (the median DR16 star);
  - restore the sky noise: the shrunk residual noise plus a real sky frame scaled so the
    total rms matches the sky frame's, at the original sky level;
  - then the usual stretch + JPEG (step3.finish).
No K-correction: band shifting changes colors, not sizes; a color-blind (grayscale)
training controls for it.
"""
import numpy as np
from scipy import integrate, ndimage, optimize, signal

import sims
import step3 as s3

OM = 0.31                                   # week-6 cosmology (06_Statistics_and_Monte_Carlo)
FWHM_PSF, BETA_PSF = 3.5, 3.5               # px; step3_calibration (DR16 stars)


def comoving(z):
    """Comoving distance in units of c/H0, flat LCDM."""
    return integrate.quad(lambda x: 1 / np.sqrt(OM * (1 + x) ** 3 + 1 - OM), 0, z)[0]


def d_a(z):
    return comoving(z) / (1 + z)


def d_l(z):
    return comoving(z) * (1 + z)


def z_for_dm(z0, dm):
    """The z at which a galaxy from z0 is dm magnitudes fainter (no K-correction)."""
    target = d_l(z0) * 10 ** (dm / 5)
    return optimize.brentq(lambda z: d_l(z) - target, z0, 20.0)


def moffat_kernel(fwhm, beta=BETA_PSF, half=20):
    k = sims.moffat(fwhm, beta, half, half, 1.0, n=2 * half + 1)
    return k / k.sum()


def shrink(obj, s):
    """Shrink about the frame centre keeping surface brightness (each new pixel is the
    mean of the 1/s x 1/s old pixels it covers), so the total flux scales as s^2."""
    box = max(1, int(round(1 / s)))
    sm = ndimage.uniform_filter(obj, size=(box, box, 1), mode="constant")
    c = (sims.N - 1) / 2
    y, x = np.mgrid[:sims.N, :sims.N]
    coords = [c + (y - c) / s, c + (x - c) / s]
    out = np.stack([ndimage.map_coordinates(sm[..., ch], coords, order=1, mode="constant")
                    for ch in range(obj.shape[-1])], -1)
    return out                         # surface brightness kept, so the sum scales as s^2


def bank_kernels(fwhm, half=20):
    """(3, 2 half + 1, 2 half + 1) extra-PSF kernels in (i, r, g) from the full model's PSF
    bank (the simulated stars' own PSF) at the nearest bank FWHM (bank grid 2-10 px)."""
    import forward as fw
    bank = fw.bank_for(fw.FULL)
    k = int(np.argmin(np.abs(bank["fwhm"] - fwhm)))
    c = sims.N // 2
    st = bank["psf"][k, 4][:, c - half:c + half + 1, c - half:c + half + 1].astype(float)
    return st / st.sum(axis=(1, 2), keepdims=True)


def redshift(v, z0, z, sky, noise=True, extra="moffat"):
    """uint8 cutout v at z0 -> linear image at z (sky level of v), and the factors used.
    noise=False skips the sky-noise restoration (for the bookkeeping check). extra: the
    missing-PSF kernel, "moffat" (beta 3.5) or "bank" (the simulation's own PSF, fix (b);
    below the bank's smallest FWHM, 2 px, the Moffat is used)."""
    u = s3.linear(v)
    mu = s3.sky_level(u)
    s = d_a(z0) / d_a(z)
    dim = ((1 + z0) / (1 + z)) ** 4
    out = shrink(u - mu, s) * dim
    fe = FWHM_PSF * np.sqrt(max(1 - s**2, 0.0))
    if fe > 0.3:
        ks = bank_kernels(fe) if extra == "bank" and fe >= 2.0 else [moffat_kernel(fe)] * 3
        out = np.stack([signal.fftconvolve(out[..., ch], ks[ch], mode="same") for ch in range(3)], -1)
    if noise:
        ub = s3.linear(sky)
        nb = ub - s3.sky_level(ub)
        res_rms = out[s3.R > 50].std()
        frac = np.sqrt(max(1 - (res_rms / nb[s3.R > 50].std()) ** 2, 0.0))
        out = out + frac * nb
    return out + mu, {"s": s, "dim": dim, "flux_factor": s**2 * dim}


def half_light_radius(u, rmax=40):
    """Radius (px) holding half the sky-subtracted channel-mean flux within rmax of the
    light-weighted centre."""
    g = u.mean(-1) - np.median(u.mean(-1)[s3.R > 50])
    w = np.clip(g, 0, None) * (s3.R < 15)
    yy, xx = np.mgrid[:sims.N, :sims.N]
    cy, cx = (w * yy).sum() / w.sum(), (w * xx).sum() / w.sum()
    r = np.hypot(yy - cy, xx - cx)
    order = np.argsort(r[r < rmax])
    cum = np.cumsum(g[r < rmax][order])
    return r[r < rmax][order][np.searchsorted(cum, cum[-1] / 2)], cum[-1]


PSF_HLR = half_light_radius(np.repeat(sims.moffat(FWHM_PSF, BETA_PSF, 59.5, 59.5, 1.0)[..., None], 3, -1))[0]


def intrinsic_ratio(r_obs0, s):
    """Intrinsic half-light radius after the shrink, over the PSF FWHM (radii in quadrature)."""
    return np.sqrt(max(r_obs0**2 - PSF_HLR**2, 0.0)) * s / FWHM_PSF
