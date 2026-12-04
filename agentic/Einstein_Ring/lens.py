"""Singular isothermal ellipsoid (SIE) lens: deflection, ray tracing, lensed images.

Angles in arcsec. Lens parameters (dict):
    theta_E  Einstein radius, intermediate-axis convention (Bolton et al. 2008):
             kappa = theta_E / (2 sqrt(q x'^2 + y'^2 / q))
    q        axis ratio (minor/major), 0 < q <= 1
    phi      position angle of the major axis, radians from +x
    x0, y0   lens centre
    g1, g2   external shear (optional)
Deflection: Kormann, Schneider & Bartelmann (1994); Keeton (2001), core s = 0.
"""
import numpy as np
from scipy.ndimage import map_coordinates


def _rotate(x, y, phi):
    c, s = np.cos(phi), np.sin(phi)
    return c * x + s * y, -s * x + c * y


def kappa(x, y, p):
    xr, yr = _rotate(x - p["x0"], y - p["y0"], p["phi"])
    q = p["q"]
    return p["theta_E"] / (2 * np.sqrt(q * xr**2 + yr**2 / q))


def alpha(x, y, p):
    """Deflection (alpha_x, alpha_y) at image-plane positions (x, y)."""
    xr, yr = _rotate(x - p["x0"], y - p["y0"], p["phi"])
    q = p["q"]
    psi = np.maximum(np.sqrt(q**2 * xr**2 + yr**2), 1e-12)   # alpha = 0 exactly at the centre
    if q > 1 - 1e-6:                               # SIS limit
        ax, ay = p["theta_E"] * xr / psi, p["theta_E"] * yr / psi
    else:
        e = np.sqrt(1 - q**2)
        b = p["theta_E"] / np.sqrt(q)              # Keeton's b: kappa = b / (2 sqrt(x^2 + y^2 / q^2))
        ax = b * q / e * np.arctan(e * xr / psi)
        ay = b * q / e * np.arctanh(e * yr / psi)
    ax, ay = _rotate(ax, ay, -p["phi"])
    g1, g2 = p.get("g1", 0.0), p.get("g2", 0.0)
    dx, dy = x - p["x0"], y - p["y0"]
    return ax + g1 * dx + g2 * dy, ay + g2 * dx - g1 * dy


def grid(n, scale, sub=1):
    """Pixel-centre coordinates of an n x n image with pixel size `scale`, each pixel split
    into sub x sub sub-pixels. Returns (x, y) of shape (n*sub, n*sub); row index = y."""
    m = n * sub
    c = (np.arange(m) - (m - 1) / 2) * scale / sub
    return np.meshgrid(c, c)


def sample(src, src_scale, bx, by):
    """Bilinear interpolation of a source image (2D, or 3D with colour last) at source-plane
    positions (bx, by). Zero outside the source stamp."""
    n = src.shape[0]
    col = bx / src_scale + (n - 1) / 2
    row = by / src_scale + (n - 1) / 2
    if src.ndim == 2:
        return map_coordinates(src, [row, col], order=1, mode="grid-constant", cval=0.0)
    return np.stack([sample(src[..., k], src_scale, bx, by) for k in range(src.shape[-1])], -1)


def lens_image(src, src_scale, n, scale, p, sub=4, src_center=(0.0, 0.0)):
    """Surface brightness of the lensed source on an n x n image of pixel size `scale`,
    averaged over sub x sub sub-pixels. The source stamp is centred at `src_center` in the
    source plane."""
    x, y = grid(n, scale, sub)
    ax, ay = alpha(x, y, p)
    im = sample(src, src_scale, x - ax - src_center[0], y - ay - src_center[1])
    shape = (n, sub, n, sub) + im.shape[2:]
    return im.reshape(shape).mean(axis=(1, 3))


def lens_matrix(src_n, src_scale, n, scale, p, sub=4, src_center=(0.0, 0.0), psf_fwhm=0.0):
    """Sparse A (n*n image pixels x src_n*src_n source pixels): bilinear ray tracing averaged
    over sub x sub sub-pixels (same as lens_image), then a Gaussian PSF of FWHM psf_fwhm
    arcsec. Image and source vectors are row-major (row = y)."""
    import scipy.sparse as sp
    x, y = grid(n, scale, sub)
    ax, ay = alpha(x, y, p)
    col = ((x - ax - src_center[0]) / src_scale + (src_n - 1) / 2).ravel()
    row = ((y - ay - src_center[1]) / src_scale + (src_n - 1) / 2).ravel()
    r_sub, c_sub = np.divmod(np.arange((n * sub) ** 2), n * sub)
    pix = (r_sub // sub) * n + c_sub // sub
    c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
    fc, fr = col - c0, row - r0
    I, J, V = [], [], []
    for dr, dc, w in [(0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc),
                      (1, 0, fr * (1 - fc)), (1, 1, fr * fc)]:
        r, c = r0 + dr, c0 + dc
        ok = (r >= 0) & (r < src_n) & (c >= 0) & (c < src_n)
        I.append(pix[ok]); J.append((r * src_n + c)[ok]); V.append(w[ok] / sub**2)
    L = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))),
                      shape=(n * n, src_n * src_n))
    if psf_fwhm == 0:
        return L
    s = psf_fwhm / 2.3548 / scale                                  # PSF sigma in pixels
    h = int(np.ceil(3 * s))
    d = np.arange(-h, h + 1)
    k = np.exp(-(d[:, None] ** 2 + d[None] ** 2) / (2 * s**2))
    k /= k.sum()
    rr, cc = np.divmod(np.arange(n * n), n)
    I, J, V = [], [], []
    for a, dy in enumerate(d):
        for b, dx in enumerate(d):
            ok = (rr + dy >= 0) & (rr + dy < n) & (cc + dx >= 0) & (cc + dx < n)
            I.append((rr * n + cc)[ok]); J.append(((rr + dy) * n + cc + dx)[ok])
            V.append(np.full(ok.sum(), k[a, b]))
    P = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n * n, n * n))
    return (P @ L).tocsr()


def critical_and_caustic(p, n=600, half=3.0):
    """Critical curves (det A = 0) in the image plane and their caustics in the source plane,
    as lists of (x, y) arrays."""
    import contourpy
    c = np.linspace(-half, half, n)
    x, y = np.meshgrid(c, c)
    h = c[1] - c[0]
    ax, ay = alpha(x, y, p)
    axy, axx = np.gradient(ax, h)
    ayy, ayx = np.gradient(ay, h)
    det = (1 - axx) * (1 - ayy) - axy * ayx
    # drop the spurious loop that finite differences draw around the singular centre
    crit = [seg for seg in contourpy.contour_generator(x, y, det).lines(0)
            if np.hypot(seg[:, 0] - p["x0"], seg[:, 1] - p["y0"]).max() > 10 * h]
    caus = []
    for seg in crit:
        sx, sy = alpha(seg[:, 0], seg[:, 1], p)
        caus.append(np.column_stack([seg[:, 0] - sx, seg[:, 1] - sy]))
    return crit, caus
