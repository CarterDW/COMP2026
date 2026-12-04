"""Step 0 checks for lens.py. Prints one line per check with the measured value and PASS/FAIL."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens import alpha, kappa, lens_image, grid


def report(name, value, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value}")
    return ok


def gaussian_source(n, scale, sigma, x0=0.0, y0=0.0):
    x, y = grid(n, scale)
    return np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2))


oks = []
rng = np.random.default_rng(0)
x, y = rng.uniform(-2, 2, (2, 2000))

# 1. SIE -> SIS as q -> 1 (general formula, not the SIS branch)
sis = dict(theta_E=1.2, q=1.0, phi=0.0, x0=0.0, y0=0.0)
sie = dict(sis, q=1 - 1e-4, phi=0.7)
d = np.hypot(*np.subtract(alpha(x, y, sie), alpha(x, y, sis))).max()
oks.append(report("q->1 limit, max |alpha_SIE - alpha_SIS| (arcsec), q = 1 - 1e-4", f"{d:.2e}", d < 2e-4))

# 2. div alpha = 2 kappa and curl alpha = 0 (Poisson equation for the lens potential)
p = dict(theta_E=1.2, q=0.7, phi=0.4, x0=0.1, y0=-0.05, g1=0.03, g2=-0.02)
h = 1e-5
axp, ayp = alpha(x + h, y, p); axm, aym = alpha(x - h, y, p)
bxp, byp = alpha(x, y + h, p); bxm, bym = alpha(x, y - h, p)
div = (axp - axm) / (2 * h) + (byp - bym) / (2 * h)
curl = (ayp - aym) / (2 * h) - (bxp - bxm) / (2 * h)
rel = np.abs(div / (2 * kappa(x, y, p)) - 1).max()
oks.append(report("div alpha = 2 kappa, max relative error (q = 0.7, with shear)", f"{rel:.2e}", rel < 1e-5))
oks.append(report("curl alpha = 0, max |curl|", f"{np.abs(curl).max():.2e}", np.abs(curl).max() < 1e-5))

# 3. No lens: the image is the source, pixel for pixel (checks the row = y, col = x convention)
src = rng.random((64, 64))
im = lens_image(src, 0.03, 64, 0.03, dict(sis, theta_E=0.0), sub=1)
oks.append(report("theta_E = 0 gives back the source, max |diff|", f"{np.abs(im - src).max():.1e}",
                  np.abs(im - src).max() < 1e-12))

# 4. Ring radius: a small source on the axis of an SIS lands on |theta| = theta_E
s_scale, i_scale, n_img = 0.002, 0.005, 720
src = gaussian_source(64, s_scale, 0.015)
im = lens_image(src, s_scale, n_img, i_scale, sis, sub=2)
gx, gy = grid(n_img, i_scale)
r = np.hypot(gx, gy)
r_mean = (r * im).sum() / im.sum()
oks.append(report("ring radius, brightness-weighted <|theta|> (theta_E = 1.2)", f"{r_mean:.5f}",
                  abs(r_mean - 1.2) < 1e-3))

# 5. Magnification of an SIS: mu_total = 2 theta_E / beta for beta < theta_E
beta = 0.3                                     # source at the origin, lens moved to x = -beta
src = gaussian_source(64, s_scale, 0.015)
im = lens_image(src, s_scale, n_img, i_scale, dict(sis, x0=-beta), sub=2)
mu = im.sum() * i_scale**2 / (src.sum() * s_scale**2)
oks.append(report(f"SIS magnification at beta = {beta}: measured / (2 theta_E / beta = {2 * 1.2 / beta:.0f})",
                  f"{mu:.3f} / 8 = {mu / 8:.4f}", abs(mu / 8 - 1) < 5e-3))

# 6. Surface brightness is conserved: the brighter image is magnified 1 + theta_E / beta = 5x in
#    area, yet its peak equals the source's peak (1). Odd grids put the source centre and the image
#    position (x = 1.2, y = 0) exactly on pixel centres, so no sampling loss enters.
src = gaussian_source(65, s_scale, 0.015)
im = lens_image(src, s_scale, 721, i_scale, dict(sis, x0=-beta), sub=1)
oks.append(report("lensed peak / source peak (analytic 1)", f"{im.max():.8f}", abs(im.max() - 1) < 1e-6))

# 7. SIE critical curve: gamma = kappa for an isothermal lens, so det A = 1 - 2 kappa and the
#    critical curve is the kappa = 1/2 ellipse, q x'^2 + y'^2 / q = theta_E^2 (major axis along PA).
from lens import critical_and_caustic
p = dict(theta_E=1.2, q=0.7, phi=0.4, x0=0.0, y0=0.0)
crit, caus = critical_and_caustic(p, n=800, half=2.5)
c = np.vstack(crit)
xr = np.cos(p["phi"]) * c[:, 0] + np.sin(p["phi"]) * c[:, 1]
yr = -np.sin(p["phi"]) * c[:, 0] + np.cos(p["phi"]) * c[:, 1]
r_ell = np.sqrt(p["q"] * xr**2 + yr**2 / p["q"])
err = np.abs(r_ell / p["theta_E"] - 1).max()
oks.append(report("SIE critical curve = kappa 1/2 ellipse, max relative deviation (grid 0.006\")",
                  f"{err:.1e}", err < 5e-3))

print(f"\n{sum(oks)}/{len(oks)} checks pass")
