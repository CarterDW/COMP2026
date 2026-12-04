"""Step 4 (cut down): un-lens a mock Einstein ring made from a held-out COSMOS galaxy.

Mock: held-out stamp -> SIE (theta_E 1.2", q 0.8, PA 30 deg) -> 0.05" pixels, PSF FWHM 0.1"
-> Gaussian noise sigma_n. Then 16 posterior samples with the diffusion prior.
Checks: each sample re-lensed fits the data (chi^2/N ~ 1); truth within the posterior spread.

Usage: python step4_mock.py [held-out index]
"""
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prior import UNet
from lens import lens_matrix, critical_and_caustic
from sample import Likelihood, posterior_samples

IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 0
LENS = dict(theta_E=1.2, q=0.8, phi=np.deg2rad(30), x0=0.0, y0=0.0)
CENTER, SIGMA_N, N_IMG, SCALE = (0.06, 0.03), 0.03, 100, 0.05

ck = torch.load("results/prior.pt")
net = UNet().cuda().eval(); net.load_state_dict(ck["ema"]); sd = ck["sigma_data"]
stamps = np.load("data/stamps.npy", mmap_mode="r")
truth = np.asarray(stamps[int(0.9 * len(stamps)) + IDX])

A = lens_matrix(64, 0.03, N_IMG, SCALE, LENS, sub=4, src_center=CENTER, psf_fwhm=0.1)
rng = np.random.default_rng(1)
y = A @ truth.ravel() + SIGMA_N * rng.standard_normal(N_IMG**2)

lik = Likelihood(A, y, SIGMA_N)
samples = np.concatenate([posterior_samples(net, sd, lik, 8, seed=s) for s in range(2)])
mean, std = samples.mean(0), samples.std(0)

chi2 = [np.sum((y - A @ s.ravel()) ** 2) / SIGMA_N**2 / N_IMG**2 for s in samples]
chi2_truth = np.sum((y - A @ truth.ravel()) ** 2) / SIGMA_N**2 / N_IMG**2
z = np.abs(truth - mean) / np.maximum(std, 1e-6)
bright = truth > 0.1
print(f"re-lensed chi2/N per sample: {np.min(chi2):.3f} .. {np.max(chi2):.3f} "
      f"(the true source gives {chi2_truth:.3f}; expect 1 +- {np.sqrt(2 / N_IMG**2):.3f})")
print(f"truth within 1 / 2 posterior std: {np.mean(z < 1):.2f} / {np.mean(z < 2):.2f} of all pixels, "
      f"{np.mean(z[bright] < 1):.2f} / {np.mean(z[bright] < 2):.2f} of bright ones (Gaussian: 0.68 / 0.95)")
print(f"rms error of posterior mean, bright pixels: {np.sqrt(np.mean((mean - truth)[bright] ** 2)):.3f} "
      f"(peak = 1)")

st = lambda im: np.arcsinh(np.clip(im, 0, None) / 0.05)
crit, caus = critical_and_caustic(LENS)
fig, axes = plt.subplots(3, 6, figsize=(18, 9.6), facecolor="k")
ext_s = [-0.96 + CENTER[0], 0.96 + CENTER[0], -0.96 + CENTER[1], 0.96 + CENTER[1]]
ext_i = [-2.5, 2.5, -2.5, 2.5]
kw = dict(cmap="magma", origin="lower", vmin=0, vmax=np.arcsinh(20))
panels = [(y.reshape(N_IMG, N_IMG), ext_i, "observed ring (mock HST)"),
          (truth, ext_s, "true source (hidden)"), (mean, ext_s, "posterior mean"),
          (std, ext_s, "posterior std")]
for ax, (im, ext, t) in zip(axes[0], panels):
    ax.imshow(st(im), extent=ext, **kw); ax.set_title(t, color="w")
for c in crit:
    axes[0, 0].plot(c[:, 0], c[:, 1], "--", color="c", lw=0.5, alpha=0.5)
for c in caus:
    axes[0, 1].plot(c[:, 0], c[:, 1], color="c", lw=0.7)
relensed = (A @ samples[0].ravel()).reshape(N_IMG, N_IMG)
axes[0, 4].imshow(st(relensed), extent=ext_i, **kw); axes[0, 4].set_title("sample 1, re-lensed", color="w")
axes[0, 5].imshow((y.reshape(N_IMG, N_IMG) - relensed) / SIGMA_N, extent=ext_i, cmap="RdBu_r",
                  vmin=-4, vmax=4, origin="lower")
axes[0, 5].set_title(f"residual / noise (χ²/N = {chi2[0]:.2f})", color="w")
for k, ax in enumerate(axes[1:].flat):
    ax.imshow(st(samples[k]), extent=ext_s, **kw)
    ax.set_title(f"posterior sample {k + 1}", color="0.8", fontsize=9)
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])
fig.text(0.5, 0.005, f"SIE θ_E = 1.2″, q = 0.8; PSF FWHM 0.1″; 0.05″ pixels; "
         f"noise σ = {SIGMA_N} (source peak = 1). Source panels 1.92″ across, asinh stretch.",
         color="0.8", ha="center")
plt.tight_layout(rect=(0, 0.02, 1, 1))
plt.savefig(f"results/step4_mock_{IDX}.png", dpi=100, facecolor="k")
np.save(f"results/step4_samples_{IDX}.npy", samples)
print(f"wrote results/step4_mock_{IDX}.png")
