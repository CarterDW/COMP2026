"""Steps 2 + 4 check: is the posterior sampler itself calibrated?

Replace the neural prior with a Gaussian prior N(mu, C) (mean and covariance of the COSMOS
training stamps). Then the posterior is exact linear algebra:

    Sigma_post = (C^-1 + A^T A / sigma_n^2)^-1,   mean = Sigma_post (C^-1 mu + A^T y / sigma_n^2)

and the exact denoiser for x = s + sigma n is D(x; sigma) = mu + C (C + sigma^2 I)^-1 (x - mu).
Run the same sampler with that denoiser on the same mock ring and compare mean and std with
the exact answer. Then: does the diffusion prior's coverage change with 4x more sampler steps?

Usage: python step2_gauss_check.py [held-out index]
"""
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prior import UNet
from lens import lens_matrix
from sample import Likelihood, posterior_samples

IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 2541
LENS = dict(theta_E=1.2, q=0.8, phi=np.deg2rad(30), x0=0.0, y0=0.0)
CENTER, SIGMA_N, N_IMG, SCALE = (0.06, 0.03), 0.03, 100, 0.05      # same mock as step4_mock.py
dev = "cuda"

stamps = np.load("data/stamps.npy", mmap_mode="r")
n_train = int(0.9 * len(stamps))
truth = np.asarray(stamps[n_train + IDX])
A = lens_matrix(64, 0.03, N_IMG, SCALE, LENS, sub=4, src_center=CENTER, psf_fwhm=0.1)
y = A @ truth.ravel() + SIGMA_N * np.random.default_rng(1).standard_normal(N_IMG**2)
lik = Likelihood(A, y, SIGMA_N)

# Gaussian prior from the training stamps
X = torch.tensor(np.asarray(stamps[:n_train]).reshape(n_train, -1), dtype=torch.float64, device=dev)
mu = X.mean(0)
C = torch.cov(X.T)
c, U = torch.linalg.eigh(C)
c = c.clamp(min=1e-8)
print(f"prior covariance eigenvalues: {c.min():.2e} .. {c.max():.2e}")
mu32, U32, c32 = mu.float(), U.float(), c.float()


def gauss_denoiser(x, sig):
    z = (x.flatten(1) - mu32) @ U32
    z = z * (c32 / (c32 + sig[0] ** 2))
    return (mu32 + z @ U32.T).view_as(x)


# exact posterior
Cinv = (U / c) @ U.T
AtA = torch.tensor((A.T @ A).toarray(), dtype=torch.float64, device=dev)
Aty = torch.tensor(A.T @ y, dtype=torch.float64, device=dev)
Sig = torch.linalg.inv(Cinv + AtA / SIGMA_N**2)
m_exact = (Sig @ (Cinv @ mu + Aty / SIGMA_N**2)).cpu().numpy().reshape(64, 64)
s_exact = Sig.diagonal().sqrt().cpu().numpy().reshape(64, 64)

# the sampler with the exact Gaussian denoiser
samp = np.concatenate([posterior_samples(None, None, lik, 128, seed=s, denoiser=gauss_denoiser)
                       for s in range(4)])
m_s, s_s = samp.mean(0), samp.std(0)
dz = (m_s - m_exact) / s_exact
ratio = s_s / s_exact
print(f"\nA. sampler vs exact, Gaussian prior, {len(samp)} samples:")
print(f"   mean offset / exact std: rms {np.sqrt(np.mean(dz**2)):.3f}, max {np.abs(dz).max():.3f} "
      f"(sampling noise alone: rms {1 / np.sqrt(len(samp)):.3f})")
print(f"   std ratio sampler/exact: median {np.median(ratio):.3f}, 5-95% {np.percentile(ratio, 5):.3f}"
      f"-{np.percentile(ratio, 95):.3f} (sampling noise ~ +-{1 / np.sqrt(2 * len(samp)):.3f})")
zt = np.abs(truth - m_exact) / s_exact
print(f"\nB. exact Gaussian posterior vs the real (non-Gaussian) hidden galaxy:")
print(f"   truth within 1 / 2 std: {np.mean(zt < 1):.2f} / {np.mean(zt < 2):.2f}; "
      f"rms error, bright pixels: {np.sqrt(np.mean((m_exact - truth)[truth > 0.1] ** 2)):.3f}")

# diffusion prior: 800 vs 3200 sampler steps
ck = torch.load("results/prior.pt")
net = UNet().cuda().eval(); net.load_state_dict(ck["ema"]); sd = ck["sigma_data"]
print("\nC. diffusion prior, coverage vs number of sampler steps (16 samples):")
for steps in (800, 3200):
    d = np.concatenate([posterior_samples(net, sd, lik, 8, seed=s, steps=steps) for s in range(2)])
    z = np.abs(truth - d.mean(0)) / d.std(0)
    print(f"   {steps} steps: truth within 1 / 2 std {np.mean(z < 1):.2f} / {np.mean(z < 2):.2f}; "
          f"median posterior std {np.median(d.std(0)):.4f}; "
          f"rms error bright {np.sqrt(np.mean((d.mean(0) - truth)[truth > 0.1] ** 2)):.3f}")

fig, ax = plt.subplots(1, 5, figsize=(19, 4))
v = dict(origin="lower", cmap="magma")
ax[0].imshow(m_exact, **v); ax[0].set_title("exact posterior mean (Gaussian prior)")
ax[1].imshow(m_s, **v); ax[1].set_title(f"sampler mean ({len(samp)} samples)")
ax[2].imshow(s_exact, **v); ax[2].set_title("exact posterior std")
ax[3].imshow(s_s, **v); ax[3].set_title("sampler std")
ax[4].hist(ratio.ravel(), 60); ax[4].axvline(1, color="k")
ax[4].set_title("std ratio sampler / exact, per pixel")
for a in ax[:4]:
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout()
plt.savefig(f"results/step2_gauss_check_{IDX}.png", dpi=100)
print(f"wrote results/step2_gauss_check_{IDX}.png")
