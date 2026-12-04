"""Does the learned prior beat the best Gaussian prior? Error of the posterior mean vs noise.

For 6 random held-out galaxies and three noise levels, compare the exact Gaussian-prior
posterior mean (prior = mean and covariance of the COSMOS training stamps) with the
diffusion-prior posterior mean (16 samples). Error = rms over bright pixels (truth > 0.1).
"""
import numpy as np
import torch
from prior import UNet
from lens import lens_matrix
from sample import Likelihood, posterior_samples

LENS = dict(theta_E=1.2, q=0.8, phi=np.deg2rad(30), x0=0.0, y0=0.0)
CENTER, N_IMG, SCALE = (0.06, 0.03), 100, 0.05
dev = "cuda"
ck = torch.load("results/prior.pt")
net = UNet().cuda().eval(); net.load_state_dict(ck["ema"]); sd = ck["sigma_data"]
stamps = np.load("data/stamps.npy", mmap_mode="r")
n_train = int(0.9 * len(stamps))
A = lens_matrix(64, 0.03, N_IMG, SCALE, LENS, sub=4, src_center=CENTER, psf_fwhm=0.1)

X = torch.tensor(np.asarray(stamps[:n_train]).reshape(n_train, -1), dtype=torch.float64, device=dev)
mu = X.mean(0); c, U = torch.linalg.eigh(torch.cov(X.T)); c = c.clamp(min=1e-8)
Cinv = (U / c) @ U.T
AtA = torch.tensor((A.T @ A).toarray(), dtype=torch.float64, device=dev)

picks = np.random.default_rng(7).choice(len(stamps) - n_train, 6, replace=False)
print("sigma_n   peak S/N   Gaussian-prior error   diffusion-prior error   ratio")
for sn in (0.03, 0.1, 0.3):
    Sig = torch.linalg.inv(Cinv + AtA / sn**2)
    eg, ed = [], []
    for k, idx in enumerate(picks):
        truth = np.asarray(stamps[n_train + idx])
        y = A @ truth.ravel() + sn * np.random.default_rng(100 + k).standard_normal(N_IMG**2)
        Aty = torch.tensor(A.T @ y, dtype=torch.float64, device=dev)
        mg = (Sig @ (Cinv @ mu + Aty / sn**2)).cpu().numpy().reshape(64, 64)
        d = np.concatenate([posterior_samples(net, sd, Likelihood(A, y, sn), 8, seed=s) for s in range(2)])
        b = truth > 0.1
        eg.append(np.sqrt(np.mean((mg - truth)[b] ** 2)))
        ed.append(np.sqrt(np.mean((d.mean(0) - truth)[b] ** 2)))
    print(f"{sn:7.2f}   {1 / sn:8.0f}   {np.mean(eg):20.3f}   {np.mean(ed):21.3f}   {np.mean(ed) / np.mean(eg):5.2f}",
          flush=True)
