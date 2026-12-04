"""Harder mock: does the learned prior matter when the data are incomplete?

Source off-centre at (0.45", 0.25") (mostly outside the caustic, weakly magnified), an annular
data mask 0.7"-1.9" around the lens (as after lens-light subtraction), noise S/N 10.
Source pixels are split into 'seen' (diag A^T A > 5% of max) and 'unseen' by the masked data.
Compares the exact Gaussian-prior posterior with the diffusion-prior posterior on 6 random
held-out galaxies, and draws a figure for the first one with samples from both.
"""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prior import UNet
from lens import lens_matrix, grid
from sample import Likelihood, posterior_samples

LENS = dict(theta_E=1.2, q=0.8, phi=np.deg2rad(30), x0=0.0, y0=0.0)
CENTER, SIGMA_N, N_IMG, SCALE = (0.45, 0.25), 0.1, 100, 0.05
dev = "cuda"
ck = torch.load("results/prior.pt")
net = UNet().cuda().eval(); net.load_state_dict(ck["ema"]); sd = ck["sigma_data"]
stamps = np.load("data/stamps.npy", mmap_mode="r")
n_train = int(0.9 * len(stamps))

A_full = lens_matrix(64, 0.03, N_IMG, SCALE, LENS, sub=4, src_center=CENTER, psf_fwhm=0.1)
gx, gy = grid(N_IMG, SCALE)
r = np.hypot(gx, gy).ravel()
mask = (r > 0.7) & (r < 1.9)
A = A_full[mask]
dg = np.asarray(A.multiply(A).sum(0)).ravel()
seen = (dg > 0.05 * dg.max()).reshape(64, 64)
print(f"data pixels used: {mask.sum()} of {N_IMG**2}; source pixels seen: {seen.mean():.0%}")

X = torch.tensor(np.asarray(stamps[:n_train]).reshape(n_train, -1), dtype=torch.float64, device=dev)
mu = X.mean(0); c, U = torch.linalg.eigh(torch.cov(X.T)); c = c.clamp(min=1e-8)
Cinv = (U / c) @ U.T
AtA = torch.tensor((A.T @ A).toarray(), dtype=torch.float64, device=dev)
Sig = torch.linalg.inv(Cinv + AtA / SIGMA_N**2)
L = torch.linalg.cholesky(Sig)

picks = np.random.default_rng(7).choice(len(stamps) - n_train, 6, replace=False)
rows = []
for k, idx in enumerate(picks):
    truth = np.asarray(stamps[n_train + idx])
    y_full = A_full @ truth.ravel() + SIGMA_N * np.random.default_rng(100 + k).standard_normal(N_IMG**2)
    y = y_full[mask]
    Aty = torch.tensor(A.T @ y, dtype=torch.float64, device=dev)
    mg_t = Sig @ (Cinv @ mu + Aty / SIGMA_N**2)
    mg = mg_t.cpu().numpy().reshape(64, 64)
    d = np.concatenate([posterior_samples(net, sd, Likelihood(A, y, SIGMA_N), 8, seed=s) for s in range(2)])
    md = d.mean(0)
    b = truth > 0.1
    err = lambda m, sel: np.sqrt(np.mean((m - truth)[b & sel] ** 2))
    rows.append([err(mg, seen), err(md, seen), err(mg, ~seen), err(md, ~seen)])
    print(f"galaxy {idx:4d}: seen  Gauss {rows[-1][0]:.3f}  diffusion {rows[-1][1]:.3f} | "
          f"unseen  Gauss {rows[-1][2]:.3f}  diffusion {rows[-1][3]:.3f}", flush=True)
    if k == 0:
        gs = (mg_t[:, None] + L @ torch.randn(4096, 3, dtype=torch.float64, device=dev)).T
        fig_data = (y_full, truth, mg, gs.cpu().numpy().reshape(3, 64, 64), md, d[:3])

R = np.array(rows).mean(0)
print(f"\nmean over 6 galaxies, rms error of posterior mean on bright pixels:")
print(f"   seen pixels:   Gaussian {R[0]:.3f}   diffusion {R[1]:.3f}   ratio {R[1] / R[0]:.2f}")
print(f"   unseen pixels: Gaussian {R[2]:.3f}   diffusion {R[3]:.3f}   ratio {R[3] / R[2]:.2f}")

y_full, truth, mg, gsamp, md, dsamp = fig_data
st = lambda im: np.arcsinh(np.clip(im, 0, None) / 0.05)
kw = dict(cmap="magma", origin="lower", vmin=0, vmax=np.arcsinh(20))
fig, ax = plt.subplots(3, 5, figsize=(16, 10), facecolor="k")
img = np.where(mask, y_full, np.nan).reshape(N_IMG, N_IMG)
ax[0, 0].imshow(st(img), **kw); ax[0, 0].set_title("observed (masked, S/N 10)", color="w")
ax[0, 1].imshow(st(truth), **kw); ax[0, 1].set_title("true source (hidden)", color="w")
ax[0, 1].contour(seen, levels=[0.5], colors="c", linewidths=0.8)
ax[0, 2].imshow(seen, cmap="gray", origin="lower"); ax[0, 2].set_title("source pixels the data see", color="w")
ax[0, 3].imshow(st(mg), **kw); ax[0, 3].set_title("Gaussian prior: mean", color="w")
ax[0, 4].imshow(st(md), **kw); ax[0, 4].set_title("diffusion prior: mean", color="w")
for j in range(3):
    ax[1, j].imshow(st(gsamp[j]), **kw); ax[1, j].set_title(f"Gaussian-prior sample {j + 1}", color="0.8")
    ax[2, j].imshow(st(dsamp[j]), **kw); ax[2, j].set_title(f"diffusion-prior sample {j + 1}", color="0.8")
    for a in (ax[1, j], ax[2, j]):
        a.contour(seen, levels=[0.5], colors="c", linewidths=0.6)
for a in (ax[1, 3], ax[1, 4], ax[2, 3], ax[2, 4]):
    a.set_visible(False)
fig.text(0.72, 0.30, f"rms error of the posterior mean\n(bright pixels, 6 random galaxies)\n\n"
         f"seen:     Gaussian {R[0]:.3f}  diffusion {R[1]:.3f}\nunseen:  Gaussian {R[2]:.3f}  diffusion {R[3]:.3f}\n\n"
         f"cyan: edge of the region the data see", color="w", fontsize=12, family="monospace")
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout()
plt.savefig("results/step5_hard_mock.png", dpi=90, facecolor="k")
print("wrote results/step5_hard_mock.png")
