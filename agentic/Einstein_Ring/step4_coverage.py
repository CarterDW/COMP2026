"""Coverage on RANDOM held-out galaxies (1130 and 2541 were hand-picked as the most structured).

Same mock as step4_mock.py for each galaxy: SIE ring, PSF, pixels, noise; 16 posterior samples.
Coverage = fraction of (bright) pixels whose truth lies within 1 / 2 posterior std.
Usage: python step4_coverage.py [n_galaxies]
"""
import sys
import numpy as np
import torch
from prior import UNet
from lens import lens_matrix
from sample import Likelihood, posterior_samples

N_GAL = int(sys.argv[1]) if len(sys.argv) > 1 else 20
PRIOR_TRUTH = "--prior-truth" in sys.argv   # truths drawn from the diffusion prior itself:
                                            # the prior is then right by construction
LENS = dict(theta_E=1.2, q=0.8, phi=np.deg2rad(30), x0=0.0, y0=0.0)
CENTER, SIGMA_N, N_IMG, SCALE = (0.06, 0.03), 0.03, 100, 0.05

ck = torch.load("results/prior.pt")
net = UNet().cuda().eval(); net.load_state_dict(ck["ema"]); sd = ck["sigma_data"]
stamps = np.load("data/stamps.npy", mmap_mode="r")
n_train = int(0.9 * len(stamps))
A = lens_matrix(64, 0.03, N_IMG, SCALE, LENS, sub=4, src_center=CENTER, psf_fwhm=0.1)
picks = np.random.default_rng(7).choice(len(stamps) - n_train, N_GAL, replace=False)
if PRIOR_TRUTH:
    from prior import sample_prior
    fakes = sample_prior(net, N_GAL, steps=40, sd=sd, seed=99)[:, 0].cpu().numpy()

z_all, z_bright, chi2 = [], [], []
for k, idx in enumerate(picks):
    truth = fakes[k] if PRIOR_TRUTH else np.asarray(stamps[n_train + idx])
    y = A @ truth.ravel() + SIGMA_N * np.random.default_rng(100 + k).standard_normal(N_IMG**2)
    lik = Likelihood(A, y, SIGMA_N)
    d = np.concatenate([posterior_samples(net, sd, lik, 8, seed=s) for s in range(2)])
    z = np.abs(truth - d.mean(0)) / d.std(0)
    z_all.append(z.ravel()); z_bright.append(z[truth > 0.1])
    chi2.append(np.mean([np.sum((y - A @ s.ravel()) ** 2) for s in d]) / SIGMA_N**2 / N_IMG**2)
    print(f"galaxy {idx:4d}: within 1/2 std {np.mean(z < 1):.2f}/{np.mean(z < 2):.2f}, "
          f"chi2/N {chi2[-1]:.3f}", flush=True)

za, zb = np.concatenate(z_all), np.concatenate(z_bright)
# 16 samples: the std estimate itself scatters, so a perfect posterior gives slightly less than
# 0.68 / 0.95; the Student-t(15) values are the honest target.
print(f"\n{N_GAL} random held-out galaxies: truth within 1 / 2 std "
      f"all pixels {np.mean(za < 1):.2f} / {np.mean(za < 2):.2f}, "
      f"bright pixels {np.mean(zb < 1):.2f} / {np.mean(zb < 2):.2f}")
print("target for a perfect posterior with 16 samples (Student-t, 15 dof): 0.67 / 0.93")
print(f"chi2/N: median {np.median(chi2):.3f}, range {min(chi2):.3f}-{max(chi2):.3f}")
