"""Posterior sampling of a lensed source with the score-based prior (Adam et al. 2022).

Data: y = A s + n, n ~ N(0, sigma_n^2 I). Reverse-time VE SDE with the posterior score

    score(s_t) = prior score (D(s_t; sigma) - s_t) / sigma^2
               + A^T (sigma_n^2 I + sigma^2 A A^T)^-1 (y - A s_t)     [convolved likelihood]

The second term equals (sigma_n^2 I + sigma^2 A^T A)^-1 A^T (y - A s_t) (push-through identity),
evaluated exactly with one eigendecomposition A^T A = V diag(lam) V^T.
"""
import numpy as np
import torch
from prior import denoise


class Likelihood:
    def __init__(self, A, y, sigma_n, device="cuda"):
        AtA = torch.tensor((A.T @ A).toarray(), dtype=torch.float64, device=device)
        lam, V = torch.linalg.eigh(AtA)
        self.lam, self.V = lam.clamp(min=0).float(), V.float()
        self.AtA = AtA.float()
        self.Aty = torch.tensor(A.T @ y, dtype=torch.float32, device=device)
        self.sn2 = sigma_n**2

    def score(self, s, sigma):
        """Convolved-likelihood score for a batch of flattened sources s (B, N)."""
        r = self.Aty[None] - s @ self.AtA                  # A^T (y - A s), batched
        w = 1 / (self.sn2 + sigma**2 * self.lam)
        return ((r @ self.V) * w) @ self.V.T


@torch.no_grad()
def posterior_samples(net, sd, lik, n, steps=800, smax=20.0, smin=0.003, seed=0, device="cuda",
                      keep=(), denoiser=None):
    """n posterior samples (n, 64, 64). `keep`: step indices whose denoised estimate D(s_t)
    (with the noisy state s_t and sigma) is also returned, for movies. `denoiser(x, sigma)` replaces the network if given
    (the exact Gaussian-prior check)."""
    if denoiser is None:
        denoiser = lambda x, sig: denoise(net, x, sig, sd)
    g = torch.Generator(device=device).manual_seed(seed)
    s = torch.tensor(np.geomspace(smax, smin, steps), dtype=torch.float32, device=device)
    x = torch.randn(n, 1, 64, 64, device=device, generator=g) * s[0]
    frames = []
    for i in range(steps - 1):
        si, sj = s[i], s[i + 1]
        d = denoiser(x, si.expand(n))
        score = (d - x) / si**2 + lik.score(x.flatten(1), si).view_as(x)
        dv = si**2 - sj**2
        x = x + dv * score + dv.sqrt() * torch.randn(x.shape, device=device, generator=g)
        if i in keep:
            frames.append((d[:, 0].cpu().numpy(), x[:, 0].cpu().numpy(), si.item()))
    out = denoiser(x, s[-1].expand(n))[:, 0].cpu().numpy()
    return (out, frames) if keep else out
