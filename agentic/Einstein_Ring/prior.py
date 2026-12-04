"""Score-based prior for 64x64 galaxy stamps: a small U-Net denoiser with EDM preconditioning
(Karras et al. 2022), variance-exploding noise x_sigma = x + sigma * n.

The denoiser D(x; sigma) estimates E[x_0 | x_sigma]; the score is (D - x) / sigma^2 (Tweedie).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SIGMA_DATA = 0.1          # set from the training stamps' std in step 3 (stored with the weights)


class Res(nn.Module):
    def __init__(self, cin, cout, temb):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(temb, cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = self.c1(F.silu(self.n1(x))) + self.t(t)[:, :, None, None]
        return self.skip(x) + self.c2(F.silu(self.n2(h)))


class UNet(nn.Module):
    """Levels at 64, 32, 16, 8 pixels; one residual block per level each way."""

    def __init__(self, ch=(48, 96, 128, 192), temb=256):
        super().__init__()
        self.register_buffer("w", torch.randn(temb // 2) * 16)       # Gaussian Fourier features
        self.tmlp = nn.Sequential(nn.Linear(temb, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.inp = nn.Conv2d(1, ch[0], 3, padding=1)
        self.down = nn.ModuleList(Res(ch[max(i - 1, 0)], ch[i], temb) for i in range(len(ch)))
        self.mid = Res(ch[-1], ch[-1], temb)
        self.up = nn.ModuleList(Res(ch[i] + ch[i], ch[max(i - 1, 0)], temb)
                                for i in reversed(range(len(ch))))
        self.outn, self.out = nn.GroupNorm(8, ch[0]), nn.Conv2d(ch[0], 1, 3, padding=1)

    def forward(self, x, c_noise):
        f = 2 * math.pi * c_noise[:, None] * self.w[None]
        t = self.tmlp(torch.cat([f.sin(), f.cos()], 1))
        h, hs = self.inp(x), []
        for i, blk in enumerate(self.down):
            h = blk(h, t)
            hs.append(h)
            if i < len(self.down) - 1:
                h = F.avg_pool2d(h, 2)
        h = self.mid(h, t)
        for i, blk in enumerate(self.up):
            h = blk(torch.cat([h, hs.pop()], 1), t)
            if i < len(self.up) - 1:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
        return self.out(F.silu(self.outn(h)))


def denoise(net, x, sigma, sd=SIGMA_DATA):
    """EDM-preconditioned denoiser D(x; sigma). sigma: tensor of shape (batch,)."""
    s = sigma.view(-1, 1, 1, 1)
    c_skip = sd**2 / (s**2 + sd**2)
    c_out = s * sd / (s**2 + sd**2).sqrt()
    c_in = 1 / (s**2 + sd**2).sqrt()
    return c_skip * x + c_out * net(c_in * x, sigma.log() / 4)


def edm_loss(net, x, sd=SIGMA_DATA, p_mean=-1.2, p_std=1.2):
    sigma = (torch.randn(x.shape[0], device=x.device) * p_std + p_mean).exp()
    n = torch.randn_like(x) * sigma.view(-1, 1, 1, 1)
    w = (sigma**2 + sd**2) / (sigma * sd) ** 2
    return (w.view(-1, 1, 1, 1) * (denoise(net, x + n, sigma, sd) - x) ** 2).mean()


def sigmas(n, smin=0.002, smax=20.0, rho=7.0):
    """Karras noise schedule, decreasing, with a final 0."""
    i = torch.arange(n) / (n - 1)
    s = (smax ** (1 / rho) + i * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
    return torch.cat([s, torch.zeros(1)])


@torch.no_grad()
def sample_prior(net, n, steps=40, sd=SIGMA_DATA, device="cuda", seed=0):
    """Deterministic Heun sampler (EDM algorithm 1) for unconditional galaxies."""
    g = torch.Generator(device=device).manual_seed(seed)
    s = sigmas(steps).to(device)
    x = torch.randn(n, 1, 64, 64, device=device, generator=g) * s[0]
    for i in range(steps):
        si, sj = s[i], s[i + 1]
        d = (x - denoise(net, x, si.expand(n), sd)) / si
        xn = x + (sj - si) * d
        if sj > 0:
            d2 = (xn - denoise(net, xn, sj.expand(n), sd)) / sj
            xn = x + (sj - si) * (d + d2) / 2
        x = xn
    return x
