"""Attribution tools for the step-3 CNN: occlusion maps and integrated gradients.

Both use the same neutral reference: the image's own sky, the per-channel median of the
pixels more than 50 px from the centre (a gray patch would itself look like an object).
Occlusion: slide a patch x patch square of sky over the image with the given stride and
record the drop in P(class); each pixel gets the mean drop over the patches covering it.
Integrated gradients (Sundararajan et al. 2017): (x - x0) times the gradient of P(class)
averaged along the straight path from the sky-only image x0 to x (n_steps midpoints);
per pixel and channel, summing to P(x) - P(x0).
"""
from pathlib import Path

import numpy as np
import torch

import models
import step3 as s3


def load_net(cache, tag, seed):
    ck = torch.load(Path(cache) / "nets" / f"{tag}_seed{seed}.pt", weights_only=False)
    net = models.cnn()
    net.load_state_dict(ck["state"])
    return net.to(models.DEVICE).eval(), ck["mean"], ck["std"]


def to_x(v, m, s):
    """uint8 (..., 120, 120, 3) -> normalized float tensor (..., 3, 120, 120) on the GPU."""
    x = torch.as_tensor(np.asarray(v), device=models.DEVICE).float() / 255.0
    return ((x - m) / s).movedim(-1, -3)


def sky_fill(v):
    return np.median(v[s3.R > 50], axis=0)


def prob(net, x, cls, batch=512):
    with torch.no_grad():
        return torch.cat([torch.softmax(net(x[i:i + batch]), 1)[:, cls] for i in range(0, len(x), batch)])


def occlusion(net, m, s, v, cls, patch=9, stride=3):
    """(120, 120) mean drop in P(cls) when a sky patch covers each pixel, and P(cls) itself."""
    x = to_x(v, m, s)
    fill = (torch.as_tensor(sky_fill(v), device=models.DEVICE).float() / 255.0 - m) / s      # (3,)
    pos = [(y, x0) for y in range(0, 121 - patch, stride) for x0 in range(0, 121 - patch, stride)]
    p0 = prob(net, x[None], cls)[0].item()
    drops = []
    for i in range(0, len(pos), 256):
        xb = x[None].repeat(len(pos[i:i + 256]), 1, 1, 1)
        for j, (y, x0) in enumerate(pos[i:i + 256]):
            xb[j, :, y:y + patch, x0:x0 + patch] = fill[:, None, None]
        drops.append(p0 - prob(net, xb, cls))
    drops = torch.cat(drops).cpu().numpy()
    acc, cnt = np.zeros((120, 120)), np.zeros((120, 120))
    for d, (y, x0) in zip(drops, pos):
        acc[y:y + patch, x0:x0 + patch] += d
        cnt[y:y + patch, x0:x0 + patch] += 1
    return acc / np.maximum(cnt, 1), p0


def integrated_gradients(net, m, s, v, cls, n_steps=64):
    """(3, 120, 120) attributions of P(cls), and P(cls) at the image and at the sky baseline."""
    x = to_x(v, m, s)
    x0 = to_x(np.broadcast_to(sky_fill(v), v.shape).astype(np.float32), m, s)
    alphas = (torch.arange(n_steps, device=models.DEVICE).float() + 0.5) / n_steps
    path = (x0[None] + alphas[:, None, None, None] * (x - x0)[None]).requires_grad_(True)
    torch.softmax(net(path), 1)[:, cls].sum().backward()
    attr = ((x - x0) * path.grad.mean(0)).detach().cpu().numpy()
    p = prob(net, torch.stack([x, x0]), cls).cpu().numpy()
    return attr, p[0], p[1]


def centre(v):
    g = v.astype(float).mean(-1)
    cy, cx = np.unravel_index(np.argmax(g[50:70, 50:70]), (20, 20))
    return cy + 50, cx + 50


def radial_fractions(a, v, edges=(0, 4, 15, 25, 200)):
    """Fractions of the total of a non-negative map a in rings about the object's centre,
    and the area fraction of each ring."""
    cy, cx = centre(v)
    r = np.hypot(*(np.mgrid[:120, :120] - np.array([cy, cx])[:, None, None]))
    tot = a.sum()
    frac = [a[(r >= lo) & (r < hi)].sum() / tot for lo, hi in zip(edges[:-1], edges[1:])]
    area = [((r >= lo) & (r < hi)).mean() for lo, hi in zip(edges[:-1], edges[1:])]
    return np.array(frac), np.array(area)
