"""Final arc, step 4b: a small U-Net labels every pixel sky / galaxy / star / artifact,
trained on the composites of finalarc_step4_seg_sets.py (per-pixel truth by construction).
Stable practice as for the classifiers: 10% validation split of the simulated composites
only, Adam with cosine decay, best epoch by validation loss restored, random D4 transforms
of image and label map together. Seeds 0-2.
Checks on the test blends (a test galaxy plus one star at a known offset):
  - star pixel recall vs offset; the offset where the star is lost (recall < 50%), in units
    of the PSF FWHM (3.5 px);
  - flux bookkeeping: star flux measured over the pixels labelled star, in linear units,
    (a) of the star alone (how much of the star the mask holds) and (b) of the blend minus
    the galaxy-free sky level (what a measurement would get, galaxy light included),
    against the injected star flux, with the sky-noise error sqrt(n_pix) x sky rms.
Usage: python finalarc_step4_unet.py CACHE -> CACHE/nets/unet_seed<s>.pt,
results/finalarc_step4_blends.png, results/finalarc_step4_seg_log.txt
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

import forward as fw
import models

torch.set_num_threads(4)
cache = Path(sys.argv[1])
OUT = fw.OUT
SEEDS, EPOCHS, BATCH, LR = range(3), 20, 32, 1e-3
CLASSES = ["sky", "galaxy", "star", "artifact"]
FWHM = 3.5
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1), nn.ReLU())


class UNet(nn.Module):
    """Three 2x poolings (120 -> 60 -> 30 -> 15; any size divisible by 8), skip connections."""

    def __init__(self, c=(16, 32, 64, 128), n_cls=4):
        super().__init__()
        self.enc = nn.ModuleList([block(3, c[0]), block(c[0], c[1]), block(c[1], c[2]), block(c[2], c[3])])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[k + 1], c[k], 2, stride=2) for k in range(3)])
        self.dec = nn.ModuleList([block(2 * c[k], c[k]) for k in range(3)])
        self.head = nn.Conv2d(c[0], n_cls, 1)

    def forward(self, x):
        skips = []
        for k, e in enumerate(self.enc):
            x = e(x)
            if k < 3:
                skips.append(x)
                x = nn.functional.max_pool2d(x, 2)
        for k in (2, 1, 0):
            x = self.dec[k](torch.cat([self.up[k](x), skips[k]], 1))
        return self.head(x)


def d4(x, k, f):
    x = torch.rot90(x, k, dims=(-2, -1))
    return x.flip(-1) if f else x


def predict(net, xu8, m, s, batch=64):
    net.eval()
    with torch.no_grad():
        out = torch.cat([net((xu8[i:i + batch].float() / 255.0 - m) / s).argmax(1).to(torch.uint8).cpu()
                         for i in range(0, len(xu8), batch)])                       # uint8: host RAM
    net.train()
    return out.numpy()


def train(seed, x, y, xv, yv, weights):
    torch.manual_seed(seed)
    net = UNet().to(models.DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    steps = EPOCHS * ((len(x) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    ce = nn.CrossEntropyLoss(weight=weights)
    best, best_state, hist = None, None, []
    for ep in range(EPOCHS):
        order = torch.randperm(len(x), device=models.DEVICE)
        for a in range(0, len(x), BATCH):
            b = order[a:a + BATCH]
            k, f = torch.randint(0, 4, (1,)).item(), torch.randint(0, 2, (1,)).item()
            opt.zero_grad()
            ce(net(d4(x[b], k, f)), d4(y[b], k, f)).backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            vl = sum(ce(net(xv[a:a + 64]), yv[a:a + 64]).item() * len(yv[a:a + 64]) for a in range(0, len(xv), 64)) / len(xv)
        net.train()
        hist.append(vl)
        if best is None or vl < hist[best]:
            best, best_state = ep, {k_: v.clone() for k_, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, best


if __name__ == "__main__":
    X = torch.from_numpy(np.load(cache / "seg_X.npy", mmap_mode="r")).to(models.DEVICE).permute(0, 3, 1, 2).contiguous()
    Y = torch.from_numpy(np.load(cache / "seg_Y.npy")).to(models.DEVICE).long()      # int64 on the GPU only
    perm = torch.from_numpy(np.random.default_rng(0).permutation(len(Y))).to(models.DEVICE)
    n_val = int(0.1 * len(Y))
    iv, it = perm[:n_val], perm[n_val:]
    xf = X[it].float() / 255.0
    m, s = xf.mean().item(), xf.std().item()
    del xf
    norm = lambda u: (u.float() / 255.0 - m) / s
    x, xv, y, yv = norm(X[it]), norm(X[iv]), Y[it], Y[iv]
    xv_u8 = X[iv]
    del X
    freq = torch.bincount(y.flatten(), minlength=4).float()
    weights = (freq.sum() / freq).sqrt()
    weights = weights / weights.mean()
    say(f"[train] {len(it)} composites, {n_val} validation; class pixel fractions "
        + " ".join(f"{c} {(freq[k] / freq.sum()).item():.4f}" for k, c in enumerate(CLASSES))
        + f"; loss weights {weights.cpu().numpy().round(2)}")
    B = np.load(cache / "blends.npz")
    xb = torch.from_numpy(B["X"]).to(models.DEVICE).permute(0, 3, 1, 2).contiguous()
    Xb_img, Yb, meta, offs = B["X"], B["Y"], B["meta"], B["offsets"]
    preds = []
    for seed in SEEDS:
        net, best = train(seed, x, y, xv, yv, weights)
        torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mean": m, "std": s, "best": best},
                   cache / "nets" / f"unet_seed{seed}.pt")
        pv = predict(net, xv_u8, m, s)
        tv = yv.cpu().numpy()
        conf = np.array([[np.sum((tv == a) & (pv == b)) for b in range(4)] for a in range(4)])
        rec = conf.diagonal() / conf.sum(1)
        prec = conf.diagonal() / np.maximum(conf.sum(0), 1)
        say(f"[val] seed {seed} (best epoch {best}): per-class recall " + " ".join(f"{c} {r:.3f}" for c, r in zip(CLASSES, rec))
            + "; precision " + " ".join(f"{c} {p:.3f}" for c, p in zip(CLASSES, prec)))
        preds.append(predict(net, xb, m, s))
        del net
        torch.cuda.empty_cache()
    preds = np.array(preds)                                            # (seeds, n_blends, 120, 120)

    # ---- blend separation vs offset ----------------------------------------------------------------
    o = meta[:, 1]
    star_true = Yb == 2
    rec = np.array([[((preds[k] == 2) & star_true)[o == d].sum() / max(star_true[o == d].sum(), 1) for d in offs]
                    for k in range(len(SEEDS))])
    per_blend = ((preds == 2) & star_true[None]).sum((2, 3)) / np.maximum(star_true.sum((1, 2)), 1)[None]
    found = np.array([[np.mean(per_blend[k][o == d] > 0.5) for d in offs] for k in range(len(SEEDS))])
    say("[blend] star pixel recall (all blends pooled) and fraction of blends whose star keeps > 50% of its pixels, "
        "vs offset from the galaxy centre; mean +/- std over seeds")
    for j, dd in enumerate(offs):
        say(f"[blend] offset {dd:3.0f} px = {dd / FWHM:4.2f} FWHM: recall {rec[:, j].mean():.3f} +/- {rec[:, j].std(ddof=1):.3f}, "
            f"stars found {100 * found[:, j].mean():5.1f}%")
    fm = found.mean(0)
    lost = np.interp(0.5, fm, offs) if fm[0] < 0.5 < fm[-1] else np.nan
    say(f"[blend] the star is lost (found in < 50% of blends) below an offset of {lost:.1f} px = {lost / FWHM:.2f} PSF FWHM")

    # ---- flux bookkeeping -----------------------------------------------------------------------------
    st_lin, gl_lin = B["star_lin"], B["gal_lin"]
    say("[flux] star flux over the pixels labelled star / injected flux (seed 0), median (16-84%) by offset: "
        "(a) star light alone in the mask, (b) blend minus sky in the mask; and the sky-noise error / injected")
    yy, xx = np.mgrid[:120, :120] - 59.5
    outer = np.hypot(yy, xx) > 50
    for dd in offs:
        sel = np.flatnonzero(o == dd)
        a_, b_, e_ = [], [], []
        for i in sel:
            msk = preds[0, i] == 2
            F = meta[i, 3]
            a_.append(st_lin[i][msk].sum() / F)
            b_.append((st_lin[i] + gl_lin[i])[msk].sum() / F)
            e_.append(np.sqrt(msk.sum()) * gl_lin[i][outer].std() / F)      # this frame's sky rms
        a_, b_, e_ = map(np.array, (a_, b_, e_))
        say(f"[flux] offset {dd:3.0f} px: (a) {np.median(a_):.3f} ({np.percentile(a_, 16):.2f}-{np.percentile(a_, 84):.2f}), "
            f"(b) {np.median(b_):.3f} ({np.percentile(b_, 16):.2f}-{np.percentile(b_, 84):.2f}), noise {np.median(e_):.3f}")

    # ---- figure ------------------------------------------------------------------------------------------
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#0b0b0b", "#eb6834", "#2a78d6", "#1baf7a"])
    n0 = int(meta[np.argmax(meta[:, 3] / meta[:, 4] > 0.4), 0])          # a blend with a reasonably bright star
    show = [d_ for d_ in (28, 14, 8, 5, 3, 0)]
    fig = plt.figure(figsize=(15, 7.8), constrained_layout=True)
    gs = fig.add_gridspec(3, len(show) + 2)
    for c, dd in enumerate(show):
        i = int(np.flatnonzero((meta[:, 0] == n0) & (o == dd))[0])
        for r, (img, title) in enumerate([(Xb_img[i], f"offset {dd} px = {dd / FWHM:.1f} FWHM"),
                                          (Yb[i], "truth"), (preds[0, i], "U-Net (seed 0)")]):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(img[30:90, 30:90], **({} if r == 0 else {"cmap": cmap, "vmin": 0, "vmax": 3, "interpolation": "nearest"}))
            ax.set_title(title, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    ax = fig.add_subplot(gs[:, len(show):])
    ax.errorbar(offs / FWHM, 100 * found.mean(0), 100 * found.std(0, ddof=1), fmt="o-", color="#2a78d6", capsize=3,
                label="stars found (> 50% of their pixels labelled star)")
    ax.errorbar(offs / FWHM, 100 * rec.mean(0), 100 * rec.std(0, ddof=1), fmt="s--", color="#52514e", capsize=3,
                label="star pixel recall")
    if np.isfinite(lost):
        ax.axvline(lost / FWHM, color="#eb6834", ls=":", label=f"star lost below {lost / FWHM:.2f} FWHM")
    ax.axvline(1, color="0.7", lw=1)
    ax.set_xlabel("star offset from the galaxy centre / PSF FWHM (3.5 px)")
    ax.set_ylabel("%")
    ax.set_ylim(0, 101)
    ax.legend(fontsize=8)
    fig.suptitle("Segmentation of simulated star-galaxy blends (test galaxies, one star at a shrinking offset); colors: "
                 "black sky, orange galaxy, blue star, green artifact.\nJPEG pixels are stretched, not linear.", fontsize=10)
    fig.savefig(OUT / "finalarc_step4_blends.png", dpi=120)
    (OUT / "finalarc_step4_seg_log.txt").write_text("\n".join(log) + "\n")
