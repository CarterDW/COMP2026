"""Step 7: MP4 of the reverse diffusion un-lensing the mock ring of held-out galaxy 2541.

Left column: the observed ring, and the hidden true source (shown at the end). Then, for two
posterior samples (two random seeds): the noisy state s_t, the network's clean guess D(s_t),
and that guess pushed back through the lens, which converges onto the observed ring.

Usage (from Einstein_Ring/): python beauty/movie.py [held-out index]
"""
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as anim
import imageio_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prior import UNet
from lens import lens_matrix
from sample import Likelihood, posterior_samples

IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 2541
LENS = dict(theta_E=1.2, q=0.8, phi=np.deg2rad(30), x0=0.0, y0=0.0)
CENTER, SIGMA_N, N_IMG, SCALE = (0.06, 0.03), 0.03, 100, 0.05        # same mock as step4_mock.py
STEPS, EVERY, HOLD, FPS = 800, 6, 40, 20
plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

ck = torch.load("results/prior.pt")
net = UNet().cuda().eval(); net.load_state_dict(ck["ema"]); sd = ck["sigma_data"]
stamps = np.load("data/stamps.npy", mmap_mode="r")
truth = np.asarray(stamps[int(0.9 * len(stamps)) + IDX])
A = lens_matrix(64, 0.03, N_IMG, SCALE, LENS, sub=4, src_center=CENTER, psf_fwhm=0.1)
y = (A @ truth.ravel() + SIGMA_N * np.random.default_rng(1).standard_normal(N_IMG**2)).reshape(N_IMG, N_IMG)
lik = Likelihood(A, y.ravel(), SIGMA_N)

final, frames = posterior_samples(net, sd, lik, 2, steps=STEPS, seed=3,
                                  keep=set(range(0, STEPS - 1, EVERY)))
frames.append((final, final, 0.0))                     # the finished samples
relens = lambda s: (A @ s.ravel()).reshape(N_IMG, N_IMG)

st = lambda im: np.arcsinh(np.clip(im, 0, None) / 0.05)
kw = dict(cmap="magma", origin="lower", vmin=0, vmax=np.arcsinh(20), interpolation="nearest")
fig, ax = plt.subplots(2, 4, figsize=(15, 7.6), facecolor="k")
for a in ax.flat:
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color("0.25")
ax[0, 0].imshow(st(y), **kw); ax[0, 0].set_title("observed Einstein ring", color="w")
im_truth = ax[1, 0].imshow(np.zeros((64, 64)), **kw)
ax[1, 0].set_title("true galaxy (hidden)", color="w")
ims, titles = [], ["noisy state  sₜ", "clean guess  D(sₜ)", "guess, re-lensed"]
for r in range(2):
    row = []
    for c in range(3):
        row.append(ax[r, c + 1].imshow(np.zeros((N_IMG, N_IMG) if c == 2 else (64, 64)), **kw))
        ax[r, c + 1].set_title(f"sample {r + 1}: {titles[c]}", color="0.85", fontsize=11)
    ims.append(row)
label = fig.text(0.5, 0.015, "", color="w", ha="center", fontsize=13, family="monospace")
fig.text(0.5, 0.965, "Un-lensing with a diffusion prior: static → galaxy, steered by the ring",
         color="w", ha="center", fontsize=15)
plt.tight_layout(rect=(0, 0.04, 1, 0.95))


def draw(i):
    d, x, sig = frames[min(i, len(frames) - 1)]
    for r in range(2):
        ims[r][0].set_data(st(x[r])); ims[r][1].set_data(st(d[r])); ims[r][2].set_data(st(relens(d[r])))
    done = i >= len(frames) - 1
    im_truth.set_data(st(truth) if done else np.zeros((64, 64)))
    ax[1, 0].set_title("true galaxy (revealed)" if done else "true galaxy (hidden)", color="w")
    label.set_text("finished: two posterior samples vs the truth" if done else
                   f"noise level σ = {sig:7.3f}   (step {min(i, len(frames) - 1) * EVERY} of {STEPS})")
    return []


out = Path("beauty")
mov = anim.FuncAnimation(fig, draw, frames=len(frames) + HOLD, blit=False)
mov.save(out / f"unlensing_{IDX}.mp4", writer=anim.FFMpegWriter(fps=FPS, bitrate=4000),
         savefig_kwargs=dict(facecolor="k"))
draw(len(frames) + HOLD - 1)
plt.savefig(out / f"unlensing_{IDX}_final.png", dpi=110, facecolor="k")
print(f"wrote beauty/unlensing_{IDX}.mp4 ({len(frames) + HOLD} frames at {FPS} fps) and the final still")
