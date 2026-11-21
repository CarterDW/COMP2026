"""Why does seed 0 of rung 11 not give step 3's 82.3%? The training set and test set are
step 3's bit for bit (test_forward.py; the size cut reproduces 79.5% exactly), so the only
difference left is the input normalization: step 3 takes mean and std on the CPU, the
ladder on the GPU. Here: step 3's exact CPU normalization, seed 0, trained twice, and the
GPU normalization once more. Writes results/finalarc_step0_repro_log.txt.
"""
import sys
from pathlib import Path

import numpy as np
import torch

import finalarc_step0 as f0
import forward as fw
import models
import step3 as s3

torch.set_num_threads(4)
cache = Path(sys.argv[1])
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


rng, d = fw.splits(star_images=True)
Xs, ys, _, _ = fw.sim_train_set(fw.FULL, d, rng)
del d                                       # host RAM: keep only what the training needs
t = np.load(cache / "test_step3.npz")
kt = t["kt"]
xt_u8 = f0.to_gpu(t["Xt"])

# step3.tensor's mean and std, on the CPU, with the same memory layout (permuted view)
x = torch.tensor(Xs, dtype=torch.float32)
x.div_(255.0)
xp = x.permute(0, 3, 1, 2)
m_cpu, s_cpu = xp.mean(), xp.std()
del x, xp
xu8 = f0.to_gpu(Xs)
xf = xu8.float() / 255.0
m_gpu, s_gpu = xf.mean(), xf.std()
del xf
say(f"[norm] mean CPU {m_cpu.item():.9f} GPU {m_gpu.item():.9f}; std CPU {s_cpu.item():.9f} GPU {s_gpu.item():.9f}")
f0.mem()


def run(m, s, seed=0):
    x = f0.normed(xu8, m.to(models.DEVICE), s.to(models.DEVICE))
    yt = torch.tensor(ys)
    torch.manual_seed(seed)
    net = models.cnn()
    models.train(net, x, yt, x[:2], yt[:2], seed=seed)
    p = s3.predict(net, f0.normed(xt_u8, m.to(models.DEVICE), s.to(models.DEVICE)))
    return [100 * np.mean((p[kt == k] > 0.5) == (k > 0)) for k in (0, 1, 2)]


for name, m, s in [("CPU norm (step 3), run 1", m_cpu, s_cpu), ("CPU norm (step 3), run 2", m_cpu, s_cpu),
                   ("GPU norm (ladder)", m_gpu, s_gpu)]:
    a = run(m, s)
    say(f"[seed 0] {name:26s}: galaxies {a[0]:.1f}%, sim stars {a[1]:.1f}%, real stars {a[2]:.1f}%")
say("[step 3 log] CNN trained on sim stars: galaxies 99.0%, sim stars 99.3%, real stars 82.3%")
(fw.OUT / "finalarc_step0_repro_log.txt").write_text("\n".join(log) + "\n")
