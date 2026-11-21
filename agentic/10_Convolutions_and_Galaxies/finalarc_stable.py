"""Stable training for the ladder: the step-3 CNN with a validation split carved from the
simulated training set (10%, fixed), cosine learning-rate decay and best-epoch selection on
validation loss (models.train_stable), optionally D4 augmentation. Real stars are only
ever the test set. Usage: python finalarc_stable.py CACHE RECIPE k [k ...]; k = "real" trains
the ceiling, the CNN on step 3's real-star training set (its validation split is carved
from that training set, never from the test set).
Results: results/finalarc_stable_runs.npz, keys p{k}_{recipe} (seeds x test images) and
best{k}_{recipe} (best epoch per seed), and p{k}_{recipe}_tta: the same networks with
test-time averaging of the logits over the 8 D4 views; resumable per rung.
"""
import sys
from pathlib import Path

import numpy as np
import torch

import models
import step3 as s3

torch.set_num_threads(4)
N_SEEDS, VAL_FRAC = 10, 0.1
RECIPES = {"cosine": dict(n_epochs=25, batch_size=64, lr=1e-3, augment=False),
           "cosine_d4": dict(n_epochs=25, batch_size=64, lr=1e-3, augment=True),
           "cosine_d4_40": dict(n_epochs=40, batch_size=64, lr=1e-3, augment=True)}
OUT = Path(__file__).parent / "results"
RUNS = OUT / "finalarc_stable_runs.npz"


def mem():
    rss = int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1e6
    avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6
    print(f"[mem] peak RSS {rss:.2f} GB, host available {avail:.2f} GB", flush=True)
    assert avail > 1.5, "host memory available fell below 1.5 GB: stopping"
    return rss


def predict_d4(net, x, batch=500):
    """P(star) with the logits averaged over the 8 rotations/reflections."""
    net.eval()
    with torch.no_grad():
        p = torch.cat([torch.softmax(torch.stack([net(models.d4(x[i:i + batch], k, f)) for k in range(4)
                                                  for f in (0, 1)]).mean(0), 1)[:, 1].cpu()
                       for i in range(0, len(x), batch)])
    net.train()
    return p.numpy()


def gpu_u8(path):
    return torch.from_numpy(np.load(path, mmap_mode="r")).to(models.DEVICE).permute(0, 3, 1, 2).contiguous()


if __name__ == "__main__":
    cache, recipe, rungs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    kw = RECIPES[recipe]
    t = np.load(cache / "test_step3.npz")
    xt_u8 = torch.from_numpy(t["Xt"]).to(models.DEVICE).permute(0, 3, 1, 2).contiguous()
    kt = t["kt"]
    del t
    res = dict(np.load(RUNS)) if RUNS.exists() else {}
    for k in rungs:
        if f"p{k}_{recipe}" in res:
            print(f"rung {k} {recipe} done", flush=True)
            continue
        if k == "real":
            t = np.load(cache / "test_step3.npz")
            xu8 = torch.from_numpy(t["Xr"]).to(models.DEVICE).permute(0, 3, 1, 2).contiguous()
            y = torch.from_numpy(t["yr"])
            del t
        else:
            xu8 = gpu_u8(cache / f"train_rung{k}_X.npy")
            y = torch.from_numpy(np.load(cache / f"train_rung{k}_y.npy"))
        perm = torch.from_numpy(np.random.default_rng(0).permutation(len(y)))     # fixed split
        n_val = int(VAL_FRAC * len(y))
        iv, it = perm[:n_val].to(models.DEVICE), perm[n_val:].to(models.DEVICE)
        xf = xu8[it].float() / 255.0
        m, s = xf.mean(), xf.std()                       # normalization from the training part
        del xf
        norm = lambda u: (u.float() / 255.0 - m) / s
        x_tr, x_val = norm(xu8[it]), norm(xu8[iv])
        y_tr, y_val = y[it.cpu()], y[iv.cpu()]
        del xu8
        x_test = norm(xt_u8)
        ps, ps_tta, bests = [], [], []
        for seed in range(N_SEEDS):
            torch.manual_seed(seed)
            net = models.cnn()
            best, _ = models.train_stable(net, x_tr, y_tr, x_val, y_val, seed=seed, **kw)
            p = s3.predict(net, x_test)
            ps.append(p)
            ps_tta.append(predict_d4(net, x_test))
            bests.append(best)
            print(f"[rung {k} {recipe} seed {seed}] best epoch {best}, real-star accuracy "
                  f"{100 * np.mean(p[kt == 2] > 0.5):.1f}%, galaxies {100 * np.mean(p[kt == 0] < 0.5):.1f}%",
                  flush=True)
        del x_tr, x_val, x_test
        torch.cuda.empty_cache()
        res[f"p{k}_{recipe}"], res[f"best{k}_{recipe}"] = np.array(ps), np.array(bests)
        res[f"p{k}_{recipe}_tta"] = np.array(ps_tta)
        res["peak_rss_gb"] = mem()
        np.savez(RUNS, **res)
