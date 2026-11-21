"""Final arc, step 1: the removal test. The full model (step-0 rung 11) and the full model
without one switch at a time, each trained with models.train_stable (recipe cosine_d4,
10 seeds, validation split from the simulated training set only) and evaluated on:
step 3's test set (real stars, real-star bright/faint split there), the step-6 quasars and
the step-7a field objects (finalarc_step1_evalsets.py), and the config's own simulated
test set (control). Training sets come from finalarc_build_sets.py.
Usage: python finalarc_step1.py CACHE TAG [TAG ...]  ->  results/finalarc_step1_runs.npz,
keys p_<TAG>_<set> (seeds x images) and best_<TAG>; resumable per tag.
"""
import sys
from pathlib import Path

import numpy as np
import torch

import finalarc_stable as fs
import models
import step3 as s3

torch.set_num_threads(4)
RECIPE = "cosine_d4"
RUNS = fs.OUT / "finalarc_step1_runs.npz"


def to_gpu(X):
    return torch.from_numpy(X).to(models.DEVICE).permute(0, 3, 1, 2).contiguous()


if __name__ == "__main__":
    cache, tags = Path(sys.argv[1]), sys.argv[2:]
    ev = np.load(cache / "evalsets.npz")
    evals = {"step3": to_gpu(np.load(cache / "test_step3.npz")["Xt"]), "qso": to_gpu(ev["X_qso"]),
             "field": to_gpu(ev["X_field"])}
    del ev
    res = dict(np.load(RUNS)) if RUNS.exists() else {}
    for tag in tags:
        if f"best_{tag}" in res:
            print(f"{tag} done", flush=True)
            continue
        xu8 = fs.gpu_u8(cache / f"train_{tag}_X.npy")
        y = torch.from_numpy(np.load(cache / f"train_{tag}_y.npy"))
        perm = torch.from_numpy(np.random.default_rng(0).permutation(len(y)))     # as finalarc_stable
        n_val = int(fs.VAL_FRAC * len(y))
        iv, it = perm[:n_val].to(models.DEVICE), perm[n_val:].to(models.DEVICE)
        xf = xu8[it].float() / 255.0
        m, s = xf.mean(), xf.std()
        del xf
        norm = lambda u: (u.float() / 255.0 - m) / s
        x_tr, x_val = norm(xu8[it]), norm(xu8[iv])
        y_tr, y_val = y[it.cpu()], y[iv.cpu()]
        del xu8
        sim = np.load(cache / f"test_sim_{tag}.npz")
        sets = dict(evals, sim=to_gpu(sim["X"]))
        res[f"y_{tag}_sim"] = sim["y"]
        out = {name: [] for name in sets}
        bests = []
        for seed in range(fs.N_SEEDS):
            torch.manual_seed(seed)
            net = models.cnn()
            best, _ = models.train_stable(net, x_tr, y_tr, x_val, y_val, seed=seed, **fs.RECIPES[RECIPE])
            bests.append(best)
            for name, u in sets.items():
                out[name].append(s3.predict(net, norm(u)))
            print(f"[{tag} seed {seed}] best epoch {best}; P(star) > 0.5: " + ", ".join(
                f"{name} {100 * np.mean(out[name][-1] > 0.5):.1f}%" for name in ("qso", "field")), flush=True)
            del net
        del x_tr, x_val, sets
        torch.cuda.empty_cache()
        for name, v in out.items():
            res[f"p_{tag}_{name}"] = np.array(v)
        res[f"best_{tag}"] = np.array(bests)
        res["peak_rss_gb"] = fs.mem()
        np.savez(RUNS, **res)
