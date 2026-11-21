"""Final arc, step 2: retrain the stable (cosine_d4) networks of steps 0-1 and keep their
weights for the feature-space and attribution analyses. Training is deterministic per
seed, so each network is checked against the step-3 test predictions stored by step 0/1.
Usage: python finalarc_step2_train.py CACHE TAG [TAG ...]; TAG = rungK, minus_<switch> or
real (the CNN trained on real stars). Weights: CACHE/nets/<TAG>_seed<s>.pt with the
training normalization (mean, std); not in git.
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


def stored(tag):
    """The step-3 test predictions this network gave in step 0 or 1."""
    if tag.startswith("rung") or tag == "real":
        return np.load(fs.OUT / "finalarc_stable_runs.npz")[f"p{tag[4:] if tag != 'real' else 'real'}_{RECIPE}"]
    return np.load(fs.OUT / "finalarc_step1_runs.npz")[f"p_{tag}_step3"]


def train_set(cache, tag):
    if tag == "real":
        t = np.load(cache / "test_step3.npz")
        return torch.from_numpy(t["Xr"]).to(models.DEVICE).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(t["yr"])
    return fs.gpu_u8(cache / f"train_{tag}_X.npy"), torch.from_numpy(np.load(cache / f"train_{tag}_y.npy"))


if __name__ == "__main__":
    cache, tags = Path(sys.argv[1]), sys.argv[2:]
    (cache / "nets").mkdir(exist_ok=True)
    xt_u8 = torch.from_numpy(np.load(cache / "test_step3.npz")["Xt"]).to(models.DEVICE).permute(0, 3, 1, 2).contiguous()
    for tag in tags:
        if (cache / "nets" / f"{tag}_seed{fs.N_SEEDS - 1}.pt").exists():
            print(f"{tag} done", flush=True)
            continue
        xu8, y = train_set(cache, tag)
        perm = torch.from_numpy(np.random.default_rng(0).permutation(len(y)))     # as finalarc_stable
        n_val = int(fs.VAL_FRAC * len(y))
        iv, it = perm[:n_val].to(models.DEVICE), perm[n_val:].to(models.DEVICE)
        xf = xu8[it].float() / 255.0
        m, s = xf.mean(), xf.std()
        del xf
        norm = lambda u: (u.float() / 255.0 - m) / s
        x_tr, x_val, y_tr, y_val = norm(xu8[it]), norm(xu8[iv]), y[it.cpu()], y[iv.cpu()]
        del xu8
        ref = stored(tag)
        for seed in range(fs.N_SEEDS):
            torch.manual_seed(seed)
            net = models.cnn()
            best, _ = models.train_stable(net, x_tr, y_tr, x_val, y_val, seed=seed, **fs.RECIPES[RECIPE])
            p = s3.predict(net, norm(xt_u8))
            assert np.array_equal(p, ref[seed]), f"{tag} seed {seed} does not reproduce its stored predictions"
            torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mean": m.item(),
                        "std": s.item(), "best": best}, cache / "nets" / f"{tag}_seed{seed}.pt")
            print(f"[{tag} seed {seed}] saved, reproduces stored predictions", flush=True)
        del x_tr, x_val
        torch.cuda.empty_cache()
        fs.mem()
