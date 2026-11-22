"""Final arc, step 4: retrain with the SDSS catalog star colors (sets from
finalarc_step4_catcolors_sets.py), same protocol as the originals: models.train_stable,
recipe cosine_d4, 10 seeds, 10% validation split of the simulated training set (fixed
permutation), normalization from the training part. Tags:
  catB  the full model (step 1) with catalog colors        (old: rung11)
  catA  the step-3 (a)+(b) configuration, catalog colors   (old: zAB)
Evaluated on step 3's test set, the step-6 quasars, the step-7a field objects, the
redshifted test galaxies and the catalog-color simulated test set.
Usage: python finalarc_step4_catcolors_train.py CACHE TAG [TAG ...] ->
results/finalarc_step4_catcolors_runs.npz (p_<tag>_<set>), CACHE/nets/<tag>_seed<s>.pt
"""
import sys
from pathlib import Path

import numpy as np
import torch

import finalarc_stable as fs
import models
import step3 as s3

torch.set_num_threads(4)
RUNS = fs.OUT / "finalarc_step4_catcolors_runs.npz"
PARTS = {"catB": ["train_catfull"], "catA": ["train_catfull", "train_redshift_fixABcat"]}


def u8(X):
    return torch.from_numpy(np.asarray(X)).to(models.DEVICE).permute(0, 3, 1, 2).contiguous()


if __name__ == "__main__":
    cache, tags = Path(sys.argv[1]), sys.argv[2:]
    ev = np.load(cache / "evalsets.npz")
    sim = np.load(cache / "test_sim_catfull.npz")
    sets = {"step3": u8(np.load(cache / "test_step3.npz")["Xt"]), "qso": u8(ev["X_qso"]), "field": u8(ev["X_field"]),
            "redshift": u8(np.load(cache / "test_redshift.npz")["X"]), "sim": u8(sim["X"])}
    y_sim = sim["y"]
    del ev, sim
    res = dict(np.load(RUNS)) if RUNS.exists() else {}
    res["y_sim"] = y_sim
    for tag in tags:
        if f"p_{tag}_step3" in res:
            print(f"{tag} done", flush=True)
            continue
        xu8 = torch.cat([u8(np.load(cache / f"{p}_X.npy", mmap_mode="r")) for p in PARTS[tag]])
        y = torch.from_numpy(np.concatenate([np.load(cache / f"{p}_y.npy") for p in PARTS[tag]]))
        perm = torch.from_numpy(np.random.default_rng(0).permutation(len(y)))
        n_val = int(fs.VAL_FRAC * len(y))
        iv, it = perm[:n_val].to(models.DEVICE), perm[n_val:].to(models.DEVICE)
        xf = xu8[it].float() / 255.0
        m, s = xf.mean().item(), xf.std().item()
        del xf
        norm = lambda u: (u.float() / 255.0 - m) / s
        x_tr, x_val, y_tr, y_val = norm(xu8[it]), norm(xu8[iv]), y[it.cpu()], y[iv.cpu()]
        del xu8
        out = {name: [] for name in sets}
        for seed in range(fs.N_SEEDS):
            torch.manual_seed(seed)
            net = models.cnn()
            best, _ = models.train_stable(net, x_tr, y_tr, x_val, y_val, seed=seed, **fs.RECIPES["cosine_d4"])
            torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mean": m, "std": s, "best": best},
                       cache / "nets" / f"{tag}_seed{seed}.pt")
            for name, u in sets.items():
                out[name].append(s3.predict(net, norm(u)))
            print(f"[{tag} seed {seed}] best epoch {best}", flush=True)
            del net
        del x_tr, x_val
        torch.cuda.empty_cache()
        for name, v in out.items():
            res[f"p_{tag}_{name}"] = np.array(v)
        res["peak_rss_gb"] = fs.mem()
        np.savez(RUNS, **res)
