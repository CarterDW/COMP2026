"""Final arc, step 3: retrain the full model with the artificially redshifted galaxies
(and their flux-matched simulated stars) added, stable training (cosine_d4, 10 seeds), and
the color-blind control. Tags:
  z          full model's training set + redshifted set, color
  z_gray     the same, every image (train and test) reduced to its channel mean
  base_gray  the full model's training set alone, gray (the control's "before")
  zA, zA_gray  fix (a): as z, but the accompanying stars went through the same redshifting
             procedure as the galaxies (finalarc_step3_fix_sets.py)
  zB, zB_gray  fix (b): as z, but the galaxies' missing PSF comes from the simulation's PSF bank
             (finalarc_step3_fixb_sets.py)
  zAB        fixes (a) + (b): stars redshifted too, bank kernel for both classes
  rung11     the saved full-model networks of step 2 (no training; the "before")
Every network is evaluated on step 3's test set, the step-6 quasars, the step-7a field
objects, the redshifted test galaxies and the full model's simulated test set.
Usage: python finalarc_step3.py CACHE TAG [TAG ...] -> results/finalarc_step3_runs.npz
(keys p_<tag>_<set>); weights in CACHE/nets/<tag>_seed<s>.pt.
"""
import sys
from pathlib import Path

import numpy as np
import torch

import finalarc_attr as fa
import finalarc_stable as fs
import models
import step3 as s3

torch.set_num_threads(4)
RECIPE = "cosine_d4"
RUNS = fs.OUT / "finalarc_step3_runs.npz"


def u8(X):
    return torch.from_numpy(np.asarray(X)).to(models.DEVICE).permute(0, 3, 1, 2).contiguous()


def view(x, gray):
    """float images (n, 3, H, W), 0-255; gray: channel mean in all three channels."""
    x = x.float()
    return x.mean(1, keepdim=True).expand(-1, 3, -1, -1) if gray else x


if __name__ == "__main__":
    cache, tags = Path(sys.argv[1]), sys.argv[2:]
    ev = np.load(cache / "evalsets.npz")
    sim = np.load(cache / "test_sim_rung11.npz")
    sets = {"step3": u8(np.load(cache / "test_step3.npz")["Xt"]), "qso": u8(ev["X_qso"]), "field": u8(ev["X_field"]),
            "redshift": u8(np.load(cache / "test_redshift.npz")["X"]), "sim": u8(sim["X"])}
    del ev, sim
    res = dict(np.load(RUNS)) if RUNS.exists() else {}
    for tag in tags:
        if f"p_{tag}_step3" in res:
            print(f"{tag} done", flush=True)
            continue
        gray = tag.endswith("gray")
        out = {name: [] for name in sets}
        if tag == "rung11":
            for seed in range(fs.N_SEEDS):
                net, m, s = fa.load_net(cache, "rung11", seed)
                for name, u in sets.items():
                    out[name].append(s3.predict(net, (view(u, False) / 255.0 - m) / s))
        else:
            extra = {"z": "train_redshift", "z_gray": "train_redshift", "zA": "train_redshift_fixA",
                     "zA_gray": "train_redshift_fixA", "zB": "train_redshift_fixB", "zB_gray": "train_redshift_fixB",
                     "zAB": "train_redshift_fixAB",
                     "base_gray": None}[tag]
            parts = [("train_rung11_X.npy", "train_rung11_y.npy")]
            if extra is not None:
                parts.append((f"{extra}_X.npy", f"{extra}_y.npy"))
            xu8 = torch.cat([u8(np.load(cache / a, mmap_mode="r")) for a, _ in parts])
            y = torch.from_numpy(np.concatenate([np.load(cache / b) for _, b in parts]))
            perm = torch.from_numpy(np.random.default_rng(0).permutation(len(y)))
            n_val = int(fs.VAL_FRAC * len(y))
            iv, it = perm[:n_val].to(models.DEVICE), perm[n_val:].to(models.DEVICE)
            xf = view(xu8[it], gray) / 255.0
            m, s = xf.mean().item(), xf.std().item()
            del xf
            norm = lambda u: (view(u, gray) / 255.0 - m) / s
            x_tr, x_val, y_tr, y_val = norm(xu8[it]), norm(xu8[iv]), y[it.cpu()], y[iv.cpu()]
            del xu8
            for seed in range(fs.N_SEEDS):
                torch.manual_seed(seed)
                net = models.cnn()
                best, _ = models.train_stable(net, x_tr, y_tr, x_val, y_val, seed=seed, **fs.RECIPES[RECIPE])
                torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mean": m, "std": s,
                            "best": best, "gray": gray}, cache / "nets" / f"{tag}_seed{seed}.pt")
                for name, u in sets.items():
                    out[name].append(s3.predict(net, norm(u)))
                print(f"[{tag} seed {seed}] best epoch {best}; field P(star)>0.5 {100 * np.mean(out['field'][-1] > 0.5):.1f}%, "
                      f"redshifted galaxies called galaxy {100 * np.mean(out['redshift'][-1] < 0.5):.1f}%", flush=True)
                del net
            del x_tr, x_val
            torch.cuda.empty_cache()
        for name, v in out.items():
            res[f"p_{tag}_{name}"] = np.array(v)
        res["peak_rss_gb"] = fs.mem()
        np.savez(RUNS, **res)
