"""Final arc, step 0: the sim-to-real ladder. One step-3 CNN per rung and seed, tested on
step 3's held-out real stars (and on the ff5790a test set, built with per-channel clip).

Rung 11 (every switch on) rebuilds step 3's training set bit for bit; the rng then runs on
into step 3's real-star training set and test set, so the test set is step 3's own.
Rung 6 is the ff5790a pipeline (step-2b bank, old FWHMs, raw blackbody colors, per-channel
clip); its rng runs on into ff5790a's test set the same way.
Results: results/finalarc_step0_runs10.npz, 10 seeds per rung (resumable per seed; test
sets cached in CACHE). Training is deterministic per seed, so seeds 0-4 of the rungs whose
config did not change with the reordering are taken from the 5-seed run
(results/finalarc_step0_runs.npz) instead of being retrained.
"""
import sys
from pathlib import Path

import numpy as np
import torch

import forward as fw
import models
import step3 as s3

torch.set_num_threads(4)
N_SEEDS = 10
CACHE = Path(sys.argv[1])                     # scratch dir for the two cached test sets
RUNS5 = fw.OUT / "finalarc_step0_runs.npz"
RUNS = fw.OUT / "finalarc_step0_runs10.npz"
OLD_SWITCHES = ["real_sky", "pupil", "kolmogorov", "blackbody", "dr16_galaxies", "brightness_matching",
                "stretch_recal", "color_saturation", "fitted_colors", "psf_halo", "fitted_vanes"]
ORDER = [11, 6] + [k for k in range(12) if k not in (11, 6)]


def mem():
    rss = int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1e6
    avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6
    print(f"[mem] peak RSS {rss:.2f} GB, host available {avail:.2f} GB", flush=True)
    assert avail > 1.5, "host memory available fell below 1.5 GB: stopping"
    return rss


def to_gpu(X):
    return torch.from_numpy(X).to(models.DEVICE).permute(0, 3, 1, 2).contiguous()   # uint8


def normed(xu8, m, s):
    return (xu8.float() / 255.0 - m) / s


def train_and_predict(X, y, tests, seeds):
    """Returns P(star) on each test set, (n_seeds, n_test)."""
    xu8 = to_gpu(X)
    xf = xu8.float() / 255.0
    m, s = xf.mean(), xf.std()
    del xf
    x = normed(xu8, m, s)
    del xu8
    yt = torch.tensor(y)
    out = {name: [] for name in tests}
    for seed in seeds:
        torch.manual_seed(seed)
        net = models.cnn()
        models.train(net, x, yt, x[:2], yt[:2], seed=seed)
        for name, t in tests.items():
            out[name].append(s3.predict(net, normed(t, m, s)))
        del net
    del x
    torch.cuda.empty_cache()
    return {k: np.array(v) for k, v in out.items()}


def test_set(cfg, d, rng, name):
    """Run the rng on through step 3's real-star training build into its test build."""
    path = CACHE / f"{name}.npz"
    if not path.exists():
        gal = fw.galaxies_for(cfg, d)
        Xr = fw.build(cfg, gal, d["gal_tr"], d["sky_tr"], d["rs_tr"], 0, rng)
        Xt = fw.build(cfg, gal, d["gal_te"], d["sky_te"], d["rs_te"], len(d["rs_te"]), rng)
        np.savez(path, Xr=Xr[0], yr=Xr[1], Xt=Xt[0], yt=Xt[1], kt=Xt[2], Ft=Xt[3])
    return np.load(path)


def old_rung(k):
    return fw.Forward(**{name: name in OLD_SWITCHES[:k] for name in fw.SWITCHES})


def from_5_seed_run():
    """The 5-seed results for the rungs whose config is unchanged."""
    old = dict(np.load(RUNS5))
    res = {key: old[key] for key in ["yt", "kt", "Ft", "t_cut", "r2_test", "kt_clip", "Ft_clip",
                                     "yt_clip", "p_real_trained"]}
    for k in range(12):
        if old_rung(k) == fw.rung(k):
            for name in ("step3", "ff5790a"):
                res[f"p{k}_{name}"] = old[f"p{k}_{name}"]
    return res


def add(res, key, p):
    res[key] = np.concatenate([res[key], p]) if key in res else p


def n_done(res, key):
    return len(res[key]) if key in res else 0


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    rng0, d = fw.splits(star_images=True)
    state0 = rng0.bit_generator.state
    res = dict(np.load(RUNS)) if RUNS.exists() else from_5_seed_run()
    print("[reuse] rungs with seeds 0-4 already done:",
          [k for k in range(12) if n_done(res, f"p{k}_step3")], flush=True)
    tests = {}
    for k, name in [(11, "test_step3"), (6, "test_ff5790a")]:     # the test sets first
        if not (CACHE / f"{name}.npz").exists():
            rng = np.random.default_rng()
            rng.bit_generator.state = state0
            fw.sim_train_set(fw.rung(k), d, rng)
            test_set(fw.rung(k), d, rng, name)
            mem()
    tests["step3"] = to_gpu(np.load(CACHE / "test_step3.npz")["Xt"])
    tests["ff5790a"] = to_gpu(np.load(CACHE / "test_ff5790a.npz")["Xt"])
    for k in ORDER:
        done = n_done(res, f"p{k}_step3")
        ceil_done = n_done(res, "p_real_trained") if k == 11 else N_SEEDS
        if done == N_SEEDS and ceil_done == N_SEEDS:
            print(f"rung {k} already done", flush=True)
            continue
        rng = np.random.default_rng()
        rng.bit_generator.state = state0
        cfg = fw.rung(k)
        print(f"=== rung {k}: {fw.RUNG_NAMES[k]} (seeds {done}-{N_SEEDS - 1})", flush=True)
        Xs, ys, ks, Fs = fw.sim_train_set(cfg, d, rng)
        mem()
        if k == 11 and ceil_done < N_SEEDS:      # the ceiling: CNN trained on real stars
            t = np.load(CACHE / "test_step3.npz")
            add(res, "p_real_trained", train_and_predict(t["Xr"], t["yr"], tests,
                                                         range(ceil_done, N_SEEDS))["step3"])
            del t
        if done < N_SEEDS:
            for name, v in train_and_predict(Xs, ys, tests, range(done, N_SEEDS)).items():
                add(res, f"p{k}_{name}", v)
        del Xs
        acc = (res[f"p{k}_step3"][:, res["kt"] == 2] > 0.5).mean(1)
        print(f"[rung {k}] real-star accuracy by seed: {np.round(100 * acc, 1)}", flush=True)
        res["peak_rss_gb"] = mem()
        np.savez(RUNS, **res)
