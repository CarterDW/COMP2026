"""Build sim-star training sets once and cache them (uint8 .npy), so the training runs
don't hold the raw data. Usage: python finalarc_build_sets.py CACHE TAG [TAG ...] where
TAG is rungK (step-0 ladder rung K) or minus_<switch> (the full model without one switch,
step 1). A simulated test set of the same config is cached too
(test_sim_<TAG>.npz: step 3's held-out galaxies and sky, 600 sim stars, rng seed 1).
All tags in one call must use the same galaxy cutouts (DR7 or DR16), for host RAM."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

import forward as fw


def config(tag):
    if tag.startswith("rung"):
        return fw.rung(int(tag[4:]))
    assert tag.startswith("minus_") and tag[6:] in fw.SWITCHES, f"unknown tag {tag}"
    return replace(fw.FULL, **{tag[6:]: False})


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    cache.mkdir(parents=True, exist_ok=True)
    tags = sys.argv[2:]
    gal = {config(t).dr16_galaxies for t in tags}
    assert len(gal) == 1, "build DR7 and DR16 configs in separate calls"
    rng0, d = fw.splits(star_images=False, galaxies="dr16" if gal.pop() else "dr7")     # host RAM
    state0 = rng0.bit_generator.state
    for tag in tags:
        cfg = config(tag)
        if not (cache / f"train_{tag}_y.npy").exists():
            rng = np.random.default_rng()
            rng.bit_generator.state = state0
            X = np.lib.format.open_memmap(cache / f"train_{tag}_X.tmp.npy", "w+", np.uint8,
                                          (fw.n_sim_train(d), 120, 120, 3))     # on disk, not in RAM
            _, y, _, _ = fw.sim_train_set(cfg, d, rng, out=X)
            X.flush()
            del X
            (cache / f"train_{tag}_X.tmp.npy").rename(cache / f"train_{tag}_X.npy")
            np.save(cache / f"train_{tag}_y.npy", y)
        if not (cache / f"test_sim_{tag}.npz").exists():
            Xt, yt, kt, Ft = fw.build(cfg, fw.galaxies_for(cfg, d), d["gal_te"], d["sky_te"], [],
                                      len(d["rs_te"]), np.random.default_rng(1))
            np.savez(cache / f"test_sim_{tag}.npz", X=Xt, y=yt)
        print(f"{tag} cached", flush=True)
