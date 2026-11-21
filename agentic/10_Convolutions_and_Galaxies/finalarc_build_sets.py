"""Build the sim-star training sets of ladder rungs once and cache them (uint8 .npy), so
the training runs don't hold the raw data. Usage: python finalarc_build_sets.py CACHE k [k ...]
All rungs in one call must use the same galaxy cutouts (rungs 0-5 DR7, rungs 6-11 DR16)."""
import sys
from pathlib import Path

import numpy as np

import forward as fw

cache = Path(sys.argv[1])
cache.mkdir(parents=True, exist_ok=True)
rungs = [int(k) for k in sys.argv[2:]]
gal = {fw.rung(k).dr16_galaxies for k in rungs}
assert len(gal) == 1, "build DR7 rungs (0-5) and DR16 rungs (6-11) in separate calls"
rng0, d = fw.splits(star_images=False, galaxies="dr16" if gal.pop() else "dr7")     # host RAM
state0 = rng0.bit_generator.state
for k in rungs:
    if (cache / f"train_rung{k}_y.npy").exists():
        print(f"rung {k} cached", flush=True)
        continue
    rng = np.random.default_rng()
    rng.bit_generator.state = state0
    X = np.lib.format.open_memmap(cache / f"train_rung{k}_X.tmp.npy", "w+", np.uint8,
                                  (fw.n_sim_train(d), 120, 120, 3))     # on disk, not in RAM
    _, y, _, _ = fw.sim_train_set(fw.rung(k), d, rng, out=X)
    X.flush()
    del X
    (cache / f"train_rung{k}_X.tmp.npy").rename(cache / f"train_rung{k}_X.npy")
    np.save(cache / f"train_rung{k}_y.npy", y)
    print(f"rung {k} built", flush=True)
