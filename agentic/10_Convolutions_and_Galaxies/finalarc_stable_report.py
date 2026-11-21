"""Before/after table for stable training: rungs 6 and 11, the step-0 training
(models.train, 15 epochs) vs each recipe of finalarc_stable.py. Usage:
python finalarc_stable_report.py CACHE recipe [recipe ...]  -> results/finalarc_stable_log.txt
Also the 10-seed ensemble (mean P over seeds) for each, as one number."""
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "results"
EPS = 1e-6
old = np.load(OUT / "finalarc_step0_runs10.npz")
new = np.load(OUT / "finalarc_stable_runs.npz")
kt = np.load(Path(sys.argv[1]) / "test_step3.npz")["kt"]
real, gal = kt == 2, kt == 0
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def metrics(p):
    p = np.atleast_2d(p)
    q = np.clip(p, EPS, 1 - EPS)
    return {"real acc %": 100 * (p[:, real] > 0.5).mean(1), "real log-loss": -np.log(q[:, real]).mean(1),
            "real P(star)": p[:, real].mean(1), "gal acc %": 100 * (p[:, gal] < 0.5).mean(1),
            "gal log-loss": -np.log(1 - q[:, gal]).mean(1), "gal P(star)": p[:, gal].mean(1)}


say("[stable] mean +/- seed std over 10 seeds; ens = the 10-seed ensemble (mean P) as one model")
say(f"[stable] {'rung, training':28s} " + " ".join(f"{k:>20s}" for k in metrics(old["p11_step3"])))
for k in (6, 11):
    runs = [("step 0 (train, 15 ep)", old[f"p{k}_step3"])] + [(r, new[f"p{k}_{r}"]) for r in sys.argv[2:]
                                                              if f"p{k}_{r}" in new.files]
    for name, p in runs:
        m = metrics(p)
        say(f"[stable] {k:2d} {name:25s} " + " ".join(f"{v.mean():9.3g} +/- {v.std(ddof=1):7.2g}" for v in m.values()))
        e = metrics(p.mean(0))
        say(f"[stable] {k:2d} {name + ', ens':25s} " + " ".join(f"{v[0]:9.3g}            " for v in e.values()))
        if f"best{k}_{name}" in new.files:
            say(f"[stable]    best epochs: {new[f'best{k}_{name}']}; real acc per seed: "
                + " ".join(f"{a:.1f}" for a in m["real acc %"]))
for r in sys.argv[2:]:
    if f"p11_{r}" in new.files:
        say(f"[bar] {r}: 2 x seed std of the full model's real-star accuracy = "
            f"{2 * metrics(new[f'p11_{r}'])['real acc %'].std(ddof=1):.1f} points (step 0: "
            f"{2 * metrics(old['p11_step3'])['real acc %'].std(ddof=1):.1f})")
(OUT / "finalarc_stable_log.txt").write_text("\n".join(log) + "\n")
