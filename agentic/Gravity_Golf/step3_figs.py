"""Step 3 figures and checks from the saved runs (works on finished or stopped runs).

    python step3_figs.py [--tier 2] [RUN ...]   # all runs of the tier in results/step3_runs/ (tier 2: the t2_ runs)

Plots: results/step3_learning.png         final learning curves (same layout as the live plot)
       results/step3_strip_<run>.png      4 test courses x milestone checkpoints, rendered
Log:   results/step3_log.txt
"""
import sys, os, math, glob
import numpy as np
import torch
TIER = 2 if "--tier" in sys.argv and sys.argv[sys.argv.index("--tier") + 1] == "2" else 1
ONLY = [a for a in sys.argv[1:] if a not in ("--tier", "1", "2")]   # optional: run names to draw (default: all)
sys.argv = sys.argv[:1] + ["--tier", str(TIER)]                       # step3's argparse sees only the tier
import step3 as s3
import golf as g
import render
import matplotlib.pyplot as plt

OUT = "results/"
lines = []
def log(x=""):
    print(x, flush=True); lines.append(x)

s3.draw_live(OUT + ("step3_learning.png" if TIER == 1 else "step3_learning_tier2.png"), planned=s3.args.updates)
runs = sorted(os.path.basename(p)[:-4] for p in glob.glob(s3.RUNS + "*.csv"))
runs = [r for r in runs if (not ONLY or r in ONLY) and r.startswith("t2_") == (TIER == 2)]
data = s3.read_runs()

# fixed showcase courses: the first test course with N = 1..4 that the straight shot can't sink
o2 = np.load(OUT + f"step2_tier{TIER}.npz")
show = [int(np.flatnonzero((s3.TEST_N == N) & ~o2["straight"])[0]) for N in (1, 2, 3, 4)]

for run in runs:
    d = data[run]
    e = ~np.isnan(d["test_all"])
    log(f"=== {run}: {int(d['update'][-1]) + 1} updates, {d['time_s'][-1]:.0f} s ===")
    last = np.flatnonzero(e)[-1]
    log("test success, deterministic shot (%): " +
        ", ".join(f"N={N}: {100*d[f'test_N{N}'][last]:.1f}" for N in s3.TEST_NS) +
        f"; all: {100*d['test_all'][last]:.1f}; sampled: {100*d['test_sampled_all'][last]:.1f}")
    log(f"best eval: {100*np.nanmax(d['test_all']):.1f}% at update {int(d['update'][e][np.nanargmax(d['test_all'][e])])}")
    log(f"final sigma_theta {d['sig_theta'][-1]:.4f} rad ({math.degrees(d['sig_theta'][-1]):.2f} deg), "
        f"sigma_logv {d['sig_logv'][-1]:.4f}; training sink rate (last 50) {100*np.mean(d['sink_rate'][-50:]):.1f}%")
    ok = np.all(d["test_all"][e] + 0.02 >= d["test_sampled_all"][e])
    log(f"check, deterministic >= sampled (within 2 points) at every eval: {'PASS' if ok else 'FAIL'}")

    ck_args = torch.load(s3.CKPT + f"{run}_000.pt", weights_only=False)["args"] if os.path.exists(s3.CKPT + f"{run}_000.pt") else {}
    pol = s3.Policy(h=ck_args.get("width", 256), depth=ck_args.get("depth", 2),        # the run's own network
                    sig_min=tuple(ck_args.get("sig_min", (0.0, 0.0)))).to(s3.DEV)       # and spread floor
    final = s3.CKPT + f"{run}_100.pt"
    if os.path.exists(final):
        pol.load_state_dict(torch.load(final, weights_only=False)["model"])
        _, th, v = s3.evaluate(pol)
        m0 = s3.TEST_N == 0
        hole = s3.TEST["hole"][m0] - g.TEE
        th_h = np.arctan2(hole[:, 1], hole[:, 0])
        hw = np.arcsin(g.R_HOLE / np.linalg.norm(hole, axis=1))
        err = np.abs((th[m0] - th_h + math.pi) % (2 * math.pi) - math.pi)
        log(f"check, N = 0: aim within the hole's half-width on {100*np.mean(err < hw):.1f}% of courses "
            f"(median error {math.degrees(np.median(err)):.3f} deg vs half-width {math.degrees(np.median(hw)):.3f})")

    # milestone strip
    cks = [(f, s3.CKPT + f"{run}_{round(100*f):03d}.pt") for f in s3.MILESTONES]
    cks = [(f, p) for f, p in cks if os.path.exists(p)]
    fig, axs = plt.subplots(len(show), len(cks), figsize=(3.1 * len(cks), 3.1 * len(show)),
                            facecolor=render.SKY_BOT, squeeze=False)
    fig.subplots_adjust(0.003, 0.003, 0.997, 0.997, 0.012, 0.012)
    gen = torch.Generator(device=s3.DEV)
    for col, (f, p) in enumerate(cks):
        ck = torch.load(p, weights_only=False)
        pol.load_state_dict(ck["model"])
        for row, i in enumerate(show):
            c = {k: s3.TEST[k][i:i + 1] for k in ("hole", "pos", "mass", "radius")}
            with torch.no_grad():
                mu, sig, _ = pol(s3.observe(c))
                gen.manual_seed(row)
                a = torch.cat([mu, mu + sig * torch.randn((6, 2), device=s3.DEV, generator=gen)])
                th, v = s3.to_shot(a)
            cc = {k: np.repeat(c[k], 7, 0) for k in c}
            r = g.simulate(cc, th.cpu().numpy(), v.cpu().numpy(), t_max=s3.t_max(), dtype=g.GAME_DTYPE,
                           record_every=4)
            tr, te, ts = r["traj"].cpu().numpy(), r["t_event"].cpu().numpy(), r["t"]
            ax = axs[row, col]
            c["N"] = int(s3.TEST_N[i])
            render.draw_course(ax, c, seed=100 + row)
            for j in list(range(1, 7)) + [0]:                     # sampled shots faint, the policy's shot on top
                kk = int(np.searchsorted(ts, te[j])) + 1
                render.draw_shot(ax, tr[j, :kk], int(r["outcome"][j]), width=2.2 if j == 0 else 0.7,
                                 fade=j == 0)
            label = f"update {ck['update']} ({round(100*f)}%)" if row == 0 else ""
            beyond = " · beyond training" if s3.TEST_N[i] > max(s3.TRAIN_NS) else ""
            render.caption(ax, f"{label}\n{s3.TEST_N[i]} planets{beyond} · {g.OUTCOME_NAMES[int(r['outcome'][0])]}"
                           if label else f"{s3.TEST_N[i]} planets{beyond} · {g.OUTCOME_NAMES[int(r['outcome'][0])]}")
    fig.savefig(OUT + f"step3_strip_{run}.png", dpi=85, facecolor=render.SKY_BOT)
    plt.close(fig)
    log("")
name = f"step3_log_{'_'.join(ONLY)}.txt" if ONLY else ("step3_log.txt" if TIER == 1 else "step3_log_tier2.txt")
open(OUT + name, "w").write("\n".join(lines) + "\n")
