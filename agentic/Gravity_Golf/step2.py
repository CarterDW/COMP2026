"""Step 2: baselines on the held-out test set (500 hard courses for each N = 0..4).

    python step2.py --tier 1      # T_max = 4  (quick)
    python step2.py --tier 2      # T_max = 20 (the game)
    python step2.py --plot        # figures from whichever tiers have been run

Baselines (all in the float32 game simulation):
  straight    aim at the hole, v0 = 1.5                                       1 shot per course
  random      uniform (theta, v0): its success rate is the sinking fraction of the 128^2 grid
  CMA-ES      cma library, popsize 12, restarts, budget 3000; we record the shot count of the first sink
  exhaustive  128^2 grid, then two levels of 16^2 local grids around the 10 best shots   ~21.5k shots

Outputs: results/step2_tier{1,2}.npz, results/step2_baselines.png, results/step2_cma_budget.png,
         results/step2_gallery_tier{1,2}.png (rendered), results/step2_log_tier{1,2}.txt
"""
import argparse, math, os, time
import numpy as np
import cma
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import golf as g

ap = argparse.ArgumentParser()
ap.add_argument("--tier", type=int, choices=[1, 2])
ap.add_argument("--plot", action="store_true")
args = ap.parse_args()
OUT = "results/"
NS = range(5)
NPER = 500
BUDGET = 3000
POP = 12
NG = 128
TH_RANGE = (-math.pi, math.pi)
V_RANGE = g.V_RANGE
log_lines = []


def log(s=""):
    print(s, flush=True)
    log_lines.append(s)


def all_courses():
    cc = g.stack_courses(*[g.test_courses(N, NPER) for N in NS])
    cc["Nidx"] = np.repeat(np.array(list(NS)), NPER)
    return cc


def grid_axes(n, lo, hi):
    return lo + (hi - lo) * (np.arange(n) + 0.5) / n


def wrap(th):
    return (th + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------------ the run for one tier
def run_tier(tier):
    t_max = g.T_MAX_TIER1 if tier == 1 else g.T_MAX
    cc = all_courses()
    nc = cc["hole"].shape[0]
    out = dict(N=cc["Nidx"])
    log(f"=== Tier {tier}: T_max = {t_max}, {nc} test courses (N = 0..4, {NPER} each) ===")
    t_all = time.time()

    # straight shot
    th_h = np.arctan2(cc["hole"][:, 1] - g.TEE[1], cc["hole"][:, 0] - g.TEE[0])
    oc, dm, _ = g.run_shots(cc, np.arange(nc), th_h, np.full(nc, 1.5), t_max=t_max)
    out["straight"] = oc == g.SUNK

    # exhaustive: grid + two refinement levels
    t0 = time.time()
    ths, vs = grid_axes(NG, *TH_RANGE), grid_axes(NG, *V_RANGE)
    TH, V = (a.ravel() for a in np.meshgrid(ths, vs))
    frac = np.zeros(nc); solved = np.zeros(nc, bool); shot = np.full((nc, 3), np.nan)
    top = np.zeros((nc, 10, 2))
    for i0 in range(0, nc, 16):                               # 16 courses = 262k shots per pass
        ii = np.arange(i0, min(i0 + 16, nc))
        idx = np.repeat(ii, TH.size)
        oc, dm, te = g.run_shots(cc, idx, np.tile(TH, ii.size), np.tile(V, ii.size), t_max=t_max)
        oc = oc.reshape(ii.size, -1); dm = dm.reshape(ii.size, -1); te = te.reshape(ii.size, -1)
        rw = g.reward(oc, dm)
        for k, i in enumerate(ii):
            s = oc[k] == g.SUNK
            frac[i] = s.mean()
            if s.any():
                j = np.flatnonzero(s)[np.argmax(te[k][s])]    # keep the longest sinking flight
                solved[i] = True; shot[i] = (TH[j], V[j], te[k, j])
            b = np.argsort(rw[k])[-10:]
            top[i] = np.stack([TH[b], V[b]], 1)
    out["grid_frac"], out["grid_solved"] = frac, solved.copy()
    cell = np.array([2 * math.pi / NG, (V_RANGE[1] - V_RANGE[0]) / NG])
    for level in (1, 2):
        todo = np.flatnonzero(~solved)
        if todo.size == 0:
            out[f"refine{level}_solved"] = solved.copy()
            continue
        u = np.linspace(-1, 1, 16)
        dU, dV = (a.ravel() for a in np.meshgrid(u, u))
        th_l = top[todo][:, :, None, 0] + dU[None, None] * cell[0]
        v_l = np.clip(top[todo][:, :, None, 1] + dV[None, None] * cell[1], *V_RANGE)
        idx = np.repeat(todo, 10 * dU.size)
        oc, dm, te = g.run_shots(cc, idx, wrap(th_l).ravel(), v_l.ravel(), t_max=t_max)
        oc = oc.reshape(todo.size, -1); rw = g.reward(oc, dm.reshape(todo.size, -1))
        te = te.reshape(todo.size, -1)
        thf, vf = wrap(th_l).reshape(todo.size, -1), v_l.reshape(todo.size, -1)
        for k, i in enumerate(todo):
            s = oc[k] == g.SUNK
            if s.any():
                j = np.flatnonzero(s)[np.argmax(te[k][s])]
                solved[i] = True; shot[i] = (thf[k, j], vf[k, j], te[k, j])
            b = np.argsort(rw[k])[-10:]
            top[i] = np.stack([thf[k, b], vf[k, b]], 1)
        cell = cell / 8
        out[f"refine{level}_solved"] = solved.copy()
    out["exh_solved"], out["exh_shot"] = solved, shot
    log(f"exhaustive search: {time.time()-t0:.0f} s")

    # random baseline, sampled directly (check against the grid fraction)
    rng = np.random.default_rng(7)
    nr = 16
    idx = np.repeat(np.arange(nc), nr)
    oc, _, _ = g.run_shots(cc, idx, rng.uniform(*TH_RANGE, idx.size), rng.uniform(*V_RANGE, idx.size), t_max=t_max)
    out["rand_frac"] = (oc == g.SUNK).reshape(nc, nr).mean(1)

    # CMA-ES
    t0 = time.time()
    first = np.full(nc, np.inf); cshot = np.full((nc, 3), np.nan); sims = np.zeros(nc, int)
    restarts = np.zeros(nc, int)
    opts = lambda seed: {"popsize": POP, "bounds": [[-np.inf, -1], [np.inf, 1]], "verbose": -9, "seed": seed}
    es = {i: cma.CMAEvolutionStrategy(rng.uniform(-1, 1, 2), 0.3, opts(1000 + i)) for i in range(nc)}
    active = list(range(nc))
    while active:
        X = np.array([es[i].ask() for i in active])                  # (na, POP, 2)
        th = math.pi * (((X[..., 0] + 1) % 2) - 1)
        v = 0.5 * (V_RANGE[0] + V_RANGE[1]) + 0.5 * (V_RANGE[1] - V_RANGE[0]) * np.clip(X[..., 1], -1, 1)
        oc, dm, te = g.run_shots(cc, np.repeat(active, POP), th.ravel(), v.ravel(), t_max=t_max)
        oc = oc.reshape(len(active), POP); rw = g.reward(oc, dm.reshape(len(active), POP))
        te = te.reshape(len(active), POP)
        nxt = []
        for k, i in enumerate(active):
            s = np.flatnonzero(oc[k] == g.SUNK)
            if s.size:
                first[i] = sims[i] + s[0] + 1
                cshot[i] = (th[k, s[0]], v[k, s[0]], te[k, s[0]])
                continue
            sims[i] += POP
            if sims[i] >= BUDGET:
                continue
            es[i].tell(list(X[k]), list(-rw[k]))
            if es[i].stop():
                restarts[i] += 1
                es[i] = cma.CMAEvolutionStrategy(rng.uniform(-1, 1, 2), 0.3,
                                                 opts(1000 + i + 100000 * restarts[i]))
            nxt.append(i)
        active = nxt
    out["cma_first"], out["cma_shot"], out["cma_restarts"] = first, cshot, restarts
    log(f"CMA-ES: {time.time()-t0:.0f} s; restarts per unsolved course (median): "
        f"{np.median(restarts[np.isinf(first)]) if np.isinf(first).any() else 0}")
    log(f"tier {tier} total: {time.time()-t_all:.0f} s")
    np.savez_compressed(OUT + f"step2_tier{tier}.npz", **out)
    report(tier, out)
    open(OUT + f"step2_log_tier{tier}.txt", "w").write("\n".join(log_lines) + "\n")


def report(tier, o):
    N = o["N"]
    log(f"\n--- tier {tier}: success rates (%) by N ---")
    log("N   straight  random(grid)  random(16 shots)   " +
        "  ".join(f"CMA@{b}" for b in (30, 100, 300, 1000, 3000)) + "   grid  +refine  exhaustive  either")
    for n in NS:
        m = N == n
        cmab = [100 * np.mean(o["cma_first"][m] <= b) for b in (30, 100, 300, 1000, 3000)]
        either = o["exh_solved"][m] | np.isfinite(o["cma_first"][m])
        log(f"{n}   {100*o['straight'][m].mean():6.1f}    {100*o['grid_frac'][m].mean():8.2f}     "
            f"{100*o['rand_frac'][m].mean():8.2f}          " + "  ".join(f"{c:6.1f}" for c in cmab) +
            f"   {100*o['grid_solved'][m].mean():5.1f}  {100*o['refine1_solved'][m].mean():5.1f}"
            f"   {100*o['exh_solved'][m].mean():6.1f}     {100*either.mean():5.1f}")
    log("\n--- checks ---")
    m0 = N == 0
    log(f"N = 0: straight {100*o['straight'][m0].mean():.1f}%, CMA@3000 {100*np.isfinite(o['cma_first'][m0]).mean():.1f}%, "
        f"exhaustive {100*o['exh_solved'][m0].mean():.1f}%  (expect ~100%)")
    for n in NS:
        m = N == n
        a, b = o["grid_frac"][m].mean(), o["rand_frac"][m].mean()
        se = math.sqrt(max(b * (1 - b), 1e-12) / (16 * m.sum()))
        log(f"N = {n}: random shot sinks {100*b:.2f}% (16/course) vs grid fraction {100*a:.2f}%: "
            f"z = {(b-a)/se:+.1f}")
    for n in NS:
        m = N == n
        cm = np.isfinite(o["cma_first"][m]); ex = o["exh_solved"][m]
        log(f"N = {n}: unsolved by exhaustive {np.sum(~ex)}, by CMA@3000 {np.sum(~cm)}, by both {np.sum(~ex & ~cm)}; "
            f"CMA-only {np.sum(cm & ~ex)}, exhaustive-only {np.sum(ex & ~cm)}")


# ------------------------------------------------------------------ figures
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})
BUDGETS = (30, 100, 300, 1000, 3000)
CMA_RAMP = ["#bcd6f5", "#86b5ea", "#4f93dd", "#2a78d6", "#174a8a"]
N_RAMP = ["#9ec5f0", "#5f9fe4", "#2a78d6", "#1d5aa6", "#123a6e"]


def binom_err(p, n):
    return np.sqrt(np.maximum(p * (1 - p), 0) / n)


def figures():
    tiers = [t for t in (1, 2) if os.path.exists(OUT + f"step2_tier{t}.npz")]
    data = {t: dict(np.load(OUT + f"step2_tier{t}.npz")) for t in tiers}
    tmax = {1: g.T_MAX_TIER1, 2: g.T_MAX}

    fig, axs = plt.subplots(1, len(tiers), figsize=(6.5 * len(tiers), 4.8), squeeze=False,
                            constrained_layout=True, sharey=True)
    for ax, t in zip(axs[0], tiers):
        o = data[t]; Ns = np.array(list(NS)); n = NPER
        def series(f):
            return np.array([f(o["N"] == k) for k in NS])
        either = o["exh_solved"] | np.isfinite(o["cma_first"])
        rows = [("exhaustive or CMA (solvable)", series(lambda m: either[m].mean()), INK, "--", "s"),
                *[(f"CMA-ES, {b} shots", series(lambda m, b=b: np.mean(o["cma_first"][m] <= b)), c, "-", "o")
                  for b, c in zip(BUDGETS, CMA_RAMP)],
                ("straight at the hole", series(lambda m: o["straight"][m].mean()), "#eb6834", "-", "D"),
                ("one random shot", series(lambda m: o["grid_frac"][m].mean()), "#a7a59c", "-", "v")]
        for lab, p, c, ls, mk in rows:
            ax.errorbar(Ns, 100 * p, yerr=100 * binom_err(p, n), color=c, ls=ls, marker=mk, ms=6,
                        lw=1.8, capsize=2, mec="white", mew=1, label=lab)
        ax.set_xticks(Ns); ax.set_xlabel("planets on the course")
        ax.set_title(f"Tier {t} (T_max = {tmax[t]:g}): {NPER} hard courses per N", color=INK, loc="left")
        ax.grid(True, color="#e4e3df", lw=0.6)
        ax.set_ylim(-3, 103)
    axs[0, 0].set_ylabel("courses sunk (%)")
    axs[0, -1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(OUT + "step2_baselines.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, len(tiers), figsize=(6.5 * len(tiers), 4.6), squeeze=False,
                            constrained_layout=True, sharey=True)
    bb = np.unique(np.round(np.geomspace(POP, BUDGET, 60) / POP).astype(int) * POP)
    for ax, t in zip(axs[0], tiers):
        o = data[t]
        for k, c in zip(NS, N_RAMP):
            m = o["N"] == k
            p = np.array([np.mean(o["cma_first"][m] <= b) for b in bb])
            ax.semilogx(bb, 100 * p, color=c, lw=2, label=f"{k} planet{'s' if k != 1 else ''}")
            ceil = 100 * o["exh_solved"][m].mean()
            ax.axhline(ceil, color=c, lw=1, ls="--", alpha=0.8)
        ax.set_xlim(POP, BUDGET * 1.1)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax.set_xlabel("shots simulated per course (CMA-ES budget)")
        ax.set_title(f"Tier {t} (T_max = {tmax[t]:g}): CMA-ES vs budget; dashed = exhaustive (~21.5k shots)",
                     color=INK, loc="left", fontsize=9.5)
        ax.grid(True, which="major", color="#e4e3df", lw=0.6)
    axs[0, 0].set_ylabel("courses sunk (%)")
    fig.savefig(OUT + "step2_cma_budget.png", dpi=150)
    plt.close(fig)

    import torch, render
    for t in tiers:
        o = data[t]
        cc = all_courses()
        fig, axs = plt.subplots(2, 2, figsize=(10, 10), facecolor=render.SKY_BOT)
        fig.subplots_adjust(0.005, 0.005, 0.995, 0.995, 0.01, 0.01)
        for ax, k in zip(axs.ravel(), (1, 2, 3, 4)):
            m = np.flatnonzero((o["N"] == k) & o["exh_solved"] & ~o["straight"])
            i = m[np.argmax(o["exh_shot"][m, 2])]                  # the longest sinking flight
            c = {key: cc[key][i:i + 1] for key in ("hole", "pos", "mass", "radius")}
            c["N"] = k
            th_h = math.atan2(c["hole"][0, 1], c["hole"][0, 0] - g.TEE[0])
            shots = [(th_h, 1.5), tuple(o["exh_shot"][i, :2])]
            r = g.simulate(c, np.array([s[0] for s in shots]), np.array([s[1] for s in shots]),
                           t_max=tmax[t], dtype=g.GAME_DTYPE, record_every=4)
            tr, te, ts = r["traj"].cpu().numpy(), r["t_event"].cpu().numpy(), r["t"]
            render.draw_course(ax, c, seed=10 * t + k)
            for j in (0, 1):
                kk = int(np.searchsorted(ts, te[j])) + 1
                render.draw_shot(ax, tr[j, :kk], int(r["outcome"][j]), width=1.6 if j == 0 else 2.4)
            render.caption(ax, f"{k} planet{'s' if k > 1 else ''} · straight shot: "
                               f"{g.OUTCOME_NAMES[int(r['outcome'][0])]} · search: sunk after a "
                               f"{te[1]:.1f}-unit flight")
        fig.savefig(OUT + f"step2_gallery_tier{t}.png", dpi=110, facecolor=render.SKY_BOT)
        plt.close(fig)


if __name__ == "__main__":
    if args.tier:
        run_tier(args.tier)
    figures()
