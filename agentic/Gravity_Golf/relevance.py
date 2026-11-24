"""Planet relevance by ablation: does removing a planet change the game?

For each planet j of a course, replay a coarse (theta, v0) grid with planet j deleted and record
  influence[j]       fraction of grid shots whose outcome changes
  sink_use[j]        fraction of the course's sinking shots that no longer sink
Run as a script to measure the current uniform layout in both tiers (results/relevance_log.txt).
"""
import math
import numpy as np
import golf as g

NG = 32


def ablation(courses, t_max, ng=NG):
    """courses: n courses with K slots. Returns influence (n, K) and sink_use (n, K); NaN for empty slots."""
    n, K = courses["mass"].shape
    th = -math.pi + 2 * math.pi * (np.arange(ng) + 0.5) / ng
    v = g.V_RANGE[0] + (g.V_RANGE[1] - g.V_RANGE[0]) * (np.arange(ng) + 0.5) / ng
    TH, V = (a.ravel() for a in np.meshgrid(th, v))
    S = TH.size
    variants = [courses]
    for j in range(K):                                   # variant j+1: planet j removed
        c = {k: courses[k].copy() for k in ("hole", "pos", "mass", "radius")}
        c["mass"][:, j] = 0; c["radius"][:, j] = 0; c["pos"][:, j] = g.PAD_POS
        variants.append(c)
    big = {k: np.concatenate([c[k] for c in variants]) for k in ("hole", "pos", "mass", "radius")}
    idx = np.repeat(np.arange(big["mass"].shape[0]), S)
    oc, _, _ = g.run_shots(big, idx, np.tile(TH, big["mass"].shape[0]), np.tile(V, big["mass"].shape[0]),
                           t_max=t_max)
    oc = oc.reshape(K + 1, n, S)
    base = oc[0]
    influence = (oc[1:] != base[None]).mean(2).T                     # (n, K)
    sunk = base == g.SUNK
    nsunk = np.maximum(sunk.sum(1), 1)
    sink_use = ((oc[1:] != g.SUNK) & sunk[None]).sum(2).T / nsunk[:, None]
    empty = courses["mass"] <= 0
    influence[empty] = np.nan; sink_use[empty] = np.nan
    return influence, sink_use


if __name__ == "__main__":
    lines = []
    def log(s=""):
        print(s, flush=True); lines.append(s)
    c = g.make_courses(300, 4, hard=True, seed=555)
    for tier, t_max in ((1, g.T_MAX_TIER1), (2, g.T_MAX)):
        inf, use = ablation(c, t_max)
        # planet 0 is the blocker; 1..3 are placed uniformly in the box
        log(f"=== uniform layout, N = 4, 300 hard courses, tier {tier} (T_max = {t_max:g}), {NG}^2 grid ===")
        for name, a in (("influence (outcomes changed)", inf), ("sink use (sinks lost)", use)):
            qs = np.nanpercentile(a[:, 1:], [10, 25, 50, 75, 90])
            log(f"{name}, non-blocking planets: percentiles 10/25/50/75/90 = "
                + ", ".join(f"{100*q:.1f}%" for q in qs))
            log(f"   blocking planet median {100*np.nanmedian(a[:, 0]):.1f}%")
        for thr in (0.01, 0.02, 0.05):
            frac_planet = np.mean(inf[:, 1:] < thr)
            frac_course = np.mean((inf < thr).any(1))
            log(f"influence < {100*thr:.0f}%: {100*frac_planet:.1f}% of non-blocking planets; "
                f"{100*frac_course:.1f}% of courses have at least one such planet")
        log(f"courses where some planet is used by no sinking shot: {100*np.mean((use <= 0).any(1)):.1f}%")
        log("")
    open("results/relevance_log.txt", "w").write("\n".join(lines) + "\n")


def engagement(courses, t_max, ng=64, close=3.0):
    """Close passes of sinking shots: for each course, the fraction of its sinking grid shots that pass
    within `close` radii of >= 2 planets, the most planets any sinking shot passes, and one shot
    (theta, v0) that achieves that maximum (the longest such flight)."""
    n, K = courses["mass"].shape
    th = -math.pi + 2 * math.pi * (np.arange(ng) + 0.5) / ng
    v = g.V_RANGE[0] + (g.V_RANGE[1] - g.V_RANGE[0]) * (np.arange(ng) + 0.5) / ng
    TH, V = (a.ravel() for a in np.meshgrid(th, v))
    S = TH.size
    oc, _, te, rm = g.run_shots(courses, np.repeat(np.arange(n), S), np.tile(TH, n), np.tile(V, n),
                                t_max=t_max, want_rmin=True)
    oc, te = oc.reshape(n, S), te.reshape(n, S)
    R = np.where(courses["radius"] > 0, courses["radius"], np.inf)
    passes = (rm.reshape(n, S, K) < close * R[:, None, :]).sum(2)          # (n, S)
    sunk = oc == g.SUNK
    frac2 = np.array([np.mean(passes[i, sunk[i]] >= 2) if sunk[i].any() else np.nan for i in range(n)])
    most = np.array([passes[i, sunk[i]].max() if sunk[i].any() else -1 for i in range(n)])
    best = np.full((n, 2), np.nan)
    for i in range(n):
        if most[i] >= 0:
            j = np.flatnonzero(sunk[i] & (passes[i] == most[i]))
            j = j[np.argmax(te[i, j])]
            best[i] = (TH[j], V[j])
    return frac2, most, best, sunk.mean(1)
