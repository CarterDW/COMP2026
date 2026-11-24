"""Step 0: course generator and integrator checks.

Plots:  results/step0_energy.png   energy error vs time (grazing flyby, circular orbit, 4-planet shot)
        results/step0_flyby.png    deflection angle vs impact parameter against tan(d/2) = GM/(b v^2)
        results/step0_courses.png  four random hard courses with random shots, colored by outcome
Log:    results/step0_log.txt
"""
import math, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import functools
import golf as g

# steps 0-1 were run with the original flight limit T_max = 4 (the game now uses 20)
g.T_MAX = 4.0
g.simulate = functools.partial(g.simulate, t_max=g.T_MAX)

OUT = "results/"
DEV = "cuda"
F64, F32 = torch.float64, torch.float32
log_lines = []


def log(s=""):
    print(s, flush=True)
    log_lines.append(s)


def T(a, dtype=F64):
    return torch.as_tensor(np.asarray(a, float), device=DEV, dtype=dtype)


# palette: sunk / crash / out / timeout
C_SUNK, C_CRASH, C_OUT, C_TIME = "#2a78d6", "#eb6834", "#a7a59c", "#1baf7a"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})

GM, RP = 0.1, float(g.planet_radius(0.1))

# ---------------------------------------------------------------- 1. energy
log("=== 1. Energy conservation (float64, KDK leapfrog) ===")


def one_planet(n):
    P = T(np.zeros((n, 1, 2)))
    return P, T(np.full((n, 1), GM)), T(np.full((n, 1), RP))


def b_for_pericenter(rp, v0, x0):
    """Impact parameter b (start at (x0, b) moving +x at v0) giving pericenter rp."""
    b = rp
    for _ in range(50):
        E = 0.5 * v0**2 - GM / math.hypot(x0, b)
        h = rp * math.sqrt(2 * E + 2 * GM / rp)
        b = h / v0
    return b


def energy_run(P, M, R, x0, v0, dt, n_steps, hole=None, box=None):
    rec = max(1, int(round(g.DT / dt)))       # record on the same time grid for dt and dt/2
    res = g.integrate(P, M, R, x0, v0, dt=dt, n_steps=n_steps, hole=hole, box=box,
                      record_every=rec, energy=True)
    E = res["E"][0].cpu().numpy()
    tt = res["t"]
    tev = float(res["t_event"][0])
    keep = tt <= tev
    return tt[keep], np.abs(E[keep] - E[0]) / abs(E[0]), res


cases = {}
# (a) grazing flyby: pericenter 1.05 R
rp = 1.05 * RP
b = b_for_pericenter(rp, 1.0, -1.0)
P, M, R = one_planet(1)
x0, v0 = T([[-1.0, b]]), T([[1.0, 0.0]])
cases["grazing flyby, pericenter 1.05 R"] = [
    energy_run(P, M, R, x0, v0, dt, int(round(2.0 / dt))) for dt in (g.DT, g.DT / 2)]
r_peri = np.min(np.linalg.norm(cases["grazing flyby, pericenter 1.05 R"][0][2]["traj"][0].cpu().numpy(), axis=1))
log(f"grazing flyby: b = {b:.4f}, target pericenter {rp:.4f}, measured {r_peri:.4f} (on the dt record grid)")

# (b) circular orbit r = 0.3, exactly one period
rc = 0.3
vc = math.sqrt(GM / rc)
Pc = 2 * math.pi * math.sqrt(rc**3 / GM)
circ = []
for dt0 in (g.DT, g.DT / 2):
    n = int(round(Pc / dt0)); dt = Pc / n
    x0, v0 = T([[rc, 0.0]]), T([[0.0, vc]])
    res = g.integrate(P, M, R, x0, v0, dt=dt, n_steps=n, box=None, record_every=max(1, int(round(g.DT / dt0))), energy=True)
    E = res["E"][0].cpu().numpy()
    circ.append((res["t"], np.abs(E - E[0]) / abs(E[0]), res))
    closure = float((res["x"][0] - x0[0]).norm()) / rc
    log(f"circular orbit dt={dt0:.0e}: one period = {Pc:.4f}, closure |x(P)-x0|/r = {closure:.2e} "
        f"(check < 1e-4: {'PASS' if closure < 1e-4 else 'FAIL'})")
cases["circular orbit, r = 0.3"] = circ

# (c) a long-lived 4-planet shot
c4 = g.make_courses(1, 4, hard=True, seed=7)
rng = np.random.default_rng(0)
ns = 8192
th_h = math.atan2(c4["hole"][0, 1] - g.TEE[1], c4["hole"][0, 0] - g.TEE[0])
th = th_h + rng.uniform(-math.pi / 2, math.pi / 2, ns)
sp = rng.uniform(0.3, 3.0, ns)
r4 = g.simulate(c4, th, sp, dtype=F64)
oc = r4["outcome"].cpu().numpy(); te = r4["t_event"].cpu().numpy()
E0 = 0.5 * sp**2 - np.sum(c4["mass"][0] / np.linalg.norm(c4["pos"][0] - g.TEE, axis=1))
cand = np.flatnonzero((oc != g.CRASH) & (np.abs(E0) > 0.2))
i4 = cand[np.argmax(te[cand])]
log(f"4-planet shot: picked shot {i4} (theta={th[i4]:.4f}, v0={sp[i4]:.4f}), "
    f"outcome {g.OUTCOME_NAMES[oc[i4]]} at t={te[i4]:.3f}")
runs = []
for dt in (g.DT, g.DT / 2):
    Pt, Mt, Rt, Ht = (T(c4[k]) for k in ("pos", "mass", "radius", "hole"))
    x0 = T(g.TEE[None])
    v0 = T([[sp[i4] * math.cos(th[i4]), sp[i4] * math.sin(th[i4])]])
    runs.append(energy_run(Pt, Mt, Rt, x0, v0, dt, int(round(g.T_MAX / dt)), hole=Ht, box=g.BOX))
cases["4-planet shot (longest-lived non-crash)"] = runs
traj4 = runs[0][2]["traj"][0].cpu().numpy()
dsurf = np.min(np.linalg.norm(traj4[:, None, :] - c4["pos"][0][None], axis=2) / c4["radius"][0][None])
log(f"4-planet shot: closest approach to a planet = {dsurf:.2f} R")

for name, ((t1, e1, _), (t2, e2, _)) in cases.items():
    m1, m2 = e1.max(), e2.max()
    f1, f2 = e1[-1], e2[-1]
    log(f"{name}: max |dE/E| = {m1:.2e} (dt), {m2:.2e} (dt/2), ratio {m1/m2:.2f}; "
        f"final {f1:.2e} / {f2:.2e}; check max < 1e-4: {'PASS' if m1 < 1e-4 else 'FAIL'}")

fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
for ax, (name, ((t1, e1, _), (t2, e2, _))) in zip(axs, cases.items()):
    ax.semilogy(t1, np.maximum(e1, 1e-16), color=C_SUNK, lw=1.6, label=f"dt = {g.DT:.0e}")
    ax.semilogy(t2, np.maximum(e2, 1e-16), color=C_CRASH, lw=1.6, label=f"dt/2")
    ax.axhline(1e-4, color=INK2, lw=1, ls="--")
    ax.text(ax.get_xlim()[0] if False else 0.02, 1.25e-4, "1e-4 target", color=INK2, fontsize=8,
            transform=ax.get_yaxis_transform())
    ax.set_title(name, fontsize=10, color=INK)
    ax.set_xlabel("time")
    ax.set_ylim(1e-13, 1e-2)
axs[0].set_ylabel("|E(t) - E(0)| / |E(0)|")
axs[0].legend(frameon=False, loc="lower right")
fig.suptitle("Leapfrog energy error stays bounded and drops back after each close pass", color=INK)
fig.savefig(OUT + "step0_energy.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 2. flyby deflection
log("\n=== 2. Flyby deflection vs impact parameter (float64) ===")
L, v0s = 20.0, 1.0
b_min = b_for_pericenter(1.5 * RP, v0s, -L)
bs = np.geomspace(b_min, 1.0, 24)
nb = bs.size
P, M, R = one_planet(nb)
x0 = T(np.stack([np.full(nb, -L), bs], 1))
vv = T(np.tile([v0s, 0.0], (nb, 1)))
t0 = time.time()
res = g.integrate(P, M, R, x0, vv, dt=g.DT, n_steps=int(round(2 * L / v0s / g.DT)), box=None)
vf = res["v"].cpu().numpy()
crashed = int((res["outcome"] == g.CRASH).sum())
delta_meas = np.degrees(np.abs(np.arctan2(vf[:, 1], vf[:, 0])))
r0 = np.hypot(L, bs)
vinf = np.sqrt(v0s**2 - 2 * GM / r0)
binf = bs * v0s / vinf
delta_th = np.degrees(2 * np.arctan(GM / (binf * vinf**2)))
resid = delta_meas - delta_th
log(f"{nb} impact parameters b in [{b_min:.3f}, 1.0] (pericenter 1.5 R and up), start at x = -{L:.0f}; "
    f"{time.time()-t0:.1f} s; crashes: {crashed}")
log(f"deflection range {delta_meas.min():.2f} to {delta_meas.max():.2f} deg; "
    f"max |measured - analytic| = {np.abs(resid).max():.4f} deg "
    f"(check < 0.5 deg: {'PASS' if np.abs(resid).max() < 0.5 else 'FAIL'})")

fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 5.6), sharex=True, height_ratios=[3, 1.3],
                             constrained_layout=True)
bb = np.geomspace(b_min * 0.9, 1.05, 300)
vi = np.sqrt(v0s**2 - 2 * GM / np.hypot(L, bb))
a1.plot(bb, np.degrees(2 * np.arctan(GM / (bb * v0s / vi * vi**2))), color=INK2, lw=1.5,
        label=r"analytic  $\tan(\delta/2) = GM / (b\,v_\infty^2)$")
a1.plot(bs, delta_meas, "o", ms=6, color=C_SUNK, mec="white", mew=1.2, label="leapfrog, dt = 2e-3")
a1.set_xscale("log"); a1.set_ylabel("deflection angle δ (deg)")
a1.legend(frameon=False)
a1.set_title(f"One planet, M = {GM}, R = {RP:.3f}: flyby bending matches Kepler", color=INK, fontsize=10)
a2.plot(bs, resid, "o", ms=5, color=C_SUNK, mec="white", mew=1)
a2.axhline(0, color=INK2, lw=1)
a2.set_ylabel("measured − analytic\n(deg)")
a2.set_xlabel("impact parameter b")
fig.savefig(OUT + "step0_flyby.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 3. batch (torch) vs single (numba)
log("\n=== 3. Batched torch vs single-shot numba reference ===")
cs = [g.make_courses(200, N, hard=N > 0, seed=100 + N, K=4) for N in range(5)]
cc = g.stack_courses(*cs)
n = cc["hole"].shape[0]
rng = np.random.default_rng(1)
th_h = np.arctan2(cc["hole"][:, 1] - g.TEE[1], cc["hole"][:, 0] - g.TEE[0])
th = th_h + rng.uniform(-math.pi / 2, math.pi / 2, n)
sp = rng.uniform(0.3, 3.0, n)
nsteps = int(round(g.T_MAX / g.DT))


def ref(i, theta, dt=g.DT):
    return g.simulate_ref(cc["pos"][i, :, 0], cc["pos"][i, :, 1], cc["mass"][i], cc["radius"][i],
                          cc["hole"][i, 0], cc["hole"][i, 1], theta, sp[i], dt,
                          int(round(g.T_MAX / dt)), g.BOX, g.R_HOLE)


ref(0, th[0])                                     # compile
t0 = time.time()
R64 = np.array([ref(i, th[i]) for i in range(n)])
log(f"numba float64 reference: {n} shots in {time.time()-t0:.2f} s")
o_ref = R64[:, 0].astype(int)
for dtype in (F64, F32):
    rr = g.simulate(cc, th, sp, dtype=dtype)
    o = rr["outcome"].cpu().numpy().astype(int)
    dm = rr["dmin"].cpu().numpy()
    dis = np.flatnonzero(o != o_ref)
    agree = o == o_ref
    rel = np.abs(dm[agree] - R64[agree, 1]) / R64[agree, 1]
    # sensitivity of each disagreeing shot: does the float64 reference flip under theta +- 1e-6?
    sens = sum(any(int(ref(i, th[i] + s)[0]) != o_ref[i] for s in (-1e-6, 1e-6)) for i in dis)
    log(f"torch {str(dtype).split('.')[-1]} vs numba: {dis.size}/{n} outcomes differ "
        f"({100*dis.size/n:.2f}%); of those, {sens} flip under a 1e-6 nudge of theta in float64; "
        f"median rel. d_min difference where outcomes agree {np.median(rel):.1e}")
counts = {g.OUTCOME_NAMES[k]: int((o_ref == k).sum()) for k in range(4)}
log(f"reference outcome counts: {counts}")
by_N = [round(100 * float(np.mean(o_ref[200 * N:200 * (N + 1)] == g.SUNK)), 1) for N in range(5)]
log(f"random-shot sink rate (%) by N = 0..4: {by_N}")

# ---------------------------------------------------------------- 4. timestep
log("\n=== 4. Outcomes at dt vs dt/2 (torch float32, 10^4 shots) ===")
cs = [g.make_courses(2000, N, hard=N > 0, seed=200 + N, K=4) for N in range(5)]
cc2 = g.stack_courses(*cs)
n2 = cc2["hole"].shape[0]
rng = np.random.default_rng(2)
th_h = np.arctan2(cc2["hole"][:, 1], cc2["hole"][:, 0] - g.TEE[0])
th2 = th_h + rng.uniform(-math.pi / 2, math.pi / 2, n2)
sp2 = rng.uniform(0.3, 3.0, n2)
ra = g.simulate(cc2, th2, sp2, dt=g.DT)
rb = g.simulate(cc2, th2, sp2, dt=g.DT / 2)
oa, ob = ra["outcome"].cpu().numpy(), rb["outcome"].cpu().numpy()
dis = np.flatnonzero(oa != ob)
# boundary test: nudge theta by +-1e-4 at dt; a shot is "boundary" if its own outcome flips
sub = {k: (v[dis] if isinstance(v, np.ndarray) else v) for k, v in cc2.items()}
flip = np.zeros(dis.size, bool)
for s in (-1e-4, 1e-4):
    flip |= g.simulate(sub, th2[dis] + s, sp2[dis], dt=g.DT)["outcome"].cpu().numpy() != oa[dis]
dmin_a = ra["dmin"].cpu().numpy()
tunnel = np.sum((ob[dis] == g.SUNK) & (oa[dis] != g.SUNK) & ~flip & (dmin_a[dis] < g.R_HOLE + 0.01))
log(f"{dis.size}/{n2} outcomes differ ({100*dis.size/n2:.2f}%); {flip.sum()} of them flip under a "
    f"1e-4 nudge of theta (boundary/chaotic shots); {dis.size - flip.sum()} do not")
log(f"possible hole tunneling (sunk at dt/2, miss at dt, d_min within 0.01 of the rim, not boundary): {tunnel}")

# ---------------------------------------------------------------- 5. throughput
cs = g.make_courses(65536, 4, hard=True, seed=5)
th5 = rng.uniform(-math.pi, math.pi, 65536); sp5 = rng.uniform(0.3, 3.0, 65536)
warm = {k: (v[:1024] if isinstance(v, np.ndarray) else v) for k, v in cs.items()}
g.simulate(warm, th5[:1024], sp5[:1024]); torch.cuda.synchronize()
t0 = time.time()
r5 = g.simulate(cs, th5, sp5); torch.cuda.synchronize()
dt5 = time.time() - t0
log(f"\nthroughput: 65536 shots on 4-planet courses (float32, GPU, full T_max): {dt5:.2f} s "
    f"= {65536/dt5:,.0f} shots/s")

# ---------------------------------------------------------------- 6. course gallery
fig, axs = plt.subplots(1, 4, figsize=(14, 3.9), constrained_layout=True)
rng = np.random.default_rng(3)
for N, ax in zip(range(1, 5), axs):
    c = g.make_courses(1, N, hard=True, seed=40 + N)
    ns = 40
    thh = math.atan2(c["hole"][0, 1], c["hole"][0, 0] - g.TEE[0])
    th = thh + rng.uniform(-0.9, 0.9, ns); sp = rng.uniform(0.5, 2.2, ns)
    rr = g.simulate(c, th, sp, record_every=5)
    tr = rr["traj"].cpu().numpy(); oc = rr["outcome"].cpu().numpy()
    te = rr["t_event"].cpu().numpy()
    col = {g.SUNK: C_SUNK, g.CRASH: C_CRASH, g.OUT: C_OUT, g.TIMEOUT: C_TIME}
    order = np.argsort(oc == g.SUNK)               # sunk drawn last, on top
    for i in order:
        k = int(np.searchsorted(rr["t"], te[i])) + 1
        ax.plot(tr[i, :k, 0], tr[i, :k, 1], color=col[int(oc[i])],
                lw=1.8 if oc[i] == g.SUNK else 0.9, alpha=1 if oc[i] == g.SUNK else 0.7)
    for p, r in zip(c["pos"][0], c["radius"][0]):
        ax.add_patch(Circle(p, r, color="#3d3b35", zorder=3))
    ax.add_patch(Circle(c["hole"][0], g.R_HOLE, fc="white", ec=INK, lw=1.4, zorder=3))
    ax.plot(*g.TEE, "^", color=INK, ms=8, zorder=4)
    ax.set_xlim(-g.BOX, g.BOX); ax.set_ylim(-g.BOX, g.BOX); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#c9c7bf")
    cnt = {g.OUTCOME_NAMES[k]: int((oc == k).sum()) for k in range(4)}
    ax.set_title(f"{N} planet{'s' if N > 1 else ''}:  {cnt['sunk']} sunk, {cnt['crash']} crash, "
                 f"{cnt['out'] + cnt['timeout']} miss", fontsize=10, color=INK)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=C_SUNK, lw=2, label="sunk"),
                    Line2D([], [], color=C_CRASH, lw=1.2, label="crashed"),
                    Line2D([], [], color=C_OUT, lw=1.2, label="out of bounds"),
                    Line2D([], [], color=C_TIME, lw=1.2, label="timed out")],
           loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
fig.suptitle("Random hard courses, 40 random shots each (tee ▲, hole ○)", color=INK)
fig.savefig(OUT + "step0_courses.png", dpi=150, bbox_inches="tight")
plt.close(fig)

open(OUT + "step0_log.txt", "w").write("\n".join(log_lines) + "\n")
