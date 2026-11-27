"""Step 4b: the triple-star challenge. Sink it, and touch three stars on the way.

    python step4b.py --courses [--tier 2]       # filtered test courses + CMA-ES star baselines (budgets 30..3000)
    python step4b.py --run st_s0 --width 512 --depth 3 --lr 1e-4 --warmup 200 --updates 3000     # tier 1
    python step4b.py --run t2_st_s0 --tier 2 --width 512 --depth 3 --lr 1e-4 --warmup 100 \\
        --init results/step4b_ckpt/st_s0_resume.pt                                                  # tier 2
    python step4b.py --checks [--tier 2]        # touch detection, reward accounting, policy vs CMA-ES@3000
    python step4b.py --figures [--tier 2]       # rendered gallery + stars-touched distribution

Courses: one blocker planet on the tee-hole line (as in step 2) plus three stars, M in [0.15, 0.3], radius by the
same density law (bigger than planets), placed along the line (t in 0.15-0.85) at 0.25-0.7 to either side.
A star is touched when the shot passes within 2.5 of its radii without crashing (golf.integrate's rmin, the
closest approach to each body). Reward: 1 for a sink + 0.5 per star touched + 1.0 more if all three are touched
(bonuses only if it sinks); a miss scores -d_min/D, a crash 0.25 less, as before.
Test courses: candidates are kept only if CMA-ES (budget 3000, star objective) finds a sinking shot touching
>= 2 stars; the first 300 kept form the test set of each tier. Training courses are not filtered.
Policy: step 4's Deep Sets with a sixth per-body input, kind (0 planet, 1 star). Tier 1 starts from step 4's
ds_s1 with the new input's weights at zero (so it starts as the step-4 policy) and a fresh Adam with a 200-update
LR warm-up; tier 2 starts from tier 1. Everything else is step3.train() (PPO, spread floor, resume, STOP).
Outputs: results/step4b_runs/, step4b_ckpt/, step4b_courses_tier<t>.npz, step4b_gallery_tier<t>.png,
step4b_stars_tier<t>.png, step4b_log.txt, step4b_checks_log_tier<t>.txt
"""
import sys, os, math, csv, argparse
import numpy as np

ap = argparse.ArgumentParser(add_help=False)
for f in ("--checks", "--figures", "--courses"):
    ap.add_argument(f, action="store_true")
mine, rest = ap.parse_known_args()
tier = 2 if "--tier" in rest and rest[rest.index("--tier") + 1] == "2" else 1
if mine.checks or mine.figures or mine.courses:
    rest = ["--tier", str(tier)]
sys.argv = [sys.argv[0]] + rest
import torch
import torch.nn as nn
import step3 as s3
import golf as g
import render
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/"
s3.RUNS, s3.CKPT = OUT + "step4b_runs/", OUT + "step4b_ckpt/"
os.makedirs(s3.RUNS, exist_ok=True); os.makedirs(s3.CKPT, exist_ok=True)
STAR_M, TOUCH, K = (0.15, 0.3), 2.5, 4
BUDGETS = (30, 100, 300, 1000, 3000)
LOG = []


def log(x=""):
    print(x, flush=True); LOG.append(x)


# ------------------------------------------------------------------ courses
def make_star_courses(n, seed):
    """n courses: body 0 a blocker planet near the tee-hole line, bodies 1-3 stars. Adds 'kind' (n, 4)."""
    rng = np.random.default_rng(seed)
    c = g.make_courses(n, 1, hard=True, seed=int(rng.integers(2**62)), K=K)
    kind = np.zeros((n, K)); kind[:, 1:] = 1
    for k in range(1, K):
        need = np.ones(n, bool)
        for _ in range(10000):
            idx = np.flatnonzero(need)
            if idx.size == 0:
                break
            m = rng.uniform(*STAR_M, idx.size)
            r = g.planet_radius(m)
            seg = c["hole"][idx] - g.TEE
            u = seg / np.linalg.norm(seg, axis=1, keepdims=True)
            perp = np.stack([-u[:, 1], u[:, 0]], 1)
            p = g.TEE + rng.uniform(0.15, 0.85, (idx.size, 1)) * seg + \
                rng.choice([-1, 1], (idx.size, 1)) * rng.uniform(0.25, 0.7, (idx.size, 1)) * perp
            ok = np.all(np.abs(p) < g.BOX - r[:, None] - 0.05, axis=1)
            ok &= np.linalg.norm(p - g.TEE, axis=1) > g.CLEAR
            ok &= np.linalg.norm(p - c["hole"][idx], axis=1) > g.CLEAR
            for j in range(k):
                ok &= np.linalg.norm(p - c["pos"][idx, j], axis=1) > r + c["radius"][idx, j] + 2 * g.GAP
            a = idx[ok]
            c["pos"][a, k], c["mass"][a, k], c["radius"][a, k] = p[ok], m[ok], r[ok]
            need[a] = False
        else:
            raise RuntimeError("star placement failed")
    c["kind"] = kind
    c["N"] = None
    return c


def touches(c, rmin):
    return ((c["kind"] == 1) & (rmin < TOUCH * c["radius"])).sum(1)


def star_reward(oc, dm, nt):
    sunk = oc == g.SUNK
    return np.where(sunk, 1 + 0.5 * nt + 1.0 * (nt == 3), -dm / g.D_TEE_HOLE - 0.25 * (oc == g.CRASH))


def shoot(c, idx, th, v, t_max=None):
    oc, dm, te, rm = g.run_shots(c, idx, th, v, t_max=t_max or s3.t_max(), want_rmin=True)
    nt = touches({k: c[k][idx] for k in ("kind", "radius")}, rm)
    return oc, dm, nt, star_reward(oc, dm, nt)


def cma_star(c, budget=3000, seed=0):
    """CMA-ES on the star reward for every course; the best (reward, sunk, touches) found within each budget."""
    import cma
    V = g.V_RANGE
    n = len(c["hole"])
    rng = np.random.default_rng(seed)
    best = {B: np.full((n, 3), [-np.inf, 0, 0]) for B in BUDGETS}
    shot = np.zeros((n, 2))
    cur = np.full((n, 3), [-np.inf, 0, 0])
    opts = lambda s: {"popsize": 12, "bounds": [[-np.inf, -1], [np.inf, 1]], "verbose": -9, "seed": s}
    es = {i: cma.CMAEvolutionStrategy(rng.uniform(-1, 1, 2), 0.3, opts(1000 + i)) for i in range(n)}
    sims, active = np.zeros(n, int), list(range(n))
    while active:
        X = np.array([es[i].ask() for i in active])
        th = math.pi * (((X[..., 0] + 1) % 2) - 1)
        vv = 0.5 * (V[0] + V[1]) + 0.5 * (V[1] - V[0]) * np.clip(X[..., 1], -1, 1)
        oc, dm, nt, rw = shoot(c, np.repeat(active, 12), th.ravel(), vv.ravel())
        oc, nt, rw = (a.reshape(len(active), 12) for a in (oc, nt, rw))
        nxt = []
        for j, i in enumerate(active):
            b = int(np.argmax(rw[j]))
            if rw[j, b] > cur[i, 0]:
                cur[i] = (rw[j, b], oc[j, b] == g.SUNK, nt[j, b] if oc[j, b] == g.SUNK else 0)
                shot[i] = (th[j, b], vv[j, b])
            sims[i] += 12
            for B in BUDGETS:
                if sims[i] <= B:
                    best[B][i] = cur[i]
            es[i].tell(list(X[j]), list(-rw[j]))
            if es[i].stop():
                es[i] = cma.CMAEvolutionStrategy(rng.uniform(-1, 1, 2), 0.3, opts(1000 + i + 7919 * sims[i]))
            if sims[i] < budget:
                nxt.append(i)
        active = nxt
    return best, shot


def build_courses():
    path = OUT + f"step4b_courses_tier{tier}.npz"
    c = make_star_courses(900, seed=4242 + tier)
    best, shot = cma_star(c)
    b3 = best[3000]
    keep = np.flatnonzero((b3[:, 1] == 1) & (b3[:, 2] >= 2))[:300]
    log(f"tier {tier}: {len(c['hole'])} candidate courses; CMA-ES@3000 finds a sink on {100 * b3[:, 1].mean():.1f}%, "
        f"a sink touching >= 2 stars on {100 * np.mean((b3[:, 1] == 1) & (b3[:, 2] >= 2)):.1f}%, all three on "
        f"{100 * np.mean((b3[:, 1] == 1) & (b3[:, 2] == 3)):.1f}%; test set = the first {len(keep)} accepted")
    sel = {k: c[k][keep] for k in ("hole", "pos", "mass", "radius", "kind")}
    np.savez(path, **sel, **{f"cma_{B}": best[B][keep] for B in BUDGETS}, cma_shot=shot[keep])
    open(OUT + f"step4b_courses_log_tier{tier}.txt", "w").write("\n".join(LOG) + "\n")


def load_courses():
    d = np.load(OUT + f"step4b_courses_tier{tier}.npz")
    return {k: d[k] for k in ("hole", "pos", "mass", "radius", "kind")}, d


# ------------------------------------------------------------------ observation and network
def observe(c):
    hole = c["hole"] - g.TEE
    rel = c["pos"] - g.TEE
    present = c["mass"] > 0
    feats = np.concatenate([np.where(present[..., None], rel, 0.0), (c["mass"] / 0.15)[..., None],
                            (c["radius"] / 0.07)[..., None], present[..., None].astype(float), c["kind"][..., None]], 2)
    return torch.as_tensor(np.concatenate([hole, feats.reshape(len(hole), -1)], 1), dtype=torch.float32, device=s3.DEV)


F = 6


class DeepSetsK(nn.Module):
    """Step 4's Deep Sets, with a sixth per-body feature (kind)."""
    def __init__(self, d_in=None, h=512, sig_min=(0.0, 0.0), depth=3, h_phi=256):
        super().__init__()
        self.register_buffer("sig_min", torch.tensor(sig_min, dtype=torch.float32), persistent=False)
        phi = lambda: nn.Sequential(nn.Linear(F, h_phi), nn.Tanh(), nn.Linear(h_phi, h_phi), nn.Tanh())
        rho = lambda: [m for i in range(depth) for m in (nn.Linear(2 + h_phi if i == 0 else h, h), nn.Tanh())]
        self.phi_pi, self.phi_v = phi(), phi()
        self.body = nn.Sequential(*rho())
        self.mu = nn.Linear(h, 2)
        self.log_sig = nn.Linear(h, 2)
        self.value_rho = nn.Sequential(*rho(), nn.Linear(h, 1))

    def encode(self, obs, phi):
        p = obs[:, 2:].reshape(obs.shape[0], (obs.shape[1] - 2) // F, F)
        M = p[..., 2] * 0.15
        gate = p[..., 4] * M / (M + 0.02)
        return torch.cat([obs[:, :2], (phi(p) * gate[..., None]).sum(1)], 1)

    def forward(self, obs):
        z = self.body(self.encode(obs, self.phi_pi))
        mu = self.mu(z)
        mu = torch.stack([mu[:, 0], 0.5 * (s3.LOGV[0] + s3.LOGV[1]) + 0.5 * (s3.LOGV[1] - s3.LOGV[0]) * torch.tanh(mu[:, 1])], 1)
        sig = self.sig_min + torch.exp(torch.clamp(self.log_sig(z), -7.0, 0.7))
        return mu, sig, self.value_rho(self.encode(obs, self.phi_v)).squeeze(1)


def convert_step4(src=OUT + "step4_ckpt/ds_s1_100.pt", dst=s3.CKPT + "init_from_ds_s1.pt"):
    """Step 4's weights with a zero column for the kind input: the converted policy acts exactly like ds_s1."""
    ck = torch.load(src, weights_only=False)
    sd = dict(ck["model"])
    for k in ("phi_pi.0.weight", "phi_v.0.weight"):
        sd[k] = torch.cat([sd[k], torch.zeros(sd[k].shape[0], 1, device=sd[k].device)], 1)
    torch.save(dict(model=sd, update=ck["update"], args=ck["args"]), dst)
    return dst


# ------------------------------------------------------------------ training patches
STATS = {"upd": 0}
s3.Policy = DeepSetsK
s3.observe = observe
s3.TEST_NS = (4,)
s3.FIELDS = ["update", "time_s", "score", "sink_rate", "crash_rate", "dmin_miss", "sig_theta", "sig_logv",
             "value_loss", "test_N4", "test_all", "test_sampled_all"]


def play(c, th, v, bonus):
    oc, dm, nt, r = shoot(c, np.arange(len(th)), th.cpu().numpy(), v.cpu().numpy())
    return oc, dm, r


def train_courses(rng, n):
    STATS["upd"] += 1
    return make_star_courses(n, int(rng.integers(2**62)))


@torch.no_grad()
def evaluate(pol, sampled=False, gen=None):
    TC = STATS["test"]
    mu, sig, _ = pol(STATS["test_obs"])
    a = mu + sig * torch.randn(mu.shape, device=s3.DEV, generator=gen) if sampled else mu
    th, v = s3.to_shot(a)
    oc, dm, nt, r = shoot(TC, np.arange(len(th)), th.cpu().numpy(), v.cpu().numpy())
    sunk = oc == g.SUNK
    if not sampled:
        with open(s3.RUNS + f"{s3.args.run}_stars.csv", "a") as fh:
            fh.write(f"{STATS['upd'] - 1},{sunk.mean():.4f},{np.mean(nt * sunk):.4f},{np.mean(sunk & (nt == 3)):.4f},"
                     f"{r.mean():.4f}\n")
    return {4: float(sunk.mean())}, th.cpu().numpy(), v.cpu().numpy()


def draw_live(path=None, planned=None):
    p = s3.RUNS + f"{s3.args.run}_stars.csv"
    if not os.path.exists(p):
        return
    d = np.loadtxt(p, delimiter=",", ndmin=2)
    if len(d) < 2:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(d[:, 0], 100 * d[:, 1], "o-", ms=3, label="test courses sunk")
    ax[0].plot(d[:, 0], 100 * d[:, 3], "s-", ms=3, label="sunk touching all 3 stars")
    ax[0].set(xlabel="update", ylabel="%", title=f"{s3.args.run}, tier {tier}"); ax[0].legend(fontsize=8)
    ax[1].plot(d[:, 0], d[:, 4], "o-", ms=3, color="C2")
    ax[1].set(xlabel="update", ylabel="mean star reward (test)")
    fig.tight_layout(); fig.savefig(path or OUT + f"step4b_live_tier{tier}.png", dpi=90); plt.close(fig)


def start_training():
    a = s3.args
    TC, _ = load_courses()
    STATS["test"], STATS["test_obs"] = TC, observe(TC)
    if a.resume:
        STATS["upd"] = torch.load(s3.CKPT + f"{a.run}_resume.pt", weights_only=False)["update"]
    else:
        open(s3.RUNS + f"{a.run}_stars.csv", "w").close()
        if not a.init and tier == 1:
            a.init = convert_step4()
    s3.play, s3.train_courses, s3.evaluate, s3.draw_live = play, train_courses, evaluate, draw_live
    s3.train()


# ------------------------------------------------------------------ checks and figures
def load_pol(run):
    ck = torch.load(s3.CKPT + f"{run}_100.pt", weights_only=False)
    a = ck["args"]
    pol = DeepSetsK(h=a["width"], depth=a["depth"], sig_min=tuple(a["sig_min"])).to(s3.DEV)
    pol.load_state_dict(ck["model"])
    return pol.eval()


@torch.no_grad()
def policy_shots(pol, c):
    mu, _, _ = pol(observe(c))
    th, v = s3.to_shot(mu)
    return th.cpu().numpy(), v.cpu().numpy()


def checks():
    c, d = load_courses()
    ok = []
    # touch detection: rmin from the integrator vs the closest approach along the recorded trajectory
    rng = np.random.default_rng(1)
    idx = np.arange(60)
    th = rng.uniform(-0.6, 0.6, len(idx)); v = rng.uniform(0.8, 2.5, len(idx))
    cc = {k: c[k][idx] for k in ("hole", "pos", "mass", "radius")}
    r = g.simulate(cc, th, v, t_max=s3.t_max(), dtype=torch.float64, record_every=1, graph=False)
    tr, te, ts = r["traj"].cpu().numpy(), r["t_event"].cpu().numpy(), r["t"]
    rm = r["rmin"].cpu().numpy()
    worst, step_travel = 0.0, 0.0
    for i in range(len(idx)):
        kk = int(np.searchsorted(ts, te[i])) + 1
        dist = np.linalg.norm(tr[i, :kk, None, :] - cc["pos"][i][None], axis=-1).min(0)
        worst = max(worst, np.abs(dist - rm[i])[cc["mass"][i] > 0].max())
        step_travel = max(step_travel, np.linalg.norm(np.diff(tr[i, :kk], axis=0), axis=1).max())
    ok.append(worst <= step_travel)
    log(f"[{'PASS' if ok[-1] else 'FAIL'}] touch detection: |rmin - closest approach along the recorded path| <= "
        f"{worst:.1e} over 60 shots x 4 bodies; one step's travel is up to {step_travel:.1e}")
    # reward accounting on sample shots of each kind
    best_th, best_v = d["cma_shot"][:, 0], d["cma_shot"][:, 1]
    pol = load_pol(("t2_" if tier == 2 else "") + "st_s0")
    pth, pv = policy_shots(pol, c)
    rth = rng.uniform(-math.pi, math.pi, 3000); rv = rng.uniform(*g.V_RANGE, 3000)
    allth = np.concatenate([best_th, pth, rth]); allv = np.concatenate([best_v, pv, rv])
    ci = np.concatenate([np.arange(300), np.arange(300), rng.integers(0, 300, 3000)])
    oc, dm, nt, rw = shoot(c, ci, allth, allv)
    rows, good = [], True
    for name, m in (("sink, no star", (oc == g.SUNK) & (nt == 0)), ("sink + 1 star", (oc == g.SUNK) & (nt == 1)),
                    ("sink + 2 stars", (oc == g.SUNK) & (nt == 2)), ("sink + 3 stars", (oc == g.SUNK) & (nt == 3)),
                    ("miss touching stars", (oc != g.SUNK) & (nt > 0))):
        if not m.any():
            rows.append(f"{name}: none"); continue
        j = np.flatnonzero(m)[0]
        parts = (1.0 + 0.5 * nt[j] + (1.0 if nt[j] == 3 else 0.0)) if oc[j] == g.SUNK else \
            (-dm[j] / g.D_TEE_HOLE - (0.25 if oc[j] == g.CRASH else 0.0))
        good &= abs(parts - rw[j]) < 1e-9
        rows.append(f"{name}: reward {rw[j]:.4f} = parts {parts:.4f}")
    ok.append(good)
    log(f"[{'PASS' if good else 'FAIL'}] reward accounting: " + "; ".join(rows))
    # policy vs CMA-ES@3000, course by course
    oc, dm, nt, rw = shoot(c, np.arange(300), pth, pv)
    pol_stars = np.where(oc == g.SUNK, nt, -1)
    cma_stars = np.where(d["cma_3000"][:, 1] == 1, d["cma_3000"][:, 2], -1)
    more = np.mean(pol_stars > cma_stars)
    ok.append(more <= 0.02)
    log(f"[{'PASS' if ok[-1] else 'FAIL'}] policy vs CMA-ES@3000: the policy's sinking shot touches more stars than "
        f"CMA-ES's best on {100 * more:.1f}% of courses (noise level: <= 2%)")
    log(f"{sum(ok)}/{len(ok)} checks passed")


def figures():
    c, d = load_courses()
    run = ("t2_" if tier == 2 else "") + "st_s0"
    pol = load_pol(run)
    pth, pv = policy_shots(pol, c)
    oc, dm, nt, rw = shoot(c, np.arange(300), pth, pv)
    # plot 2: stars touched by sinking shots
    fig, ax = plt.subplots(figsize=(9, 4.4))
    groups = [(f"CMA-ES@{B}", np.where(d[f"cma_{B}"][:, 1] == 1, d[f"cma_{B}"][:, 2], -1)) for B in BUDGETS]
    groups.append(("policy, 1 shot", np.where(oc == g.SUNK, nt, -1)))
    cats = ["no sink", "sink, 0", "1 star", "2 stars", "3 stars"]
    w = 0.13
    for k, (name, st) in enumerate(groups):
        frac = [np.mean(st == -1)] + [np.mean(st == s) for s in range(4)]
        ax.bar(np.arange(5) + (k - 2.5) * w, 100 * np.array(frac), w, label=name,
               color=plt.cm.Blues(0.3 + 0.12 * k) if k < 5 else "#eb6834")
    ax.set_xticks(range(5)); ax.set_xticklabels(cats)
    ax.set(ylabel="% of 300 test courses", title=f"Stars touched by the sinking shot, tier {tier} (best found within each budget)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT + f"step4b_stars_tier{tier}.png", dpi=110); plt.close(fig)
    log(f"tier {tier} {run}: policy sinks {100 * np.mean(oc == g.SUNK):.1f}% of test courses, touching all three on "
        f"{100 * np.mean((oc == g.SUNK) & (nt == 3)):.1f}%; CMA-ES@3000: sinks {100 * d['cma_3000'][:, 1].mean():.1f}%, "
        f"all three {100 * np.mean((d['cma_3000'][:, 1] == 1) & (d['cma_3000'][:, 2] == 3)):.1f}%; CMA-ES@100: "
        f"all three {100 * np.mean((d['cma_100'][:, 1] == 1) & (d['cma_100'][:, 2] == 3)):.1f}%")
    # plot 1: gallery of the best paths (CMA-ES@3000 three-star shots and the policy's shots)
    three = np.flatnonzero((d["cma_3000"][:, 1] == 1) & (d["cma_3000"][:, 2] == 3))[:3]
    pol3 = np.lexsort((-nt, oc != g.SUNK))[:3]                   # the policy's best: sunk first, then most stars
    panels = [(i, d["cma_shot"][i, 0], d["cma_shot"][i, 1], "CMA-ES@3000") for i in three] + \
             [(i, pth[i], pv[i], "policy, one shot") for i in pol3]
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 9), facecolor=render.SKY_BOT)
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995, 0.015, 0.015)
    for ax, (i, th, v, who) in zip(axs.flat, panels):
        cc = {k: c[k][i:i + 1] for k in ("hole", "pos", "mass", "radius")}
        r = g.simulate(cc, np.array([th]), np.array([v]), t_max=s3.t_max(), dtype=g.GAME_DTYPE, record_every=4, graph=False)
        tr, te, ts, rm = r["traj"].cpu().numpy()[0], float(r["t_event"][0]), r["t"], r["rmin"].cpu().numpy()[0]
        cc["N"] = 4
        render.draw_course(ax, cc, seed=i)
        for k in range(1, 4):                                      # stars: glow, and a flash ring if touched
            x, y = c["pos"][i, k]; R = c["radius"][i, k]
            for s, al in ((9, 0.05), (5, 0.10), (2.6, 0.22)):
                ax.add_patch(plt.Circle((x, y), R * s, color="#ffe9a8", alpha=al, lw=0, zorder=5))
            ax.add_patch(plt.Circle((x, y), R * 1.1, color="#fff6d8", zorder=6))
            if rm[k] < TOUCH * R:
                ax.add_patch(plt.Circle((x, y), TOUCH * R, fill=False, color="#ffffff", lw=1.6, ls="--", zorder=6))
        kk = int(np.searchsorted(ts, te)) + 1
        render.draw_shot(ax, tr[:kk], int(r["outcome"][0]))
        n_t = int(sum(rm[k] < TOUCH * c["radius"][i, k] for k in range(1, 4)))
        render.caption(ax, f"{who}: {g.OUTCOME_NAMES[int(r['outcome'][0])]}, {n_t} star{'s' * (n_t != 1)} touched")
    for ax in list(axs.flat)[len(panels):]:
        ax.axis("off")
    fig.savefig(OUT + f"step4b_gallery_tier{tier}.png", dpi=90, facecolor=render.SKY_BOT)


if __name__ == "__main__":
    if mine.courses:
        build_courses()
    elif mine.checks:
        checks()
        open(OUT + f"step4b_checks_log_tier{tier}.txt", "w").write("\n".join(LOG) + "\n")
    elif mine.figures:
        figures()
        open(OUT + f"step4b_log_tier{tier}.txt", "w").write("\n".join(LOG) + "\n")
    else:
        start_training()
