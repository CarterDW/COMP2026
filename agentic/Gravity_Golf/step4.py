"""Step 4: a Deep Sets policy and a curriculum, trained with step 3's PPO loop.

    python step4.py --run ds_s0 --width 512 --depth 3 --lr 1e-4                  # tier 1, curriculum from N <= 1
    python step4.py --run t2_ds_s0 --tier 2 --width 512 --depth 3 --lr 1e-4 \\
        --init results/step4_ckpt/ds_s0_resume.pt --warmup 100                   # tier 2 from the tier-1 policy
    python step4.py --checks [--tier 2]       # permutation, ghost planet, policy + CMA-ES refine
    python step4.py --figures                 # plot 1 (success vs N = 0..6) and plot 2 (training, level changes)

The network: rho(sum_i gate_i phi(planet_i), hole), Zaheer et al. 2017. phi sees (dx, dy, M/0.15, R/0.07, 1)
of one planet; padding slots are masked out; gate_i = M_i / (M_i + 0.02), so a planet's say in the sum
fades with its pull and a zero-mass planet drops out (the ghost-planet check). It takes any number of
planets in any order. Policy and value each have their own phi; rho is width x depth with tanh, like step 3.
Curriculum (Bengio et al. 2009): training courses have N = 0..level planets, level starts at 1 and goes up
by one each time the held-out success at N = level passes 60% (checked at every evaluation), up to 4.
Everything else (PPO-clip, spread floor, resume, STOP, milestones, live plot) is step3.train(), with this
step's network, curriculum, test set (N = 0..6; N = 5, 6 never trained on) and output folders patched in.
Outputs: results/step4_runs/, results/step4_ckpt/, results/step4_live[_tier2].png, results/step4_success_vs_N.png,
results/step4_training.png, results/step4_log.txt, results/step4_checks_log.txt
"""
import sys, os, math, json, time, argparse
import numpy as np

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--checks", action="store_true")
ap.add_argument("--figures", action="store_true")
mine, rest = ap.parse_known_args()
tier = 2 if "--tier" in rest and rest[rest.index("--tier") + 1] == "2" else 1
if mine.checks or mine.figures:
    rest = ["--tier", str(tier)]
sys.argv = [sys.argv[0]] + rest
import torch
import torch.nn as nn
import step3 as s3
import golf as g
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/"
s3.RUNS, s3.CKPT = OUT + "step4_runs/", OUT + "step4_ckpt/"
os.makedirs(s3.RUNS, exist_ok=True); os.makedirs(s3.CKPT, exist_ok=True)
NS = (0, 1, 2, 3, 4, 5, 6)
s3.TEST = g.stack_courses(*[g.test_courses(N) if N <= 4 else
                            g.make_courses(500, N, hard=True, seed=2026 * 100 + N, K=N) for N in NS])
s3.TEST_N = np.repeat(np.array(NS), 500)
s3.TEST_NS = NS
s3.TEST_OBS = None
s3.FIELDS = ["update", "time_s", "score", "sink_rate", "crash_rate", "dmin_miss", "sig_theta", "sig_logv",
             "value_loss"] + [f"test_N{N}" for N in NS] + ["test_all", "test_sampled_all"]
LOG = []


def log(x=""):
    print(x, flush=True); LOG.append(x)


# ------------------------------------------------------------------ the Deep Sets network
class DeepSets(nn.Module):
    def __init__(self, d_in=None, h=512, sig_min=(0.0, 0.0), depth=3, h_phi=256):
        super().__init__()
        self.register_buffer("sig_min", torch.tensor(sig_min, dtype=torch.float32), persistent=False)
        phi = lambda: nn.Sequential(nn.Linear(5, h_phi), nn.Tanh(), nn.Linear(h_phi, h_phi), nn.Tanh())
        rho = lambda: [m for i in range(depth) for m in (nn.Linear(2 + h_phi if i == 0 else h, h), nn.Tanh())]
        self.phi_pi, self.phi_v = phi(), phi()
        self.body = nn.Sequential(*rho())
        self.mu = nn.Linear(h, 2)
        self.log_sig = nn.Linear(h, 2)
        self.value_rho = nn.Sequential(*rho(), nn.Linear(h, 1))
        nn.init.zeros_(self.mu.weight); nn.init.zeros_(self.mu.bias)
        nn.init.zeros_(self.log_sig.weight)
        with torch.no_grad():
            self.log_sig.bias.copy_(torch.tensor([math.log(0.6), math.log(0.5)]))

    @staticmethod
    def planets(obs):
        n = obs.shape[0]
        return obs[:, 2:].reshape(n, (obs.shape[1] - 2) // 5, 5)

    def encode(self, obs, phi):
        p = self.planets(obs)
        M = p[..., 2] * 0.15
        gate = p[..., 4] * M / (M + 0.02)
        return torch.cat([obs[:, :2], (phi(p) * gate[..., None]).sum(1)], 1)

    def forward(self, obs):
        z = self.body(self.encode(obs, self.phi_pi))
        mu = self.mu(z)
        mu = torch.stack([mu[:, 0], 0.5 * (s3.LOGV[0] + s3.LOGV[1]) + 0.5 * (s3.LOGV[1] - s3.LOGV[0]) * torch.tanh(mu[:, 1])], 1)
        sig = self.sig_min + torch.exp(torch.clamp(self.log_sig(z), -7.0, 0.7))
        return mu, sig, self.value_rho(self.encode(obs, self.phi_v)).squeeze(1)


MLP = s3.Policy
s3.Policy = DeepSets


# ------------------------------------------------------------------ the curriculum
LEVEL_FILE = lambda run: s3.RUNS + f"{run}_levels.json"
CUR = {"level": 1, "history": [], "upd": 0}


def cur_save():
    json.dump({"level": CUR["level"], "history": CUR["history"]}, open(LEVEL_FILE(s3.args.run), "w"))


def train_courses(rng, n):
    CUR["upd"] += 1
    Ns = tuple(range(CUR["level"] + 1))
    per = np.full(len(Ns), n // len(Ns)); per[: n - per.sum()] += 1
    seeds = rng.integers(0, 2**63 - 1, len(Ns))
    return g.stack_courses(*[g.make_courses(int(k), N, hard=N > 0, seed=int(sd), K=s3.K,
                                            layout="relay" if N >= 2 else "uniform") for N, k, sd in zip(Ns, per, seeds)])


_evaluate = s3.evaluate


def evaluate(pol, sampled=False, gen=None):
    det, th, v = _evaluate(pol, sampled, gen)
    if not sampled and CUR["level"] < 4 and det[CUR["level"]] >= 0.6:
        CUR["level"] += 1
        CUR["history"].append((CUR["upd"] - 1, CUR["level"]))
        cur_save()
        print(f"curriculum: test success at N = {CUR['level'] - 1} is {100 * det[CUR['level'] - 1]:.0f}%; "
              f"training now on N <= {CUR['level']} (update {CUR['upd'] - 1})", flush=True)
    return det, th, v


_draw_live = s3.draw_live
s3.draw_live = lambda path=None, planned=None: _draw_live(path or OUT + ("step4_live.png" if tier == 1 else
                                                                          "step4_live_tier2.png"), planned)


def start_training():
    a = s3.args
    if a.resume:
        CUR.update(json.load(open(LEVEL_FILE(a.run))))
        CUR["upd"] = torch.load(s3.CKPT + f"{a.run}_resume.pt", weights_only=False)["update"]
    elif a.init:
        src = os.path.basename(a.init).replace("_resume.pt", "")
        p = LEVEL_FILE(src)
        CUR["level"] = json.load(open(p))["level"] if os.path.exists(p) else 4
        CUR["history"] = [(0, CUR["level"])]
    else:
        CUR["history"] = [(0, 1)]
    cur_save()
    s3.train_courses = train_courses
    s3.evaluate = evaluate
    s3.train()


# ------------------------------------------------------------------ checks
def load(run, cls):
    ck = torch.load((s3.CKPT if cls is DeepSets else OUT + "step3_ckpt/") + f"{run}_100.pt", weights_only=False)
    a = ck["args"]
    pol = cls(h=a["width"], depth=a["depth"], sig_min=tuple(a["sig_min"])).to(s3.DEV)
    pol.load_state_dict(ck["model"])
    return pol.eval()


def obs_for(pol, c):
    o = s3.observe(c)
    return o if isinstance(pol, DeepSets) else o[:, :2 + 5 * s3.K]      # the MLP sees the 4 planets nearest the line


@torch.no_grad()
def shots(pol, c):
    mu, _, _ = pol(obs_for(pol, c))
    th, v = s3.to_shot(mu)
    return th.cpu().numpy(), v.cpu().numpy()


def checks():
    pre = "t2_" if tier == 2 else ""
    ds, mlp = load(pre + "ds_s1", DeepSets), load(pre + "wide_s1", MLP)
    c = {k: s3.TEST[k] for k in ("hole", "pos", "mass", "radius")}
    sel = np.isin(s3.TEST_N, (2, 3, 4))
    o = s3.observe(c)[sel]
    rng = np.random.default_rng(0)
    P = o[:, 2:2 + 5 * s3.K].reshape(len(o), s3.K, 5)
    perm = torch.as_tensor(rng.permutation(s3.K), device=s3.DEV)
    o_p = torch.cat([o[:, :2], P[:, perm].reshape(len(o), -1), o[:, 2 + 5 * s3.K:]], 1)
    oo = o[:, :2 + 5 * s3.K]; oo_p = o_p[:, :2 + 5 * s3.K]
    with torch.no_grad():
        d_ds = (ds(o)[0] - ds(o_p)[0]).abs().max(1).values.cpu().numpy()
        d_ml = (mlp(oo)[0] - mlp(oo_p)[0]).abs().max(1).values.cpu().numpy()
    ok1 = d_ds.max() < 1e-5
    log(f"[{'PASS' if ok1 else 'FAIL'}] permutation (first 4 planet slots shuffled, 1500 courses with 2-4 planets): "
        f"Deep Sets shot moves by at most {d_ds.max():.1e}; the MLP's by median {np.median(d_ml):.3f}, "
        f"max {d_ml.max():.2f} (rad or log v0)")
    # ghost planet: zero mass, far outside the course, in a new slot
    ghost = torch.tensor([3.0, 3.0, 0.0, 0.5, 1.0], device=s3.DEV).expand(len(o), 5)
    o_g = torch.cat([o, ghost], 1)
    with torch.no_grad():
        d_g = (ds(o)[0] - ds(o_g)[0]).abs().max().item()
    ok2 = d_g < 1e-6
    log(f"[{'PASS' if ok2 else 'FAIL'}] ghost planet (M = 0 at (3, 3), outside the course): Deep Sets shot moves by {d_g:.1e}")
    # policy + refine: CMA-ES started at the Deep Sets shot, budgets 30 and 100
    import cma
    o2 = np.load(OUT + f"step2_tier{tier}.npz")
    idx = np.flatnonzero(np.isin(s3.TEST_N, (1, 2, 3, 4)))
    th, v = shots(ds, {k: v_[idx] for k, v_ in c.items()})
    first = cma_from(c, idx, th, v, budget=100)
    for B in (1, 30, 100):
        parts = [f"N = {N}: {100 * np.mean(first[s3.TEST_N[idx] == N] <= B):.1f}%" for N in (1, 2, 3, 4)]
        log(f"policy + CMA-ES refine, budget {B} (incl. the policy's shot): " + ", ".join(parts))
    cold = [f"N = {N}: {100 * np.mean(o2['cma_first'][o2['N'] == N] <= 1000):.1f}%" for N in (1, 2, 3, 4)]
    log("cold-start CMA-ES, budget 1000 (step 2): " + ", ".join(cold))
    np.savez(OUT + f"step4_refine_tier{tier}.npz", first=first, N=s3.TEST_N[idx])
    return [ok1, ok2]


def cma_from(c, idx, th0, v0, budget, sigma0=0.02, seed=0):
    """Simulations until the first sink when CMA-ES starts at (th0, v0); the start shot counts as 1. inf if none."""
    import cma
    V = g.V_RANGE
    x0 = np.stack([th0 / math.pi, (v0 - 0.5 * (V[0] + V[1])) / (0.5 * (V[1] - V[0]))], 1)
    oc, _, _ = g.run_shots(s3.TEST, idx, th0, v0, t_max=s3.t_max())
    first = np.where(oc == g.SUNK, 1.0, np.inf)
    sims = np.ones(len(idx), int)
    opts = lambda s: {"popsize": 12, "bounds": [[-np.inf, -1], [np.inf, 1]], "verbose": -9, "seed": s}
    es = {k: cma.CMAEvolutionStrategy(x0[k], sigma0, opts(seed + k)) for k in np.flatnonzero(np.isinf(first))}
    active = list(es)
    while active:
        X = np.array([es[k].ask() for k in active])
        th = math.pi * (((X[..., 0] + 1) % 2) - 1)
        vv = 0.5 * (V[0] + V[1]) + 0.5 * (V[1] - V[0]) * np.clip(X[..., 1], -1, 1)
        oc, dm, _ = g.run_shots(s3.TEST, np.repeat(idx[active], 12), th.ravel(), vv.ravel(), t_max=s3.t_max())
        oc = oc.reshape(len(active), 12); rw = g.reward(oc, dm.reshape(len(active), 12))
        nxt = []
        for j, k in enumerate(active):
            s = np.flatnonzero(oc[j] == g.SUNK)
            if s.size:
                first[k] = sims[k] + s[0] + 1
                continue
            sims[k] += 12
            if sims[k] >= budget or es[k].stop():
                continue
            es[k].tell(list(X[j]), list(-rw[j]))
            nxt.append(k)
        active = nxt
    return first


# ------------------------------------------------------------------ figures
def figures():
    c = {k: s3.TEST[k] for k in ("hole", "pos", "mass", "radius")}
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    for t, ls in ((1, "--"), (2, "-")):
        pre = "t2_" if t == 2 else ""
        for run, cls, col, name in ((pre + "wide_s1", MLP, "#9a9a9a", "MLP (step 3)"), (pre + "ds_s1", DeepSets, "#2a78d6", "Deep Sets")):
            p = (s3.CKPT if cls is DeepSets else OUT + "step3_ckpt/") + f"{run}_100.pt"
            if not os.path.exists(p):
                continue
            pol = load(run, cls)
            th, v = shots(pol, c)
            oc, _, _ = g.run_shots(s3.TEST, np.arange(len(th)), th, v, t_max=g.T_MAX_TIER1 if t == 1 else g.T_MAX)
            sr = [100 * np.mean(oc[s3.TEST_N == N] == g.SUNK) for N in NS]
            ax[0].plot(NS, sr, ls + "o", color=col, ms=5, label=f"{name}, tier {t}")
            log(f"{run} ({name}, tier {t}): success by N = 0..6: " + ", ".join(f"{x:.1f}" for x in sr))
    ax[0].axvspan(-0.3, 4.3, color="0.93", zorder=0)
    ax[0].text(2, 3, "training range", ha="center", color="0.4", fontsize=9)
    ax[0].axhline(100, color="k", ls=":", lw=1, label="CMA-ES with 3000 shots / exhaustive (N ≤ 4)")
    ax[0].set(xlabel="planets on the course", ylabel="held-out courses sunk in one shot (%)", ylim=(0, 102),
              title="One shot, more planets than it trained on")
    ax[0].legend(fontsize=8, loc="lower left")
    import csv
    off = 0
    for run, col in (("ds_s1", "#2a78d6"), ("t2_ds_s1", "#eb6834")):
        p = s3.RUNS + f"{run}.csv"
        if not os.path.exists(p):
            continue
        rows = [r for r in csv.DictReader(open(p)) if r["test_N1"] != ""]
        u = np.array([float(r["update"]) for r in rows]) + off
        for N, lsN in ((1, ":"), (2, "-."), (3, "--"), (4, "-")):
            ax[1].plot(u, [100 * float(r[f"test_N{N}"]) for r in rows], lsN, color=col, lw=1.2, label=f"{run}, N = {N}")
        lv = json.load(open(LEVEL_FILE(run)))["history"] if os.path.exists(LEVEL_FILE(run)) else []
        for upd, level in lv[1:]:
            ax[1].axvline(upd + off, color=col, lw=0.8, alpha=0.6)
            ax[1].text(upd + off, 101, f"N ≤ {level}", color=col, fontsize=8, ha="center")
        off_next = u.max() + 1
        if run == "ds_s1":
            ax[1].axvline(off_next, color="k", lw=0.8, ls=":")
            ax[1].text(off_next, 3, " tier 2 (T_max = 20) →", fontsize=8)
            off = off_next
    ax[1].set(xlabel="update (tier 2 continues from the tier-1 run)", ylabel="held-out courses sunk (%)", ylim=(0, 108),
              title="Training with the curriculum (vertical lines: a planet added)")
    ax[1].legend(fontsize=7, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT + "step4_success_vs_N.png", dpi=110)


if __name__ == "__main__":
    if mine.checks:
        ok = checks()
        log(f"{sum(ok)}/{len(ok)} checks passed")
        open(OUT + f"step4_checks_log_tier{tier}.txt", "w").write("\n".join(LOG) + "\n")
    elif mine.figures:
        figures()
        open(OUT + "step4_log.txt", "w").write("\n".join(LOG) + "\n")
    else:
        start_training()
