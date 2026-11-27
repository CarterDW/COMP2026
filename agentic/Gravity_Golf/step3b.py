"""Step 3b: train the one-shot policy by differentiating through the physics.

    python step3b.py --check                       # checks + plot 2 (gradient growth with flight time)
    python step3b.py --run an_wide_s0              # tier 1 (T_max = 4), from scratch
    python step3b.py --run t2_an_wide_s0 --tier 2 --init results/step3b_ckpt/an_wide_s0_resume.pt --warmup 100
    python step3b.py --figures                     # plot 1: analytic gradients vs REINFORCE (PPO), both tiers

How the gradient is taken. Each shot's reward depends only on its own action a = (theta, log v0), so the
exact per-shot derivative dR/da comes from forward-mode autodiff through the leapfrog integrator: one pass
with two tangents ((1, 0) and (0, 1), the batch duplicated). Forward mode stores nothing per step, so the
10,000-step tier-2 flights need no gradient checkpointing (the plan's suggestion for reverse mode). The
network gradient is then one ordinary backward pass: d/dw sum_k dR/da_k . a_k(w).
Reward (differentiable): -d_min/D + sigmoid((r_h - d_min)/tau), tau = r_h/4 (the plan's smoothed sink).
The game score reported is still the step-3 reward (+1 sunk, else -d_min/D, -0.25 for a crash).
The policy is step 3's network (3 x 512 here, as the best REINFORCE runs); the shot is its mean action.
Like every training script it saves milestone checkpoints, a resume checkpoint every 2 min, and stops
cleanly on SIGTERM / Ctrl-C / a STOP file (then --resume).
Outputs: results/step3b_runs/<run>.csv, results/step3b_ckpt/, results/step3b_learning.png,
results/step3b_gradients.png, results/step3b_log.txt
"""
import sys, os, math, csv, time, signal, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.autograd.forward_ad as fwAD

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="an_wide_s0")
ap.add_argument("--tier", type=int, default=1, choices=[1, 2])
ap.add_argument("--updates", type=int, default=2000)
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--lr_end", type=float, default=0.1)
ap.add_argument("--width", type=int, default=512)
ap.add_argument("--depth", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--init", default="")
ap.add_argument("--warmup", type=int, default=0)
ap.add_argument("--check", action="store_true")
ap.add_argument("--figures", action="store_true")
ap.add_argument("--variance", action="store_true", help="gradient-variance diagnostic of an_wide_s0's checkpoints")
args = ap.parse_args()
sys.argv = [sys.argv[0], "--tier", str(args.tier)]          # step3's argparse sees only the tier
import step3 as s3
import golf as g
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEV, OUT = s3.DEV, "results/"
RUNS, CKPT = OUT + "step3b_runs/", OUT + "step3b_ckpt/"
os.makedirs(RUNS, exist_ok=True); os.makedirs(CKPT, exist_ok=True)
TAU = g.R_HOLE / 4
FIELDS = s3.FIELDS + ["grad_norm", "frac_nonfinite"]
LOG = []


def log(x=""):
    print(x, flush=True); LOG.append(x)


# ------------------------------------------------------------------ differentiable flight (forward mode)
def fly(c, a, tangent=None, t_max=None, dtype=torch.float32, track=False):
    """Fly shot k with action a[k] = (theta, log v0) on course row k of c (numpy dict).

    Same KDK leapfrog and event rule as golf.integrate. With `tangent` (n, 2), also returns the
    forward-mode derivative of d_min along it. With track=True, also the median over shots still in
    flight of log |dx/d(tangent)| every 50 steps (the separation growth). Returns numpy arrays.
    """
    t_max = t_max or s3.t_max()
    n = len(a)
    T = lambda z: torch.as_tensor(np.asarray(z), device=DEV, dtype=dtype)
    P, M, R, H = T(c["pos"]), T(c["mass"]), T(c["radius"]), T(c["hole"])
    a = torch.as_tensor(a, device=DEV, dtype=dtype)
    n_steps = int(round(t_max / g.DT))
    with fwAD.dual_level():
        if tangent is not None:
            a = fwAD.make_dual(a, torch.as_tensor(tangent, device=DEV, dtype=dtype))
        th = a[:, 0]                                   # wrapping doesn't change the physics or the derivative
        v = torch.exp(torch.clamp(a[:, 1], *s3.LOGV))
        x = T(g.TEE).expand(n, 2).clone()
        vel = torch.stack([v * torch.cos(th), v * torch.sin(th)], 1)
        acc, r = g._acc(x, P, M)
        alive = torch.ones(n, dtype=torch.bool, device=DEV)
        outcome = torch.zeros(n, dtype=torch.int8, device=DEV)
        t_event = torch.full((n,), n_steps * g.DT, dtype=dtype, device=DEV)
        dmin = (x - H).norm(dim=1)
        growth = []
        for s in range(1, n_steps + 1):
            vh = vel + 0.5 * g.DT * acc
            xn = x + g.DT * vh
            an, rn = g._acc(xn, P, M)
            vn = vh + 0.5 * g.DT * an
            am = alive[:, None]
            x, vel, acc, r = (torch.where(am, p, q) for p, q in ((xn, x), (vn, vel), (an, acc), (rn, r)))
            crash = alive & (fwAD.unpack_dual(r).primal < R).any(1)
            dh = (x - H).norm(dim=1)
            dmin = torch.where(alive, torch.minimum(dmin, dh), dmin)
            dhp = fwAD.unpack_dual(dh).primal
            sunk = alive & ~crash & (dhp < g.R_HOLE)
            out = alive & ~crash & ~sunk & (fwAD.unpack_dual(x).primal.abs().amax(1) > g.BOX)
            ev = crash | sunk | out
            oc = torch.where(crash, g.CRASH, torch.where(sunk, g.SUNK, torch.where(out, g.OUT, 0)))
            outcome = torch.where(ev, oc.to(torch.int8), outcome)
            t_event = torch.where(ev, torch.as_tensor(s * g.DT, dtype=dtype, device=DEV), t_event)
            alive = alive & ~ev
            if track and s % 50 == 0:
                tx = fwAD.unpack_dual(x).tangent
                k = alive & torch.isfinite(tx).all(1)
                lg = torch.log(tx[k].norm(dim=1)) if k.sum() > 20 else None
                growth.append((s * g.DT, int(k.sum()), float(lg.median()) if lg is not None else np.nan,
                               float(torch.quantile(lg, 0.9)) if lg is not None else np.nan))
            if s % 100 == 0 and not bool(alive.any()):
                break
        dm = fwAD.unpack_dual(dmin)
    res = dict(outcome=outcome.cpu().numpy(), t_event=t_event.cpu().numpy(), dmin=dm.primal.detach().cpu().numpy())
    if tangent is not None:
        res["ddmin"] = dm.tangent.detach().cpu().numpy() if dm.tangent is not None else np.zeros(n)
    if track:
        res["growth"] = np.array(growth)
    return res


@torch.no_grad()
def fly_tangent(c, a, t_max=None, dtype=torch.float32, chunk=200):
    """d_min and its gradient (n, 2) with respect to a = (theta, log v0), for training.

    The same leapfrog and events, with the tangent (variational) equations written out by hand,
    so the loop is plain tensor code and can be captured as a CUDA graph like golf.integrate_graph
    (eager forward-mode autodiff, fly(), is launch-bound at ~7 s per training update). Both tangents
    ride along each shot: dX, dV, dA are (n, 2 tangents, 2 coords). The acceleration's Jacobian
    applied to a tangent u is sum_k M_k [-u / r_k^3 + 3 d_k (d_k . u) / r_k^5], with d_k = P_k - x.
    check_tangent() compares it with fly() on the same shots.
    """
    t_max = t_max or s3.t_max()
    n = len(a)
    T = lambda z: torch.as_tensor(np.asarray(z), device=DEV, dtype=dtype)
    P, M, R, H = T(c["pos"]), T(c["mass"]), T(c["radius"]), T(c["hole"])
    a = T(a)
    n_steps = int(round(t_max / g.DT))
    dt = g.DT

    def acc_t(x, U):
        d = P - x[:, None, :]
        r2 = (d * d).sum(-1)
        r = torch.sqrt(r2)
        w3 = M / (r2 * r)
        acc = (w3[..., None] * d).sum(1)
        du = torch.einsum("nkc,njc->nkj", d, U)                                  # (n, K, tangents)
        dA = -w3.sum(1)[:, None, None] * U + 3 * torch.einsum("nk,nkc,nkj->njc", w3 / r2, d, du)
        return acc, r, dA

    th, lv = a[:, 0], torch.clamp(a[:, 1], *s3.LOGV)
    v = torch.exp(lv)
    inside = ((a[:, 1] > s3.LOGV[0]) & (a[:, 1] < s3.LOGV[1])).to(dtype)
    e = torch.stack([torch.cos(th), torch.sin(th)], 1)
    x = T(g.TEE).expand(n, 2).clone()
    vel = v[:, None] * e
    dX = torch.zeros((n, 2, 2), device=DEV, dtype=dtype)
    dV = torch.stack([v[:, None] * torch.stack([-e[:, 1], e[:, 0]], 1), (v * inside)[:, None] * e], 1)
    acc, _, dA = acc_t(x, dX)
    dmin = (x - H).norm(dim=1)
    dD = torch.zeros((n, 2), device=DEV, dtype=dtype)
    alive = torch.ones(n, dtype=torch.bool, device=DEV)
    outcome = torch.zeros(n, dtype=torch.int8, device=DEV)
    ev_step = torch.full((n,), n_steps, dtype=torch.int32, device=DEV)
    step = torch.zeros((), dtype=torch.int32, device=DEV)
    k_crash, k_sunk, k_out = (torch.tensor(k, dtype=torch.int8, device=DEV) for k in (g.CRASH, g.SUNK, g.OUT))

    def one():
        vh = vel + 0.5 * dt * acc
        dVh = dV + 0.5 * dt * dA
        xn = x + dt * vh
        dXn = dX + dt * dVh
        an, rn, dAn = acc_t(xn, dXn)
        vn = vh + 0.5 * dt * an
        dVn = dVh + 0.5 * dt * dAn
        am, am3 = alive[:, None], alive[:, None, None]
        x.copy_(torch.where(am, xn, x)); vel.copy_(torch.where(am, vn, vel)); acc.copy_(torch.where(am, an, acc))
        dX.copy_(torch.where(am3, dXn, dX)); dV.copy_(torch.where(am3, dVn, dV)); dA.copy_(torch.where(am3, dAn, dA))
        step.add_(1)
        crash = alive & (rn < R).any(1)
        rel = x - H
        dh = rel.norm(dim=1)
        better = alive & (dh < dmin)
        dD.copy_(torch.where(better[:, None], torch.einsum("nc,njc->nj", rel, dX) / dh[:, None], dD))
        dmin.copy_(torch.where(better, dh, dmin))
        sunk = alive & ~crash & (dh < g.R_HOLE)
        out = alive & ~crash & ~sunk & (x.abs().amax(1) > g.BOX)
        ev = crash | sunk | out
        oc = torch.where(crash, k_crash, torch.where(sunk, k_sunk, k_out))
        outcome.copy_(torch.where(ev, oc, outcome))
        ev_step.copy_(torch.where(ev, step, ev_step))
        alive.copy_(alive & ~ev)

    done = min(3, n_steps)
    side = torch.cuda.Stream(device=DEV)
    side.wait_stream(torch.cuda.current_stream(DEV))
    with torch.cuda.stream(side):
        for _ in range(done):
            one()
    torch.cuda.current_stream(DEV).wait_stream(side)
    if n_steps - done >= chunk:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(chunk):
                one()
        while n_steps - done >= chunk:
            graph.replay()
            done += chunk
            if not bool(alive.any()):
                done = n_steps
                break
        del graph
    if done < n_steps and bool(alive.any()):
        for _ in range(n_steps - done):
            one()
    te = (ev_step.double() * dt).cpu().numpy()
    return outcome.cpu().numpy(), dmin.cpu().numpy(), te, dD.cpu().numpy()


def dmin_grad(c, a):
    """d_min and its gradient (n, 2) with respect to (theta, log v0): (outcome, dmin, t_event, grad)."""
    return fly_tangent(c, a)


def check_tangent():
    """The CUDA-graph tangent integrator gives the same d_min gradient as forward-mode autodiff (float64)."""
    rng = np.random.default_rng(3)
    c, a = random_shots(2000, rng, (0, 1, 2))
    c = {k: v for k, v in c.items() if k != "N"}
    oc, dm, te, G = fly_tangent(c, a, t_max=g.T_MAX_TIER1, dtype=torch.float64)
    ref = [fly(c, a, np.tile(t, (len(a), 1)), t_max=g.T_MAX_TIER1, dtype=torch.float64)["ddmin"]
           for t in ([1.0, 0.0], [0.0, 1.0])]
    ref = np.stack(ref, 1)
    err = np.abs(G - ref) / np.maximum(np.abs(ref), 1e-6)
    ok = np.nanmax(err) < 1e-8
    log(f"[{'PASS' if ok else 'FAIL'}] hand-written tangent (CUDA graph) vs forward-mode autodiff, 2000 tier-1 shots, "
        f"float64: max relative difference {np.nanmax(err):.1e}")
    return ok


# ------------------------------------------------------------------ checks and plot 2
def random_shots(n, rng, N_choices=(1, 2, 3, 4)):
    cs = [g.make_courses(n // len(N_choices), N, hard=True, seed=int(rng.integers(2**62)), K=s3.K,
                         layout="relay" if N >= 2 else "uniform") for N in N_choices]
    c = g.stack_courses(*cs)
    a = np.stack([rng.uniform(-math.pi, math.pi, len(c["hole"])), rng.uniform(*s3.LOGV, len(c["hole"]))], 1)
    return c, a


def check_fd():
    """Forward-mode d(d_min)/d(theta) vs central finite differences, float64, 100 short (tier-1) shots."""
    rng = np.random.default_rng(1)
    c, _ = random_shots(400, rng, (1, 2))
    hole = c["hole"] - g.TEE                           # aim near the hole so shots fly a while
    a = np.stack([np.arctan2(hole[:, 1], hole[:, 0]) + rng.normal(0, 0.3, len(hole)),
                  rng.uniform(math.log(0.8), math.log(2.0), len(hole))], 1)[:100]
    c = {k: v[:100] for k, v in c.items() if k != "N"}
    tan = np.tile([1.0, 0.0], (100, 1))
    r = fly(c, a, tan, t_max=g.T_MAX_TIER1, dtype=torch.float64)
    h = 1e-6
    rp = fly(c, a + h * tan, t_max=g.T_MAX_TIER1, dtype=torch.float64)
    rm = fly(c, a - h * tan, t_max=g.T_MAX_TIER1, dtype=torch.float64)
    fd = (rp["dmin"] - rm["dmin"]) / (2 * h)
    same = (rp["outcome"] == rm["outcome"]) & (rp["outcome"] == r["outcome"])
    rel = np.abs(r["ddmin"] - fd) / np.maximum(np.abs(fd), 1e-3)
    ok = np.mean(rel[same] < 1e-3) >= 0.9
    log(f"[{'PASS' if ok else 'FAIL'}] autograd vs finite differences (float64, 100 tier-1 shots, h = 1e-6): "
        f"{same.sum()} keep their outcome under +-h; relative error median {np.median(rel[same]):.1e}, "
        f"{100 * np.mean(rel[same] < 1e-3):.0f}% below 1e-3, worst {rel[same].max():.1e}")
    return ok


def check_growth():
    """Plot 2: |d d_min / d theta| against flight time for random tier-2 shots, and the separation growth."""
    rng = np.random.default_rng(2)
    c, a = random_shots(16000, rng)
    c = {k: v for k, v in c.items() if k != "N"}
    tan = np.tile([1.0, 0.0], (len(a), 1))
    r = fly(c, a, tan, t_max=g.T_MAX, dtype=torch.float64, track=True)
    te, gr = r["t_event"], np.abs(r["ddmin"])
    ok_ = np.isfinite(gr) & (gr > 0)
    bins = np.arange(0, 20.0, 1.0)                     # shots still flying at T_max (t_event = 20) left out
    mid, med, p90 = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ok_ & (te >= lo) & (te < hi)
        if m.sum() >= 30:
            mid.append(0.5 * (lo + hi)); med.append(np.median(np.log(gr[m]))); p90.append(np.quantile(np.log(gr[m]), 0.9))
    mid, med, p90 = np.array(mid), np.array(med), np.array(p90)
    fit = (mid >= 3) & (mid <= 15)
    lam_med = np.polyfit(mid[fit], med[fit], 1)[0]
    lam_grad = np.polyfit(mid[fit], p90[fit], 1)[0]
    G = r["growth"]
    gm = np.isfinite(G[:, 3]) & (G[:, 0] >= 3) & (G[:, 0] <= 15) & (G[:, 1] >= 50)
    lam_sep = np.polyfit(G[gm, 0], G[gm, 3], 1)[0]
    lam_sep_med = np.polyfit(G[gm, 0], G[gm, 2], 1)[0]
    agree = lam_grad > 0 and lam_sep > 0 and abs(lam_grad - lam_sep) / max(lam_grad, lam_sep) < 0.25
    log(f"[{'PASS' if agree else 'FAIL'}] growth rates (fit t = 3-15, {len(a)} random tier-2 shots, float64), 90th "
        f"percentile: |d d_min/d theta| vs flight time {lam_grad:.2f}, separation |dx/d theta| of shots still flying "
        f"{lam_sep:.2f} per time unit. Medians: {lam_med:.2f} and {lam_sep_med:.2f}. Step 1b's escape rate was 0.30.")
    FIG_G = (mid, med, p90, fit, lam_grad, G, gm, lam_sep)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    sel = ok_ & (rng.random(len(te)) < 0.25)
    ax[0].scatter(te[sel], np.log10(gr[sel]), s=2, alpha=0.25, color="#6250d6", label="one random shot")
    ax[0].plot(mid, med / math.log(10), "o-", color="k", ms=4, label="median per unit of flight time")
    ax[0].plot(mid, p90 / math.log(10), "s-", color="#2a78d6", ms=4, label="90th percentile")
    ax[0].plot(mid[fit], (np.polyval(np.polyfit(mid[fit], p90[fit], 1), mid[fit])) / math.log(10), "-", color="#eb6834",
               lw=2, label=fr"fit to the 90th percentile: $\lambda$ = {lam_grad:.2f}")
    ax[0].axvline(g.T_MAX_TIER1, color="gray", ls=":", lw=1)
    ax[0].text(g.T_MAX_TIER1 + 0.2, ax[0].get_ylim()[0] + 0.5, "tier-1 limit", color="gray", fontsize=8)
    ax[0].set(xlabel="flight time of the shot", ylabel=r"log$_{10}$ |$\partial d_{min} / \partial\theta$|",
              title="Gradient each random shot hands back, vs its flight time")
    ax[0].legend(fontsize=8, loc="upper left")
    ax[1].plot(G[:, 0], G[:, 2] / math.log(10), "-", color="k", label=r"median log$_{10}$ |$\partial x/\partial\theta$|, shots still flying")
    ax[1].plot(G[:, 0], G[:, 3] / math.log(10), "-", color="#2a78d6", label="90th percentile")
    ax[1].plot(G[gm, 0], np.polyval(np.polyfit(G[gm, 0], G[gm, 3], 1), G[gm, 0]) / math.log(10), "--", color="#eb6834",
               label=fr"fit to the 90th percentile, $\lambda$ = {lam_sep:.2f}")
    a2 = ax[1].twinx()
    a2.semilogy(G[:, 0], G[:, 1], color="0.6", lw=1)
    a2.set_ylabel("shots still flying", color="0.5")
    ax[1].set(xlabel="time since launch", ylabel=r"log$_{10}$ separation per unit $\delta\theta$",
              title="Separation of neighboring trajectories")
    ax[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT + "step3b_gradients.png", dpi=110)
    return agree


# ------------------------------------------------------------------ training
stop_requested = False


def _stop(signum, frame):
    global stop_requested
    stop_requested = True
    print(f"\nsignal {signum}: finishing this update, saving, exiting", flush=True)


def save_resume(pol, opt, sched, upd, rng, t_used):
    torch.save(dict(model=pol.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), update=upd,
                    rng=rng.bit_generator.state, time_s=t_used, args=vars(args)), CKPT + f"{args.run}_resume.pt")


def train():
    assert args.run.startswith("t2_") == (args.tier == 2), "tier-2 run names start with t2_"
    if args.resume:
        saved = torch.load(CKPT + f"{args.run}_resume.pt", weights_only=False)["args"]
        for k, v in saved.items():
            if k not in ("run", "resume", "check", "figures"):
                setattr(args, k, v)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    pol = s3.Policy(h=args.width, depth=args.depth, sig_min=(0.01, 0.01)).to(DEV)
    params = list(pol.body.parameters()) + list(pol.mu.parameters())      # sigma and value heads are unused
    opt = torch.optim.Adam(params, lr=args.lr)
    lam = lambda u: min(1.0, (u + 1) / args.warmup if args.warmup else 1.0) * \
        (args.lr_end + (1 - args.lr_end) * 0.5 * (1 + math.cos(math.pi * min(u, args.updates) / args.updates)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    if args.init and not args.resume:                     # warm Adam moments, as in step 3's tier-2 start
        ck = torch.load(args.init, weights_only=False)
        pol.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        for grp in opt.param_groups:
            grp["initial_lr"] = args.lr
            grp["lr"] = args.lr * lam(0)
        print(f"initialized from {args.init} (update {ck['update']}, with its Adam moments)", flush=True)
    csv_path = RUNS + f"{args.run}.csv"
    start, t_used = 0, 0.0
    if args.resume:
        ck = torch.load(CKPT + f"{args.run}_resume.pt", weights_only=False)
        pol.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        start, t_used = ck["update"], ck["time_s"]
        with open(csv_path) as fh:
            rows = [r for r in csv.DictReader(fh) if int(float(r["update"])) < start]
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS); w.writeheader(); w.writerows(rows)
        print(f"resumed {args.run} at update {start}", flush=True)
    else:
        with open(csv_path, "w", newline="") as fh:
            csv.DictWriter(fh, FIELDS).writeheader()
    if os.path.exists(s3.STOP_FILE):
        os.remove(s3.STOP_FILE)
    signal.signal(signal.SIGINT, _stop); signal.signal(signal.SIGTERM, _stop)
    mile = {round(f * args.updates): f for f in s3.MILESTONES}
    t0, t_res = time.time() - t_used, time.time()
    for upd in range(start, args.updates + 1):
        name = CKPT + f"{args.run}_{round(100 * mile[upd]):03d}.pt" if upd in mile else None
        if name and not os.path.exists(name):
            torch.save(dict(model=pol.state_dict(), update=upd, args=vars(args)), name)
        if upd == args.updates:
            break
        c = s3.train_courses(rng, args.batch)
        mu, _, _ = pol(s3.observe(c))
        oc, dm, te, gdm = dmin_grad(c, mu.detach().cpu().numpy())
        bad = ~np.isfinite(gdm).all(1)
        gdm[bad] = 0.0
        sg = 1 / (1 + np.exp(-(g.R_HOLE - dm) / TAU))
        dR = (-1 / g.D_TEE_HOLE - sg * (1 - sg) / TAU)[:, None] * gdm          # dR/da per shot
        surrogate = -(torch.as_tensor(dR, dtype=torch.float32, device=DEV) * mu).sum(1).mean()
        opt.zero_grad(); surrogate.backward()
        gn = float(nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); sched.step()
        r = g.reward(oc, dm, 1.0)
        row = dict(update=upd, time_s=round(time.time() - t0, 2), score=float(r.mean()),
                   sink_rate=float(np.mean(oc == g.SUNK)), crash_rate=float(np.mean(oc == g.CRASH)),
                   dmin_miss=float(dm[oc != g.SUNK].mean()) if np.any(oc != g.SUNK) else np.nan,
                   sig_theta=np.nan, sig_logv=np.nan, value_loss=np.nan, grad_norm=gn, frac_nonfinite=float(bad.mean()))
        if upd % s3.EVAL_EVERY == 0 or upd == args.updates - 1:
            det, _, _ = s3.evaluate(pol)
            row.update({f"test_N{N}": det[N] for N in s3.TEST_NS})
            row["test_all"] = float(np.mean(list(det.values())))
            row["test_sampled_all"] = np.nan
            print(f"{args.run} update {upd:5d}  score {row['score']:+.3f}  train sink {100 * row['sink_rate']:5.2f}%  "
                  f"test 1-2 planets {50 * (det[1] + det[2]):5.1f}%  all {100 * row['test_all']:5.1f}%  "
                  f"|grad| {gn:.2e}  {row['time_s']:.0f} s", flush=True)
        with open(csv_path, "a", newline="") as fh:
            csv.DictWriter(fh, FIELDS).writerow(row)
        if time.time() - t_res > 120:
            save_resume(pol, opt, sched, upd + 1, rng, time.time() - t0); t_res = time.time()
        if stop_requested or os.path.exists(s3.STOP_FILE):
            save_resume(pol, opt, sched, upd + 1, rng, time.time() - t0)
            print(f"stopped after update {upd}; resume with: python step3b.py --run {args.run} --resume", flush=True)
            return
    save_resume(pol, opt, sched, args.updates, rng, time.time() - t0)
    print(f"{args.run} finished {args.updates} updates in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ gradient variance (the plan's first diagnostic)
def variance():
    """For tier-1 checkpoints of an_wide_s0: network gradients from 8 independent batches of 4096 courses.
    Reports their mean pairwise cosine, the signal-to-noise |mean g| / rms |g_i - mean g|, and how much of the
    per-shot |dR/da| mass the top 1% of shots carry."""
    rng = np.random.default_rng(9)
    for tag in ("000", "050", "100"):
        ck = torch.load(CKPT + f"an_wide_s0_{tag}.pt", weights_only=False)
        pol = s3.Policy(h=512, depth=3, sig_min=(0.01, 0.01)).to(DEV)
        pol.load_state_dict(ck["model"])
        params = list(pol.body.parameters()) + list(pol.mu.parameters())
        gs, top = [], []
        for _ in range(8):
            c = s3.train_courses(rng, 4096)
            mu, _, _ = pol(s3.observe(c))
            oc, dm, te, gdm = dmin_grad(c, mu.detach().cpu().numpy())
            gdm[~np.isfinite(gdm).all(1)] = 0.0
            sg = 1 / (1 + np.exp(-np.clip((g.R_HOLE - dm) / TAU, -50, 50)))
            dR = (-1 / g.D_TEE_HOLE - sg * (1 - sg) / TAU)[:, None] * gdm
            mag = np.linalg.norm(dR, axis=1)
            top.append(np.sort(mag)[-len(mag) // 100:].sum() / mag.sum())
            pol.zero_grad()
            (-(torch.as_tensor(dR, dtype=torch.float32, device=DEV) * mu).sum(1).mean()).backward()
            gs.append(torch.cat([p.grad.flatten() for p in params]).cpu().numpy())
        G = np.array(gs)
        u = G / np.linalg.norm(G, axis=1, keepdims=True)
        cos = (u @ u.T)[np.triu_indices(8, 1)].mean()
        m = G.mean(0)
        snr = np.linalg.norm(m) / np.sqrt(((G - m) ** 2).sum(1).mean())
        log(f"an_wide_s0 at update {ck['update']}: 8 batches x 4096 courses: mean pairwise cosine {cos:.2f}, "
            f"signal-to-noise {snr:.2f}, batch gradient norm {np.linalg.norm(G, axis=1).mean():.1f}; "
            f"top 1% of shots carry {100 * np.mean(top):.0f}% of the per-shot |dR/da|")
    # local minima: per-course gradient descent on the shot itself, from the final policy's shot, on missed test courses
    pol.eval()
    sel = np.flatnonzero(np.isin(s3.TEST_N, (1, 2)))
    with torch.no_grad():
        mu, _, _ = pol(s3.TEST_OBS if s3.TEST_OBS is not None else s3.observe(s3.TEST))
    a0 = mu.cpu().numpy()[sel]
    c = {k: s3.TEST[k][sel] for k in ("hole", "pos", "mass", "radius")}
    oc, dm, _, _ = dmin_grad(c, a0)
    miss = oc != g.SUNK
    cm = {k: v[miss] for k, v in c.items()}
    a = torch.tensor(a0[miss], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([a], lr=3e-3)
    ever = np.zeros(miss.sum(), bool)
    d_start = dm[miss]
    for it in range(300):
        o, d, _, gd = dmin_grad(cm, a.detach().numpy())
        ever |= o == g.SUNK
        gd[~np.isfinite(gd).all(1)] = 0.0
        sg = 1 / (1 + np.exp(-np.clip((g.R_HOLE - d) / TAU, -50, 50)))
        a.grad = torch.as_tensor(-(-1 / g.D_TEE_HOLE - sg * (1 - sg) / TAU)[:, None] * gd, dtype=torch.float32)
        opt.step()
    log(f"local minima: the final policy misses {miss.sum()} of {len(sel)} 1-2 planet test courses; 300 steps of "
        f"gradient descent on each shot alone (Adam, lr 3e-3, from the policy's shot) sink {ever.sum()} "
        f"({100 * ever.mean():.0f}%); median d_min {np.median(d_start):.3f} -> {np.median(d):.3f} (hole radius "
        f"{g.R_HOLE}). CMA-ES sinks all of them.")


# ------------------------------------------------------------------ plot 1
def read(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    d = {k: np.array([float(r[k]) if r.get(k, "") not in ("", None) else np.nan for r in rows]) for k in rows[0]}
    e = np.isfinite(d["test_N1"])
    return d["update"][e], d["time_s"][e], 50 * (d["test_N1"][e] + d["test_N2"][e]), d


def figures():
    groups = {1: ([("REINFORCE (PPO) " + r, s3.RUNS + r + ".csv") for r in ("floor_wide", "wide_s1", "wide_s2")],
                  [("analytic " + r[:-4], RUNS + r) for r in sorted(os.listdir(RUNS)) if not r.startswith("t2_")]),
              2: ([("REINFORCE (PPO) t2_wide_s1", s3.RUNS + "t2_wide_s1.csv")],
                  [("analytic " + r[:-4], RUNS + r) for r in sorted(os.listdir(RUNS)) if r.startswith("t2_")])}
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.6))
    for tier, col in ((1, 0), (2, 2)):
        rein, anal = groups[tier]
        for (lab, p), c in zip(rein, ("#9a9a9a", "#6a6a6a", "#3a3a3a")):
            if os.path.exists(p):
                u, t, s, _ = read(p)
                ax[col].plot(u, s, "-", color=c, lw=1.3, label=lab)
                if tier == 1:
                    ax[1].plot(t / 60, s, "-", color=c, lw=1.3, label=lab)
        for (lab, p), c in zip(anal, ("#eb6834", "#2a78d6")):
            u, t, s, d = read(p)
            ax[col].plot(u, s, "-", color=c, lw=2, label=lab)
            if tier == 1:
                ax[1].plot(t / 60, s, "-", color=c, lw=2, label=lab)
            log(f"{lab}: final 1-2 planets {s[-1]:.1f}% (best {s.max():.1f}%), N=3 {100 * d['test_N3'][np.isfinite(d['test_N3'])][-1]:.1f}%, "
                f"N=4 {100 * d['test_N4'][np.isfinite(d['test_N4'])][-1]:.1f}%; {d['time_s'][-1] / 60:.0f} min; "
                f"non-finite gradients in {100 * np.nanmean(d['frac_nonfinite']):.2f}% of shots")
        ax[col].set(xlabel="update", ylabel="unseen 1-2 planet courses sunk (%)", ylim=(0, 100),
                    title=f"Tier {tier} (T_max = {g.T_MAX_TIER1 if tier == 1 else g.T_MAX:g}): success vs update")
        ax[col].legend(fontsize=8, loc="lower right")
    ax[1].set(xlabel="wall-clock minutes (same GPU)", ylabel="unseen 1-2 planet courses sunk (%)", ylim=(0, 100),
              title="Tier 1: success vs training time")
    ax[1].legend(fontsize=8, loc="lower right")
    # check: updates to reach the REINFORCE level
    for tier in (1, 2):
        rein, anal = groups[tier]
        for lab, p in anal:
            u, t, s, _ = read(p)
            for rl, rp in rein:
                if not os.path.exists(rp):
                    continue
                ur, tr, sr, _ = read(rp)
                target = 0.95 * sr[-1]
                hit_a = u[np.argmax(s >= target)] if np.any(s >= target) else None
                hit_r = ur[np.argmax(sr >= target)]
                log(f"tier {tier}: {lab} reaches 95% of {rl}'s final level ({target:.1f}%) at update "
                    f"{hit_a if hit_a is not None else 'never'} vs {int(hit_r)}")
    fig.suptitle("Step 3b: backprop through the physics vs policy gradient (one shot, mean action, held-out courses)")
    fig.tight_layout()
    fig.savefig(OUT + "step3b_learning.png", dpi=110)


if __name__ == "__main__":
    if args.check:
        ok = [check_fd(), check_tangent(), check_growth()]
        log(f"{sum(ok)}/{len(ok)} checks passed")
        open(OUT + "step3b_checks_log.txt", "w").write("\n".join(LOG) + "\n")
    elif args.variance:
        variance()
        open(OUT + "step3b_variance_log.txt", "w").write("\n".join(LOG) + "\n")
    elif args.figures:
        figures()
        open(OUT + "step3b_log.txt", "w").write("\n".join(LOG) + "\n")
    else:
        train()
