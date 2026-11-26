"""Step 3: one-shot policy trained with REINFORCE.

    python step3.py --run b1 --bonus 1            # train (tier 1 by default)
    python step3.py --run b5 --bonus 5
    python step3.py --run b1 --resume             # continue a stopped run exactly
    python step3.py --figures                     # final figures from whatever runs exist
    python step3.py --run t2_wide_s1 --tier 2 --init results/step3_ckpt/wide_s1_resume.pt --width 512 --depth 3 --lr 1e-4 --warmup 100
                                                  # tier 2 (T_max = 20) from a tier-1 policy; tier-2 run names
                                                  # start with "t2_" and get their own figures (--figures --tier 2)
    touch STOP                                    # every running job saves and exits (or Ctrl-C); the next
                                                  # start removes the file

The policy sees the course (hole + up to 4 planets relative to the tee) and outputs a Gaussian over
(theta, log v0). Each update: 4096 fresh courses, one sampled shot each, REINFORCE with a learned value
baseline. Everything except course generation runs on the GPU.

Files (per run):  results/step3_runs/<run>.csv              one row per update, eval columns every 50
                  results/step3_ckpt/<run>_{000,033,050,075,100}.pt   milestone checkpoints
                  results/step3_ckpt/<run>_resume.pt         rolling resume checkpoint (~2 min)
                  results/step3_live.png                     redrawn every ~30 s while training
"""
import argparse, csv, math, os, signal, time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import golf as g

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="b1")
ap.add_argument("--bonus", type=float, default=1.0)
ap.add_argument("--tier", type=int, default=1, choices=[1, 2])
ap.add_argument("--updates", type=int, default=2000)
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--lr_end", type=float, default=0.1, help="final LR as a fraction of --lr (cosine decay)")
ap.add_argument("--epochs", type=int, default=4, help="passes over each batch (1 = plain REINFORCE)")
ap.add_argument("--minibatch", type=int, default=1024)
ap.add_argument("--clip", type=float, default=0.2, help="PPO ratio clip (huge = no clipping)")
ap.add_argument("--width", type=int, default=256, help="hidden units per layer")
ap.add_argument("--depth", type=int, default=2, help="hidden layers (policy and value nets)")
ap.add_argument("--sig_min", type=float, nargs=2, default=[0.01, 0.01],
                help="floor on the policy's spread in (theta [rad], log v0); 0 0 = no floor (runs before 2026-11-24 13:00)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--init", default="", help="start from this checkpoint's policy (same width and depth); a *_resume.pt "
                                        "also brings Adam's moment estimates")
ap.add_argument("--warmup", type=int, default=0, help="linear LR warmup over this many updates (for --init)")
ap.add_argument("--figures", action="store_true")
args = ap.parse_args()

DEV = "cuda"
OUT = "results/"
RUNS, CKPT = OUT + "step3_runs/", OUT + "step3_ckpt/"
os.makedirs(RUNS, exist_ok=True); os.makedirs(CKPT, exist_ok=True)
K = 4                                    # planet slots the policy sees
TRAIN_NS = (0, 1, 2)
TEST_NS = (0, 1, 2, 3, 4)
EVAL_EVERY = 50
LIVE_EVERY, RESUME_EVERY = 30.0, 120.0
MILESTONES = (0.0, 1 / 3, 0.5, 0.75, 1.0)
LOGV = (math.log(g.V_RANGE[0]), math.log(g.V_RANGE[1]))
STOP_FILE = "STOP"


# ------------------------------------------------------------------ observation and policy
def observe(c):
    """(n, 2 + 5K) features: hole - tee, then per planet (dx, dy, M/0.15, R/0.07, present),
    planets sorted by distance to the tee-hole line (padding last)."""
    hole = c["hole"] - g.TEE
    rel = c["pos"] - g.TEE
    u = hole / np.linalg.norm(hole, axis=1, keepdims=True)
    dist = np.abs(rel[..., 0] * u[:, None, 1] - rel[..., 1] * u[:, None, 0])
    present = c["mass"] > 0
    dist = np.where(present, dist, np.inf)
    o = np.argsort(dist, axis=1)
    take = lambda a: np.take_along_axis(a, o if a.ndim == 2 else o[..., None], 1)
    rel, m, r, pr = take(np.where(present[..., None], rel, 0.0)), take(c["mass"]), take(c["radius"]), take(present)
    feats = np.concatenate([rel, (m / 0.15)[..., None], (r / 0.07)[..., None], pr[..., None].astype(float)], 2)
    return torch.as_tensor(np.concatenate([hole, feats.reshape(len(hole), -1)], 1), dtype=torch.float32, device=DEV)


class Policy(nn.Module):
    def __init__(self, d_in=2 + 5 * K, h=256, sig_min=(0.0, 0.0), depth=2):
        super().__init__()
        # the spread can't shrink below sig_min, so the policy keeps exploring (not saved in checkpoints;
        # runs record it in their args)
        self.register_buffer("sig_min", torch.tensor(sig_min, dtype=torch.float32), persistent=False)
        mlp = lambda: [m for i in range(depth) for m in (nn.Linear(d_in if i == 0 else h, h), nn.Tanh())]
        self.body = nn.Sequential(*mlp())
        self.mu = nn.Linear(h, 2)
        self.log_sig = nn.Linear(h, 2)
        self.value = nn.Sequential(*mlp(), nn.Linear(h, 1))
        nn.init.zeros_(self.mu.weight); nn.init.zeros_(self.mu.bias)
        nn.init.zeros_(self.log_sig.weight)
        with torch.no_grad():
            self.log_sig.bias.copy_(torch.tensor([math.log(0.6), math.log(0.5)]))  # start broad

    def forward(self, obs):
        z = self.body(obs)
        mu = self.mu(z)
        mu = torch.stack([mu[:, 0], 0.5 * (LOGV[0] + LOGV[1]) + 0.5 * (LOGV[1] - LOGV[0]) * torch.tanh(mu[:, 1])], 1)
        sig = self.sig_min + torch.exp(torch.clamp(self.log_sig(z), -7.0, 0.7))
        return mu, sig, self.value(obs).squeeze(1)


def to_shot(a):
    """Action (theta, log v0) -> launch angle wrapped to (-pi, pi], speed clipped to the allowed range."""
    th = torch.remainder(a[:, 0] + math.pi, 2 * math.pi) - math.pi
    v = torch.exp(torch.clamp(a[:, 1], *LOGV))
    return th, v


def t_max():
    return g.T_MAX_TIER1 if args.tier == 1 else g.T_MAX


def play(c, th, v, bonus):
    oc, dm, _ = g.run_shots(c, np.arange(len(th)), th.cpu().numpy(), v.cpu().numpy(), t_max=t_max())
    r = g.reward(oc, dm, bonus)
    return oc, dm, r


def train_courses(rng, n):
    per = np.full(len(TRAIN_NS), n // len(TRAIN_NS)); per[: n - per.sum()] += 1
    seeds = rng.integers(0, 2**63 - 1, len(TRAIN_NS))
    return g.stack_courses(*[g.make_courses(int(k), N, hard=N > 0, seed=int(s), K=K,
                                            layout="relay" if N >= 2 else "uniform")
                             for N, k, s in zip(TRAIN_NS, per, seeds)])


TEST = g.stack_courses(*[g.test_courses(N) for N in TEST_NS])
TEST_N = np.repeat(np.array(TEST_NS), 500)
TEST_OBS = None


@torch.no_grad()
def evaluate(pol, sampled=False, gen=None):
    global TEST_OBS
    if TEST_OBS is None:
        TEST_OBS = observe(TEST)
    mu, sig, _ = pol(TEST_OBS)
    a = mu + sig * torch.randn(mu.shape, device=DEV, generator=gen) if sampled else mu
    th, v = to_shot(a)
    oc, dm, _ = play(TEST, th, v, 1.0)
    s = oc == g.SUNK
    return {N: float(s[TEST_N == N].mean()) for N in TEST_NS}, th.cpu().numpy(), v.cpu().numpy()


# ------------------------------------------------------------------ checkpoints, CSV, stopping
FIELDS = ["update", "time_s", "score", "sink_rate", "crash_rate", "dmin_miss", "sig_theta", "sig_logv",
          "value_loss"] + [f"test_N{N}" for N in TEST_NS] + ["test_all", "test_sampled_all"]


def ckpt_name(frac):
    return CKPT + f"{args.run}_{round(100 * frac):03d}.pt"


def save_resume(pol, opt, sched, upd, rng, t_used):
    torch.save(dict(model=pol.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), update=upd,
                    rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), time_s=t_used,
                    args=vars(args)), CKPT + f"{args.run}_resume.pt")


stop_requested = False


def _request_stop(signum, frame):
    global stop_requested
    stop_requested = True
    print(f"\nsignal {signum}: finishing this update, saving, exiting", flush=True)


# ------------------------------------------------------------------ live plot
INK, INK2 = "#0b0b0b", "#52514e"
RUN_COLS = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#7a5a2e", "#0f8a8a", "#9a9a9a"]


def read_runs():
    """The runs of the current tier: tier-2 run names start with "t2_"."""
    runs = {}
    for f in sorted(os.listdir(RUNS)):
        if f.endswith(".csv") and f.startswith("t2_") == (args.tier == 2):
            with open(RUNS + f) as fh:
                rows = list(csv.DictReader(fh))
            if rows:
                runs[f[:-4]] = {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in FIELDS}
    return runs


def baselines():
    p = OUT + f"step2_tier{args.tier}.npz"
    if not os.path.exists(p):
        return {}
    o = np.load(p)
    m = np.isin(o["N"], [N for N in TRAIN_NS if N > 0])
    return {"one random shot, 1–2 planets": 100 * o["grid_frac"][m].mean(),
            "CMA-ES 30 shots, 1–2 planets": 100 * np.mean(o["cma_first"][m] <= 30),
            "CMA-ES 100 shots, 1–2 planets": 100 * np.mean(o["cma_first"][m] <= 100)}


def draw_live(path=None, planned=None):
    path = path or OUT + ("step3_live.png" if args.tier == 1 else "step3_live_tier2.png")
    runs = read_runs()
    if not runs:
        return
    assert len(runs) <= len(RUN_COLS), f"{len(runs)} runs but only {len(RUN_COLS)} colors: add colors to RUN_COLS"
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    for (name, d), col in zip(runs.items(), RUN_COLS):
        u = d["update"]
        w = max(1, min(25, len(u) // 10))
        roll = lambda y: np.convolve(y, np.ones(w) / w, mode="valid")
        axs[0].plot(u, d["score"], color=col, alpha=0.25, lw=0.8)
        axs[0].plot(u[w - 1:], roll(d["score"]), color=col, lw=2, label=f"{name}")
        axs[1].plot(u, 100 * d["sink_rate"], color=col, alpha=0.25, lw=0.8)
        axs[1].plot(u[w - 1:], roll(100 * d["sink_rate"]), color=col, lw=2, label=name)
        e = ~np.isnan(d["test_all"])
        seen = np.mean([d[f"test_N{N}"] for N in TEST_NS if N in TRAIN_NS and N > 0], 0)   # 0 planets is trivial
        new = np.mean([d[f"test_N{N}"] for N in TEST_NS if N not in TRAIN_NS], 0)
        axs[2].plot(u[e], 100 * seen[e], "o-", color=col, lw=2, ms=4, mec="white", mew=0.8)
        axs[2].plot(u[e], 100 * new[e], "--", color=col, lw=1.3, alpha=0.85)
    for name, y in baselines().items():
        axs[2].axhline(y, color=INK2, lw=0.9, ls=":")
        axs[2].text(axs[2].get_xlim()[0], y, f" {name} ({y:.1f}%)", color=INK2, fontsize=7.5, va="bottom")
    if planned:
        for ax in axs:
            for f in MILESTONES[1:-1]:
                ax.axvline(f * planned, color="#c9c7bf", lw=0.8, ls="--")
            ax.set_xlim(0, planned)
    axs[0].set_title("Average score per update (training shots)", loc="left", color=INK, fontsize=10)
    axs[1].set_title("Sink rate of training shots (%)", loc="left", color=INK, fontsize=10)
    axs[2].set_title("Test set: held-out courses sunk by the policy's own shot (%)", loc="left", color=INK, fontsize=10)
    for ax in axs:
        ax.set_xlabel("update"); ax.grid(True, color="#e4e3df", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8)
    axs[2].legend(handles=[plt.Line2D([], [], color=INK2, marker="o", lw=2, ms=4, label="1–2 planets (trained on)"),
                           plt.Line2D([], [], color=INK2, ls="--", lw=1.3, label="3–4 planets (never seen)")],
                  frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1, 0.5))
    fig.suptitle(f"Step 3 policy gradient, tier {args.tier} (T_max = {t_max():g}); faint = per update, bold = rolling mean; "
                 f"updated {time.strftime('%H:%M:%S')}", color=INK, fontsize=10)
    tmp = path + f".{os.getpid()}.tmp.png"
    fig.savefig(tmp, dpi=110)
    os.replace(tmp, path)                           # atomic, so a viewer never sees half a file
    plt.close(fig)


# ------------------------------------------------------------------ training
RESUME_KEEP = ("run", "resume", "figures")        # the only flags a resume takes from the command line


def train():
    if args.resume:                                  # every training setting comes from the checkpoint
        saved = torch.load(CKPT + f"{args.run}_resume.pt", weights_only=False)["args"]
        for k, v in saved.items():
            if k not in RESUME_KEEP:
                setattr(args, k, v)
        print("resuming with the run's own settings: " +
              ", ".join(f"{k}={v}" for k, v in saved.items() if k not in RESUME_KEEP), flush=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    pol = Policy(h=args.width, depth=args.depth, sig_min=tuple(args.sig_min)).to(DEV)
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda u: min(1.0, (u + 1) / args.warmup if args.warmup else 1.0) *
        (args.lr_end + (1 - args.lr_end) * 0.5 * (1 + math.cos(math.pi * min(u, args.updates) / args.updates))))
    assert args.run.startswith("t2_") == (args.tier == 2), "tier-2 run names start with t2_, tier-1 names don't"
    if args.init and not args.resume:
        ck = torch.load(args.init, weights_only=False)
        assert (ck["args"]["width"], ck["args"]["depth"]) == (args.width, args.depth), \
            f"--init network is {ck['args']['width']} x {ck['args']['depth']}, this run is {args.width} x {args.depth}"
        pol.load_state_dict(ck["model"])
        # A fresh Adam takes sign-like first steps of ~lr on every weight, which knocks a sharp pretrained aim far
        # outside the hole (a tier-2 start from wide_s1 fell from 90% to 1% in one update). Warm moments avoid it.
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
            for grp in opt.param_groups:               # this run's schedule, not the old run's
                grp["initial_lr"] = args.lr
                grp["lr"] = args.lr * sched.lr_lambdas[0](0)
        print(f"initialized from {args.init} (tier {ck['args']['tier']}, update {ck['update']}"
              f"{', with its Adam moments' if 'opt' in ck else ''})", flush=True)
    csv_path = RUNS + f"{args.run}.csv"
    start, t_used = 0, 0.0
    if args.resume:
        ck = torch.load(CKPT + f"{args.run}_resume.pt", weights_only=False)
        pol.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"]); torch.cuda.set_rng_state(ck["cuda_rng"])
        start, t_used = ck["update"], ck["time_s"]
        with open(csv_path) as fh:                  # drop rows logged after the checkpoint
            rows = [r for r in csv.DictReader(fh) if int(float(r["update"])) < start]
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS); w.writeheader(); w.writerows(rows)
        print(f"resumed {args.run} at update {start}", flush=True)
    else:
        with open(csv_path, "w", newline="") as fh:
            csv.DictWriter(fh, FIELDS).writeheader()
    if os.path.exists(STOP_FILE):                   # a STOP left over from an earlier stop
        try:
            os.remove(STOP_FILE)
        except FileNotFoundError:                   # a parallel run removed it first
            pass
        print("removed a leftover STOP file", flush=True)
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    mile = {round(f * args.updates): f for f in MILESTONES}
    gen = torch.Generator(device=DEV); gen.manual_seed(12345)
    t_live = t_res = time.time()
    t0 = time.time() - t_used
    upd = start
    for upd in range(start, args.updates + 1):
        if upd in mile and not os.path.exists(ckpt_name(mile[upd])):
            torch.save(dict(model=pol.state_dict(), update=upd, args=vars(args)), ckpt_name(mile[upd]))
        if upd == args.updates:
            break
        c = train_courses(rng, args.batch)
        obs = observe(c)
        with torch.no_grad():                                   # the policy that fires this batch
            mu, sig, val = pol(obs)
            a = mu + sig * torch.randn_like(mu)
            logp_old = (-0.5 * ((a - mu) / sig) ** 2 - torch.log(sig)).sum(1)
        th, v = to_shot(a)
        oc, dm, r = play(c, th, v, args.bonus)
        r = torch.as_tensor(r, dtype=torch.float32, device=DEV)
        adv = r - val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        # PPO-clip on a one-step problem: reuse the batch for a few epochs, but never let the
        # probability ratio of a shot move outside [1 - clip, 1 + clip]. epochs=1, minibatch=batch and
        # a huge clip is exactly the REINFORCE update.
        v_losses = []
        for _ in range(args.epochs):
            perm = torch.randperm(len(r), device=DEV)
            for mb in perm.split(args.minibatch):
                mu_n, sig_n, val_n = pol(obs[mb])
                logp = (-0.5 * ((a[mb] - mu_n) / sig_n) ** 2 - torch.log(sig_n)).sum(1)
                ratio = torch.exp(logp - logp_old[mb])
                pg = -torch.min(ratio * adv[mb], torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv[mb]).mean()
                v_loss = ((val_n - r[mb]) ** 2).mean()
                loss = pg + 0.5 * v_loss - 1e-3 * torch.log(sig_n).sum(1).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                opt.step()
                v_losses.append(float(v_loss.detach()))
        sched.step()
        v_loss = torch.tensor(np.mean(v_losses))
        row = dict(update=upd, time_s=round(time.time() - t0, 2), score=float(r.mean()),
                   sink_rate=float(np.mean(oc == g.SUNK)), crash_rate=float(np.mean(oc == g.CRASH)),
                   dmin_miss=float(dm[oc != g.SUNK].mean()) if np.any(oc != g.SUNK) else np.nan,
                   sig_theta=float(sig[:, 0].mean().detach()), sig_logv=float(sig[:, 1].mean().detach()),
                   value_loss=float(v_loss.detach()))
        if upd % EVAL_EVERY == 0 or upd == args.updates - 1:
            det, _, _ = evaluate(pol)
            smp, _, _ = evaluate(pol, sampled=True, gen=gen)
            row.update({f"test_N{N}": det[N] for N in TEST_NS})
            row["test_all"] = float(np.mean(list(det.values())))
            row["test_sampled_all"] = float(np.mean(list(smp.values())))
            print(f"{args.run} update {upd:5d}  score {row['score']:+.3f}  train sink {100*row['sink_rate']:5.2f}%  "
                  f"test {100*row['test_all']:5.1f}% (sampled {100*row['test_sampled_all']:5.1f}%)  "
                  f"sig_th {row['sig_theta']:.3f}  {row['time_s']:.0f} s", flush=True)
        with open(csv_path, "a", newline="") as fh:
            csv.DictWriter(fh, FIELDS).writerow(row)
        now = time.time()
        if now - t_live > LIVE_EVERY:
            draw_live(planned=args.updates); t_live = now
        if now - t_res > RESUME_EVERY:
            save_resume(pol, opt, sched, upd + 1, rng, now - t0); t_res = now
        stop_requested_now = stop_requested or os.path.exists(STOP_FILE)   # left in place so parallel runs all stop
        if stop_requested_now:
            save_resume(pol, opt, sched, upd + 1, rng, time.time() - t0)
            draw_live(planned=args.updates)
            print(f"stopped after update {upd}; resume with: python step3.py --run {args.run} --resume",
                  flush=True)
            return
    save_resume(pol, opt, sched, args.updates, rng, time.time() - t0)
    draw_live(planned=args.updates)
    print(f"{args.run} finished {args.updates} updates in {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    if args.figures:
        draw_live(OUT + ("step3_learning.png" if args.tier == 1 else "step3_learning_tier2.png"), planned=args.updates)
    else:
        train()
