"""Speed fix check: the CUDA-graph integrator must give identical results to the eager one, faster.

Plot: results/speed_check.png  shots per second vs batch size at T_max = 20, eager vs graph
Log:  results/speed_check_log.txt
"""
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import golf as g

OUT = "results/"
log_lines = []


def log(s=""):
    print(s, flush=True)
    log_lines.append(s)


def shots(n, seed):
    cs = [g.make_courses(n // 5, N, hard=N > 0, seed=seed + N, K=4) for N in range(5)]
    cc = g.stack_courses(*cs)
    m = cc["hole"].shape[0]
    rng = np.random.default_rng(seed)
    th0 = np.arctan2(cc["hole"][:, 1], cc["hole"][:, 0] - g.TEE[0])
    return cc, th0 + rng.uniform(-np.pi / 2, np.pi / 2, m), rng.uniform(0.3, 3.0, m)


# ------------------------------------------------------------------ 1. identical results
log("=== 1. Graph vs eager: identical outcomes, d_min and event times ===")
cc, th, sp = shots(20000, 1)
for dtype in (torch.float32, torch.float64):
    for t_max in (0.3, 4.0, 20.0):                 # 0.3 s = 150 steps < one 200-step chunk
        re = g.simulate(cc, th, sp, dtype=dtype, t_max=t_max, graph=False)
        rg = g.simulate(cc, th, sp, dtype=dtype, t_max=t_max, graph=True)
        same_o = int((re["outcome"] == rg["outcome"]).sum())
        d_dm = float((re["dmin"] - rg["dmin"]).abs().max())
        d_te = float((re["t_event"] - rg["t_event"]).abs().max())
        d_x = float((re["x"] - rg["x"]).abs().max())
        ok = same_o == th.size and d_dm == 0 and d_te == 0 and d_x == 0
        log(f"{str(dtype)[6:]:8s} T_max {t_max:4}: outcomes equal {same_o}/{th.size}, max |d dmin| {d_dm:.1e}, "
            f"max |d t_event| {d_te:.1e}, max |d x| {d_x:.1e}  {'PASS (bitwise)' if ok else 'DIFFERENT'}")
counts = {g.OUTCOME_NAMES[k]: int((rg["outcome"] == k).sum()) for k in range(4)}
log(f"outcomes at T_max 20, float64: {counts}")

# ------------------------------------------------------------------ 2. throughput at T_max = 20
log("\n=== 2. Throughput at T_max = 20 (10,000 steps), realistic random shots on 0-4 planet courses ===")
sizes = [4096, 16384, 65536, 262144, 1048576]
big, thb, spb = shots(sizes[-1], 2)
rate = {}
for dtype in (torch.float32, torch.float64):
    for graph in (False, True):
        key = f"{'graph' if graph else 'eager'} {str(dtype)[6:]}"
        rate[key] = []
        for n in sizes:
            sub = {k: (v[:n] if isinstance(v, np.ndarray) else v) for k, v in big.items()}
            g.simulate(sub, thb[:n], spb[:n], dtype=dtype, t_max=0.5, graph=graph)   # warm caches
            torch.cuda.synchronize()
            t0 = time.time()
            r = g.simulate(sub, thb[:n], spb[:n], dtype=dtype, t_max=20.0, graph=graph)
            torch.cuda.synchronize()
            dt = time.time() - t0
            rate[key].append(n / dt)
            log(f"{key:14s} n = {n:8,d}: {dt:6.2f} s = {dt/1e4*1e3:.3f} ms/step, {n/dt:10,.0f} shots/s")
log("")
for dtype in ("float32", "float64"):
    sp_up = np.array(rate[f"graph {dtype}"]) / np.array(rate[f"eager {dtype}"])
    log(f"speedup {dtype}: " + ", ".join(f"n={n:,}: {s:.1f}x" for n, s in zip(sizes, sp_up)))
log(f"GPU while timing: another process was using it (nvidia-smi showed ~20% utilization beforehand)")

INK, INK2 = "#0b0b0b", "#52514e"
cols = {"graph float32": "#2a78d6", "graph float64": "#eb6834",
        "eager float32": "#2a78d6", "eager float64": "#eb6834"}
fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
for key, rr in rate.items():
    ls = "-" if key.startswith("graph") else "--"
    ax.loglog(sizes, rr, ls, marker="o", color=cols[key], lw=2, ms=7, mec="white", mew=1.2, label=key)
    ax.text(sizes[-1] * 1.15, rr[-1], key, color=INK2, fontsize=8, va="center")
ax.set_xlim(3000, 4e6)
ax.set_xlabel("batch size (shots per call)")
ax.set_ylabel("shots per second (T_max = 20, 10,000 steps)")
ax.set_title("CUDA-graph replay vs eager PyTorch, same physics", color=INK, loc="left")
ax.grid(True, which="major", color="#e4e3df", lw=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.savefig(OUT + "speed_check.png", dpi=150)
open(OUT + "speed_check_log.txt", "w").write("\n".join(log_lines) + "\n")
