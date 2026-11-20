"""Gravity golf: course generator and integrators.

Units G = 1. A ball (test particle) is launched from the tee through a field of fixed
planets. Outcomes: 0 timeout, 1 sunk, 2 crashed, 3 out of bounds.

Two independent implementations of the same kick-drift-kick leapfrog:
  integrate()    batched torch (GPU, float32 or float64), used for everything
  simulate_ref() single-shot numba float64, used only as a cross-check
Both use the same event rule: after each full step, check crash, then sunk, then out.
"""
import math
import numpy as np
import torch
from numba import njit

# ---- course conventions (see Gravity_Golf_RL_Plan.md) ----
BOX = 1.2                    # course is [-BOX, BOX]^2
TEE = np.array([-0.8, 0.0])
TEE_X, TEE_Y = float(TEE[0]), float(TEE[1])
HOLE_X = 0.8
HOLE_Y_MAX = 0.4
R_HOLE = 0.04
M_MIN, M_MAX = 0.02, 0.15
CLEAR = 0.25                 # planet centers at least this far from tee and hole
GAP = 0.02                   # minimum surface-to-surface gap between planets
HARD_DIST = 0.15             # hard course: a planet within this of the tee-hole line
DT = 2e-3
T_MAX = 4.0
PAD_POS = 100.0              # where zero-mass padding planets live

SUNK, CRASH, OUT, TIMEOUT = 1, 2, 3, 0
OUTCOME_NAMES = {0: "timeout", 1: "sunk", 2: "crash", 3: "out"}


def planet_radius(M):
    """Constant density: R = 0.06 (M/0.1)^(1/3)."""
    return 0.06 * (np.asarray(M) / 0.1) ** (1.0 / 3.0)


def make_courses(n, N, hard=False, seed=None, K=None):
    """n random courses with N planets each, padded to K planet slots.

    Returns a dict of numpy arrays: hole (n,2), pos (n,K,2), mass (n,K), radius (n,K).
    Padding slots have mass 0, radius 0 and sit at PAD_POS.
    """
    rng = np.random.default_rng(seed)
    K = N if K is None else max(K, N)
    hole = np.stack([np.full(n, HOLE_X), rng.uniform(-HOLE_Y_MAX, HOLE_Y_MAX, n)], 1)
    pos = np.full((n, K, 2), PAD_POS)
    mass = np.zeros((n, K))
    rad = np.zeros((n, K))
    for k in range(N):
        need = np.ones(n, bool)
        for _ in range(10000):
            idx = np.flatnonzero(need)
            if idx.size == 0:
                break
            m = rng.uniform(M_MIN, M_MAX, idx.size)
            r = planet_radius(m)
            if hard and k == 0:
                # put planet 0 near the straight tee-hole line
                seg = hole[idx] - TEE
                L = np.linalg.norm(seg, axis=1, keepdims=True)
                u = seg / L
                perp = np.stack([-u[:, 1], u[:, 0]], 1)
                t = rng.uniform(0.2, 0.8, (idx.size, 1))
                off = rng.uniform(-HARD_DIST, HARD_DIST, (idx.size, 1))
                p = TEE + t * seg + off * perp
            else:
                p = rng.uniform(-BOX, BOX, (idx.size, 2))
            ok = np.all(np.abs(p) < BOX - r[:, None] - 0.05, axis=1)
            ok &= np.linalg.norm(p - TEE, axis=1) > CLEAR
            ok &= np.linalg.norm(p - hole[idx], axis=1) > CLEAR
            for j in range(k):
                ok &= np.linalg.norm(p - pos[idx, j], axis=1) > r + rad[idx, j] + GAP
            acc = idx[ok]
            pos[acc, k] = p[ok]
            mass[acc, k] = m[ok]
            rad[acc, k] = r[ok]
            need[acc] = False
        else:
            raise RuntimeError("course placement failed")
    return dict(hole=hole, pos=pos, mass=mass, radius=rad, N=N)


def stack_courses(*cs):
    """Concatenate course dicts (pads to a common K)."""
    K = max(c["pos"].shape[1] for c in cs)
    out = {k: [] for k in ("hole", "pos", "mass", "radius")}
    for c in cs:
        n, k = c["pos"].shape[:2]
        pad = K - k
        out["hole"].append(c["hole"])
        out["pos"].append(np.concatenate([c["pos"], np.full((n, pad, 2), PAD_POS)], 1))
        out["mass"].append(np.concatenate([c["mass"], np.zeros((n, pad))], 1))
        out["radius"].append(np.concatenate([c["radius"], np.zeros((n, pad))], 1))
    d = {k: np.concatenate(v) for k, v in out.items()}
    d["N"] = None
    return d


def _t(a, device, dtype):
    return torch.as_tensor(np.asarray(a), device=device, dtype=dtype)


def _acc(x, P, M):
    d = P - x[:, None, :]
    r2 = (d * d).sum(-1)
    r = torch.sqrt(r2)
    a = ((M / (r2 * r))[..., None] * d).sum(1)
    return a, r


@torch.no_grad()
def integrate(P, M, R, x0, v0, dt=DT, n_steps=None, t_max=T_MAX, hole=None,
              r_hole=R_HOLE, box=BOX, record_every=0, energy=False):
    """Batched KDK leapfrog. All array args are torch tensors on one device.

    P (n,K,2), M (n,K), R (n,K), x0 (n,2), v0 (n,2), hole (n,2) or None, box float or None.
    Frozen on the first event. Returns a dict of tensors.
    """
    n = x0.shape[0]
    if n_steps is None:
        n_steps = int(round(t_max / dt))
    x, v = x0.clone(), v0.clone()
    a, r = _acc(x, P, M)
    alive = torch.ones(n, dtype=torch.bool, device=x.device)
    outcome = torch.zeros(n, dtype=torch.int8, device=x.device)
    t_event = torch.full((n,), n_steps * dt, dtype=x.dtype, device=x.device)
    dmin = (x - hole).norm(dim=1) if hole is not None else None
    traj, Es, ts = [], [], []

    def E_of(x, v, r):
        return 0.5 * (v * v).sum(1) - (M / r).sum(1)

    if record_every:
        traj.append(x.clone()); ts.append(0.0)
        if energy:
            Es.append(E_of(x, v, r))
    for s in range(1, n_steps + 1):
        vh = v + 0.5 * dt * a
        xn = x + dt * vh
        an, rn = _acc(xn, P, M)
        vn = vh + 0.5 * dt * an
        am = alive[:, None]
        x = torch.where(am, xn, x)
        v = torch.where(am, vn, v)
        a = torch.where(am, an, a)
        r = torch.where(am, rn, r)
        crash = alive & (r < R).any(1)
        ev = crash
        oc = torch.where(crash, CRASH, 0)
        if hole is not None:
            dh = (x - hole).norm(dim=1)
            dmin = torch.where(alive, torch.minimum(dmin, dh), dmin)
            sunk = alive & ~ev & (dh < r_hole)
            oc = torch.where(sunk, SUNK, oc)
            ev = ev | sunk
        if box is not None:
            out = alive & ~ev & (x.abs().amax(1) > box)
            oc = torch.where(out, OUT, oc)
            ev = ev | out
        outcome = torch.where(ev, oc.to(torch.int8), outcome)
        t_event = torch.where(ev, torch.as_tensor(s * dt, dtype=x.dtype, device=x.device), t_event)
        alive = alive & ~ev
        if record_every and s % record_every == 0:
            traj.append(x.clone()); ts.append(s * dt)
            if energy:
                Es.append(E_of(x, v, r))
        if s % 100 == 0 and not bool(alive.any()):
            break
    res = dict(outcome=outcome, t_event=t_event, x=x, v=v, dmin=dmin)
    if record_every:
        res["traj"] = torch.stack(traj, 1)          # (n, frames, 2)
        res["t"] = np.array(ts)
        if energy:
            res["E"] = torch.stack(Es, 1)
    return res


def simulate(courses, theta, v0, dt=DT, t_max=T_MAX, device="cuda", dtype=torch.float32,
             record_every=0, energy=False):
    """Launch one shot per course from the tee. theta, v0: arrays of length n."""
    th = _t(theta, device, dtype)
    sp = _t(v0, device, dtype)
    n = th.shape[0]
    P = _t(courses["pos"], device, dtype)
    M = _t(courses["mass"], device, dtype)
    R = _t(courses["radius"], device, dtype)
    H = _t(courses["hole"], device, dtype)
    if P.shape[0] == 1 and n > 1:                  # one course, many shots
        P, M, R, H = (z.expand(n, *z.shape[1:]) for z in (P, M, R, H))
    x0 = _t(TEE, device, dtype).expand(n, 2).clone()
    vv = torch.stack([sp * torch.cos(th), sp * torch.sin(th)], 1)
    return integrate(P, M, R, x0, vv, dt=dt, t_max=t_max, hole=H, box=BOX,
                     record_every=record_every, energy=energy)


@njit(cache=True)
def simulate_ref(px, py, m, rad, hx, hy, theta, v0, dt, n_steps, box, r_hole):
    """Single shot, float64, scalar loops. Returns (outcome, dmin, t_event)."""
    K = px.shape[0]
    x, y = TEE_X, TEE_Y
    vx, vy = v0 * math.cos(theta), v0 * math.sin(theta)
    ax = ay = 0.0
    for k in range(K):
        dx, dy = px[k] - x, py[k] - y
        r2 = dx * dx + dy * dy
        f = m[k] / (r2 * math.sqrt(r2))
        ax += f * dx; ay += f * dy
    dmin = math.hypot(x - hx, y - hy)
    for s in range(1, n_steps + 1):
        vx += 0.5 * dt * ax; vy += 0.5 * dt * ay
        x += dt * vx; y += dt * vy
        ax = ay = 0.0
        crash = False
        for k in range(K):
            dx, dy = px[k] - x, py[k] - y
            r2 = dx * dx + dy * dy
            rr = math.sqrt(r2)
            f = m[k] / (r2 * rr)
            ax += f * dx; ay += f * dy
            if rr < rad[k]:
                crash = True
        vx += 0.5 * dt * ax; vy += 0.5 * dt * ay
        dh = math.hypot(x - hx, y - hy)
        if dh < dmin:
            dmin = dh
        if crash:
            return CRASH, dmin, s * dt
        if dh < r_hole:
            return SUNK, dmin, s * dt
        if max(abs(x), abs(y)) > box:
            return OUT, dmin, s * dt
    return TIMEOUT, dmin, n_steps * dt

