"""Export courses for the playable web version (portfolio: gravity-golf/play/).

    python play_export.py      -> results/play/courses.json (shipped), results/play/validate.json (for the JS check)

Holes 1-32: held-out test courses with 1, 2, 3, 4 planets (8 each, the long-flight game, T_max = 20); for each N,
4 that step 4's Deep Sets policy (t2_ds_s1) sinks in one shot and 4 it misses, so some holes beat the AI.
Holes 33-40: triple-star courses (step 4b tier-2 test set) on which CMA-ES@3000 found a three-star tour.
Each hole carries two reference shots:
- ai:  the trained policy's single shot (t2_ds_s1 on planets, t2_st_s0 on stars);
- opt: the optimizer's shot (step 2's first CMA-ES sink on planets, with the number of simulations it needed;
       step 4b's best star shot on stars).
Every outcome stored here comes from fly() below, a float64 scalar leapfrog written in exactly the order of
play.js's fly(), so the browser replays the same shot to the same bits (checked by play_check.py). It is the
same physics and event rule as golf.simulate_ref (and so as the GPU game), with sqrt in place of hypot.
"""
import json, math, os, sys
import numpy as np
import torch

OUT = "results/play/"
os.makedirs(OUT, exist_ok=True)
sys.argv = ["step4.py", "--figures", "--tier", "2"]
import step4                                         # patches step3 for 0..6 planets; we use its network only
import step3 as s3
import golf as g

DT, T_MAX, BOX, RH = g.DT, g.T_MAX, g.BOX, g.R_HOLE
TOUCH = 2.5


def launch_velocity(theta, v0):
    return v0 * math.cos(theta), v0 * math.sin(theta)


def fly(bodies, hole, theta, v0, record=0):
    """bodies: list of (x, y, m, r, star). Returns outcome, t, dmin, rmin per body, end (x, y), and every
    record-th position if record > 0. The launch velocity is stored with every exported shot, so the browser
    starts from the same bits (JS and C libm cos/sin may differ in the last place)."""
    x, y = float(g.TEE[0]), float(g.TEE[1])
    vx, vy = launch_velocity(theta, v0)
    hx, hy = hole
    ax = ay = 0.0
    rmin = []
    for (px, py, m, r, _) in bodies:
        dx, dy = px - x, py - y
        r2 = dx * dx + dy * dy
        rr = math.sqrt(r2)
        f = m / (r2 * rr)
        ax += f * dx; ay += f * dy
        rmin.append(rr)
    dmin = math.sqrt((x - hx) * (x - hx) + (y - hy) * (y - hy))
    path = [(x, y)]
    n = int(round(T_MAX / DT))
    for s in range(1, n + 1):
        vx += 0.5 * DT * ax; vy += 0.5 * DT * ay
        x += DT * vx; y += DT * vy
        ax = ay = 0.0
        crash = False
        for k, (px, py, m, r, _) in enumerate(bodies):
            dx, dy = px - x, py - y
            r2 = dx * dx + dy * dy
            rr = math.sqrt(r2)
            f = m / (r2 * rr)
            ax += f * dx; ay += f * dy
            if rr < rmin[k]:
                rmin[k] = rr
            if rr < r:
                crash = True
        vx += 0.5 * DT * ax; vy += 0.5 * DT * ay
        dh = math.sqrt((x - hx) * (x - hx) + (y - hy) * (y - hy))
        if dh < dmin:
            dmin = dh
        if record and s % record == 0:
            path.append((x, y))
        oc = g.CRASH if crash else g.SUNK if dh < RH else g.OUT if max(abs(x), abs(y)) > BOX else None
        if oc is not None:
            return dict(outcome=oc, t=s * DT, dmin=dmin, rmin=rmin, end=(x, y), path=path)
    return dict(outcome=g.TIMEOUT, t=n * DT, dmin=dmin, rmin=rmin, end=(x, y), path=path)


def stars_touched(bodies, res):
    return sum(1 for (px, py, m, r, star), rm in zip(bodies, res["rmin"]) if star and rm < TOUCH * r)


def bodies_of(c, i, kind=None):
    out = []
    for k in range(c["mass"].shape[1]):
        if c["mass"][i, k] > 0:
            out.append((float(c["pos"][i, k, 0]), float(c["pos"][i, k, 1]), float(c["mass"][i, k]),
                        float(c["radius"][i, k]), bool(kind is not None and kind[i, k] == 1)))
    return out


def shot_record(bodies, hole, th, v, extra=None):
    r = fly(bodies, hole, float(th), float(v))
    vx, vy = launch_velocity(float(th), float(v))
    d = dict(theta=float(th), v=float(v), vx=vx, vy=vy, outcome=g.OUTCOME_NAMES[r["outcome"]], t=round(r["t"], 3),
             stars=stars_touched(bodies, r))
    if extra:
        d.update(extra)
    return d, r


holes, valid = [], []
# ---- planet holes: step 3/4's held-out test set, N = 1..4 --------------------------------------------------
o2 = np.load("results/step2_tier2.npz")
pol = step4.load("t2_ds_s1", step4.DeepSets)
TEST = s3.TEST
with torch.no_grad():
    mu, _, _ = pol(s3.observe({k: TEST[k] for k in ("hole", "pos", "mass", "radius")}))
    th_ai, v_ai = (a.cpu().numpy() for a in s3.to_shot(mu))
for N in (1, 2, 3, 4):
    picked = {True: [], False: []}
    for i in np.flatnonzero(s3.TEST_N == N):
        if not np.isfinite(o2["cma_first"][i]) or o2["N"][i] != N:
            continue
        b = bodies_of(TEST, i)
        hole = (float(TEST["hole"][i, 0]), float(TEST["hole"][i, 1]))
        ai, rai = shot_record(b, hole, th_ai[i], v_ai[i])
        opt, ropt = shot_record(b, hole, o2["cma_shot"][i, 0], o2["cma_shot"][i, 1], dict(tries=int(o2["cma_first"][i])))
        if opt["outcome"] != "sunk":                   # the stored optimizer shot must also sink in float64
            continue
        win = ai["outcome"] == "sunk"
        if len(picked[win]) < 4:
            picked[win].append(dict(source=f"test course {int(i)}", N=N, kind="planets", hole=hole, bodies=b, ai=ai, opt=opt,
                                    _val=[(ai["theta"], ai["v"], rai), (opt["theta"], opt["v"], ropt)]))
        if all(len(p) == 4 for p in picked.values()):
            break
    for a, b_ in zip(picked[True], picked[False]):
        holes += [a, b_]
# ---- star holes: step 4b's tier-2 test courses with a three-star tour ---------------------------------------
sys.argv = ["step4b.py", "--figures", "--tier", "2"]
import step4b
d = np.load("results/step4b_courses_tier2.npz")
cs = {k: d[k] for k in ("hole", "pos", "mass", "radius", "kind")}
spol = step4b.load_pol("t2_st_s0")
sth, sv = step4b.policy_shots(spol, cs)
n_star = 0
for i in range(len(cs["hole"])):
    if not (d["cma_3000"][i, 1] == 1 and d["cma_3000"][i, 2] == 3):
        continue
    b = bodies_of(cs, i, cs["kind"])
    hole = (float(cs["hole"][i, 0]), float(cs["hole"][i, 1]))
    opt, ropt = shot_record(b, hole, d["cma_shot"][i, 0], d["cma_shot"][i, 1])
    if not (opt["outcome"] == "sunk" and opt["stars"] == 3):
        continue
    ai, rai = shot_record(b, hole, sth[i], sv[i])
    holes.append(dict(source=f"star course {i}", N=4, kind="stars", hole=hole, bodies=b, ai=ai, opt=opt,
                      _val=[(ai["theta"], ai["v"], rai), (opt["theta"], opt["v"], ropt)]))
    n_star += 1
    if n_star == 8:
        break
# ---- extra validation shots: random shots on every hole ------------------------------------------------------
valid = [dict(shots=h.pop("_val")) for h in holes]           # one entry per hole, in hole order
rng = np.random.default_rng(0)
for h, vd in zip(holes, valid):
    for _ in range(6):
        th, v = rng.uniform(-math.pi, math.pi), math.exp(rng.uniform(*s3.LOGV))
        vd["shots"].append((th, v, fly(h["bodies"], h["hole"], th, v)))

game = dict(dt=DT, t_max=T_MAX, box=BOX, r_hole=RH, tee=[float(g.TEE[0]), float(g.TEE[1])], v_range=list(g.V_RANGE),
            touch=TOUCH, holes=[dict(n=k + 1, **h) for k, h in enumerate(holes)])
json.dump(game, open(OUT + "courses.json", "w"), separators=(",", ":"))
json.dump([dict(hole=k, shots=[dict(theta=th, v=v, vx=launch_velocity(th, v)[0], vy=launch_velocity(th, v)[1],
                                    outcome=r["outcome"], t=r["t"], dmin=r["dmin"], rmin=r["rmin"], end=r["end"])
                               for th, v, r in vd["shots"]]) for k, vd in enumerate(valid)],
          open(OUT + "validate.json", "w"))
for h in holes:
    print(f"hole {len(holes) and holes.index(h) + 1:2d} ({h['kind']}, N = {h['N']}, {h['source']}): AI {h['ai']['outcome']}"
          f"{' + %d stars' % h['ai']['stars'] if h['kind'] == 'stars' else ''}; optimizer {h['opt']['outcome']}"
          f"{' after %d tries' % h['opt']['tries'] if 'tries' in h['opt'] else ' + %d stars' % h['opt']['stars']}")
print(f"{len(holes)} holes; courses.json {os.path.getsize(OUT + 'courses.json') / 1e3:.0f} kB")
