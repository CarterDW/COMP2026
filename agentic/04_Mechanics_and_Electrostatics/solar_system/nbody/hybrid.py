"""Hybrid symplectic integrator for planetary systems (Wisdom-Holman with a close-encounter switch, as in MERCURIUS).

Coordinates are democratic heliocentric (Duncan, Levison & Lee 1998): heliocentric positions Q, barycentric
velocities v. The Hamiltonian splits into
    H_kepler = sum (1/2 m v^2 - mu m / |Q|)          (each body's orbit about the star: solved exactly)
    H_jump   = |sum m v|^2 / (2 M_star)              (the star's reflex motion: a uniform drift of all Q)
    H_inter  = sum_pairs phi_ij,  phi = -G m_i m_j / r_ij
and each pair potential is cut smoothly (Rein et al. 2019) into a far part L(r) phi, applied as kicks, and a close part
(1 - L(r)) phi, which is integrated with the Kepler motion of the bodies that are in an encounter, using adaptive
Dormand-Prince Runge-Kutta. Splitting the potential (not the force) keeps the scheme exactly Hamiltonian, so the
force from each part includes the dL/dr term. Bodies flagged "big" interact with everything; the others
(planetesimals) feel the star and the big bodies but not each other.

Step:  kick(dt/2) jump(dt/2) drift(dt) jump(dt/2) kick(dt/2).  Units: AU, Msun, yr.
"""
import numpy as np
from numba import njit, prange
from nbody.units import G
from nbody.kepler import kepler_drift
from nbody.collisions import outcome_scalar, MERGE, HIT_AND_RUN

N_HILL = 3.0          # changeover radius: this many Hill radii (MERCURY/MERCURIUS standard; 6 made a 2.5 MJ
                      # giant's zone 3.6 AU wide, so nearby bodies sat in slow Runge-Kutta encounters every step) ...
N_VEL = 0.4           # ... or the distance covered in this fraction of a step, whichever is larger
RK_RTOL = 1e-10       # Dormand-Prince tolerance during encounters (1e-12 cost ~1.6x more for no useful gain: Rung 6 tests)


@njit
def changeover(r, rc):
    """L(r) and dL/dr: 0 inside 0.1 rc, 1 outside rc, the C2-smooth step 10y^3 - 15y^4 + 6y^5 in between."""
    y = (r - 0.1 * rc) / (0.9 * rc)
    if y <= 0.0:
        return 0.0, 0.0
    if y >= 1.0:
        return 1.0, 0.0
    return 10 * y**3 - 15 * y**4 + 6 * y**5, (30 * y**2 - 60 * y**3 + 30 * y**4) / (0.9 * rc)


@njit
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit
def interacts(i, j, alive, big):
    return i != j and alive[i] and alive[j] and (big[i] or big[j])


@njit
def critical_radii(Q, v, m, alive, mu, dt):
    """max(N_HILL Hill radii, N_VEL * speed * dt) for each body, from its current state."""
    rc = np.zeros(len(m))
    for i in range(len(m)):
        if alive[i]:
            r = np.sqrt(Q[i, 0] ** 2 + Q[i, 1] ** 2 + Q[i, 2] ** 2)
            hill = r * (G * m[i] / (3 * mu)) ** (1 / 3)
            speed = np.sqrt(v[i, 0] ** 2 + v[i, 1] ** 2 + v[i, 2] ** 2)
            rc[i] = max(N_HILL * hill, N_VEL * speed * dt)
    return rc


@njit(parallel=True)
def far_accelerations(Q, m, alive, big, rc):
    """a_i = sum_j G m_j (Q_j - Q_i) [L / r^3 - L' / r^2]: minus the gradient of the far potential L phi.

    Big bodies feel everyone; small bodies only the big ones (their mutual forces are switched off).
    """
    n = len(m)
    acc = np.zeros((n, 3))
    big_idx = np.flatnonzero(big & alive)
    alive_idx = np.flatnonzero(alive)                 # skipping dead slots in order keeps every sum bit-identical
    for i in prange(n):
        if not alive[i]:
            continue
        n_j = len(alive_idx) if big[i] else len(big_idx)
        for jj in range(n_j):
            j = alive_idx[jj] if big[i] else big_idx[jj]
            if not interacts(i, j, alive, big):
                continue
            d0, d1, d2 = Q[j, 0] - Q[i, 0], Q[j, 1] - Q[i, 1], Q[j, 2] - Q[i, 2]
            r = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
            L, dL = changeover(r, max(rc[i], rc[j]))
            w = G * m[j] * (L / r**3 - dL / r**2)
            acc[i, 0] += w * d0
            acc[i, 1] += w * d1
            acc[i, 2] += w * d2
    return acc


@njit(parallel=True)
def _kepler_all(Q, v, alive, mu, dt):
    Q1, v1 = Q.copy(), v.copy()
    for i in prange(len(Q)):
        if alive[i]:
            Q1[i], v1[i] = kepler_drift(Q[i], v[i], mu, dt)
    return Q1, v1


@njit
def _close_rhs(y, members, m, alive, big, rc, mu, w):
    """d/dt (Q, v) for the encounter set: the star plus the close part of their mutual forces. w: the jump velocity
    p / M_star when the set carries its own jumps (zero otherwise)."""
    k = len(members)
    dy = np.zeros((k, 6))
    for a in range(k):
        dy[a, 0:3] = y[a, 3:6] + w
        r = np.sqrt(y[a, 0] ** 2 + y[a, 1] ** 2 + y[a, 2] ** 2)
        dy[a, 3:6] = -mu * y[a, 0:3] / r**3
        i = members[a]
        for b in range(k):
            j = members[b]
            if not interacts(i, j, alive, big):
                continue
            d = y[b, 0:3] - y[a, 0:3]
            rij = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
            L, dL = changeover(rij, max(rc[i], rc[j]))
            dy[a, 3:6] += G * m[j] * ((1 - L) / rij**3 + dL / rij**2) * d
    return dy


# Dormand-Prince 5(4) coefficients
_A = np.array([[0, 0, 0, 0, 0, 0], [1 / 5, 0, 0, 0, 0, 0], [3 / 40, 9 / 40, 0, 0, 0, 0],
               [44 / 45, -56 / 15, 32 / 9, 0, 0, 0], [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0, 0],
               [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0]])
_C = np.array([0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1])
_B5 = np.array([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0])
_B4 = np.array([5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40])


@njit
def _dopri_step(y, h, members, m, alive, big, rc, mu, t, w0, dw):
    """One Dormand-Prince step from time t; the jump velocity is w0 + dw t (zero when the set has no own jumps)."""
    k = np.zeros((7, y.shape[0], 6))
    k[0] = _close_rhs(y, members, m, alive, big, rc, mu, w0 + dw * t)
    for s in range(1, 6):
        ys = y.copy()
        for q in range(s):
            ys += h * _A[s, q] * k[q]
        k[s] = _close_rhs(ys, members, m, alive, big, rc, mu, w0 + dw * (t + _C[s] * h))
    y5 = y.copy()
    for q in range(6):
        y5 += h * _B5[q] * k[q]
    k[6] = _close_rhs(y5, members, m, alive, big, rc, mu, w0 + dw * (t + h))
    err = np.zeros(y.shape)
    for q in range(7):
        err += h * (_B5[q] - _B4[q]) * k[q]
    scale = np.empty(y.shape)
    for a in range(y.shape[0]):                       # positions and velocities scaled by their own magnitudes
        rmag = np.sqrt(y5[a, 0] ** 2 + y5[a, 1] ** 2 + y5[a, 2] ** 2)
        vmag = np.sqrt(y5[a, 3] ** 2 + y5[a, 4] ** 2 + y5[a, 5] ** 2)
        scale[a, 0:3] = RK_RTOL * rmag + 1e-300
        scale[a, 3:6] = RK_RTOL * vmag + 1e-300
    return y5, np.max(np.abs(err) / scale)


@njit
def _root(group, i):
    while group[i] != i:
        group[i] = group[group[i]]                    # path halving
        i = group[i]
    return i


@njit
def merge(i, j, Q, v, m, R, alive, big, comp):
    """Perfect merger of j into i: mass and momentum conserved, at the center of mass, volumes added.

    comp rows are (seed solids, solids gained in collisions, pebbles, gas). j's seed and collision mass become
    collision mass of i; its pebbles and gas stay pebbles and gas, so the solid/gas split is kept.
    """
    comp[i, 1] += comp[j, 0] + comp[j, 1]
    comp[i, 2] += comp[j, 2]
    comp[i, 3] += comp[j, 3]
    comp[j, :] = 0.0
    M = m[i] + m[j]
    Q[i] = (m[i] * Q[i] + m[j] * Q[j]) / M
    v[i] = (m[i] * v[i] + m[j] * v[j]) / M
    R[i] = (R[i] ** 3 + R[j] ** 3) ** (1 / 3)
    big[i] = big[i] or big[j]
    m[i] = M
    m[j] = 0.0
    alive[j] = False


@njit
def total_energy(Q, v, m, alive, big, mu, M_star):
    """Barycentric energy: kinetic of bodies and star, star-body potential, and interacting-pair potential."""
    n = len(m)
    p = np.zeros(3)
    E = 0.0
    for i in range(n):
        if alive[i]:
            E += 0.5 * m[i] * (v[i, 0] ** 2 + v[i, 1] ** 2 + v[i, 2] ** 2)
            E -= mu * m[i] / np.sqrt(Q[i, 0] ** 2 + Q[i, 1] ** 2 + Q[i, 2] ** 2)
            p += m[i] * v[i]
    E += 0.5 * (p[0] ** 2 + p[1] ** 2 + p[2] ** 2) / M_star          # the star's reflex kinetic energy
    for i in range(n):
        for j in range(i + 1, n):
            if interacts(i, j, alive, big):
                d = Q[j] - Q[i]
                E -= G * m[i] * m[j] / np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    return E


@njit
def _encounter_drift(members, Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, w0, dw):
    """Integrate the encounter set over dt; merge bodies that touch. Returns the updated event count.
    w0 + dw t: the jump velocity, when the set carries its own jumps (see _step); zero otherwise."""
    k = len(members)
    y = np.zeros((k, 6))
    for a in range(k):
        y[a, 0:3] = Q[members[a]]
        y[a, 3:6] = v[members[a]]
    t, h = 0.0, dt / 10
    while t < dt:
        h = min(h, dt - t)
        y_new, err = _dopri_step(y, h, members, m, alive, big, rc, mu, t, w0, dw)
        if err > 1.0:
            h *= max(0.2, 0.9 * err ** -0.2)
            continue
        t += h
        y = y_new
        h *= min(5.0, 0.9 * max(err, 1e-10) ** -0.2)
        for a in range(k):                                         # collisions at this sub-step
            for b in range(a + 1, k):
                i, j = members[a], members[b]
                if not interacts(i, j, alive, big):
                    continue
                d = y[b, 0:3] - y[a, 0:3]
                if np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2) < R[i] + R[j]:
                    for c in range(k):                              # write back, merge, measure the energy lost
                        Q[members[c]] = y[c, 0:3]
                        v[members[c]] = y[c, 3:6]
                    E_before = total_energy(Q, v, m, alive, big, mu, M_star)
                    keep, gone = (i, j) if m[i] >= m[j] else (j, i)
                    if n_log < len(log):
                        log[n_log, 0], log[n_log, 1], log[n_log, 2] = t_now + t, keep, gone
                        log[n_log, 3], log[n_log, 4] = m[keep], m[gone]
                    merge(keep, gone, Q, v, m, R, alive, big, comp)
                    a_keep = a if keep == i else b
                    y[a_keep, 0:3] = Q[keep]
                    y[a_keep, 3:6] = v[keep]
                    if n_log < len(log):
                        log[n_log, 5] = E_before - total_energy(Q, v, m, alive, big, mu, M_star)
                    n_log += 1
    for a in range(k):
        if alive[members[a]]:
            Q[members[a]] = y[a, 0:3]
            v[members[a]] = y[a, 3:6]
    return n_log


# ---- Collision outcomes (final arc, step 4b): Leinhardt & Stewart (2012) instead of perfect mergers ----------------
# Log rows when fragmenting (LOG_COLS_FRAG columns): time, target, projectile, m_target, m_projectile (before),
# energy lost, regime (nbody.collisions), first fragment index (-1 if none), number of fragments,
# target mass after, projectile mass after (0 if destroyed), impact speed, impact parameter b = sin(theta).
LOG_COLS_FRAG = 13
FRAG_SPEED = 1.05     # fragments leave at this multiple of the escape speed from the remnant at their launch distance
FRAG_DISTANCE = 2.0   # launch distance from the remnant's center, in units of (R_remnant + R_fragment)


@njit
def _free_slot(m, R, alive, start):
    """Index of the next preallocated empty slot (never used: R == 0) at or after start."""
    for f in range(start, len(m)):
        if R[f] == 0.0 and not alive[f] and m[f] == 0.0:
            return f
    raise RuntimeError("no free slot for a collision fragment: preallocate more spare slots")


@njit
def _spawn(c, X, V, M_group, n_f, m_f, R_f, comp_f, n_hat, Q, v, m, R, alive, big, comp, rc):
    """Put body c and n_f fragments of mass m_f on a ring around it, perpendicular to n_hat, so that the group's
    center of mass X and velocity V (total mass M_group = m[c] + n_f m_f) are exactly preserved. Fragments leave
    radially at FRAG_SPEED times the escape speed from c. Returns the first fragment index."""
    a = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = a - (a[0] * n_hat[0] + a[1] * n_hat[1] + a[2] * n_hat[2]) * n_hat
    e1 /= np.sqrt(e1[0] ** 2 + e1[1] ** 2 + e1[2] ** 2)
    e2 = np.array([n_hat[1] * e1[2] - n_hat[2] * e1[1], n_hat[2] * e1[0] - n_hat[0] * e1[2],
                   n_hat[0] * e1[1] - n_hat[1] * e1[0]])
    s = FRAG_DISTANCE * (R[c] + R_f)
    w = FRAG_SPEED * np.sqrt(2 * G * (m[c] + m_f) / s)
    dirs = np.zeros((n_f, 3))
    for k in range(n_f):
        phi = 2 * np.pi * k / n_f
        dirs[k] = np.cos(phi) * e1 + np.sin(phi) * e2
    dsum = np.zeros(3)
    for k in range(n_f):
        dsum += dirs[k]
    Q[c] = X - m_f * s * dsum / M_group                       # so that the group's center of mass stays at X
    v[c] = V - m_f * w * dsum / M_group
    first, f = -1, 0
    for k in range(n_f):
        f = _free_slot(m, R, alive, f)
        if k == 0:
            first = f
        Q[f] = Q[c] + s * dirs[k]
        v[f] = v[c] + w * dirs[k]
        m[f], R[f], alive[f], big[f], rc[f] = m_f, R_f, True, False, rc[c]
        comp[f] = comp_f
    return first


@njit
def _collide(i, j, Q, v, m, R, alive, big, comp, rc, mu, M_star, log, n_log, t_coll, m_frag):
    """Resolve the contact of i and j with nbody.collisions. Debris below m_frag goes back into the largest
    remnant (or, in hit-and-run, the projectile), so such a collision is a perfect merger or a clean bounce.
    Hit-and-run: the bodies are moved apart to touching along their line of centers and the normal part of their
    relative velocity is removed (a sliding contact); both keep their pair center of mass and momentum.
    Returns (n_log, first fragment index, number of fragments)."""
    assert n_log < len(log), "collision log is full"
    tg, pj = (i, j) if m[i] >= m[j] else (j, i)
    m_t, m_p = m[tg], m[pj]
    M_tot = m_t + m_p
    rv, u = Q[pj] - Q[tg], v[pj] - v[tg]
    rn = np.sqrt(rv[0] ** 2 + rv[1] ** 2 + rv[2] ** 2)
    vi = np.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
    n_hat = rv / rn
    cr = np.array([rv[1] * u[2] - rv[2] * u[1], rv[2] * u[0] - rv[0] * u[2], rv[0] * u[1] - rv[1] * u[0]])
    b = min(1.0, np.sqrt(cr[0] ** 2 + cr[1] ** 2 + cr[2] ** 2) / (rn * vi))
    regime, M_lr, M_proj, _, _, _, _, _ = outcome_scalar(m_t, m_p, vi, b)
    n_f = int((M_tot - M_lr - M_proj) / m_frag)
    E_before = total_energy(Q, v, m, alive, big, mu, M_star)
    X = (m_t * Q[tg] + m_p * Q[pj]) / M_tot
    V = (m_t * v[tg] + m_p * v[pj]) / M_tot
    first = -1
    if regime == HIT_AND_RUN:
        if n_f == 0:
            M_proj = m_p
        comp_p = comp[pj].copy()
        m_f = (m_p - M_proj) / n_f if n_f > 0 else 0.0
        R_proj = R[pj] * (M_proj / m_p) ** (1 / 3)
        R_f = R[pj] * (m_f / m_p) ** (1 / 3)
        D = (R[tg] + R_proj) * (1 + 1e-6)
        un = u[0] * n_hat[0] + u[1] * n_hat[1] + u[2] * n_hat[2]
        ut = u - un * n_hat if un < 0 else u.copy()              # remove the approaching normal velocity
        Q[tg] = X - (m_p / M_tot) * D * n_hat
        v[tg] = V - (m_p / M_tot) * ut
        Xg, Vg = X + (m_t / M_tot) * D * n_hat, V + (m_t / M_tot) * ut
        m[pj], R[pj] = M_proj, R_proj
        comp[pj] = comp_p * (M_proj / m_p)
        if n_f > 0:
            first = _spawn(pj, Xg, Vg, m_p, n_f, m_f, R_f, comp_p * (m_f / m_p), n_hat, Q, v, m, R, alive, big,
                           comp, rc)
        else:
            Q[pj], v[pj] = Xg, Vg
    elif regime == MERGE or n_f == 0:
        merge(tg, pj, Q, v, m, R, alive, big, comp)
        n_f = 0
    else:                                                        # partial accretion, erosion, disruption
        mix = np.array([comp[tg, 0], comp[tg, 1] + comp[pj, 0] + comp[pj, 1], comp[tg, 2] + comp[pj, 2],
                        comp[tg, 3] + comp[pj, 3]]) / M_tot     # as in merge(): the projectile's solids count as
        R3 = R[tg] ** 3 + R[pj] ** 3                             # collision mass; mixed density for the products
        m_f = (M_tot - M_lr) / n_f
        m[tg], R[tg] = M_lr, (R3 * M_lr / M_tot) ** (1 / 3)
        comp[tg] = mix * M_lr
        big[tg] = big[tg] or big[pj]
        m[pj], alive[pj] = 0.0, False
        comp[pj, :] = 0.0
        first = _spawn(tg, X, V, M_tot, n_f, m_f, (R3 * m_f / M_tot) ** (1 / 3), mix * m_f, n_hat, Q, v, m, R, alive,
                       big, comp, rc)
    log[n_log, 0], log[n_log, 1], log[n_log, 2], log[n_log, 3], log[n_log, 4] = t_coll, tg, pj, m_t, m_p
    log[n_log, 5] = E_before - total_energy(Q, v, m, alive, big, mu, M_star)
    log[n_log, 6], log[n_log, 7], log[n_log, 8] = regime, first, n_f
    log[n_log, 9], log[n_log, 10], log[n_log, 11], log[n_log, 12] = m[tg], m[pj], vi, b
    return n_log + 1, first, n_f


@njit
def _encounter_drift_fragmenting(members, Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, w0,
                                 dw, m_frag):
    """_encounter_drift with collision outcomes (_collide). After each collision the set is rebuilt, with any new
    fragments as members, and the Runge-Kutta integration continues from the collision time."""
    t, h = 0.0, dt / 10
    while True:
        k = len(members)
        y = np.zeros((k, 6))
        for a in range(k):
            y[a, 0:3] = Q[members[a]]
            y[a, 3:6] = v[members[a]]
        hit = False
        first, n_f = -1, 0
        while t < dt and not hit:
            h = min(h, dt - t)
            y_new, err = _dopri_step(y, h, members, m, alive, big, rc, mu, t, w0, dw)
            if err > 1.0:
                h *= max(0.2, 0.9 * err ** -0.2)
                continue
            t += h
            y = y_new
            h *= min(5.0, 0.9 * max(err, 1e-10) ** -0.2)
            for a in range(k):
                for b in range(a + 1, k):
                    if hit:
                        break
                    i, j = members[a], members[b]
                    if not interacts(i, j, alive, big):
                        continue
                    d = y[b, 0:3] - y[a, 0:3]
                    if np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2) < R[i] + R[j]:
                        for c in range(k):
                            if alive[members[c]]:
                                Q[members[c]] = y[c, 0:3]
                                v[members[c]] = y[c, 3:6]
                        n_log, first, n_f = _collide(i, j, Q, v, m, R, alive, big, comp, rc, mu, M_star, log, n_log,
                                                     t_now + t, m_frag)
                        hit = True
        if not hit:
            for a in range(k):
                if alive[members[a]]:
                    Q[members[a]] = y[a, 0:3]
                    v[members[a]] = y[a, 3:6]
            return n_log
        new = first + np.arange(n_f)                              # _free_slot hands out consecutive slots
        live = members[alive[members]]
        members = np.concatenate((live, new))


@njit
def step(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now):
    """One hybrid step. log rows: (time, survivor, absorbed, m_survivor, m_absorbed, energy lost). Returns n_log.

    rc: each body's changeover radius (critical_radii). It must stay fixed from step to step, or the split
    Hamiltonian would change every step and the scheme would no longer be symplectic; recompute it only when
    masses change (mergers, gas accretion).
    """
    acc = far_accelerations(Q, m, alive, big, rc)
    return _step(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, np.ones(len(m), dtype=np.int64),
                 acc, 0.0)


@njit
def step_resolving_pericenters(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, acc):
    """step(), but each body that passes pericenter quickly (pericenter_substeps) drifts in its own substeps.

    acc: the far accelerations at the current Q (far_accelerations), overwritten with those at the new Q, so the
    next step's opening kick reuses the previous step's closing one (same result, half the force evaluations).
    Recompute it whenever Q, m, alive or rc change between steps (removals, a new rc after mergers).
    """
    n_sub = pericenter_substeps(Q, v, alive, mu, dt)
    return _step(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, n_sub, acc, 0.0)


@njit
def step_fragmenting(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, acc, m_frag):
    """step_resolving_pericenters() with collision outcomes (Leinhardt & Stewart 2012, nbody.collisions) in place of
    perfect mergers. Debris is split into equal fragments of at least m_frag, which go into preallocated empty slots
    (alive False, m = 0, R = 0) and behave like planetesimals (big False). log needs LOG_COLS_FRAG columns.
    After any event, recompute rc and acc as for mergers."""
    assert m_frag > 0.0, "m_frag must be positive (use step_resolving_pericenters for perfect mergers)"
    assert log.shape[1] == LOG_COLS_FRAG, "the fragmenting log needs LOG_COLS_FRAG columns"
    n_sub = pericenter_substeps(Q, v, alive, mu, dt)
    return _step(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, n_sub, acc, m_frag)


@njit
def _substepped_drift(x, u, mu, dt, k, p0, p1, M_star):
    """One body's jump(dt/2) drift(dt) jump(dt/2), split into k substeps of jump(h/2) drift(h) jump(h/2), h = dt/k.
    The total momentum p behind the jump (the star's reflex motion) goes linearly from p0 to p1 over the step."""
    x, u = x.copy(), u.copy()
    h = dt / k
    for s in range(k):
        x += 0.5 * h * (p0 + (p1 - p0) * s / k) / M_star
        x, u = kepler_drift(x, u, mu, h)
        x += 0.5 * h * (p0 + (p1 - p0) * (s + 1) / k) / M_star
    return x, u


@njit
def _step(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, n_sub, acc, m_frag):
    """step() in which each body i with n_sub[i] > 1 that is not in an encounter does its jumps and Kepler drift
    in n_sub[i] substeps (_substepped_drift); everything else is the standard hybrid step. acc: far accelerations
    at the current Q on entry, at the new Q on return. m_frag = 0: perfect mergers; m_frag > 0: collision outcomes
    with fragments of at least m_frag (_encounter_drift_fragmenting)."""
    n = len(m)
    v += 0.5 * dt * acc
    p = np.zeros(3)
    for i in range(n):
        if alive[i]:
            p += m[i] * v[i]
    for i in range(n):
        if alive[i]:
            Q[i] += 0.5 * dt * p / M_star
    p0 = p.copy()

    # Kepler-drift everyone, then find pairs whose separation dips below the changeover radius during the step.
    Q1, v1 = _kepler_all(Q, v, alive, mu, dt)
    in_enc = np.zeros(n, dtype=np.bool_)
    group = np.arange(n)                              # union-find: bodies linked by a close pair share a group
    big_idx = np.flatnonzero(big & alive)
    alive_idx = np.flatnonzero(alive)                 # dead slots (e.g. spares for fragments) cost nothing
    for i in big_idx:
        for j in alive_idx:
            if not interacts(i, j, alive, big) or (big[j] and j < i):      # each big-big pair once
                continue
            # closest approach along the straight line between the start and end separations (scalar math: no
            # temporary arrays, which numba would allocate on the heap for every pair)
            ax, ay, az = Q[j, 0] - Q[i, 0], Q[j, 1] - Q[i, 1], Q[j, 2] - Q[i, 2]
            bx, by, bz = Q1[j, 0] - Q1[i, 0] - ax, Q1[j, 1] - Q1[i, 1] - ay, Q1[j, 2] - Q1[i, 2] - az
            bb = bx * bx + by * by + bz * bz
            tau = 0.0 if bb == 0 else min(1.0, max(0.0, -(ax * bx + ay * by + az * bz) / bb))
            cx, cy, cz = ax + tau * bx, ay + tau * by, az + tau * bz
            if cx * cx + cy * cy + cz * cz < max(rc[i], rc[j]) ** 2:
                in_enc[i] = True
                in_enc[j] = True
                ri, rj = _root(group, i), _root(group, j)
                group[max(ri, rj)] = min(ri, rj)
    p1 = np.zeros(3)                                  # the momentum after the drift, predicted from the Kepler drifts
    for i in range(n):
        if alive[i]:
            p1 += m[i] * v1[i]
    own_jumps = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        if alive[i] and not in_enc[i]:
            if n_sub[i] > 1:
                Q[i], v[i] = _substepped_drift(Q[i] - 0.5 * dt * p0 / M_star, v[i], mu, dt, n_sub[i], p0, p1, M_star)
                own_jumps[i] = True
            else:
                Q[i] = Q1[i]
                v[i] = v1[i]
    flagged = np.flatnonzero(in_enc)
    roots = np.empty(len(flagged), dtype=np.int64)
    for a in range(len(flagged)):
        roots[a] = _root(group, flagged[a])
    zero = np.zeros(3)
    was_alive = alive.copy()
    for root in np.unique(roots):                     # integrate each independent encounter group on its own
        members = flagged[roots == root]
        if (n_sub[members] > 1).any():                # a fast pericenter passage: the group carries its own jumps,
            for i in members:                         # as a velocity p(t) / M_star inside the Runge-Kutta drift
                Q[i] -= 0.5 * dt * p0 / M_star
                own_jumps[i] = True
            w0, dw = p0 / M_star, (p1 - p0) / (M_star * dt)
        else:
            w0, dw = zero, zero
        if m_frag == 0.0:
            n_log = _encounter_drift(members, Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now,
                                     w0, dw)
        else:
            n_log = _encounter_drift_fragmenting(members, Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log,
                                                 n_log, t_now, w0, dw, m_frag)
            for i in range(n):                        # new fragments share their group's frame
                if alive[i] and not was_alive[i]:
                    own_jumps[i] = own_jumps[members[0]]
                    was_alive[i] = True

    p[:] = 0.0
    for i in range(n):
        if alive[i]:
            p += m[i] * v[i]
    for i in range(n):
        if alive[i] and not own_jumps[i]:
            Q[i] += 0.5 * dt * p / M_star
    acc[:] = far_accelerations(Q, m, alive, big, rc)
    v += 0.5 * dt * acc
    return n_log


def from_heliocentric(x_h, u_h, m, M_star):
    """Heliocentric positions and velocities (relative to the star) -> democratic heliocentric (Q, barycentric v).

    The star moves with v_star = -sum m u_h / (M_star + sum m), and each body's barycentric velocity is u_h + v_star.
    """
    v_star = -(m @ u_h) / (M_star + m.sum())
    return x_h.copy(), u_h + v_star


def to_heliocentric(Q, v, m, M_star):
    """Democratic heliocentric -> heliocentric velocities: u_h = v - v_star with v_star = -sum m v / M_star."""
    return Q.copy(), v + (m @ v) / M_star


PERI_THETA = 0.42     # max angle (rad) a body may sweep near pericenter per (sub)step: 2 pi / 15, what a circular
                      # orbit at the inner edge gets with dt = P_in / 15, so near-circular bodies never trigger it
PERI_ZONE = 8.0       # substep while a body is within this many pericenter distances (5 left 2.4e-3 errors in a at
                      # q = 0.093 AU, 8 gives 7.5e-4; 3 left ~1% errors at q = 0.2)


@njit
def time_to_radius_inbound(r, vr, v2, e, mu, r_target):
    """Time until a body on the Kepler orbit (radius r, radial velocity vr, speed^2 v2, eccentricity e) next reaches
    r_target <= r while falling in (r_target = q gives the time to pericenter); inf if it never does. From Kepler's
    equation: a straight-line estimate from vr misses how fast an eccentric body falls in."""
    energy = 0.5 * v2 - mu / r
    if energy < 0:                                              # ellipse: eccentric anomaly E, mean anomaly E - e sin E
        a = -mu / (2 * energy)
        E = np.arccos(min(1.0, max(-1.0, (1 - r / a) / e))) if e > 0 else 0.0
        if vr < 0:
            E = 2 * np.pi - E
        E_in = 2 * np.pi - (np.arccos(min(1.0, max(-1.0, (1 - r_target / a) / e))) if e > 0 else 0.0)
        dM = (E_in - e * np.sin(E_in)) - (E - e * np.sin(E))
        return (dM % (2 * np.pi)) / np.sqrt(mu / a**3)
    if vr >= 0:
        return np.inf
    if energy == 0 or e <= 1:                                   # parabolic (measure zero): treat as arriving now
        return 0.0
    a = mu / (2 * energy)                                       # hyperbola: mean anomaly e sinh H - H
    H = np.arccosh(max(1.0, (1 + r / a) / e))
    H_t = np.arccosh(max(1.0, (1 + r_target / a) / e))
    return ((e * np.sinh(H) - H) - (e * np.sinh(H_t) - H_t)) / np.sqrt(mu / a**3)


@njit
def pericenter_substeps(Q, v, alive, mu, dt):
    """For each body, how many equal substeps its drift needs so that, if it is near pericenter (within PERI_ZONE
    pericenter distances, or falling into that zone during the step), it sweeps at most PERI_THETA radians per substep
    at its pericenter speed; 1 otherwise. Wisdom-Holman cannot resolve a pericenter passage much faster than one step
    (Rauch & Holman 1999); here it shows up through the star's reflex (jump) term, so only that body's jumps and
    Kepler drift are split (step_resolving_pericenters)."""
    n_sub = np.ones(len(Q), dtype=np.int64)
    for i in range(len(Q)):
        if not alive[i]:
            continue
        x0, x1, x2 = Q[i, 0], Q[i, 1], Q[i, 2]
        u0, u1, u2 = v[i, 0], v[i, 1], v[i, 2]
        r = np.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
        vr = (x0 * u0 + x1 * u1 + x2 * u2) / r
        v2 = u0 * u0 + u1 * u1 + u2 * u2
        h2 = (x1 * u2 - x2 * u1) ** 2 + (x2 * u0 - x0 * u2) ** 2 + (x0 * u1 - x1 * u0) ** 2
        e = np.sqrt(max(0.0, 1 + (v2 - 2 * mu / r) * h2 / mu**2))
        q = h2 / (mu * (1 + e))                                 # pericenter distance
        if r > PERI_ZONE * q and time_to_radius_inbound(r, vr, v2, e, mu, PERI_ZONE * q) > dt:   # outside the zone
            continue                                                                         # and not entering it
        v_p = np.sqrt(mu * (1 + e) / q)
        n_sub[i] = min(1000, max(1, int(np.ceil(v_p * dt / (q * PERI_THETA)))))
    return n_sub


@njit
def _encounter_labels(Q, Q1, alive, big, rc):
    """The encounter search of _step as a label per body: -1 free, else the root of its encounter group. Pairs whose
    straight-line closest approach between Q and Q1 dips below the changeover radius are linked (union-find)."""
    n = len(Q)
    group = np.arange(n)
    in_enc = np.zeros(n, dtype=np.bool_)
    big_idx = np.flatnonzero(big & alive)
    alive_idx = np.flatnonzero(alive)
    for i in big_idx:
        for j in alive_idx:
            if not interacts(i, j, alive, big) or (big[j] and j < i):
                continue
            ax, ay, az = Q[j, 0] - Q[i, 0], Q[j, 1] - Q[i, 1], Q[j, 2] - Q[i, 2]
            bx, by, bz = Q1[j, 0] - Q1[i, 0] - ax, Q1[j, 1] - Q1[i, 1] - ay, Q1[j, 2] - Q1[i, 2] - az
            bb = bx * bx + by * by + bz * bz
            tau = 0.0 if bb == 0 else min(1.0, max(0.0, -(ax * bx + ay * by + az * bz) / bb))
            cx, cy, cz = ax + tau * bx, ay + tau * by, az + tau * bz
            if cx * cx + cy * cy + cz * cz < max(rc[i], rc[j]) ** 2:
                in_enc[i] = True
                in_enc[j] = True
                ri, rj = _root(group, i), _root(group, j)
                group[max(ri, rj)] = min(ri, rj)
    labels = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        if in_enc[i]:
            labels[i] = _root(group, i)
    return labels


@njit
def _jump(Q, v, m, alive, M_star, h):
    """The star's reflex term for time h: every body moves by h P / M_star, P the current total momentum (exact)."""
    p = np.zeros(3)
    for i in range(len(m)):
        if alive[i]:
            p += m[i] * v[i]
    for i in range(len(m)):
        if alive[i]:
            Q[i] += h * p / M_star


@njit
def _step_nested(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, k, acc, m_frag):
    """kick(dt/2) [jump(h/2) drift(h) jump(h/2)]^k kick(dt/2), h = dt/k: Wisdom-Holman whose Kepler + jump part runs
    at the finer step h for every body (Kepler drifts for free bodies, the Runge-Kutta encounter integrator for each
    encounter group, both over h). Every piece is an exact (or, for groups, accurately integrated) flow with the
    current total momentum, so the map stays symplectic: no interpolated reflex momentum, hence no secular drift.
    Encounter groups are found once per step, over the whole step; fragments join their parent's group."""
    n = len(m)
    v += 0.5 * dt * acc
    Qd = Q.copy()
    _jump(Qd, v, m, alive, M_star, 0.5 * dt)
    Q1, _ = _kepler_all(Qd, v, alive, mu, dt)
    labels = _encounter_labels(Qd, Q1, alive, big, rc)
    roots = np.unique(labels[labels >= 0])
    zero = np.zeros(3)
    h = dt / k
    for s in range(k):
        _jump(Q, v, m, alive, M_star, 0.5 * h)
        for i in range(n):
            if alive[i] and labels[i] < 0:
                Q[i], v[i] = kepler_drift(Q[i], v[i], mu, h)
        for root in roots:
            members = np.flatnonzero((labels == root) & alive)
            if len(members) == 0:
                continue
            was_alive = alive.copy()
            if m_frag == 0.0:
                n_log = _encounter_drift(members, Q, v, m, R, alive, big, comp, rc, mu, M_star, h, log, n_log,
                                         t_now + s * h, zero, zero)
            else:
                n_log = _encounter_drift_fragmenting(members, Q, v, m, R, alive, big, comp, rc, mu, M_star, h, log,
                                                     n_log, t_now + s * h, zero, zero, m_frag)
                for i in range(n):
                    if alive[i] and not was_alive[i]:
                        labels[i] = root
        _jump(Q, v, m, alive, M_star, 0.5 * h)
    acc[:] = far_accelerations(Q, m, alive, big, rc)
    v += 0.5 * dt * acc
    return n_log


@njit
def step_nested(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, acc, m_frag):
    """Replacement for step_resolving_pericenters / step_fragmenting whose pericenter treatment is symplectic
    (final arc, 2026-11-21): if any body needs k > 1 pericenter substeps (pericenter_substeps), the whole Kepler + jump
    part of the step is split into k (_step_nested); otherwise it is exactly the standard step. m_frag = 0: perfect
    mergers (log of 6 or more columns); m_frag > 0: collision outcomes (log of LOG_COLS_FRAG columns).
    The old scheme interpolated the reflex momentum across the step for the substepped body only, which is not
    symplectic and drifted the energy by ~5e-4 per Myr in the Rung 6c runs (final_arc/energy_trace.py)."""
    if m_frag > 0.0:
        assert log.shape[1] == LOG_COLS_FRAG, "the fragmenting log needs LOG_COLS_FRAG columns"
    n_sub = pericenter_substeps(Q, v, alive, mu, dt)
    k = 1
    for i in range(len(m)):
        if alive[i] and n_sub[i] > k:
            k = n_sub[i]
    if k == 1:
        return _step(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, n_sub, acc, m_frag)
    return _step_nested(Q, v, m, R, alive, big, comp, rc, mu, M_star, dt, log, n_log, t_now, k, acc, m_frag)
