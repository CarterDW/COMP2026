"""Checkerboard Metropolis for 2D spin models on an L x L periodic square lattice, in numba.

Arrays are (R, L, L): R independent replicas, each with its own temperature.
Black sites (i + j even) only have white neighbours and vice versa, so all sites
of one colour can be updated at once. Every (replica, row) of a colour is a
separate parallel task.

Two models share the sweep structure:
- XY: spins are angles theta (float), H = -sum cos(theta_i - theta_j).
- Ising: spins are +-1 (int8), H = -sum s_i s_j.
J = 1, k_B = 1, and one sweep is L^2 attempted moves. L must be even: with odd L
two sites of the same colour are neighbours across the periodic wrap.

Random numbers come from numba's per-thread generators, seeded by seed() below.
Streams are independent across threads but not bit-reproducible, because which
thread gets which row varies from run to run.
"""

import numpy as np
from numba import njit, prange

TWO_PI = 2 * np.pi


@njit(cache=True)
def seed(s):
    np.random.seed(s)


@njit(cache=True)
def _xy_site(th, r, i, j, beta, delta):
    """Metropolis move at site (i, j) of replica r, in place. Returns 1 if accepted.

    Proposal theta -> theta + delta * U(-1, 1) is symmetric, so the acceptance is
    min(1, exp(-beta dE)). The local field h = sum_j (cos, sin)(theta_j) gives
    E_i = -h . (cos, sin)(theta_i).
    """
    L = th.shape[1]
    hx = hy = 0.0
    for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
        t = th[r, a % L, b % L]
        hx += np.cos(t)
        hy += np.sin(t)
    old = th[r, i, j]
    new = old + delta * (2 * np.random.random() - 1)
    dE = hx * (np.cos(old) - np.cos(new)) + hy * (np.sin(old) - np.sin(new))
    if dE <= 0 or np.random.random() < np.exp(-beta * dE):
        th[r, i, j] = new % TWO_PI
        return 1
    return 0


@njit(parallel=True, cache=True)
def xy_sweep(th, beta, delta):
    """One sweep, black then white, in place. beta, delta are (R,). Returns acceptance (R,)."""
    R, L, _ = th.shape
    acc_row = np.zeros((R, L))
    for colour in (0, 1):
        for k in prange(R * L):
            r, i = k // L, k % L
            n = 0
            for j in range((i + colour) % 2, L, 2):
                n += _xy_site(th, r, i, j, beta[r], delta[r])
            acc_row[r, i] += n
    return acc_row.sum(axis=1) / (L * L)


@njit(parallel=True, cache=True)
def xy_site_moves(th, beta, delta, i, j, n_moves):
    """n_moves moves at site (i, j) only, in every replica. For testing the site kernel."""
    for r in prange(th.shape[0]):
        for _ in range(n_moves):
            _xy_site(th, r, i, j, beta[r], delta[r])


def xy_energy(theta):
    """Energy per spin, per replica: -(1/N) sum over the 2N bonds of cos(dtheta)."""
    bonds = sum(np.cos(theta - np.roll(theta, -1, ax)) for ax in (1, 2))
    return -bonds.mean(axis=(1, 2))


def xy_bond_sums(theta):
    """Per replica, (sum cos dtheta, sum sin dtheta) over x-bonds and over y-bonds: four arrays (R,).

    The stiffness is Upsilon = (1/N)[<sum_x cos> - beta <(sum_x sin)^2>], the free
    energy's response to a twist along x; averaging the x and y versions halves the noise.
    """
    dx = np.roll(theta, -1, 2) - theta
    dy = np.roll(theta, -1, 1) - theta
    return [f(d).sum(axis=(1, 2)) for d in (dx, dy) for f in (np.cos, np.sin)]


def wrap(d):
    """Angle differences wrapped to [-pi, pi)."""
    return (d + np.pi) % TWO_PI - np.pi


def vortices(theta):
    """Integer vortex charge on every plaquette, shape (R, L, L).

    Plaquette (i, j) has corners (i, j), (i, j+1), (i+1, j+1), (i+1, j), with x
    along j and y along i. Going around it anticlockwise, the wrapped angle
    differences sum to 2 pi q, with q in {-1, 0, +1}.
    """
    right = np.roll(theta, -1, 2)
    up_right = np.roll(right, -1, 1)
    up = np.roll(theta, -1, 1)
    loop = wrap(right - theta) + wrap(up_right - right) + wrap(up - up_right) + wrap(theta - up)
    return np.rint(loop / TWO_PI).astype(int)


def tune_delta(theta, beta, n_sweeps=200, target=0.5):
    """Warm up while adapting the step size towards the target acceptance. Returns delta (R,).

    Adapting breaks detailed balance, so delta is frozen after this and the
    measurement sweeps use it unchanged. Capped at pi, where the proposal is uniform.
    """
    delta = np.ones_like(beta)
    for n in range(n_sweeps):
        acc = xy_sweep(theta, beta, delta)
        if n % 10 == 9:
            delta = np.minimum(delta * (acc / target) ** 0.5 + 1e-3, np.pi)
    return delta


def run_xy(L, T, n_warm, n_meas, s, ordered=False):
    """Equilibrate and measure the energy. T is one temperature per replica; s seeds the run.

    Returns (theta, u) with u of shape (n_meas, R): the energy per spin after
    every measurement sweep.
    """
    seed(s)
    beta = 1 / np.asarray(T, float)
    R = len(beta)
    theta = np.zeros((R, L, L)) if ordered else np.random.default_rng(s).uniform(0, TWO_PI, (R, L, L))
    delta = tune_delta(theta, beta)
    for _ in range(n_warm):
        xy_sweep(theta, beta, delta)
    u = np.empty((n_meas, R))
    for n in range(n_meas):
        xy_sweep(theta, beta, delta)
        u[n] = xy_energy(theta)
    return theta, u


# ---- Ising ------------------------------------------------------------------------------------------------

T_C = 2 / np.log(1 + np.sqrt(2))


@njit(parallel=True, cache=True)
def ising_sweep(s, beta, glauber=True):
    """One sweep, black then white, in place. s is int8 (R, L, L), beta is (R,). Returns the acceptance rate (R,).

    Flipping s_i costs dE = 2 s_i h_i with h_i the sum of the four neighbours, so dE = 2x with
    x = s_i h_i in {-4, -2, 0, 2, 4}; the acceptance comes from a five-entry table per replica.
    - glauber=True (heat bath, the default): p = 1 / (1 + exp(beta dE)).
    - glauber=False (Metropolis): p = min(1, exp(-beta dE)).
    Both sample the Boltzmann distribution exactly, but only Glauber has sound dynamics on a
    checkerboard. Metropolis accepts every dE = 0 flip, so all zero-cost spins of a sublattice flip
    together, deterministically, and kinks on a wall run ballistically instead of diffusing: after a
    quench to 0.5 T_c the wall density falls as t^-0.75 instead of the t^-1/2 that random-site
    Metropolis gives (check_coarsening_rule in checks/kz_step1_engine.py). Use Glauber for dynamics.
    """
    R, L, _ = s.shape
    w = np.empty((R, 5))
    for r in range(R):
        for m in range(5):
            dE = 2.0 * (2 * m - 4)
            w[r, m] = 1 / (1 + np.exp(beta[r] * dE)) if glauber else min(1.0, np.exp(-beta[r] * dE))
    acc_row = np.zeros((R, L))
    for colour in (0, 1):
        for k in prange(R * L):
            r, i = k // L, k % L
            up, dn = (i + 1) % L, (i - 1) % L
            n = 0
            for j in range((i + colour) % 2, L, 2):
                x = s[r, i, j] * (s[r, up, j] + s[r, dn, j] + s[r, i, (j + 1) % L] + s[r, i, (j - 1) % L])
                if np.random.random() < w[r, x // 2 + 2]:
                    s[r, i, j] = -s[r, i, j]
                    n += 1
            acc_row[r, i] += n
    return acc_row.sum(axis=1) / (L * L)


def ising_energy(s):
    """Energy per spin, per replica: -(1/N) sum over the 2N bonds of s_i s_j."""
    s = s.astype(np.int32)
    return -(s * np.roll(s, -1, 1) + s * np.roll(s, -1, 2)).mean(axis=(1, 2))


def ising_mag(s):
    """Magnetization per spin, per replica (signed)."""
    return s.mean(axis=(1, 2), dtype=np.float64)


def ising_walls(s):
    """Unsatisfied bonds, for drawing domain walls: (x-bonds, y-bonds), each bool (R, L, L).

    x-bond (i, j) joins (i, j) and (i, j+1); y-bond (i, j) joins (i, j) and (i+1, j).
    """
    return s != np.roll(s, -1, 2), s != np.roll(s, -1, 1)


def onsager_u(T):
    """Exact energy per spin of the infinite lattice (Onsager)."""
    from scipy.special import ellipk
    b = 1 / np.asarray(T, float)
    kappa = 2 * np.sinh(2 * b) / np.cosh(2 * b) ** 2
    return -1 / np.tanh(2 * b) * (1 + 2 / np.pi * (2 * np.tanh(2 * b) ** 2 - 1) * ellipk(kappa ** 2))


def kaufman_logz(K, L):
    """Exact ln Z of the finite L x L periodic lattice at coupling K = 1/T (Kaufman 1949), J = 1.

    Z = (1/2) (2 sinh 2K)^(L^2/2) [Z1 + Z2 + Z3 + Z4], products of 2 cosh or 2 sinh of L gamma_k / 2 over
    odd (Z1, Z2) or even (Z3, Z4) k < 2L, with cosh gamma_k = cosh 2K cosh 2K* - cos(pi k / L) and the signed
    gamma_0 = 2(K - K*), tanh K* = exp(-2K). Checked against enumeration of all 4 x 4 states.
    """
    Ks = -0.5 * np.log(np.tanh(K))
    k = np.arange(2 * L)
    g = np.arccosh(np.maximum(np.cosh(2 * K) * np.cosh(2 * Ks) - np.cos(np.pi * k / L), 1.0))
    g[0] = 2 * (K - Ks)
    terms = []
    for x in (g[1::2], g[0::2]):
        for f in (np.cosh, np.sinh):
            v = 2 * f(L * x / 2)
            terms.append((np.log(np.abs(v)).sum(), np.prod(np.sign(v))))
    mx = max(t[0] for t in terms)
    tot = sum(sg * np.exp(lv - mx) for lv, sg in terms)
    return np.log(0.5) + L * L / 2 * np.log(2 * np.sinh(2 * K)) + mx + np.log(tot)


def kaufman_u(T, L, h=1e-6):
    """Exact energy per spin of the finite L x L periodic lattice, -d ln Z / dK / L^2."""
    K = 1 / T
    return -(kaufman_logz(K + h, L) - kaufman_logz(K - h, L)) / (2 * h) / L ** 2


def yang_m(T):
    """Exact spontaneous magnetization (Yang); zero at and above T_c."""
    b = 1 / np.asarray(T, float)
    return np.where(np.asarray(T) < T_C, np.clip(1 - np.sinh(2 * b) ** -4.0, 0, None) ** 0.125, 0.0)


# ---- Kawasaki (conserved magnetization) --------------------------------------------------------------------

@njit(parallel=True, cache=True)
def kawasaki_sweep(s, beta, order):
    """One Kawasaki sweep, in place: every one of the 2 L^2 bonds is offered one spin exchange, Glauber acceptance.

    Bonds are split into 16 classes, (orientation, line parity, offset mod 4): horizontal bonds
    (i, j)-(i, j+1) with i % 2 == p and j % 4 == c, and vertical ones (i, j)-(i+1, j) with j % 2 == p and
    i % 4 == c. No two bonds of one class share a site or have neighbouring sites, so a class is updated
    in parallel exactly. order (16,) is the class order for this sweep (shuffle it per sweep). Needs
    L % 4 == 0. Exchanging unequal spins a, b costs dE = (s_a - s_b)(h_a - h_b) with h the sum over the
    other three neighbours of each; accepted with probability 1 / (1 + exp(beta dE)). Returns the
    accepted exchanges per site (R,).
    """
    R, L, _ = s.shape
    acc = np.zeros((R, L))
    for cls in order:
        o, p, c = cls // 8, (cls // 4) % 2, cls % 4
        for k in prange(R * (L // 2)):
            r, line = k // (L // 2), 2 * (k % (L // 2)) + p
            n = 0
            for pos in range(c, L, 4):
                if o == 0:
                    ai, aj, bi, bj = line, pos, line, (pos + 1) % L
                else:
                    ai, aj, bi, bj = pos, line, (pos + 1) % L, line
                sa, sb = s[r, ai, aj], s[r, bi, bj]
                if sa == sb:
                    continue
                if o == 0:
                    ha = s[r, (ai + 1) % L, aj] + s[r, (ai - 1) % L, aj] + s[r, ai, (aj - 1) % L]
                    hb = s[r, (bi + 1) % L, bj] + s[r, (bi - 1) % L, bj] + s[r, bi, (bj + 1) % L]
                else:
                    ha = s[r, ai, (aj + 1) % L] + s[r, ai, (aj - 1) % L] + s[r, (ai - 1) % L, aj]
                    hb = s[r, bi, (bj + 1) % L] + s[r, bi, (bj - 1) % L] + s[r, (bi + 1) % L, bj]
                dE = (sa - sb) * (ha - hb)
                if np.random.random() < 1.0 / (1.0 + np.exp(beta[r] * dE)):
                    s[r, ai, aj], s[r, bi, bj] = sb, sa
                    n += 1
            acc[r, line] += n
    return acc.sum(axis=1) / (L * L)
