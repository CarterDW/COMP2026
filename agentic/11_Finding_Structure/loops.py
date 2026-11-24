"""The loop as a period finder.

For a trial period P:
  1. fold the light curve to phase and average it in NB phase bins;
  2. embed bin b as the point (m_b, m_{b+K}, m_{b+2K}), indices mod NB, with
     K = NB/3, so the three coordinates are the curve a third of a cycle apart;
  3. run ripser and score P by the most persistent H1 bar, in units of the
     bin-mean noise sigma_b = median(err) / sqrt(N / NB).

At the right period the bin means trace the light curve and the 48 points lie on
a closed loop. At a wrong one every bin mean is the overall mean plus noise of
size sigma_b, so the points form a blob with no persistent loop.

A sinusoid of amplitude A embeds on a circle of radius R = sqrt(3/2) A, because
sum_j cos^2(theta + 2 pi j/3) = 3/2. Its Rips H1 class dies at the side of the
inscribed equilateral triangle, sqrt(3) R = (3/sqrt 2) A = 2.121 A.

Empty bins: near periods commensurate with one day, the folded epochs pile into a
few phases and some bins are empty. Those bins are filled by linear
interpolation around the circle of phase, and `scan` returns how many were
filled at each trial period so the affected periods can be seen.
"""

import numpy as np
from ripser import ripser

NB = 48
K = NB // 3
DEATH_PER_AMP = 3 / np.sqrt(2)


def bin_means(t, mag, P, nb=NB):
    """Mean magnitude in nb phase bins (mean removed), and the number of empty bins."""
    b = ((t / P) % 1 * nb).astype(int)
    n = np.bincount(b, minlength=nb)
    s = np.bincount(b, weights=mag, minlength=nb)
    full = n > 0
    m = np.empty(nb)
    m[full] = s[full] / n[full]
    if not full.all():
        c = np.arange(nb)
        m[~full] = np.interp(c[~full], c[full], m[full], period=nb)
    return m - m.mean(), nb - full.sum()


def embed(m, k=K):
    return np.column_stack([m, np.roll(m, -k), np.roll(m, -2 * k)])


def h1(X):
    """The H1 persistence diagram of a point cloud, as an (n, 2) array of (birth, death)."""
    return ripser(X, maxdim=1)["dgms"][1]


def loop_score(t, mag, P, sigma_b):
    m, empty = bin_means(t, mag, P)
    d = h1(embed(m))
    best = (d[:, 1] - d[:, 0]).max() if len(d) else 0.0
    return best / sigma_b, empty


def sigma_bin(t, err):
    return np.median(err) / np.sqrt(t.size / NB)


def scan(t, mag, err, freqs):
    """Loop score and empty-bin count at every trial frequency (cycles / day)."""
    sb = sigma_bin(t, err)
    out = np.array([loop_score(t, mag, 1 / f, sb) for f in freqs])
    return out[:, 0], out[:, 1].astype(int)


def freq_grid(t, fmin=0.02, fmax=5.0, oversample=5):
    T = t.max() - t.min()
    return np.arange(fmin, fmax, 1 / (oversample * T))


# ---------------------------------------------------------------- the harmonic check
# Folding at k P (k not a multiple of 3) traces the same loop k times, so the loop
# score cannot tell P from 2P, 4P, 5P, ... The check below chooses within a
# harmonic family by how well the folded curve fits the data instead. At k P each
# phase bin spans k/48 of the true cycle, so the bin means smear the curve and chi^2
# rises. At P/2 an eclipsing binary's unequal eclipses land on top of each other,
# and chi^2 rises again.

def chi2_bins(t, mag, err, f, nb=NB):
    """chi^2 of the data about its own phase-bin means at frequency f."""
    b = ((t * f) % 1 * nb).astype(int)
    w = 1 / err**2
    n = np.bincount(b, weights=w, minlength=nb)
    s = np.bincount(b, weights=w * mag, minlength=nb)
    full = n > 0
    mean = np.zeros(nb)
    mean[full] = s[full] / n[full]
    return np.sum(w * (mag - mean[b]) ** 2)


def refine(t, mag, err, f, step, half_width):
    """The frequency within f +- half_width (grid `step`) with the lowest chi2_bins."""
    fs = np.arange(f - half_width, f + half_width + step / 2, step)
    fs = fs[fs > 0]
    c = np.array([chi2_bins(t, mag, err, x) for x in fs])
    return fs[np.argmin(c)], c.min()


def harmonic_check(t, mag, err, f, kmax=10, down=False):
    """Best member of the harmonic family k f (and f/k if down) by the folded chi^2.

    Only moves to shorter periods (k f) by default. Step 2 found that on real stars,
    which are not strictly periodic (second modes, alternating cycles, period
    drift), folding at k P lets the bin means of the k interleaved groups of cycles
    soak up that extra variance, so moves to f/k won by noise-like amounts of chi^2
    and broke 84 correct periods. A move to k f mixes phases when f is right, so it
    cannot win by accident. The eclipsing-binary half period (the one real case
    for f/2) is decided after classification, in step 3.

    Each candidate is refined on a grid 10x finer than the scan's, over +-k scan
    steps, because a frequency error of half a step becomes k times larger at k f.
    Returns (frequency, dchi2), where dchi2 is how much lower its chi^2 is than at
    the refined starting frequency, in units of the best fold's reduced chi^2. Real
    photometric errors can be under- or overestimated, and that normalization keeps
    the threshold meaningful. For correct errors it is close to 1. Moving is only worth
    it when dchi2 is larger than noise alone produces; the caller sets that threshold
    from pure-noise stars.
    """
    T = t.max() - t.min()
    step = 1 / (5 * T)
    f_ref, c_ref = refine(t, mag, err, f, step / 10, step)
    cands = set()
    for k in range(2, kmax + 1):
        cands |= {k * f, f / k} if down else {k * f}
    best = min((refine(t, mag, err, c, step / 10, step * max(c / f, 1)) for c in cands),
               key=lambda x: x[1])
    if best[1] >= c_ref:
        return f_ref, 0.0
    return best[0], (c_ref - best[1]) / (best[1] / (t.size - NB))
