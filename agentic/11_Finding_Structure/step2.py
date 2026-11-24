"""Step 2: period finding on real OGLE-III light curves.

    python step2.py compute   # ~1 h on 24 workers; resumable: each star is appended to
                              # results/step2_rows.jsonl, and a rerun skips finished stars.
                              # Progress in results/step2_progress.txt
    python step2.py plot      # checks, figures, the wrong-period budget entry

Sample: every LMC classical Cepheid with an I light curve, all Type II and anomalous
Cepheids, and fixed random draws of 500 RRab, 500 RRc, 200 RRd and 500 eclipsing
binaries. Lomb-Scargle (1 and 3 terms) runs on all of them. The loop runs on 100
stars per class (all 83 anomalous Cepheids), because it costs ~60 s a star and step 1
showed Lomb-Scargle is the better finder.
"""

import json
import os
import sys
import time
import numpy as np
from multiprocessing import Pool
from astropy.timeseries import LombScargle
import lightcurves as lc
import loops
import ogle

OUT = "results/"
ROWS = OUT + "step2_rows.jsonl"          # one line per finished star
PROGRESS = OUT + "step2_progress.txt"
DRAWS = {"RRab": 500, "RRc": 500, "RRd": 200, "ECL": 500}
LOOP_CLASSES = {"CEP F": 100, "CEP 1O": 100, "T2CEP": 100, "ACEP F": 62, "ACEP 1O": 21,
                "RRab": 100, "RRc": 100, "ECL": 100}
FMIN = 0.008                       # P < 125 d
WORKERS = 24


def sample():
    """The catalog rows to scan and, for each, whether the loop runs on it."""
    rows = [r for r in ogle.read_all()
            if os.path.exists(f"{ogle.ROOT}{r['dir']}/phot/I/{r['id']}.dat")]
    rng = np.random.default_rng(2)
    keep = []
    for cls in sorted({r["cls"] for r in rows}):
        rs = [r for r in rows if r["cls"] == cls]
        if cls in DRAWS:
            rs = [rs[i] for i in np.sort(rng.choice(len(rs), DRAWS[cls], replace=False))]
        n_loop = LOOP_CLASSES.get(cls, 0)
        pick = set(rng.choice(len(rs), n_loop, replace=False)) if n_loop else set()
        keep += [dict(r, loop=i in pick) for i, r in enumerate(rs)]
    return keep


def run(row):
    t, mag, err = ogle.light_curve(row)
    f = loops.freq_grid(t, fmin=FMIN)
    out = dict(N=t.size, T=t.max() - t.min(), med_err=np.median(err))
    methods = {"ls1": LombScargle(t, mag, err, nterms=1).power(f),
               "ls3": LombScargle(t, mag, err, nterms=3).power(f)}
    if row["loop"]:
        methods["tda"] = loops.scan(t, mag, err, f)[0]
    for m, p in methods.items():
        fb = f[np.argmax(p)]
        fc, dc = loops.harmonic_check(t, mag, err, fb)
        out.update({f"{m}_raw": fb, f"{m}_chk": fc, f"{m}_dchi2": dc, f"{m}_peak": p.max()})
    # Signal to noise at the catalog period: first-harmonic amplitude over the rms
    # residual of an order-8 Fourier fit. Step 1's synthetic Cepheid at sigma has
    # A1 / sigma = 0.3 / sigma, which is how the two are compared.
    fit = lc.fourier_fit(t, mag, err, row["periods"][0], 8)
    phi = (t - lc.T0) / row["periods"][0] % 1
    resid = mag - lc.fourier(phi, fit["m0"], fit["amps"], fit["phases"])
    out.update(A1=fit["amps"][0], rms=resid.std())
    return out


def compute():
    """Scan every star not already in ROWS. Safe to kill and rerun: each finished star
    is appended to ROWS as one JSON line, and a rerun skips those.

    Order: Lomb-Scargle-only stars first, Cepheids before the rest, because the
    budget entry needs those. Then the loop stars, which are the slow ones.
    """
    rows = sample()
    done = set()
    if os.path.exists(ROWS):
        done = {json.loads(ln)["id"] for ln in open(ROWS)}
    todo = [r for r in rows if r["id"] not in done]
    todo.sort(key=lambda r: (r["loop"], not r["cls"].startswith("CEP")))
    with open(PROGRESS, "a") as fp:
        fp.write(f"{time.strftime('%H:%M')} start: {len(rows)} stars, {len(done)} already "
                 f"done, {len(todo)} to go ({sum(r['loop'] for r in todo)} with the loop)\n")
    t0 = time.time()
    with Pool(WORKERS) as pool, open(ROWS, "a") as out:
        for n, res in enumerate(pool.imap_unordered(_one, todo)):
            out.write(json.dumps(res) + "\n")
            out.flush()
            if (n + 1) % 25 == 0 or n + 1 == len(todo):
                with open(PROGRESS, "a") as fp:
                    fp.write(f"{time.strftime('%H:%M')} {len(done) + n + 1}/{len(rows)} done, "
                             f"{(time.time() - t0) / 60:.1f} min this run\n")


def _one(row):
    res = run(row)
    return dict(res, id=row["id"], cls=row["cls"], loop=row["loop"], I=row["I"], V=row["V"],
                periods=row["periods"])


def load():
    """All finished stars, as a dict of arrays (multi-mode periods padded with NaN)."""
    recs = [json.loads(ln) for ln in open(ROWS)]
    keys = sorted({k for r in recs for k in r} - {"periods"})
    out = {k: np.array([r.get(k, np.nan) for r in recs]) for k in keys}
    out["P_cat"] = np.array([r["periods"] + [np.nan] * (3 - len(r["periods"])) for r in recs])
    return out


if __name__ == "__main__" and sys.argv[1] == "compute":
    compute()


# ====================================================================== checks and figures
def outcome(f, Ps, T):
    """Like step 1's, but correct if f matches any of the catalog's modes."""
    tol = 1 / T
    fs = [1 / P for P in Ps if P == P]
    if any(abs(f - x) < tol for x in fs):
        return "correct"
    f0 = fs[0]
    for k in range(2, 11):
        if abs(f - k * f0) < tol:
            return "half period" if k == 2 else f"period / {k}"
        if abs(f - f0 / k) < tol:
            return "double period" if k == 2 else f"period x {k}"
    if min(abs(f - abs(x + n)) for x in fs for n in (-2, -1, 1, 2)) < tol:
        return "daily alias"
    if min(abs(f - abs(2 * f0 + n)) for n in (-2, -1, 1, 2)) < tol:
        return "alias of half period"
    return "other"


def _recheck(arg):
    row, raw = arg
    t, mag, err = ogle.light_curve(row)
    return {m: (loops.harmonic_check(t, mag, err, f) if f == f else (np.nan, np.nan))
            for m, f in raw.items()}


def step1_threshold():
    for line in open(OUT + "step1_log.txt"):
        if line.startswith("harmonic check:"):
            return float(line.split("=")[1])
    raise ValueError("no harmonic-check threshold in step1_log.txt; run step1.py plot")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import Counter
    INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    log = open(OUT + "step2_log.txt", "w")

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        log.write(s + "\n")

    z = load()
    thr = step1_threshold()
    # The scan stored a harmonic check that could also move to longer periods. Redo it
    # with loops.harmonic_check as it is now (shorter periods only); it's cheap.
    rowmap = {r["id"]: r for r in ogle.read_all()}
    args = [(rowmap[i], {m: z[f"{m}_raw"][k] for m in ("ls1", "ls3", "tda")})
            for k, i in enumerate(z["id"])]
    with Pool(WORKERS) as pool:
        redo = pool.map(_recheck, args, chunksize=20)
    for m in ("ls1", "ls3", "tda"):
        z[f"{m}_chk"] = np.array([r[m][0] for r in redo])
        z[f"{m}_dchi2"] = np.array([r[m][1] for r in redo])
    n = len(z["id"])
    say(f"{n} stars; harmonic-check threshold {thr:.1f} (from step 1's noise stars)")
    say(f"epochs: median {np.median(z['N']):.0f}, range {z['N'].min():.0f}-{z['N'].max():.0f};"
        f" baseline median {np.median(z['T']):.0f} d")
    allrows = ogle.read_all()
    nofile = Counter(r["cls"] for r in allrows
                     if not os.path.exists(f"{ogle.ROOT}{r['dir']}/phot/I/{r['id']}.dat"))
    say(f"catalog stars without an I light curve, by class: {dict(nofile)}")
    nf = [r for r in allrows if r["cls"] == "CEP F"]
    P_no = np.array([r["periods"][0] for r in nf
                     if not os.path.exists(f"{ogle.ROOT}{r['dir']}/phot/I/{r['id']}.dat")])
    P_yes = np.array([r["periods"][0] for r in nf
                      if os.path.exists(f"{ogle.ROOT}{r['dir']}/phot/I/{r['id']}.dat")])
    say(f"  their periods: median {np.median(P_no):.1f} d (min {P_no.min():.1f}); F Cepheids"
        f" with light curves: median {np.median(P_yes):.1f} d, "
        f"{(P_yes > P_no.min()).sum()} above {P_no.min():.1f} d")

    def chosen(m):
        """The pipeline's answer for method m: the harmonic check's frequency if it beats
        the threshold, else the scan's highest peak."""
        return np.where(z[f"{m}_dchi2"] > thr, z[f"{m}_chk"], z[f"{m}_raw"])

    oc = {}
    for m in ("ls1", "ls3", "tda"):
        has = np.isfinite(z[f"{m}_raw"])
        for tag, f in (("raw", z[f"{m}_raw"]), ("checked", chosen(m))):
            oc[m, tag] = np.array([outcome(fi, Ps, T) if h else "n/a"
                                   for fi, Ps, T, h in zip(f, z["P_cat"], z["T"], has)])

    classes = ["CEP F", "CEP 1O", "CEP F/1O", "CEP 1O/2O", "CEP 2O", "T2CEP", "ACEP F",
               "ACEP 1O", "RRab", "RRc", "RRd", "ECL"]
    say("\nFraction with the catalog period (any mode), raw -> after the harmonic check:")
    say(f"  {'class':10s} {'N':>5s}  {'LS 1 term':>16s} {'LS 3 terms':>16s}   "
        f"{'loop (N)':>20s}")
    for c in classes:
        sel = z["cls"] == c
        cells = []
        for m in ("ls1", "ls3", "tda"):
            s2 = sel & (oc[m, "raw"] != "n/a")
            if s2.sum() == 0:
                cells.append("—")
                continue
            r = (oc[m, "raw"][s2] == "correct").mean()
            k = (oc[m, "checked"][s2] == "correct").mean()
            cells.append(f"{r:.3f} -> {k:.3f}" + (f" ({s2.sum()})" if m == "tda" else ""))
        say(f"  {c:10s} {sel.sum():5d}  {cells[0]:>16s} {cells[1]:>16s}   {cells[2]:>20s}")
    say("\nFailures of LS 1 term after the check, by class and kind:")
    for c in classes:
        sel = (z["cls"] == c) & (oc["ls1", "checked"] != "correct")
        if sel.any():
            say(f"  {c:10s} " + ", ".join(f"{k} {v}" for k, v in
                                          Counter(oc["ls1", "checked"][sel]).most_common()))
    sel = z["cls"] == "CEP F"
    frac = (oc["ls1", "checked"][sel] == "correct").mean()
    say(f"\nCHECK F Cepheids, LS 1 term + check: {frac:.4f} correct "
        f"({'PASS' if frac > 0.98 else 'FAIL'} against > 0.98)")
    puls = np.isin(z["cls"], classes[:-1])
    bad = puls & (oc["ls1", "checked"] != "correct")
    kinds = Counter(oc["ls1", "checked"][bad])
    say(f"CHECK pulsator failures that are harmonics or aliases: "
        f"{sum(v for k, v in kinds.items() if k != 'other')} of {bad.sum()}")

    # Signal to noise: A1 / rms at the catalog period. Step 1's synthetic Cepheid
    # had A1 / sigma = 0.3 / sigma: 6 at sigma = 0.05, 1.5 at 0.2, 0.6 at 0.5.
    snr = z["A1"] / z["rms"]
    say("\nA1 / rms at the catalog period (step 1's synthetic Cepheid: 6, 1.5, 0.6 at "
        "sigma = 0.05, 0.2, 0.5):")
    for c in ("CEP F", "CEP 1O", "T2CEP", "RRab", "RRc", "ECL"):
        s = snr[z["cls"] == c]
        say(f"  {c:8s} median {np.median(s):6.1f}, 5th percentile {np.percentile(s, 5):5.2f}, "
            f"fraction below 1.5: {(s < 1.5).mean():.3f}")
    s = snr[z["cls"] == "CEP F"]
    pred = (s < 0.6).mean()
    say(f"CHECK step 1 predicts LS 1 term + check fails only below A1/sigma ~ 0.6-1.5, "
        f"i.e. for at most {(s < 1.5).mean():.3f} of F Cepheids; observed failure rate "
        f"{1 - frac:.4f}")

    # ------------------------------------------------------------ figure 1: recovered vs catalog
    COL = {"CEP F": "#2a78d6", "CEP 1O": "#eb6834", "T2CEP": "#1baf7a", "ACEP F": "#eda100",
           "RRab": "#e87ba4", "RRc": "#008300", "RRd": "#6250d6", "ECL": "#e34948"}
    LAB = {"CEP F": "Cepheid F", "CEP 1O": "Cepheid 1O", "T2CEP": "Type II Cepheid",
           "ACEP F": "anomalous Cepheid", "RRab": "RR Lyrae ab", "RRc": "RR Lyrae c",
           "RRd": "RR Lyrae d", "ECL": "eclipsing binary"}
    group = np.array(["ACEP F" if c.startswith("ACEP") else
                      ("CEP 1O" if c in ("CEP 1O", "CEP 1O/2O", "CEP 2O", "CEP 1O/3O",
                                         "CEP 1O/2O/3O") else
                       ("CEP F" if c in ("CEP F", "CEP F/1O", "CEP F/1O/2O") else c))
                      for c in z["cls"]])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    Pg = np.logspace(np.log10(0.15), np.log10(130), 400)
    for ax, m, title in [(axes[0], "ls1", f"Lomb–Scargle (1 term) + harmonic check, all "
                          f"{n} stars"),
                         (axes[1], "tda", f"Loop + harmonic check, "
                          f"{int(np.isfinite(z['tda_raw']).sum())}-star subset")]:
        for k, ls, lab in [(1, "-", "1:1"), (2, ":", "2:1, 1:2"), (0.5, ":", None)]:
            ax.plot(Pg, Pg * k, color=INK2, lw=0.8, ls=ls)
        for sgn in (1, -1):
            Pa = 1 / np.abs(1 / Pg + sgn)
            ax.plot(Pg, Pa, color=INK2, lw=0.8, ls="--")
        has = np.isfinite(z[f"{m}_raw"])
        # Double-mode stars: plot against whichever catalog mode is nearest in frequency.
        fch = chosen(m)
        near = np.argmin(np.abs(1 / np.where(np.isfinite(z["P_cat"]), z["P_cat"], np.inf)
                                - fch[:, None]), axis=1)
        P_x = z["P_cat"][np.arange(n), near]
        for g in COL:
            s = has & (group == g)
            ax.plot(P_x[s], 1 / fch[s], "o", ms=3.5, color=COL[g], alpha=0.7,
                    mew=0, label=f"{LAB[g]} ({s.sum()})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.15, 130)
        ax.set_ylim(0.1, 200)
        ax.set_xlabel("catalog period (days; the nearest mode for double-mode stars)")
        ax.set_ylabel("recovered period (days)")
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", markerscale=1.5)
    axes[1].text(0.97, 0.03, "solid 1:1   dotted 2:1 and 1:2\ndashed 1-day aliases",
                 transform=axes[1].transAxes, ha="right", fontsize=8, color=INK2)
    fig.suptitle("Real OGLE-III LMC light curves: recovered vs catalog period",
                 x=0.02, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT + "step2_recovered.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ figure 2: failure gallery
    fails = [i for i in np.where(puls & (oc["ls1", "checked"] != "correct"))[0]]
    fails = sorted(fails, key=lambda i: (not z["cls"][i].startswith("CEP"), z["cls"][i]))[:8]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4))
    for ax, i in zip(axes.flat, fails):
        t, mag, err = ogle.light_curve(rowmap[z["id"][i]])
        for P, col, lab in [(z["P_cat"][i, 0], COL["CEP F"], "catalog"),
                            (1 / chosen("ls1")[i], COL["CEP 1O"], "found")]:
            ax.plot((t / P) % 1, mag, "o", ms=2, color=col, alpha=0.5, mew=0,
                    label=f"{lab} {P:.4f} d")
        ax.invert_yaxis()
        ax.set_title(f"{z['id'][i]} ({z['cls'][i]})\n{oc['ls1', 'checked'][i]}", loc="left",
                     fontsize=9)
        ax.legend(frameon=False, fontsize=7, loc="lower left", markerscale=2)
        ax.set_xlabel("phase")
    for ax in axes.flat[len(fails):]:
        ax.axis("off")
    fig.suptitle("Pulsators where Lomb–Scargle + check disagrees with the catalog: folded "
                 "at both periods", x=0.02, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT + "step2_failures.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ the budget entry
    # Fundamental-mode LMC Cepheids with catalog I and V: the LMC intercept with
    # label-free periods (LS 1 term + check) minus the intercept with catalog periods,
    # both with 3-sigma clipping, classes from the catalog. Paired bootstrap for the
    # uncertainty of the difference.
    sel = (z["cls"] == "CEP F") & np.isfinite(z["I"]) & np.isfinite(z["V"])
    W = z["I"][sel] - 1.55 * (z["V"][sel] - z["I"][sel])
    x_cat = np.log10(z["P_cat"][sel, 0]) - 1
    x_lf = np.log10(1 / chosen("ls1")[sel]) - 1
    a_cat = ogle.clipped_line(x_cat, W)
    a_lf = ogle.clipped_line(x_lf, W)
    rng = np.random.default_rng(5)
    boot = []
    for _ in range(200):
        j = rng.integers(0, W.size, W.size)
        boot.append(ogle.clipped_line(x_lf[j], W[j])[0] - ogle.clipped_line(x_cat[j], W[j])[0])
    bias, unc = a_lf[0] - a_cat[0], np.std(boot)
    say(f"\nBUDGET wrong periods: {sel.sum()} F Cepheids with I and V")
    say(f"  catalog periods:    W_I = {a_cat[0]:.4f} {a_cat[1]:+.4f}(log P - 1), "
        f"rms {a_cat[3]:.4f}, kept {a_cat[2]}")
    say(f"  label-free periods: W_I = {a_lf[0]:.4f} {a_lf[1]:+.4f}(log P - 1), "
        f"rms {a_lf[3]:.4f}, kept {a_lf[2]}")
    say(f"  bias {bias:+.5f} mag, bootstrap uncertainty {unc:.5f} mag "
        f"({0.461 * 100 * abs(bias):.3f}% of distance)")
    entry = dict(bias=bias, uncertainty=unc, step=2,
                 how="LMC F Cepheids (catalog classes, catalog I and V, W_I = I - 1.55(V-I)); "
                     "3-sigma-clipped linear PL at log P = 1; periods from Lomb-Scargle "
                     "(1 term) + harmonic check vs the OGLE catalog; 200 paired bootstraps")
    budget = json.load(open(OUT + "budget.json")) if os.path.exists(OUT + "budget.json") else {}
    budget["wrong periods"] = entry
    json.dump(budget, open(OUT + "budget.json", "w"), indent=2)
    log.close()


if __name__ == "__main__" and sys.argv[1] == "plot":
    plot()
