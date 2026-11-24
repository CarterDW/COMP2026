"""Step 1: the loop as a period finder, on synthetic stars.

    python step1.py compute   # scans (~15 min on 30 cores), cached to results/step1_scans.npz
    python step1.py plot      # checks and figures from the cache

Outputs in results/: step1_loop.png, step1_periodograms.png, step1_recovery.png,
step1_log.txt.
"""

import sys
import numpy as np
from multiprocessing import Pool
from astropy.timeseries import LombScargle
import lightcurves as lc
import loops

OUT = "results/"
CACHE = OUT + "step1_scans.npz"
KINDS = ["cepheid", "rrab", "rrc", "eclipsing"]
SIGMAS = [0.05, 0.2, 0.5, 1.0, 1.5]
N_PER = 20                   # stars per (kind, sigma)
N_NOISE = 100                # pure-noise stars for the false-alarm thresholds
SHOW_SIGMA = 0.05            # the showcase periodograms


def star_for(spec):
    """Rebuild a star from (kind, sigma, seed): random period within +-20% and epoch."""
    kind, sigma, seed = spec
    rng = np.random.default_rng(seed)
    return lc.make(kind, rng, sigma=sigma, P_scale=rng.uniform(0.8, 1.2),
                   phase0=rng.random())


def run(spec, keep=False):
    s = star_for(spec)
    f = loops.freq_grid(s["t"])
    tda, empty = loops.scan(s["t"], s["mag"], s["err"], f)
    ls1 = LombScargle(s["t"], s["mag"], s["err"], nterms=1).power(f)
    ls3 = LombScargle(s["t"], s["mag"], s["err"], nterms=3).power(f)
    best = {k: f[np.argmax(v)] for k, v in [("tda", tda), ("ls1", ls1), ("ls3", ls3)]}
    res = dict(best=best, peak=dict(tda=tda.max(), ls1=ls1.max(), ls3=ls3.max()),
               P=s["P"], T=s["t"].max() - s["t"].min())
    if keep:
        res.update(f=f, tda=tda, empty=empty, ls1=ls1, ls3=ls3)
    return res


def run_keep(spec):
    return run(spec, keep=True)


def specs():
    rec = [(k, sg, 10_000 * (i + 1) + 100 * j + n)
           for i, k in enumerate(KINDS) for j, sg in enumerate(SIGMAS) for n in range(N_PER)]
    noise = [("noise", 0.05, 900_000 + n) for n in range(N_NOISE)]
    show = [(k, SHOW_SIGMA, 77 + i) for i, k in enumerate(KINDS)]
    return rec, noise, show


def compute():
    rec, noise, show = specs()
    with Pool(30) as pool:
        r_show = pool.map(run_keep, show)
        r_rec = pool.map(run, rec, chunksize=2)
        r_noise = pool.map(run, noise, chunksize=2)
    flat = lambda rs, m: np.array([r["best"][m] for r in rs])
    peak = lambda rs, m: np.array([r["peak"][m] for r in rs])
    np.savez(CACHE,
             rec_spec=np.array(rec, dtype=object), noise_spec=np.array(noise, dtype=object),
             rec_P=np.array([r["P"] for r in r_rec]), rec_T=np.array([r["T"] for r in r_rec]),
             **{f"rec_best_{m}": flat(r_rec, m) for m in ("tda", "ls1", "ls3")},
             **{f"rec_peak_{m}": peak(r_rec, m) for m in ("tda", "ls1", "ls3")},
             **{f"noise_peak_{m}": peak(r_noise, m) for m in ("tda", "ls1", "ls3")},
             **{f"show{i}_{k}": r[k] for i, r in enumerate(r_show)
                for k in ("f", "tda", "empty", "ls1", "ls3", "P")})


def outcome(f, f0, T):
    """Classify a recovered frequency against the true one."""
    tol = 1 / T
    if abs(f - f0) < tol:
        return "correct"
    if abs(f - 2 * f0) < tol:
        return "half period"
    if abs(f - f0 / 2) < tol:
        return "double period"
    if min(abs(f - abs(f0 + n)) for n in (-2, -1, 1, 2)) < tol:
        return "daily alias"
    return "other"


if __name__ == "__main__" and sys.argv[1] == "compute":
    compute()


# ====================================================================== plots and checks
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import Counter

    INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
    M_COL = {"tda": "#2a78d6", "ls1": "#eb6834", "ls3": "#1baf7a"}
    M_LAB = {"tda": "loop (H₁ persistence)", "ls1": "Lomb–Scargle, 1 term",
             "ls3": "Lomb–Scargle, 3 terms"}
    K_LAB = {"cepheid": "Cepheid", "rrab": "RR Lyrae ab", "rrc": "RR Lyrae c",
             "eclipsing": "Eclipsing binary"}
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    log = open(OUT + "step1_log.txt", "w")

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        log.write(s + "\n")

    # ------------------------------------------------------------ analytic loop checks
    A = 0.2
    c = (np.arange(loops.NB) + 0.5) / loops.NB
    m = A * np.cos(2 * np.pi * c)
    d = loops.h1(loops.embed(m - m.mean()))
    say(f"sinusoid at bin centres: H1 death {d[:, 1].max():.7f}, "
        f"predicted 3/sqrt(2) A = {loops.DEATH_PER_AMP * A:.7f}, bars {len(d)}")
    # With noise the loop dies early: a few of the 48 points get pushed inward and
    # fill the hole sooner. If that's all it is, the shortfall scales with sigma_b.
    pred = loops.DEATH_PER_AMP * lc.KINDS["sinusoid"]["A1"] * np.sinc(1 / loops.NB)
    say(f"noisy sinusoid stars, 100 each; noiseless prediction {pred:.4f} (with sinc):")
    for sg in (0.005, 0.01, 0.02, 0.04):
        deaths, sbs = [], []
        for s in range(100):
            st = lc.make("sinusoid", np.random.default_rng(500 + s), sigma=sg)
            mb, _ = loops.bin_means(st["t"], st["mag"], st["P"])
            deaths.append(loops.h1(loops.embed(mb))[:, 1].max())
            sbs.append(loops.sigma_bin(st["t"], st["err"]))
        short = (pred - np.mean(deaths)) / np.mean(sbs)
        say(f"  sigma {sg:5.3f}: death {np.mean(deaths):.4f} +- {np.std(deaths) / 10:.4f}"
            f"   shortfall = {short:.2f} sigma_b")

    # ------------------------------------------------------------ figure 1: the loop
    st = lc.make("cepheid", np.random.default_rng(77), sigma=SHOW_SIGMA)
    P0, sb = st["P"], loops.sigma_bin(st["t"], st["err"])
    wrong = 1 / (1 / P0 + 0.0137)
    fig = plt.figure(figsize=(13, 8))
    for row, (P, name) in enumerate([(P0, "true period"), (wrong, "wrong period")]):
        mb, _ = loops.bin_means(st["t"], st["mag"], P)
        X = loops.embed(mb)
        dg = loops.h1(X)
        pers = dg[:, 1] - dg[:, 0]
        ax = fig.add_subplot(2, 3, 3 * row + 1)
        ph = (st["t"] / P) % 1
        ax.plot(ph, st["mag"] - st["mag"].mean(), "o", ms=2, color=INK2, alpha=0.25, mew=0)
        ax.plot(c, mb, "o", ms=5, color=M_COL["tda"], mec=SURF, mew=0.7)
        ax.invert_yaxis()
        ax.set_xlabel("phase")
        ax.set_ylabel("I − mean (mag)")
        ax.set_title(f"Folded at the {name}, P = {P:.4f} d\n48 bin means over "
                     f"{st['t'].size} epochs", loc="left", fontsize=10)
        ax = fig.add_subplot(2, 3, 3 * row + 2, projection="3d")
        Xc = np.vstack([X, X[:1]])
        ax.plot(Xc[:, 0], Xc[:, 1], Xc[:, 2], color=M_COL["tda"], lw=1, alpha=0.5)
        ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=14, color=M_COL["tda"], depthshade=False)
        lim = 0.35
        for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            set_lim(-lim, lim)
        ax.set_xlabel("m(φ)", fontsize=9)
        ax.set_ylabel("m(φ + ⅓)", fontsize=9)
        ax.set_zlabel("m(φ + ⅔)", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.set_title("Delay embedding", loc="left", fontsize=10)
        ax = fig.add_subplot(2, 3, 3 * row + 3)
        top = 0.65
        ax.plot([0, top], [0, top], color=INK2, lw=1)
        ax.plot(dg[:, 0], dg[:, 1], "o", ms=7, color=M_COL["tda"], mec=SURF, mew=1)
        i = np.argmax(pers)
        ax.annotate(f"most persistent: {pers[i] / sb:.0f} σ_b", (dg[i, 0], dg[i, 1]),
                    xytext=(12, -4), textcoords="offset points", fontsize=9, color=INK)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.set_xlabel("birth (mag)")
        ax.set_ylabel("death (mag)")
        ax.set_title(f"H₁ persistence diagram ({len(dg)} classes)", loc="left", fontsize=10)
    fig.suptitle(f"A synthetic Cepheid: a loop at the true period, a blob at a wrong one "
                 f"(σ = {SHOW_SIGMA} mag, σ_b = {sb:.4f} mag)", x=0.02, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT + "step1_loop.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ figure 2: periodograms
    z = np.load(CACHE, allow_pickle=True)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex="col")
    for j, kind in enumerate(KINDS):
        f, f0 = z[f"show{j}_f"], 1 / float(z[f"show{j}_P"])
        rows = [("tda", ["tda"], "loop score (σ_b)"), ("ls", ["ls1", "ls3"], "LS power")]
        for i, (_, ms, ylab) in enumerate(rows):
            ax = axes[i, j]
            for mth in ms:
                ax.plot(f, z[f"show{j}_{mth}"], color=M_COL[mth], lw=0.7, label=M_LAB[mth])
                fb = f[np.argmax(z[f"show{j}_{mth}"])]
                ax.plot(fb, z[f"show{j}_{mth}"].max(), "v", ms=8, color=M_COL[mth],
                        mec=SURF, clip_on=False)
            ax.axvline(f0, color=INK, lw=0.8, ls="--")
            if kind == "eclipsing":
                ax.axvline(2 * f0, color=INK2, lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_ylim(bottom=0)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(f"{K_LAB[kind]}, P = {1 / f0:.3f} d", loc="left", fontsize=10)
            else:
                ax.set_xlabel("frequency (cycles / day)")
        n_empty = (z[f"show{j}_empty"] > 0).mean()
        say(f"{kind}: {100 * n_empty:.1f}% of trial periods had an empty phase bin")
    axes[1, 0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[0, 3].text(0.98, 0.95, "dashed: true f\ndotted: 2f (half period)",
                    transform=axes[0, 3].transAxes, ha="right", va="top", fontsize=8,
                    color=INK2)
    fig.suptitle(f"Periodograms of four synthetic stars (σ = {SHOW_SIGMA} mag); "
                 "triangles mark each method's highest peak", x=0.02, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT + "step1_periodograms.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ false alarms and recovery
    thr = {mth: np.quantile(z[f"noise_peak_{mth}"], 0.99) for mth in M_COL}
    say("\n99th-percentile peak over 100 pure-noise stars (the 1% false-alarm threshold):")
    for mth in M_COL:
        say(f"  {M_LAB[mth]:24s} {thr[mth]:.3f}")
    spec = z["rec_spec"]
    kinds_r = np.array([s[0] for s in spec])
    sig_r = np.array([s[1] for s in spec]).astype(float)
    f0 = 1 / z["rec_P"]
    T = z["rec_T"]
    # The harmonic check moves a scan's answer only when the folded chi^2 improves
    # by more than the 99th percentile of the improvement on pure-noise stars.
    nstars = [star_for(tuple(sp)) for sp in z["noise_spec"]]
    zn = {mth: [] for mth in M_COL}
    for st in nstars:
        f = loops.freq_grid(st["t"])
        for mth, nt in [("ls1", 1), ("ls3", 3)]:
            fb = f[np.argmax(LombScargle(st["t"], st["mag"], st["err"], nterms=nt).power(f))]
            zn[mth].append(loops.harmonic_check(st["t"], st["mag"], st["err"], fb)[1])
    # The loop scans of noise stars kept only their peak, not their frequency, so the
    # threshold is calibrated on the Lomb-Scargle answers and applied to all three.
    dthr = np.quantile(zn["ls1"] + zn["ls3"], 0.99)
    say(f"\nharmonic check: 99th-percentile chi^2 improvement on noise stars = {dthr:.1f}")
    stars = [star_for(tuple(sp)) for sp in spec]
    checked = {}
    for mth in M_COL:
        out = []
        for st, f in zip(stars, z[f"rec_best_{mth}"]):
            fc, dc = loops.harmonic_check(st["t"], st["mag"], st["err"], f)
            out.append(fc if dc > dthr else f)
        checked[mth] = np.array(out)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    say("\nOutcomes (all noise levels pooled; 'missed' = peak below the 1% threshold):")
    for j, kind in enumerate(KINDS):
        ax = axes[j]
        sel = kinds_r == kind
        for mth in M_COL:
            pk = z[f"rec_peak_{mth}"]
            for tag, fb in [("raw", z[f"rec_best_{mth}"]), ("checked", checked[mth])]:
                ok = np.array([outcome(a, b, t) == "correct" for a, b, t in zip(fb, f0, T)])
                ok &= pk > thr[mth]
                fr = np.array([ok[sel & (sig_r == s)].mean() for s in SIGMAS])
                if tag == "checked":
                    say(f"  {kind:9s} {mth:3s} recovered by sigma {SIGMAS}: "
                        + " ".join(f"{x:.2f}" for x in fr))
                    ax.errorbar(SIGMAS, fr, np.sqrt(fr * (1 - fr) / N_PER), color=M_COL[mth],
                                marker="o", ms=6, lw=2, capsize=0, mec=SURF, label=M_LAB[mth])
                else:
                    ax.plot(SIGMAS, fr, color=M_COL[mth], lw=1, ls="--", alpha=0.45)
                cnt = Counter(outcome(a, b, t) if p > thr[mth] else "missed"
                              for a, b, t, p in zip(fb[sel], f0[sel], T[sel], pk[sel]))
                say(f"  {kind:9s} {mth:3s} {tag:7s}: "
                    + ", ".join(f"{k} {v}" for k, v in cnt.most_common()))
        ax.set_xscale("log")
        ax.set_xticks(SIGMAS, [str(s) for s in SIGMAS])
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_title(K_LAB[kind], loc="left", fontsize=10)
        ax.set_xlabel("noise σ (mag)")
    axes[0].set_ylabel(f"fraction recovered ({N_PER} stars per point)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[3].text(0.98, 0.6, "solid: after the harmonic check\ndashed: raw highest peak",
                 transform=axes[3].transAxes, ha="right", fontsize=8, color=INK2)
    fig.suptitle("Period recovery vs noise: correct period and above the 1% false-alarm "
                 "threshold", x=0.02, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT + "step1_recovery.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ budget preview
    # What a wrong period does to the LMC intercept. Real catalog periods and W_I of
    # fundamental-mode LMC Cepheids (the oracle), with a fraction p of the periods
    # replaced by wrong ones, then a 3-sigma-clipped linear fit at pivot log P = 1.
    import ogle
    cat = ogle.read_cep("data/ogle/lmc_cep/cepF.dat")
    good = np.isfinite(cat["I"]) & np.isfinite(cat["V"])
    say(f"\nBudget preview: {good.sum()} of {len(cat['P'])} LMC F Cepheids have I and V")
    W = cat["I"][good] - 1.55 * (cat["V"][good] - cat["I"][good])
    a0, b0, n0, s0 = ogle.clipped_line(np.log10(cat["P"][good]) - 1, W)
    say(f"  oracle: W_I = {a0:.4f} {b0:+.4f} (log P - 1), scatter {s0:.3f}, kept {n0}")
    ratio = (z["rec_P"] * z["rec_best_tda"])[(kinds_r == "cepheid") & (sig_r <= 0.2)]
    ratio = ratio[np.abs(ratio - 1) > 0.01]             # f_found / f_true of the raw failures
    models = {"raw loop failures (mostly subharmonics), from the scan":
              lambda P, rng: P / rng.choice(ratio, P.size),
              "daily aliases, f → f + 1/day": lambda P, rng: 1 / (1 / P + 1)}
    fracs = np.array([0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30])
    rng = np.random.default_rng(11)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axhspan(-0.026, 0.026, color=GRID, lw=0)
    ax.text(0.31, 0.0, "±0.026 mag: the 1% geometric\ndistance's uncertainty", fontsize=8,
            color=INK2, va="center")
    for (name, model), col in zip(models.items(), [M_COL["tda"], M_COL["ls1"]]):
        da = []
        for p in fracs:
            trials = []
            for _ in range(200):
                P = cat["P"][good].copy()
                hit = rng.random(P.size) < p
                P[hit] = model(P[hit], rng)
                trials.append(ogle.clipped_line(np.log10(P) - 1, W)[0] - a0)
            da.append((np.mean(trials), np.std(trials)))
        da = np.array(da)
        ax.errorbar(fracs, da[:, 0], da[:, 1], color=col, marker="o", ms=6, lw=2,
                    capsize=0, mec=SURF, label=name)
        say(f"  {name}: " + ", ".join(f"p={p:.2f}: {m:+.4f}+-{e:.4f}"
                                      for p, (m, e) in zip(fracs, da)))
    ax.set_xlabel("fraction of periods that are wrong")
    ax.set_ylabel("shift in the LMC intercept, Δμ (mag)")
    ax.set_xlim(-0.01, 0.45)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Budget preview: wrong periods, after 3σ clipping (real OGLE W_I, "
                 "catalog periods corrupted)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT + "step1_budget.png", dpi=150)
    plt.close(fig)
    log.close()


if __name__ == "__main__" and sys.argv[1] == "plot":
    plot()
