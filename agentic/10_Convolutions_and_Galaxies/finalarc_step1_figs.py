"""Final arc, step 1: the necessity matrix and log, from results/finalarc_step1_runs.npz.
Usage: python finalarc_step1_figs.py CACHE -> results/finalarc_step1_necessity.png and
results/finalarc_step1_log.txt.
Columns: real stars (bright, faint, all; split at the median ln F of step 3's test stars),
step-6 quasars and step-7a catalog stars ("star" is correct for all of these), step-7a
catalog galaxies (extra), and the config's own simulated test set (control). A shift is
(config mean - full mean) in accuracy points; z = shift / full-model seed std of that
column. The stated bar (plan, before the runs): 6.7 points on real-star accuracy, i.e.
2x the full model's seed std; other columns use 2x their own full-model seed std.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import forward as fw

OUT = fw.OUT
BAR_REAL = 6.7
cache = Path(sys.argv[1])
res = np.load(OUT / "finalarc_step1_runs.npz")
r10 = np.load(OUT / "finalarc_step0_runs10.npz")
stable = np.load(OUT / "finalarc_stable_runs.npz")
ev = np.load(cache / "evalsets.npz")
kt, Ft = r10["kt"], r10["Ft"]
real = kt == 2
med = np.median(Ft[real])
tf = ev["type_field"]
TAGS = ["rung11"] + [f"minus_{s}" for s in fw.SWITCHES]
ROWS = ["full model"] + [f"- {s.replace('_', ' ')}" for s in fw.SWITCHES]
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def acc(p, sel, star):
    return 100 * ((p[:, sel] > 0.5) == star).mean(1)


def columns(tag):
    s3p, q, f, sm = (res[f"p_{tag}_{n}"] for n in ("step3", "qso", "field", "sim"))
    ysim = res[f"y_{tag}_sim"]
    return {"bright stars": acc(s3p, real & (Ft >= med), True),
            "faint stars": acc(s3p, real & (Ft < med), True),
            "all real stars": acc(s3p, real, True),
            "quasars": acc(q, np.ones(q.shape[1], bool), True),
            "7a catalog stars": acc(f, tf == 6, True),
            "7a catalog galaxies": acc(f, tf == 3, False),
            "sim test (control)": 100 * ((sm > 0.5) == ysim).mean(1)}


table = {tag: columns(tag) for tag in TAGS}
cols = list(table["rung11"])
full = table["rung11"]
same = np.array_equal(res["p_rung11_step3"], stable["p11_cosine_d4"])
say(f"[check] full model = step-0 rung 11 (stable, cosine_d4): real stars {full['all real stars'].mean():.1f} +/- "
    f"{full['all real stars'].std(ddof=1):.1f}% (step 0: 77.8 +/- 3.4); predictions identical to step 0's: {same}")
say(f"[sets] step 3 test: {real.sum()} real stars (bright/faint at ln F {med:.2f}); quasars {res['p_rung11_qso'].shape[1]} "
    f"(r median {np.median(ev['r_qso']):.2f}); step-7a fields: {np.sum(tf == 6)} catalog stars, {np.sum(tf == 3)} "
    f"catalog galaxies; sim control: {len(res['y_rung11_sim'])} images per config")
say(f"[bar] real-star accuracy: {BAR_REAL} points (stated before the runs). 2x full-model seed std per column: "
    + ", ".join(f"{c} {2 * full[c].std(ddof=1):.1f}" for c in cols))
say("[table] accuracy %, mean +/- seed std over 10 seeds")
say(f"[table] {'':26s}" + "".join(f"{c:>22s}" for c in cols))
for tag, row in zip(TAGS, ROWS):
    say(f"[table] {row:26s}" + "".join(f"{table[tag][c].mean():13.1f} +/- {table[tag][c].std(ddof=1):4.1f}"
                                       for c in cols))
shift = np.array([[table[t][c].mean() - full[c].mean() for c in cols] for t in TAGS[1:]])
sd = np.array([full[c].std(ddof=1) for c in cols])
z = shift / sd
bar = np.array([BAR_REAL if c == "all real stars" else 2 * s for c, s in zip(cols, sd)])
say("[shift] removal - full, accuracy points (z = shift / full seed std); * = beyond the bar")
for i, row in enumerate(ROWS[1:]):
    say(f"[shift] {row:26s}" + "".join(f"{shift[i, j]:+10.1f} ({z[i, j]:+6.1f}){'*' if abs(shift[i, j]) > bar[j] else ' '}"
                                       for j in range(len(cols))))
j_real, j_sim = cols.index("all real stars"), cols.index("sim test (control)")
g = r10["kt"] == 0
gal = {tag: 100 * (res[f"p_{tag}_step3"][:, g] < 0.5).mean(1) for tag in TAGS}
say("[sim vs real] removal: shift on real stars vs on its own simulated test set, and on step 3's test "
    "galaxies. A removal whose sim test is solved perfectly has handed the network a tell; a real-star gain "
    "paid for with test galaxies (beyond 2x their full-model seed std) is the decision moving toward 'star'; "
    "otherwise a real shift beyond the bar with a sim shift under a quarter of it is realism, else task difficulty")
g_bar = 2 * gal["rung11"].std(ddof=1)
for i, (tag, row) in enumerate(zip(TAGS[1:], ROWS[1:])):
    dr, ds, dg = shift[i, j_real], shift[i, j_sim], gal[tag].mean() - gal["rung11"].mean()
    verdict = ("within the bar on real stars" if abs(dr) <= BAR_REAL else
               "sim task made trivial (a tell): 100% on its own sim test" if table[tag][cols[j_sim]].min() == 100 else
               "decision moved toward 'star' (galaxies pay)" + (", plus realism" if dr + dg > BAR_REAL else "")
               if dr > 0 and dg < -g_bar else
               "realism (real moves, sim barely)" if abs(ds) < 0.25 * abs(dr) else
               "task difficulty (sim moves too)")
    say(f"[sim vs real] {row:26s} real {dr:+6.1f}, sim {ds:+6.1f}, test galaxies {dg:+6.1f}: {verdict}")
say("[balanced] (real-star + test-galaxy accuracy) / 2, mean +/- seed std:")
for tag, row in zip(TAGS, ROWS):
    bal = (table[tag]["all real stars"] + gal[tag]) / 2
    say(f"[balanced] {row:26s} {bal.mean():5.1f} +/- {bal.std(ddof=1):.1f}   (test galaxies {gal[tag].mean():5.1f} "
        f"+/- {gal[tag].std(ddof=1):.1f}%)")

# ---- the necessity matrix -----------------------------------------------------------------
show = [c for c in cols if c != "all real stars"]
js = [cols.index(c) for c in show]
Z = z[:, js]
lim = 8
fig, ax = plt.subplots(figsize=(12, 7.5), constrained_layout=True)
im = ax.imshow(np.clip(Z, -lim, lim), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
for i in range(Z.shape[0]):
    for k, j in enumerate(js):
        beyond = abs(shift[i, j]) > bar[j]
        ax.text(k, i, f"{shift[i, j]:+.1f}\n({z[i, j]:+.1f}σ)", ha="center", va="center", fontsize=8,
                color="white" if abs(Z[i, k]) > 0.6 * lim else "#0b0b0b", fontweight="bold" if beyond else "normal")
        if beyond:
            ax.add_patch(plt.Rectangle((k - 0.5, i - 0.5), 1, 1, fill=False, lw=2, color="#0b0b0b"))
ax.set_xticks(range(len(show)))
ax.set_xticklabels([f"{c}\n(bar {bar[j]:.1f} pts)" for c, j in zip(show, js)], fontsize=9)
ax.set_yticks(range(len(ROWS) - 1))
ax.set_yticklabels(ROWS[1:], fontsize=9)
ax.axvline(len(show) - 1.5, color="#0b0b0b", lw=1.5)
cb = fig.colorbar(im, ax=ax, shrink=0.8)
cb.set_label(f"accuracy shift / full-model seed std (clipped at ±{lim}); red: removal hurts")
ax.set_title("Necessity matrix: the full model without one ingredient (10 seeds each). Cell: accuracy shift in "
             "points (and in seed std);\nboxed and bold: beyond the bar (2× full-model seed std; real stars 6.7 pts). "
             "Right of the line: simulated control.", fontsize=10)
fig.savefig(OUT / "finalarc_step1_necessity.png", dpi=140)
(OUT / "finalarc_step1_log.txt").write_text("\n".join(log) + "\n")
