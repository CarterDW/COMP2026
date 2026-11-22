"""Final arc, step 4: old (blackbody star colors) vs new (SDSS catalog star colors) networks.
Pairs: step-1 full model rung11 -> catB; step-3 (a)+(b) zAB -> catA. Mean +/- seed std over
10 seeds of the per-seed rate. Old predictions from results/finalarc_step3_runs.npz, new ones
from results/finalarc_step4_catcolors_runs.npz; field stars (observed, and faded as in
finalarc_step4_brightness.py, same seed) evaluated here with the saved networks.
Bar: 6.7 points (2x the full model's seed std, step 1). Galaxy accuracy must not drop
beyond it.
Usage: python finalarc_step4_catcolors_eval.py CACHE -> results/finalarc_step4_catcolors.png,
results/finalarc_step4_catcolors_log.txt
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

import finalarc_attr as fa
import finalarc_step1_evalsets as ev
import forward as fw
import models
import sims
import step3 as s3

torch.set_num_threads(4)
cache = Path(sys.argv[1])
OUT = fw.OUT
TAGS = {"rung11": "full model, blackbody (old)", "catB": "full model, catalog colors (new)",
        "zAB": "step-3 (a)+(b), blackbody (old)", "catA": "step-3 (a)+(b), catalog colors (new)"}
PAIRS = [("rung11", "catB"), ("zAB", "catA")]
BAR = 6.7


def load(tag, seed):
    ck = torch.load(cache / "nets" / f"{tag}_seed{seed}.pt", weights_only=False)
    net, m, s = fa.load_net(cache, tag, seed)
    return net, m, s, ck.get("gray", False)


NETS = {t: [load(t, s) for s in range(10)] for t in TAGS}
assert not any(n[3] for t in TAGS for n in NETS[t]), "all four are color networks"
log = []


def say(s):
    print(s, flush=True)
    log.append(s)


def pstar(tag, X):
    """(10 seeds, n) P(star)."""
    out = []
    for net, m, s, gray in NETS[tag]:
        ps = []
        for i in range(0, len(X), 300):
            x = torch.as_tensor(X[i:i + 300], device=models.DEVICE).float().movedim(-1, -3)
            if gray:
                x = x.mean(-3, keepdim=True).expand(-1, 3, -1, -1)
            ps.append(fa.prob(net, (x / 255.0 - m) / s, 1).cpu().numpy())
        out.append(np.concatenate(ps))
    return np.array(out)


def rate(p, sel=None):
    a = (p if sel is None else p[:, sel]) > 0.5
    return 100 * a.mean(1).mean(), 100 * a.mean(1).std(ddof=1)


# ---- field stars: raw windows --------------------------------------------------------------------
rows = list(csv.DictReader(open(s3.SD / "fields" / "index.csv")))
cat = {}
for r in csv.DictReader(open(s3.SD / "fields" / "catalog.csv")):
    cat.setdefault(r["field"], []).append(r)
raw, rmag = [], []
for r in rows:
    objs = cat.get(r["name"], [])
    if not objs:
        continue
    v = ev.jpg(s3.SD / "fields" / f"{r['name']}.jpg")
    cy, cx = ev.to_pixels(np.array([float(o["ra"]) for o in objs]), np.array([float(o["dec"]) for o in objs]),
                          float(r["ra"]), float(r["dec"]))
    lab, n = ndimage.label(sims.detected_sources(v))
    g = ndimage.gaussian_filter(v.astype(float).mean(-1), 1.0)
    for y, x in ndimage.maximum_position(g, lab, range(1, n + 1)):
        y, x = int(y), int(x)
        if not (ev.H <= y < ev.N_F - ev.H and ev.H <= x < ev.N_F - ev.H) or np.hypot(y - 179.5, x - 179.5) < 15:
            continue
        dist = np.hypot(cy - y, cx - x)
        j = int(np.argmin(dist))
        if dist[j] < 3 and objs[j]["type"] == "6":
            raw.append(v[y - 60:y + 60, x - 60:x + 60])
            rmag.append(float(objs[j]["modelMag_r"]))
raw, rmag = np.stack(raw), np.array(rmag)
assert len(raw) == 112, "the 112 matched catalog stars of step 1"
F0 = np.array([s3.total_flux(s3.linear(w)) for w in raw])
peak = raw[:, 55:65, 55:65].max(axis=(1, 2, 3))
sat = np.where(peak >= 254, "clipped", np.where(peak >= 230, "near", "unsaturated"))
sky_names = np.load(OUT / "step3_sky_usable.npy")
_, sky = s3.load_dir("sky", sky_names[-200:])
say(f"[data] 112 field catalog stars: ln F median {np.median(np.log(F0)):.2f} (5-95%: {np.percentile(np.log(F0), 5):.2f}-"
    f"{np.percentile(np.log(F0), 95):.2f}); core peak: clipped {np.sum(sat == 'clipped')}, near {np.sum(sat == 'near')}, "
    f"unsaturated {np.sum(sat == 'unsaturated')}")

# ---- the test set (reference) ---------------------------------------------------------------------
Xt = np.load(cache / "test_step3.npz")["Xt"]
r10 = np.load(OUT / "finalarc_step0_runs10.npz")
kt, Ft = r10["kt"], r10["Ft"]
Xr, Fr = Xt[kt == 2], Ft[kt == 2]
peak_r = Xr[:, 55:65, 55:65].max(axis=(1, 2, 3))
say("[nets] " + ", ".join(f"{t} = {v}" for t, v in TAGS.items()))
say(f"[data] step-3 real test stars: ln F median {np.median(Fr):.2f} (5-95%: {np.percentile(Fr, 5):.2f}-"
    f"{np.percentile(Fr, 95):.2f}); core peak clipped {np.sum(peak_r >= 254)}, near {np.sum((peak_r >= 230) & (peak_r < 254))}")
P_test = {t: pstar(t, Xr) for t in TAGS}

# ---- field stars: observed and faded (the brightness test's construction) ----------------------------
rng = np.random.default_rng(4)
f_i = np.minimum(1.0, np.exp(rng.choice(Fr, len(raw))) / F0)
X_i = np.stack([s3.finish(s3.fade(w, f, sky[rng.integers(len(sky))])) for w, f in zip(raw, f_i)])
X_unf = np.stack([ev.window(w) for w in raw])
clip = sat == "clipped"
FIELD = {t: {"observed": pstar(t, X_unf), "faded": pstar(t, X_i)} for t in TAGS}

# ---- stored predictions ----------------------------------------------------------------------------------
old = np.load(OUT / "finalarc_step3_runs.npz")
new = np.load(OUT / "finalarc_step4_catcolors_runs.npz")
src = {"rung11": old, "zAB": old, "catA": new, "catB": new}
ev_ = np.load(cache / "evalsets.npz")
tf, rf = ev_["type_field"], ev_["r_field"]
y_sim_old = np.load(cache / "test_sim_rung11.npz")["y"]


def acc(p, sel, star):
    a = ((p[:, sel] > 0.5) == star).mean(1)
    return 100 * a.mean(), 100 * a.std(ddof=1)


COLS = {}
for t in TAGS:
    S = src[t]
    p3 = S[f"p_{t}_step3"]
    ysim = new["y_sim"] if t.startswith("cat") else y_sim_old
    c = {"test galaxies": acc(p3, kt == 0, False), "real test stars": acc(p3, kt == 2, True),
         "overall (galaxies + real stars)": tuple(np.array(acc(np.where(kt[None] == 0, 1 - p3, p3), (kt == 0) | (kt == 2), True))),
         "quasars": acc(S[f"p_{t}_qso"], np.ones(S[f"p_{t}_qso"].shape[1], bool), True),
         "7a catalog stars (observed)": acc(FIELD[t]["observed"], np.ones(112, bool), True),
         "field stars faded": acc(FIELD[t]["faded"], np.ones(112, bool), True),
         "field stars faded, unclipped": acc(FIELD[t]["faded"], ~clip, True),
         "field stars faded, clipped": acc(FIELD[t]["faded"], clip, True),
         "7a catalog galaxies, all": acc(S[f"p_{t}_field"], tf == 3, False)}
    for lo, hi in [(18, 19), (19, 20), (20, 21)]:
        c[f"7a catalog galaxies r {lo}-{hi}"] = acc(S[f"p_{t}_field"], (tf == 3) & (rf >= lo) & (rf < hi), False)
    c["redshifted test galaxies"] = acc(S[f"p_{t}_redshift"], np.ones(S[f"p_{t}_redshift"].shape[1], bool), False)
    c["sim control (own sim test)"] = tuple(np.array((100 * ((S[f"p_{t}_sim"] > 0.5) == ysim).mean(1).mean(),
                                                     100 * ((S[f"p_{t}_sim"] > 0.5) == ysim).mean(1).std(ddof=1))))
    COLS[t] = c
say("[table] % correct (stars called star, galaxies called galaxy), mean +/- seed std over 10 seeds; "
    "'overall' = step-3 test galaxies and real test stars pooled; field stars n = 112 (clipped 30)")
for old_t, new_t in PAIRS:
    say(f"[table] {TAGS[old_t]}  ->  {TAGS[new_t]}")
    for k in COLS[old_t]:
        a, b = COLS[old_t][k], COLS[new_t][k]
        d_ = b[0] - a[0]
        flag = "  ** beyond the bar" if abs(d_) > BAR else ""
        say(f"[table]   {k:34s}: {a[0]:5.1f} +/- {a[1]:4.1f}  ->  {b[0]:5.1f} +/- {b[1]:4.1f}   ({d_:+5.1f}){flag}")
for old_t, new_t in PAIRS:
    gal = [k for k in COLS[old_t] if "galax" in k]
    drops = {k: COLS[new_t][k][0] - COLS[old_t][k][0] for k in gal}
    worst = min(drops, key=drops.get)
    say(f"[galaxy check] {TAGS[new_t]}: largest galaxy-accuracy change {drops[worst]:+.1f} points ({worst}); "
        + ("NO galaxy column drops beyond the 6.7-point bar" if min(drops.values()) >= -BAR else
           "a galaxy column DROPS beyond the 6.7-point bar"))
d_star = COLS["catA"]["real test stars"][0] - COLS["zAB"]["real test stars"][0]
say(f"[ledger] | SDSS photometric star colors (catalog g, r, i via the fitted JPG color mapping) | Field stars are "
    f"redder than blackbody 3000-12000 K draws | final arc step 4 | (a)+(b) real test stars "
    f"{COLS['zAB']['real test stars'][0]:.1f} -> {COLS['catA']['real test stars'][0]:.1f}%, field stars "
    f"{COLS['zAB']['7a catalog stars (observed)'][0]:.1f} -> {COLS['catA']['7a catalog stars (observed)'][0]:.1f}% |")

fig, axes = plt.subplots(1, 2, figsize=(16, 5.2), constrained_layout=True)
keys = ["test galaxies", "real test stars", "quasars", "7a catalog stars (observed)", "field stars faded",
        "7a catalog galaxies, all", "redshifted test galaxies"]
for ax, (old_t, new_t) in zip(axes, PAIRS):
    for k_, (t, c) in enumerate([(old_t, "#52514e"), (new_t, "#2a78d6")]):
        ax.bar(np.arange(len(keys)) + (k_ - 0.5) * 0.38, [COLS[t][k][0] for k in keys], 0.38,
               yerr=[COLS[t][k][1] for k in keys], color=c, capsize=2, label=TAGS[t])
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("% correct")
    ax.set_ylim(0, 101)
    ax.legend(fontsize=8, loc="lower left")
fig.suptitle("Blackbody vs SDSS catalog star colors (10 seeds each). JPEG pixels are stretched, and chroma subsampling "
             "writes color into shape.", fontsize=10)
fig.savefig(OUT / "finalarc_step4_catcolors.png", dpi=130)
(OUT / "finalarc_step4_catcolors_log.txt").write_text("\n".join(log) + "\n")
