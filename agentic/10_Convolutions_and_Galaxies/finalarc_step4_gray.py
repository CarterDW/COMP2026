"""Final arc, step 4: is the remaining field-star gap color? The saved grayscale networks
(evaluated on channel-mean images, as they were trained) on the 112 field catalog stars, as
observed and faded into the training flux range exactly as in finalarc_step4_brightness.py
(same seed, so the same targets and sky frames), against the real test stars.
Gray networks: zA_gray (step 3 fix (a), gray; no gray (a)+(b) variant was trained) and
base_gray (the full model's training set, gray). Color references: zA, zAB, rung11.
Evaluation only; 10 seeds each; "% called star" = mean over seeds of the per-seed rate.

Field-star windows: 120 px crops centred on the detection peak (finalarc_step1_evalsets.py
construction). Fading as for step 3's test stars (step3.fade: linear flux, light scaled by
f about the window's own sky level, real sky noise restored from a real sky frame, then
stretch + JPEG):
  (i)  to a target flux drawn from the step-3 test stars' faded-flux distribution (the
       training distribution: both are faded-galaxy fluxes); stars already fainter keep f = 1;
  (ii) to fixed fractions f = 1, 0.5, 0.25, 0.1, 0.05 of their own flux.
Saturation, from the raw window's core (r < 5 px) brightest channel: clipped (>= 254; the
stretch clips at 255), near (230-253), unsaturated (< 230). Fading cannot restore a clipped
core (the flat top and the lost flux stay), so clipped stars are reported separately.
Verdict rule (coordinator, before looking): gray + faded within the 6.7-point seed bar of the
gray networks' test-star level means the color gap is the remainder.
Usage: python finalarc_step4_gray.py CACHE -> results/finalarc_step4_gray.png,
results/finalarc_step4_gray_log.txt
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
TAGS = {"zA_gray": "gray, step-3 fix (a)", "base_gray": "gray, full model", "zA": "color, step-3 fix (a)",
        "zAB": "color, step-3 (a)+(b)", "rung11": "color, step-1 full model"}


def load(tag, seed):
    ck = torch.load(cache / "nets" / f"{tag}_seed{seed}.pt", weights_only=False)
    net, m, s = fa.load_net(cache, tag, seed)
    return net, m, s, ck.get("gray", False)


NETS = {t: [load(t, s) for s in range(10)] for t in TAGS}
assert all(n[3] for t in ("zA_gray", "base_gray") for n in NETS[t]), "gray checkpoints must carry gray=True"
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

# ---- fading: the brightness test's construction, same seed ------------------------------------------
rng = np.random.default_rng(4)
F_target = np.exp(rng.choice(Fr, len(raw)))
f_i = np.minimum(1.0, F_target / F0)
X_i = np.stack([s3.finish(s3.fade(w, f, sky[rng.integers(len(sky))])) for w, f in zip(raw, f_i)])
lnF_i = np.log(f_i * F0)
X_unf = np.stack([ev.window(w) for w in raw])
P = {t: {"observed": pstar(t, X_unf), "faded": pstar(t, X_i)} for t in TAGS}
mid_t = (Fr >= np.percentile(Fr, 25)) & (Fr <= np.percentile(Fr, 75))
clip = sat == "clipped"
say("[table] % called star, mean +/- seed std over 10 seeds; field stars n = 112 (clipped 30, unclipped 82); "
    "test stars all n = 600, matched = the middle half of their flux (ln F "
    f"{np.percentile(Fr, 25):.2f}-{np.percentile(Fr, 75):.2f}, n = {mid_t.sum()}), where the faded field stars lie "
    f"(median ln F {np.median(lnF_i):.2f})")
say(f"[table] {'network':28s} {'field obs':>13s} {'field faded':>13s} {'faded unclip':>13s} {'faded clipped':>13s} "
    f"{'test all':>13s} {'test matched':>13s}")
rows_out = {}
for t, name in TAGS.items():
    v = [rate(P[t]["observed"]), rate(P[t]["faded"]), rate(P[t]["faded"], ~clip), rate(P[t]["faded"], clip),
         rate(P_test[t]), rate(P_test[t], mid_t)]
    rows_out[t] = v
    say(f"[table] {name:28s} " + " ".join(f"{a:6.1f} +/- {e:4.1f}" for a, e in v))
for t in ("zA_gray", "base_gray"):
    gap = rows_out[t][5][0] - rows_out[t][1][0]
    gap_u = rows_out[t][5][0] - rows_out[t][2][0]
    say(f"[verdict] {TAGS[t]}: test matched - field faded = {gap:+.1f} points (unclipped only {gap_u:+.1f}); "
        f"bar 6.7 -> {'within' if abs(gap) <= 6.7 else 'outside'} (unclipped: {'within' if abs(gap_u) <= 6.7 else 'outside'})")
for t in ("zA", "zAB", "rung11"):
    say(f"[verdict] color reference {TAGS[t]}: test matched - field faded = {rows_out[t][5][0] - rows_out[t][1][0]:+.1f} points")

fig, ax = plt.subplots(figsize=(9, 4.4), constrained_layout=True)
cols = ["field observed", "field faded", "faded, unclipped", "faded, clipped", "test, all", "test, matched flux"]
colors = ["#eb6834", "#2a78d6", "#1baf7a", "#eda100", "#52514e", "#0b0b0b"]
for k, (c, col) in enumerate(zip(cols, colors)):
    ax.bar(np.arange(len(TAGS)) + (k - 2.5) * 0.13, [rows_out[t][k][0] for t in TAGS], 0.13,
           yerr=[rows_out[t][k][1] for t in TAGS], color=col, capsize=2, label=c)
ax.set_xticks(range(len(TAGS)))
ax.set_xticklabels(list(TAGS.values()), fontsize=8)
ax.set_ylabel("% called star")
ax.set_ylim(0, 101)
ax.legend(fontsize=7, ncol=3, loc="lower right")
ax.set_title("Field stars vs test stars, grayscale and color networks (JPEG pixels are stretched, not linear)", fontsize=9)
fig.savefig(OUT / "finalarc_step4_gray.png", dpi=130)
(OUT / "finalarc_step4_gray_log.txt").write_text("\n".join(log) + "\n")
