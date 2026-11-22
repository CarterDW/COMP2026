"""The simulated-star forward model of step 3 as one config: a switch per ingredient.

The switches are in the order the project added them (the final-arc ledger), except
that brightness matching comes first: without it every early rung calls everything
"star" (user's decision after the first ladder). The first 6 switches are still the
ff5790a pipeline, so rung 6 is the 73.5% config and rung 11 the 82.3% one.
Rung k of the sim-to-real ladder turns on the first k switches; rung 11 (all on) is the
current step-3 pipeline and `build(FULL, ...)` reproduces `step3.build` bit for bit.

What each switch changes, and where the "off" state comes from:
  real_sky             stars on real SDSS sky; off: Gaussian noise with the real sky's
                       per-channel mean and rms (linear flux).                  step 2a
  pupil                obstruction + four 20 mm vanes (Fraunhofer); off: no pupil.   2b
  kolmogorov           exact Kolmogorov long exposure, chromatic; off: achromatic
                       Moffat (beta 4.5, step 2a).                               step 2b
  blackbody            blackbody colors 3000-12000 K; off: step-2a field-star colors.  2b
  dr16_galaxies        DR16 galaxy cutouts; off: the DR7-era Galaxy Zoo JPGs.     step 3
  brightness_matching  galaxies faded to f ~ logU(0.02, 1) and stars drawn from the
                       faded-galaxy flux distribution; off: galaxies unfaded, star
                       fluxes from the step-2a field stars.                       step 3
  stretch_recal        A = 25 confirmed on DR16 catalog fluxes, beta = 3.5; the only
                       change that reached the pipeline is the star FWHM distribution
                       (step3_calibration) replacing step3_sdss_star_fwhm.   dcad2e8/7d8af91
  color_saturation     color-preserving saturation in the stretch (every image);
                       off: per-channel clip.                                    2385490
  fitted_colors        fitted JPG color mapping of the blackbody fluxes.         7d8af91
  psf_halo             10% Moffat halo (FWHM 2x seeing, beta 2) in the PSF.      7d8af91
  fitted_vanes         vane width fitted to real stars (0 mm); off: 20 mm.       7d8af91

PSFs (bank_for): a core (analytic Moffat, or Kolmogorov) through an aperture (clear disc
without the pupil switch; obstruction + 20 mm vanes; or 0 mm once fitted), plus the halo.
Saved banks are used where they exist: step 2b (Kolmogorov, 20 mm), step-3 v2 (Kolmogorov,
0 mm, halo), the step-0 Moffat x pupil bank; step-2b + halo uses step3_psffix's halo
formula (checked in test_forward.py); other combinations (step-1 removals) are made here.
"""
import csv
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

import optics as o
import sims
import step3 as s3

OUT = Path(__file__).parent / "results"
BETA_2A = float(s3.cal["beta"])                                       # 4.5
FIELD = np.load(OUT / "step2a_calibration.npz")                        # field-star colors, ln F
FWHM_OLD = np.load(OUT / "step3_sdss_star_fwhm.npz")["fwhm"]           # used up to ff5790a
OFFS = [(dy, dx) for dy in (-1 / 3, 0, 1 / 3) for dx in (-1 / 3, 0, 1 / 3)]   # bank phases
N_FINE, THETA, SEEING_R = 2048, 0.018, 1.4                             # step 2b fine grid


@dataclass(frozen=True)
class Forward:
    brightness_matching: bool
    real_sky: bool
    pupil: bool
    kolmogorov: bool
    blackbody: bool
    dr16_galaxies: bool
    stretch_recal: bool
    color_saturation: bool
    fitted_colors: bool
    psf_halo: bool
    fitted_vanes: bool
    star_colors: str = "blackbody"      # "blackbody" (T log-uniform 3000-12000 K, every config
                                        # before step 4) or "catalog" (SDSS DR16 photometric stars)


SWITCHES = [f.name for f in fields(Forward) if f.name != "star_colors"]     # the ladder's on/off ingredients
STAR_CAT = None                                                    # data/star_colors_dr16.csv, loaded on first use
FULL = Forward(**{k: True for k in SWITCHES})


def rung(k):
    """The first k ingredients on."""
    return Forward(**{name: i < k for i, name in enumerate(SWITCHES)})


RUNG_NAMES = ["bare Moffat, Gaussian sky", "+ brightness matching", "+ real sky",
              "+ pupil diffraction", "+ Kolmogorov seeing", "+ blackbody colors",
              "+ DR16 galaxies", "+ recalibrated FWHM", "+ color-kept saturation",
              "+ fitted JPG colors", "+ PSF halo", "+ fitted vane width"]


# --- PSF banks --------------------------------------------------------------------------
APERTURES = {"vanes20": dict(), "vanes0": dict(vane=0.0), "clear": dict(d_sec=0.0, vane=0.0)}


def aperture(cfg):
    """The pupil a config uses: no pupil switch means a clear (unobstructed, vane-free) disc;
    with it, the secondary obstruction plus 20 mm vanes, or 0 mm once the width is fitted."""
    return "clear" if not cfg.pupil else "vanes0" if cfg.fitted_vanes else "vanes20"


def fine_moffat_pupil(ap="vanes20"):
    """Fine-grid (step 2b) PSFs in (i, r, g): achromatic Moffat seeing (FWHM 1.4", beta 4.5)
    convolved with each band's diffraction pattern through aperture ap (APERTURES)."""
    import torch
    m = sims.moffat(SEEING_R / THETA, BETA_2A, N_FINE / 2, N_FINE / 2, 1.0, n=N_FINE, sub=1)
    M = torch.fft.fft2(torch.as_tensor(m / m.sum(), device=o.DEV))
    out = {}
    for band, lam in o.BANDS.items():
        dx = lam / (N_FINE * THETA * o.ARCSEC)
        D = torch.fft.fft2(torch.fft.ifftshift(o.psf(o.pupil(N_FINE, dx, **APERTURES[ap])).double()))
        out[band] = torch.fft.ifft2(D * M).real.float().cpu().numpy()
    return out


def fine_kolmogorov(ap):
    """step3_psffix.fine_psfs: exact Kolmogorov long exposures at 1.4" (r band), aperture ap."""
    lam_r = o.BANDS["r"]
    r0_500 = 0.98 * lam_r / (SEEING_R * o.ARCSEC) * (500e-9 / lam_r) ** 1.2
    out = {}
    for band, lam in o.BANDS.items():
        dx = lam / (N_FINE * THETA * o.ARCSEC)
        out[band] = o.long_exposure_exact(o.pupil(N_FINE, dx, **APERTURES[ap]), dx, o.r0_at(lam, r0_500))
    return out


def detector_bank(fine, fw_grid):
    """Step-2b bank layout: (n_fwhm, 9 phases, 3 bands i r g, N, N), float32."""
    z0 = o.fwhm(fine["r"], THETA) / THETA
    bank = np.zeros((len(fw_grid), len(OFFS), 3, sims.N, sims.N), np.float32)
    for i_f, fw in enumerate(fw_grid):
        for i_o, off in enumerate(OFFS):
            for i_b, band in enumerate(["i", "r", "g"]):
                bank[i_f, i_o, i_b] = o.to_detector(fine[band], fw / z0, off)
    return bank


def halo_stamp(fw, off):
    """The step3_psffix halo for seeing FWHM fw (px) at subpixel phase off = (dy, dx)."""
    return sims.moffat(float(s3.FIX["halo_fwhm_ratio"]) * fw, float(s3.FIX["halo_beta"]),
                       59.5 + off[1], 59.5 + off[0], 1.0)


def add_halo(bank):
    eps = float(s3.FIX["eps"])
    out = np.empty_like(bank["psf"])
    for i_f, fw in enumerate(bank["fwhm"]):
        for i_o, off in enumerate(OFFS):
            out[i_f, i_o] = (1 - eps) * bank["psf"][i_f, i_o] + eps * halo_stamp(fw, off)[None]
    return {"psf": out, "fwhm": bank["fwhm"]}


_BANKS = {}
SAVED = {("kolmogorov", "vanes20", False): "step2b_psf_bank.npz",          # step 2b
         ("kolmogorov", "vanes0", True): "step3_psf_bank_v2.npz",           # step3_psffix
         ("moffat", "vanes20", False): "finalarc_bank_moffat_pupil.npz"}    # step 0 ladder


def bank_for(cfg):
    """The PSF bank for cfg, or None for the analytic Moffat (no pupil, no Kolmogorov, no
    halo). Saved banks are used where they exist; the 20 mm + halo bank is step 2b's plus
    the halo; any other combination is made here once and cached in results/."""
    core = "kolmogorov" if cfg.kolmogorov else "moffat"
    key = (core, aperture(cfg), cfg.psf_halo)
    if key == ("moffat", "clear", False):
        return None
    if key not in _BANKS:
        fw = np.arange(2.0, 10.01, 0.5)
        if key in SAVED and (OUT / SAVED[key]).exists():
            b = np.load(OUT / SAVED[key])
        elif key == ("kolmogorov", "vanes20", True):
            b = add_halo(dict(np.load(OUT / SAVED[("kolmogorov", "vanes20", False)])))
        else:
            path = OUT / (SAVED[key] if key in SAVED else f"finalarc_bank_{core}_{key[1]}{'_halo' if key[2] else ''}.npz")
            if not path.exists():
                fine = fine_kolmogorov(key[1]) if core == "kolmogorov" else fine_moffat_pupil(key[1])
                bank = {"psf": detector_bank(fine, fw), "fwhm": fw}
                np.savez_compressed(path, **(add_halo(bank) if key[2] else bank))
            b = np.load(path)
        _BANKS[key] = {"psf": b["psf"], "fwhm": b["fwhm"]}
    return _BANKS[key]


# --- the pipeline -------------------------------------------------------------------------
def finish(u, cfg):
    return sims.jpeg(sims.stretch(u, s3.A, cfg.color_saturation), s3.QT)


def catalog_fractions(rng):
    """Band fluxes (i, r, g), summing to 3, of a random SDSS DR16 photometric star
    (finalarc_star_colors.py: clean, psfMag_r 17-21, six high-latitude boxes)."""
    global STAR_CAT
    if STAR_CAT is None:
        rows = list(csv.DictReader(open(Path(__file__).parent / "data" / "star_colors_dr16.csv")))
        STAR_CAT = np.array([[float(r[b]) for b in ("i", "r", "g")] for r in rows])
    f = 10 ** (-0.4 * STAR_CAT[rng.integers(len(STAR_CAT))])
    return 3 * f / f.sum()


def star_color(cfg, rng):
    """Channel fractions of one star. With blackbody on, the band fluxes come from a
    blackbody (star_colors = "blackbody") or from a real star's catalog g, r, i
    (star_colors = "catalog"); the fitted JPG color mapping then acts on them. The step-2a
    field-star colors (blackbody off) were measured in the JPGs already, so fitted_colors
    and star_colors have no effect on them."""
    if not cfg.blackbody:
        return FIELD["colors"][rng.integers(len(FIELD["colors"]))]
    if cfg.star_colors == "blackbody":
        f = o.blackbody_fractions(np.exp(rng.uniform(np.log(3000), np.log(12000))))
    elif cfg.star_colors == "catalog":
        f = catalog_fractions(rng)
    else:
        raise ValueError(f"star_colors must be 'blackbody' or 'catalog', not {cfg.star_colors!r}")
    return sims.image_colors(f, s3.FIX["color_offset"], s3.FIX["color_slope"]) if cfg.fitted_colors else f


def star_light(cfg, rng, fwhm, flux, col):
    """Linear star image (N, N, 3), centred within +-2 px."""
    bank = bank_for(cfg)
    if bank is None:
        return sims.star(rng, fwhm, BETA_2A, flux, col)
    return sims.star_from_bank(rng, bank, fwhm, flux, col)


def build(cfg, gal_images, gal_idx, sky, real_stars, n_sim, rng, out=None):
    """step3.build with the switches. Returns images (uint8), labels (0 galaxy, 1 star),
    kind (0 galaxy, 1 sim star, 2 real star), ln F. The rng is consumed exactly as in
    step3.build when every switch is on. out: a preallocated (n, N, N, 3) uint8 array to
    fill (e.g. a .npy memmap, to keep host RAM free); None allocates one in RAM."""
    n = len(gal_idx) + n_sim + len(real_stars)
    X = np.empty((n, sims.N, sims.N, 3), np.uint8) if out is None else out
    assert X.shape == (n, sims.N, sims.N, 3) and X.dtype == np.uint8
    kind, logF = [], []
    fwhm_pool = s3.FWHM_REAL if cfg.stretch_recal else FWHM_OLD
    gflux = np.array([s3.total_flux(s3.linear(gal_images[i])) for i in gal_idx])
    for i, F0 in zip(gal_idx, gflux):
        f = np.exp(rng.uniform(np.log(s3.F_MIN), 0)) if cfg.brightness_matching else 1.0
        X[len(kind)] = finish(s3.fade(gal_images[i], f, sky[rng.integers(len(sky))]), cfg)
        kind.append(0)
        logF.append(np.log(f * F0))
    target = lambda: gflux[rng.integers(len(gflux))] * np.exp(rng.uniform(np.log(s3.F_MIN), 0))
    if not cfg.real_sky:
        lin = s3.linear(sky[:300])
        sky_mu, sky_sd = lin.mean(axis=(0, 1, 2)), lin.std(axis=(0, 1, 2))
    for _ in range(n_sim):
        F = target() if cfg.brightness_matching else np.exp(FIELD["logF"][rng.integers(len(FIELD["logF"]))])
        col = star_color(cfg, rng)
        bg = (s3.linear(sky[rng.integers(len(sky))]) if cfg.real_sky
              else sky_mu + sky_sd * rng.standard_normal((sims.N, sims.N, 3)))
        u = bg + star_light(cfg, rng, fwhm_pool[rng.integers(len(fwhm_pool))], F, col)
        X[len(kind)] = finish(u, cfg)
        kind.append(1)
        logF.append(np.log(F))
    if len(real_stars):
        sflux = np.array([s3.total_flux(s3.linear(v)) for v in real_stars])
        for _ in range(len(real_stars)):                    # fade a brighter real star to the target
            F = target()
            brighter = np.flatnonzero(sflux >= F)
            j = rng.choice(brighter) if len(brighter) else int(np.argmax(sflux))
            f = min(1.0, F / sflux[j])
            X[len(kind)] = finish(s3.fade(real_stars[j], f, sky[rng.integers(len(sky))]), cfg)
            kind.append(2)
            logF.append(np.log(f * sflux[j]))
    kind = np.array(kind)
    return X, (kind > 0).astype(int), kind, np.array(logF)


def splits(star_images, galaxies="both"):
    """step3.__main__'s data and splits, with the rng in the state step3 builds from.
    star_images=False skips loading the real-star JPGs (the sim-star sets only need their
    number): rs_tr and rs_te are then index arrays into the star list, not images.
    galaxies: "both" keeps the DR7 and DR16 cutouts; for host RAM, "dr16" writes the DR16
    cutouts over s3.images in place (d["dr7"] is None) and "dr7" skips loading DR16
    (d["dr16"] is None), so only those rungs can be built."""
    rng = np.random.default_rng(0)
    sky_names = np.load(OUT / "step3_sky_usable.npy")
    _, sky = s3.load_dir("sky", sky_names)
    if star_images:
        rstars = s3.load_dir("stars")[1]
    else:
        rstars = np.arange(len(list(csv.DictReader(open(s3.SD / "stars" / "index.csv")))))
    sky_perm, star_perm = rng.permutation(len(sky)), rng.permutation(len(rstars))
    d = dict(sky_tr=sky[sky_perm[len(sky) // 5:]], sky_te=sky[sky_perm[:len(sky) // 5]],
             rs_tr=rstars[star_perm[len(rstars) // 5:]], rs_te=rstars[star_perm[:len(rstars) // 5]])
    train_c, test_c = s3.data.split(s3.labels)
    unc = rng.permutation(np.flatnonzero(s3.labels == 2))
    gal_tr, gal_te = np.r_[train_c, unc[len(unc) // 5:]], np.r_[test_c, unc[:len(unc) // 5]]
    rows = list(csv.DictReader(open(s3.SD / "galaxies" / "index.csv")))
    by_id = {r["dr7objid"]: r["name"] for r in rows}
    have = np.array([i in by_id for i in s3.ids])                   # as in s3.load_dr16_galaxies
    if galaxies == "both":
        dr16, dr7 = s3.load_dr16_galaxies()[0], s3.images
    elif galaxies == "dr16":
        for k in np.flatnonzero(have):
            s3.images[k] = np.asarray(s3.Image.open(s3.SD / "galaxies" / f"{by_id[s3.ids[k]]}.jpg"))
        dr16, dr7 = s3.images, None
    elif galaxies == "dr7":
        dr16, dr7 = None, s3.images
    else:
        raise ValueError(f"galaxies must be 'both', 'dr16' or 'dr7', not {galaxies!r}")
    d.update(gal_tr=gal_tr[have[gal_tr]], gal_te=gal_te[have[gal_te]], dr16=dr16, dr7=dr7)
    return rng, d


def galaxies_for(cfg, d):
    return d["dr16"] if cfg.dr16_galaxies else d["dr7"]


def sim_train_set(cfg, d, rng, out=None):
    """The sim-star training set of step 3 for this config (out: see build)."""
    return build(cfg, galaxies_for(cfg, d), d["gal_tr"], d["sky_tr"], [], len(d["rs_tr"]), rng, out)


def n_sim_train(d):
    return len(d["gal_tr"]) + len(d["rs_tr"])


def render_star(cfg, flux, fwhm, temp, bg, phase_seed=0):
    """One star for the star strip: fixed flux, FWHM, temperature and background frame
    (uint8 sky cutout; with real_sky off its mean and rms set the Gaussian noise)."""
    rng = np.random.default_rng(phase_seed)
    f = o.blackbody_fractions(temp)
    col = (np.median(FIELD["colors"], axis=0) if not cfg.blackbody
           else sims.image_colors(f, s3.FIX["color_offset"], s3.FIX["color_slope"]) if cfg.fitted_colors else f)
    lin = s3.linear(bg)
    if not cfg.real_sky:
        lin = lin.mean(axis=(0, 1)) + lin.std(axis=(0, 1)) * rng.standard_normal(lin.shape)
    star = star_light(cfg, np.random.default_rng(phase_seed), fwhm, flux, col)
    return finish(lin + star, cfg), star
