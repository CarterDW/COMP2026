"""Checks for forward.py. Run: OMP_NUM_THREADS=4 python -m pytest -q test_forward.py

1. All switches on reproduces step3.build bit for bit (images, labels, kinds, ln F, and
   the rng state afterwards), on the full sim-star training set and on a real-star slice.
2. The banks the ladder derives match the saved ones: regenerated step-2b and v2 bank
   entries agree to 1e-6 of the peak, and v2 = (1 - eps) core(0 mm) + eps halo.
3. Rung k turns on exactly the first k switches, and every rung has a PSF.
"""
import copy

import numpy as np
import pytest

import forward as fw
import step3 as s3


@pytest.fixture(scope="module")
def setup():
    return fw.splits(star_images=True)


def same_build(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def test_full_config_reproduces_step3_sim_star_set(setup):
    rng, d = setup
    r_ref, r_new = copy.deepcopy(rng), copy.deepcopy(rng)
    s3.images = d["dr16"]                           # what step3.__main__ does before building
    ref = s3.build(d["gal_tr"], d["sky_tr"], [], len(d["rs_tr"]), r_ref)
    new = fw.sim_train_set(fw.FULL, d, r_new)
    assert ref[0].dtype == new[0].dtype == np.uint8
    assert same_build(ref, new)                     # tolerance: exact
    assert r_ref.bit_generator.state == r_new.bit_generator.state


def test_full_config_reproduces_step3_real_star_set(setup):
    rng, d = setup
    r_ref, r_new = copy.deepcopy(rng), copy.deepcopy(rng)
    s3.images = d["dr16"]
    gal, rs = d["gal_tr"][:200], d["rs_tr"][:200]
    ref = s3.build(gal, d["sky_tr"], rs, 50, r_ref)
    new = fw.build(fw.FULL, d["dr16"], gal, d["sky_tr"], rs, 50, r_new)
    assert same_build(ref, new)
    assert r_ref.bit_generator.state == r_new.bit_generator.state


@pytest.mark.parametrize("ap,saved,halo", [("vanes20", "step2b_psf_bank.npz", False),
                                           ("vanes0", "step3_psf_bank_v2.npz", True)])
def test_regenerated_banks_match_saved(ap, saved, halo):
    b = np.load(fw.OUT / saved)
    k = 3                                           # FWHM 3.5 px, the median star
    core = fw.detector_bank(fw.fine_kolmogorov(ap), b["fwhm"][k:k + 1])[0]
    if halo:
        eps = float(s3.FIX["eps"])
        core = np.stack([(1 - eps) * c + eps * fw.halo_stamp(b["fwhm"][k], off)[None]
                         for c, off in zip(core, fw.OFFS)])
    err = np.abs(core - b["psf"][k]).max() / b["psf"][k].max()
    assert err < 1e-6, f"regenerated vs saved bank: max error {err:.2e} of the peak"


def test_halo_bank_is_step2b_plus_halo():
    """The 20 mm + halo rung: unit flux kept, and it differs from step 2b only by the halo."""
    b2 = dict(np.load(fw.OUT / "step2b_psf_bank.npz"))
    bh = fw.add_halo(b2)
    eps = float(s3.FIX["eps"])
    halo = fw.halo_stamp(b2["fwhm"][3], fw.OFFS[4])
    np.testing.assert_allclose(bh["psf"][3, 4], (1 - eps) * b2["psf"][3, 4] + eps * halo[None], atol=1e-7)


def test_rungs():
    assert fw.rung(0) == fw.Forward(**{k: False for k in fw.SWITCHES})
    assert fw.rung(len(fw.SWITCHES)) == fw.FULL
    assert len(fw.RUNG_NAMES) == len(fw.SWITCHES) + 1
    for k in range(len(fw.SWITCHES) + 1):
        on = [getattr(fw.rung(k), s) for s in fw.SWITCHES]
        assert on == [i < k for i in range(len(fw.SWITCHES))]
        fw.bank_for(fw.rung(k))                     # raises if a rung has no PSF


def test_ladder_banks_are_the_saved_ones():
    """The step-0 ladder rungs keep the banks they were trained with."""
    assert fw.bank_for(fw.rung(1)) is None
    for k, saved in [(3, "finalarc_bank_moffat_pupil.npz"), (4, "step2b_psf_bank.npz"),
                     (11, "step3_psf_bank_v2.npz")]:
        assert np.array_equal(fw.bank_for(fw.rung(k))["psf"], np.load(fw.OUT / saved)["psf"])


def test_catalog_star_colors():
    """Catalog mode: fractions of real catalog stars (sum 3, all positive), mapped by the
    fitted JPG colors; blackbody mode stays the default of every ladder config."""
    from dataclasses import replace
    cat = replace(fw.FULL, star_colors="catalog")
    assert fw.FULL.star_colors == "blackbody" and all(fw.rung(k).star_colors == "blackbody" for k in range(12))
    rng = np.random.default_rng(0)
    cols = np.array([fw.star_color(cat, rng) for _ in range(500)])
    assert np.allclose(cols.sum(1), 3) and (cols > 0).all()
    f = fw.catalog_fractions(np.random.default_rng(1))
    assert np.allclose(fw.star_color(cat, np.random.default_rng(1)), s3.sims.image_colors(
        f, s3.FIX["color_offset"], s3.FIX["color_slope"]), rtol=0, atol=1e-12)
