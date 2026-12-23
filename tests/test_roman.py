# Copyright (c) 2016 by Mike Jarvis and the other collaborators on GitHub at
# https://github.com/rmjarvis/Piff  All rights reserved.
#
# Piff is free software: Redistribution and use in source and binary forms
# with or without modification, are permitted provided that the following
# conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the disclaimer given in the accompanying LICENSE
#    file.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the disclaimer given in the documentation
#    and/or other materials provided with the distribution.

from __future__ import print_function

from contextlib import contextmanager
from functools import partial
import os
import shutil
import tempfile
from unittest import mock

import numpy as np
import piff
import galsim
import pytest
import fitsio

from piff.util import make_flat
from piff.roman import RomanOpticsPSF, RomanOpticalModel, RomanSCAInterp
from piff_test_helper import timer


def make_roman_model(**kwargs):
    model = RomanOpticalModel(**kwargs)
    model.set_bandpass(galsim.roman.getBandpasses()['H158'])
    return model


@contextmanager
def fast_pupil_bin(value=16):
    """Temporarily raise Roman `pupil_bin` to speed up the getPSF calls in unit tests.
    Using a coarser pupil sampling makes those calls fast enough for routine test runs,
    so most of the tests below are run entirely in this context.
    """
    from piff.roman import roman_psf
    original = roman_psf.pupil_bin
    roman_psf.pupil_bin = value
    try:
        yield
    finally:
        roman_psf.pupil_bin = original


@timer
def test_roman_optics():
    """Check RomanOptics basic construction, drawing, and SCA/chipnum property handling.
    """
    with fast_pupil_bin():
        bandpass = galsim.roman.getBandpasses()['H158']

        # Check basic construction.
        # Use config expressions here to check that these values are parsed properly.
        psf = piff.PSF.process(
            {
                'type': 'RomanOptics',
                'filter_name': '@roman_filter',
                'chromatic': '$2 < 1',
                'max_zernike': '$3 + 3',
                'chisq_thresh': '$0.05 + 0.05',
                'min_iter': '$1 + 1',
                'max_iter': '$20 + 10',
                'aberration_prior_sigma': '$0.1 / 2',
            },
            {
                'roman_filter': 'H158',
            },
        )
        assert isinstance(psf, RomanOpticsPSF)
        assert psf.model.filter_name == 'H158'
        logger = piff.config.setup_logger()
        assert psf.interp_property_names == ('sca',)
        assert psf.fit_center is True
        assert psf.model.aberration_interp == 'constant'
        assert psf.model.nominal_interp == 'bilinear'
        assert psf.interp.per_sca is True
        assert psf.chisq_thresh == 0.1
        assert psf.min_iter == 2
        assert psf.max_iter == 30
        np.testing.assert_allclose(psf.model.orig_prior_sigma, [0.05, 0.05, 0.05])

        # Accept both Roman F names and GalSim's wavelength-specific names.
        for roman_name, galsim_name in [('F062', 'R062'), ('F087', 'Z087'),
                                       ('F106', 'Y106'), ('F129', 'J129'),
                                       ('F146', 'W146'), ('F158', 'H158'),
                                       ('F184', 'F184'), ('F213', 'K213')]:
            for name in [roman_name, galsim_name]:
                named_psf = piff.PSF.process({'type': 'RomanOptics', 'filter_name': name})
                assert named_psf.model.filter_name == galsim_name
                assert named_psf.model.kwargs['filter_name'] == galsim_name

        # Global mode uses one aberration vector for full focal plane.
        psf_global = piff.PSF.process(
            {
                'type': 'RomanOptics',
                'filter_name': '@roman_filter',
                'chromatic': False,
                'max_zernike': 6,
                'aberration_interp': '@ab_interp',
            },
            {
                'roman_filter': 'F158',
                'ab_interp': 'global',
            },
        )
        assert psf_global.model.aberration_interp == 'constant'
        assert psf_global.model.filter_name == 'H158'
        assert psf_global.interp.per_sca is False

        # Check the core RomanOptics flow: initialize, draw, and profile retrieval.
        star = piff.Star.makeTarget(
            x=123.4,
            y=456.7,
            stamp_size=25,
            scale=0.11,
            properties={'sca': 5},
        ).withFlux(1.0, (0.0, 0.0))

        stars, nremoved = psf.initialize_params([star], logger=logger)
        assert nremoved == 0
        psf.set_context({5: galsim.PixelScale(0.11)}, None, bandpass)
        psf.interp.set_sca_solution({5: np.zeros(psf.model.param_len)})
        prof, method = psf.get_profile(x=123.4, y=456.7, sca=5)
        assert prof is not None
        assert method == psf.model._method
        image = psf.draw(x=123.4, y=456.7, sca=5)
        assert image.array.shape == (48, 48)  # Default stamp_size=48 in draw function.
        assert np.isclose(image.array.sum(), 1.0, rtol=0.05)

        chromatic_psf = piff.PSF.process(
            {
                'type': 'RomanOptics',
                'chromatic': True,
                'max_zernike': 6,
            }
        )
        # If the filter_name is omitted, it infers it from the bandpass (if possible).
        # Including adjusting the first letter if necessary.
        bandpass.name = 'F158'
        chromatic_psf.set_context({5: galsim.PixelScale(0.11)}, None, bandpass)
        chromatic_star = piff.Star.makeTarget(
            x=123.4,
            y=456.7,
            stamp_size=25,
            scale=0.11,
            properties={'sca': 5}, bandpass=bandpass,
            sed_file_name='1', sed_wave_type='nm', sed_flux_type='fphotons',
        ).withFlux(1.0, (0.0, 0.0))
        assert chromatic_star['sed_file_name'] == '1'
        sed = chromatic_star.data.sed_eff
        np.testing.assert_allclose(sed.calculateFlux(make_flat(bandpass)), 1.0, rtol=1.e-12)
        chromatic_stars, _ = chromatic_psf.initialize_params([chromatic_star], logger=logger)
        chromatic_psf.interp.set_sca_solution({5: np.zeros(chromatic_psf.model.param_len)})
        chromatic_model_star = chromatic_psf.drawStar(chromatic_stars[0])
        assert chromatic_psf.model.filter_name == 'H158'
        assert np.isfinite(chromatic_model_star.image.array).all()
        assert chromatic_model_star.image.array.sum() > 0.0
        chromatic_psf.drawStar(chromatic_stars[0])
        assert chromatic_stars[0].data.sed_eff is sed

        # A chromatic fit requires an SED for each star.
        missing_sed_star = piff.Star.makeTarget(
            x=123.4,
            y=456.7,
            stamp_size=25,
            scale=0.11,
            properties={'sca': 5},
        ).withFlux(1.0, (0.0, 0.0))
        with pytest.raises(ValueError) as err:
            chromatic_psf.fit([missing_sed_star], logger=logger)
        assert "requires each star to have an effective SED" in str(err.value)

        # Helper function to use as a side-effect of getPSF to record what sca argument is used.
        used_sca = [] # Use a list so we can modify in place.
        real_get_psf = galsim.roman.getPSF  # Save this here to avoid recursion when patched.
        def traced_get_psf(*args, **kwargs):
            sca = args[0] if args else kwargs['SCA']
            # Clear list first, so it always has just a single element.
            used_sca.clear()
            used_sca.append(sca)
            return real_get_psf(*args, **kwargs)

        # If both chipnum and sca are present, sca takes precedence.
        star = piff.Star.makeTarget(
            x=12.3,
            y=45.6,
            stamp_size=25,
            scale=0.11,
            properties={'chipnum': 7, 'sca': 4},
        ).withFlux(1.0, (0.0, 0.0))
        with mock.patch('galsim.roman.getPSF', side_effect=traced_get_psf):
            psf.drawStar(psf.initialize_params([star], logger=logger)[0][0])
        assert used_sca[0] == 4

        # If only chipnum is present, assume that is the sca number.
        star = piff.Star.makeTarget(
            x=78.9,
            y=10.1,
            stamp_size=25,
            scale=0.11,
            properties={'chipnum': 8},
        ).withFlux(1.0, (0.0, 0.0))
        with mock.patch('galsim.roman.getPSF', side_effect=traced_get_psf):
            psf.drawStar(psf.initialize_params([star], logger=logger)[0][0])
        assert used_sca[0] == 8

        # If neither is present, raise an exception.
        star = piff.Star.makeTarget(x=11.1, y=22.2, stamp_size=25, scale=0.11)
        star = star.withFlux(1.0, (0.0, 0.0))
        with pytest.raises(ValueError) as err:
            psf.drawStar(psf.initialize_params([star], logger=logger)[0][0])
        assert "explicit 'sca' property" in str(err.value)

        # Check some simple interpolation machinery.
        star = piff.Star.makeTarget(
            x=30.0,
            y=40.0,
            stamp_size=15,
            scale=0.11,
            properties={'sca': 2},
        ).withFlux(1.0, (0.0, 0.0))
        stars, _ = psf.initialize_params([star], logger=logger)
        psf.interp.set_sca_solution({2: np.zeros(psf.model.param_len)})
        interp_star = psf.interpolateStar(stars[0], inplace=False)
        assert interp_star is not stars[0]

        # Check that it fails gracefully when no stars are left unflagged.
        flagged = stars[0].flag_if(True)
        with pytest.raises(RuntimeError) as err:
            psf.single_iteration([flagged], logger=logger, draw_funcs=None)
        assert "No stars left to fit" in str(err.value)

        # Check outliers round trip through file
        psf1 = piff.PSF.process(
            {
                'type': 'RomanOptics',
                'chromatic': False,
                'max_zernike': 6,
                'outliers': [
                    {'type': 'Chisq', 'nsigma': 5.0},
                    {'type': 'Centroid', 'max_offset': 0.2},
                ],
            }
        )
        psf1.set_context(None, None, bandpass)
        assert psf1.outliers is not None
        assert isinstance(psf1.outliers, list)
        fn = os.path.join('output', 'roman_outliers_write_test.piff')
        psf1.write(fn)
        psf2 = piff.read(fn)
        assert isinstance(psf2.outliers, list)
        assert len(psf2.outliers) == len(psf1.outliers)
        assert psf2.outliers[0]._type_name == 'Chisq'
        assert psf2.outliers[1]._type_name == 'Centroid'

        # Round trip WCS + bandpass through the read path where set_context is called
        # before _finish_read has replaced the placeholder model.
        psf1 = piff.PSF.process(
            {
                'type': 'RomanOptics',
                'chromatic': True,
                'max_zernike': 6,
            }
        )
        wcs = {5: galsim.PixelScale(0.11)}
        psf1.set_context(wcs, None, bandpass)
        fn = os.path.join('output', 'roman_context_write_test.piff')
        psf1.write(fn)
        psf2 = piff.read(fn)
        assert psf2.wcs == wcs
        assert psf2.bandpass == bandpass
        assert psf2.model.bandpass == bandpass
        assert psf2.model.filter_name == 'H158'

    # max_zernike must be >= 4
    with pytest.raises(ValueError) as err:
        RomanOpticalModel(chromatic=False, max_zernike=3)
    assert "range 4..22" in str(err.value)

    # max_zernike must be <= 22
    with pytest.raises(ValueError) as err:
        RomanOpticalModel(chromatic=False, max_zernike=23)
    assert "range 4..22" in str(err.value)

    # A custom bandpass can be used as long as the Roman filter_name is given explicitly.
    model = RomanOpticalModel(chromatic=False, max_zernike=6)
    custom_bandpass = galsim.Bandpass(lambda wave: 1.0, 'nm', blue_limit=1000, red_limit=2000)
    with pytest.raises(ValueError) as err:
        model.getProfile(params=np.zeros(model.param_len), star=star)
    assert "requires bandpass to be set before use" in str(err.value)
    with pytest.raises(ValueError) as err:
        model.set_bandpass(custom_bandpass)
    assert "requires filter_name" in str(err.value)
    model.set_bandpass(custom_bandpass, filter_name='F158')
    assert model.bandpass == custom_bandpass
    assert model.filter_name == 'H158'

    # It's ok, but unnecessary to give the filter_name explicitly with a roman bandpass.
    model.set_bandpass(galsim.roman.getBandpasses()['H158'], filter_name='H158')
    assert model.filter_name == 'H158'      # The explicitly set filter_name.
    assert model.bandpass.name == 'H158'    # The one that galsim.roman sets in the bandpass obj.

    # Invalid filter_name fails when GalSim is actually asked to build the Roman PSF.
    model.filter_name = None  # Lets set_bandpass actually work.
    model.set_bandpass(
        galsim.Bandpass(lambda wave: 1.0, 'nm', blue_limit=1000, red_limit=2000),
        filter_name='NotAFilter',
    )
    with pytest.raises(ValueError) as err:
        model.getProfile(params=np.zeros(model.param_len), star=star)
    assert "valid Roman bandpass" in str(err.value)

    # Invalid aberration_interp
    with pytest.raises(ValueError) as err:
        RomanOpticalModel(chromatic=False, max_zernike=6, aberration_interp='bad')
    assert "must be one of" in str(err.value)

    # Invalid nominal_interp
    with pytest.raises(ValueError) as err:
        RomanOpticalModel(chromatic=False, max_zernike=6, nominal_interp='bad')
    assert "must be one of" in str(err.value)

@timer
def test_corner_cache():
    """Verify corner-profile caching reuses one 4-corner set for same SCA and params.
    """
    with fast_pupil_bin():
        bandpass = galsim.roman.getBandpasses()['H158']
        psf = piff.PSF.process(
            {
                'type': 'RomanOptics',
                'chromatic': False,
                'max_zernike': 6,
            }
        )
        psf.set_context(None, None, bandpass)
        logger = piff.config.setup_logger()
        stars = [
            piff.Star.makeTarget(
                x=100.0,
                y=200.0,
                stamp_size=25,
                scale=0.11,
                properties={'sca': 5},
            ).withFlux(1.0, (0.0, 0.0)),
            piff.Star.makeTarget(
                x=800.0,
                y=600.0,
                stamp_size=25,
                scale=0.11,
                properties={'sca': 5},
            ).withFlux(1.0, (0.0, 0.0)),
        ]
        stars, _ = psf.initialize_params(stars, logger=logger)
        psf.drawStar(stars[0])
        psf.drawStar(stars[1])

        params = stars[0].fit.params
        profiles1 = psf.model._get_sample_profiles(stars[0], params, cache=True)
        profiles2 = psf.model._get_sample_profiles(stars[1], params, cache=True)
        assert profiles1 is profiles2
        assert len(psf.model._corner_cache) == 1
        assert 5 in psf.model._corner_cache
        assert len(psf.model._corner_cache[5][2]) == 4

        # In five-point mode, the cache stores four corners plus center.
        psf5 = piff.PSF.process(
            {
                'type': 'RomanOptics',
                'chromatic': False,
                'max_zernike': 6,
                'nominal_interp': 'five_point',
            }
        )
        psf5.set_context(None, None, bandpass)
        stars5, _ = psf5.initialize_params(stars, logger=logger)
        psf5.drawStar(stars5[0])
        params5 = stars5[0].fit.params
        profiles5 = psf5.model._get_sample_profiles(stars5[0], params5, cache=True)
        assert len(profiles5) == 5
        assert len(psf5.model._corner_cache[5][2]) == 5


@timer
def test_five_point_weights():
    """Check five-point interpolation weights for corner/center and quadratic basis terms.
    """
    model = make_roman_model(chromatic=False, max_zernike=6, nominal_interp='five_point')
    sca = 7
    size = model.sca_size

    def make_star(x, y):
        return piff.Star.makeTarget(
            x=x,
            y=y,
            stamp_size=25,
            scale=0.11,
            properties={'sca': sca},
        ).withFlux(1.0, (0.0, 0.0))

    fp = model._get_roman_five_point_data(sca)
    points = fp['points']

    # Sampling locations used by the interpolation should have a single w=1.
    w_ll = model._five_point_weights(make_star(points[0].x, points[0].y))
    w_lr = model._five_point_weights(make_star(points[1].x, points[1].y))
    w_ul = model._five_point_weights(make_star(points[2].x, points[2].y))
    w_ur = model._five_point_weights(make_star(points[3].x, points[3].y))
    w_c = model._five_point_weights(make_star(points[4].x, points[4].y))
    np.testing.assert_allclose(w_ll, [1, 0, 0, 0, 0], atol=1.e-11, rtol=0.0)
    np.testing.assert_allclose(w_lr, [0, 1, 0, 0, 0], atol=1.e-11, rtol=0.0)
    np.testing.assert_allclose(w_ul, [0, 0, 1, 0, 0], atol=1.e-11, rtol=0.0)
    np.testing.assert_allclose(w_ur, [0, 0, 0, 1, 0], atol=1.e-11, rtol=0.0)
    np.testing.assert_allclose(w_c, [0, 0, 0, 0, 1], atol=1.e-11, rtol=0.0)

    # Verify exact reproduction of [1, x, y, xy, x^2+y^2] basis under this interpolation.
    sample_xy = np.array([(p.x, p.y) for p in points], dtype=float)

    def basis_values(x, y):
        return np.array([1.0, x, y, x * y, x * x + y * y], dtype=float)

    sample_basis = np.array([basis_values(x, y) for x, y in sample_xy])
    test_positions = [
        (0.13 * size, 0.27 * size),
        (0.82 * size, 0.39 * size),
        (0.61 * size, 0.91 * size),
    ]
    for x, y in test_positions:
        star = make_star(x, y)
        w = np.array(model._five_point_weights(star))
        expected = basis_values(x, y)
        interp = w.dot(sample_basis)
        np.testing.assert_allclose(interp, expected, atol=1.e-8, rtol=0.0)


@timer
def test_fit():
    """Check local convergence of single-star Roman fits in constant mode.
    """
    with fast_pupil_bin():
        model = make_roman_model(chromatic=False, max_zernike=6, aberration_prior_sigma=1.0e6)
        star = piff.Star.makeTarget(
            x=64.0,
            y=64.0,
            stamp_size=25,
            scale=0.11,
            properties={'sca': 5},
        ).withFlux(1.0, (0.0, 0.0))

        star = model.initialize(star)
        # Keep injected extra aberrations modest relative to baseline Roman optics.
        # Typical built-in |z4..z22| values are around 1e-3 to a few e-2, so 4-5e-3 is
        # realistic while still providing measurable signal in this unit test.
        truth_params = np.array([0.004, -0.003, 0.005])
        prof = model.getProfile(truth_params, star=star)
        (prof * star.fit.flux).drawImage(image=star.image, center=star.image_pos, method='auto')
        fitted = model.fit(star)
        print('fit = ',fitted.fit.params)
        # 1 pass isn't great, but after 2 passes, the agreement is sub percent.
        fitted = model.fit(fitted)
        print('fit => ',fitted.fit.params)
        # And 3 is within 0.1% agreement.
        fitted = model.fit(fitted)
        print('fit => ',fitted.fit.params)
        fitted_params = fitted.fit.params
        fitted_var = fitted.fit.params_var

        assert fitted.fit.chisq >= 0
        assert fitted.fit.dof > 0
        print('final fit = ',fitted_params)
        print('    truth = ',truth_params)
        np.testing.assert_allclose(fitted_params, truth_params, atol=0.0, rtol=1.e-3)
        assert np.all(fitted_var >= 0)

        # Sanity tests about getting profile and drawing it.
        prof = model.getProfile(star=star)
        assert prof is not None
        drawn_star = model.draw(star)
        assert drawn_star.image.array.shape == star.image.array.shape

        # Error if no star argument in getProfile.  (Allowed by some other classes.)
        with pytest.raises(ValueError) as err:
            model.getProfile(params=np.zeros(model.param_len), star=None)
        assert "requires the star argument" in str(err.value)

        # Error if params is given and has wrong length.
        with pytest.raises(ValueError) as err:
            model.getProfile(star=star, params=np.zeros(model.param_len+2))
        assert "params must have length 3" in str(err.value)

        # Error if draw_funcs is given but has different length than stars.
        with pytest.raises(ValueError) as err:
            model.fit_many([star], draw_funcs=[])
        assert "len(draw_funcs) must match len(stars)" in str(err.value)


@timer
def test_aberration_prior():
    """Validate the use of priors on the aberration values.
    """
    # Check that fitted aberrations stay closer to 0 when strong prior is applied.
    weak_prior = make_roman_model(chromatic=False, max_zernike=6, aberration_prior_sigma=1.0e6)
    strong_prior = make_roman_model(
        chromatic=False, max_zernike=6, aberration_prior_sigma=[0.02]
    )  # List with 1 element treated as scalar.
    aw = np.zeros((10, weak_prior.param_len))
    aw[:, 0] = 12.3
    aw[:, 1] = 1.7
    aw[:, 2] = 2.4
    bw = np.ones(10)
    p0 = np.zeros(weak_prior.param_len)
    new_weak, _ = weak_prior._solve_params(aw, bw, p0)
    new_strong, _ = strong_prior._solve_params(aw, bw, p0)
    assert abs(new_strong[0]) < abs(new_weak[0])

    # None means no prior, which is equivalent to infinite prior.
    no_prior = make_roman_model(chromatic=False, max_zernike=6, aberration_prior_sigma=None)
    ata = np.eye(no_prior.param_len)
    atb = np.ones(no_prior.param_len)
    p = np.zeros(no_prior.param_len)
    # Internally this means that the apply_prior doesn't change the inputs.
    ata0 = ata.copy()
    atb0 = atb.copy()
    no_prior._apply_prior(ata, atb, p)
    np.testing.assert_allclose(ata, ata0)
    np.testing.assert_allclose(atb, atb0)

    # Compare the solve to what you get with an actually infinite prior.
    inf_prior = make_roman_model(chromatic=False, max_zernike=6, aberration_prior_sigma=np.inf)
    no_prior_result, _ = no_prior._solve_params(aw, bw, p0)
    inf_prior_result, _ = inf_prior._solve_params(aw, bw, p0)
    print('no prior',no_prior_result)
    print('inf prior',inf_prior_result)
    np.testing.assert_allclose(no_prior_result, inf_prior_result)

    # prior length must match number of zernikes used
    with pytest.raises(ValueError) as err:
        make_roman_model(chromatic=False, max_zernike=6, aberration_prior_sigma=[1.0, 2.0])
    assert "scalar or length 3" in str(err.value)

    with pytest.raises(ValueError) as err:
        make_roman_model(chromatic=False, max_zernike=6, aberration_prior_sigma=[])
    assert "scalar or length 3" in str(err.value)

    # Same for linear mode (in particular the allowed length is 3 here, not 9,
    # which is the full param_len).
    with pytest.raises(ValueError) as err:
        make_roman_model(
            chromatic=False,
            max_zernike=6,
            aberration_interp='linear',
            aberration_prior_sigma=[1.0] * 12,
        )
    assert "scalar or length 3" in str(err.value)

    # In linear mode, scalar and one-point vectors tile to the (a, b, c) coefficient blocks.
    linear_scalar = make_roman_model(
        chromatic=False,
        max_zernike=6,
        aberration_interp='linear',
        aberration_prior_sigma=0.05,
    )
    np.testing.assert_allclose(linear_scalar.prior_sigma, np.full(9, 0.05))

    linear_vec = make_roman_model(
        chromatic=False,
        max_zernike=6,
        aberration_interp='linear',
        aberration_prior_sigma=[0.1, 0.2, 0.3],
    )
    np.testing.assert_allclose(linear_vec.prior_sigma, np.tile([0.1, 0.2, 0.3], 3))

    # priors cannot be <= 0
    with pytest.raises(ValueError) as err:
        make_roman_model(chromatic=False, max_zernike=6, aberration_prior_sigma=[1.0, 0.0, 1.0])
    assert "must all be > 0" in str(err.value)

    with pytest.raises(ValueError) as err:
        make_roman_model(chromatic=False, max_zernike=6, aberration_prior_sigma=[1.0, -1.0, 1.0])
    assert "must all be > 0" in str(err.value)


@timer
def test_linear_prior_io():
    """Ensure linear-mode aberration priors serialize compactly and round-trip correctly.
    """
    psf = piff.PSF.process(
        {
            'type': 'RomanOptics',
            'chromatic': False,
            'max_zernike': 6,
            'aberration_interp': 'linear',
            'aberration_prior_sigma': [0.11, 0.22, 0.33],
        }
    )

    fn = os.path.join('output', 'roman_linear_prior_io.piff')
    psf.write(fn)
    psf2 = piff.read(fn)

    model = psf2.model
    np.testing.assert_allclose(model.orig_prior_sigma,
                               [0.11, 0.22, 0.33], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        model.prior_sigma,
        np.tile([0.11, 0.22, 0.33], 3),
        atol=0.0,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        model.kwargs['aberration_prior_sigma'],
        [0.11, 0.22, 0.33],
        atol=0.0,
        rtol=0.0,
    )

    # Also check scalar prior in input config.
    psf_scalar = piff.PSF.process(
        {
            'type': 'RomanOptics',
            'chromatic': False,
            'max_zernike': 6,
            'aberration_interp': 'linear',
            'aberration_prior_sigma': 0.05,
        }
    )
    fn_scalar = os.path.join('output', 'roman_linear_prior_io_scalar.piff')
    psf_scalar.write(fn_scalar)
    psf_scalar2 = piff.read(fn_scalar)
    model_scalar = psf_scalar2.model
    np.testing.assert_allclose(model_scalar.orig_prior_sigma,
                               [0.05, 0.05, 0.05], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        model_scalar.prior_sigma,
        np.full(9, 0.05),
        atol=0.0,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        model_scalar.kwargs['aberration_prior_sigma'],
        [0.05, 0.05, 0.05],
        atol=0.0,
        rtol=0.0,
    )


@timer
def test_fit_many():
    """Check accuracy of fitting multiple stars using fit_many.
    """
    with fast_pupil_bin():
        model = make_roman_model(chromatic=False, max_zernike=6, aberration_prior_sigma=1.0e6)
        stars = [
            piff.Star.makeTarget(
                x=64.2,
                y=64.1,
                stamp_size=25,
                scale=0.11,
                properties={'sca': 5},
            ).withFlux(1.0, (0.0, 0.0)),
            piff.Star.makeTarget(
                x=71.8,
                y=62.7,
                stamp_size=25,
                scale=0.11,
                properties={'sca': 5},
            ).withFlux(1.0, (0.0, 0.0)),
        ]
        stars = [model.initialize(s) for s in stars]
        # Use the same realistic small-amplitude extra-aberration vector as test_fit.
        truth_params = np.array([0.004, -0.003, 0.005])
        stars = [
            piff.Star(
                s.data,
                s.fit.newParams(
                    np.zeros_like(truth_params),
                    params_var=np.zeros_like(truth_params),
                ),
            )
            for s in stars
        ]
        for star in stars:
            prof = model.getProfile(truth_params, star=star)
            (prof * star.fit.flux).drawImage(image=star.image, center=star.image_pos, method='auto')

        # 1 pass isn't great, but after 2 passes, the agreement is sub percent.
        # And 3 is within 0.1% agreement.
        for _ in range(3):
            stars = model.fit_many(stars)
            print('fit[0] => ',stars[0].fit.params)

        p0 = stars[0].fit.params
        p1 = stars[1].fit.params
        print('final p0 = ',p0)
        print('final p1 = ',p1)
        print('   truth = ',truth_params)
        np.testing.assert_allclose(p0, p1, atol=1.0e-12, rtol=0.0)
        np.testing.assert_allclose(p0, truth_params, atol=0.0, rtol=1.e-3)


@timer
def test_fit_many_nproc():
    """Check `fit_many` multiprocessing path and accuracy with `nproc > 1`.
    """
    with fast_pupil_bin():
        model = make_roman_model(
            chromatic=False, max_zernike=6, aberration_prior_sigma=1.0e6, nproc=2
        )
        stars = [
            piff.Star.makeTarget(
                x=64.2,
                y=64.1,
                stamp_size=25,
                scale=0.11,
                properties={'sca': 5},
            ).withFlux(1.0, (0.0, 0.0)),
            piff.Star.makeTarget(
                x=171.8,
                y=162.7,
                stamp_size=25,
                scale=0.11,
                properties={'sca': 5},
            ).withFlux(1.0, (0.0, 0.0)),
        ]
        stars = [model.initialize(s) for s in stars]
        truth_params = np.array([0.004, -0.003, 0.005])
        stars = [
            piff.Star(
                s.data,
                s.fit.newParams(
                    np.zeros_like(truth_params),
                    params_var=np.zeros_like(truth_params),
                ),
            )
            for s in stars
        ]
        for star in stars:
            prof = model.getProfile(truth_params, star=star)
            (prof * star.fit.flux).drawImage(image=star.image, center=star.image_pos, method='auto')

        for _ in range(3):
            stars = model.fit_many(stars)

        assert [int(s['sca']) for s in stars] == [5, 5]
        for s in stars:
            np.testing.assert_allclose(s.fit.params, truth_params, atol=0.0, rtol=2.e-3)
        assert list(model._corner_cache.keys()) == [5]


@timer
def test_chromatic():
    """Check realistic chromatic RomanOptics fitting with different stellar SEDs.
    """
    piff.StarData._sed_cache = {}
    with fast_pupil_bin():
        bandpass = galsim.roman.getBandpasses()['H158']
        flat_bandpass = make_flat(bandpass)
        psf = piff.PSF.process(
            {
                'type': 'RomanOptics',
                'chromatic': True,
                'max_zernike': 6,
                'max_iter': 1,  # Not used until later when we run fit() directly.
            }
        )
        psf.set_context({5: galsim.PixelScale(0.11)}, None, bandpass)
        logger = piff.config.setup_logger()

        def read_xsl_sed(file_name):
            from astropy import units as u
            data = fitsio.read(os.path.join(os.path.dirname(__file__), 'input', file_name))
            table = galsim.LookupTable(data['WAVE'], data['FLUX'], interpolant='linear')
            return galsim.SED(
                table,
                wave_type=u.nm,
                flux_type=u.Unit('erg cm**(-2) s**(-1) angstrom**(-1)'),
            )

        # Build independent effective SEDs for comparison with the lazy-loading targets.
        sed_blue = read_xsl_sed('xsl_spectrum_X0529_merged.fits')
        sed_red = read_xsl_sed('xsl_spectrum_X0066_merged_scl.fits')
        sed_eff_blue = (sed_blue * bandpass).thin(rel_err=0.1).withFlux(1.0, flat_bandpass)
        sed_eff_red = (sed_red * bandpass).thin(rel_err=0.1).withFlux(1.0, flat_bandpass)
        print('sed_eff_blue wave_list = ',sed_eff_blue.wave_list)
        print('sed_eff_red wave_list = ',sed_eff_red.wave_list)
        assert len(sed_eff_blue.wave_list) <= 10
        assert len(sed_eff_red.wave_list) <= 10

        flux = 1.e5
        truth_params = np.array([0.004, -0.003, 0.005])

        # Fit with disposable copies so we can remove the actual training SEDs before readback.
        sed_files = [os.path.join('output', name) for name in
                     ['chromatic_blue.fits', 'chromatic_red.fits']]
        for source, target in zip(['xsl_spectrum_X0529_merged.fits',
                                   'xsl_spectrum_X0066_merged_scl.fits'], sed_files):
            shutil.copyfile(os.path.join(os.path.dirname(__file__), 'input', source), target)

        # Make the stars with images using a less-thinned sed and bandpass.
        stars = [
            piff.Star.makeTarget(x=64.2, y=64.1, stamp_size=25, scale=0.11,
                                 properties={'sca': 5}, bandpass=bandpass,
                                 sed_file_name=sed_files[0],
                                 sed_wave_type='nm',
                                 sed_flux_type='erg cm**(-2) s**(-1) angstrom**(-1)',
                                 sed_tol=0.1).withFlux(flux),
            piff.Star.makeTarget(x=171.8, y=162.7, stamp_size=25, scale=0.11,
                                 properties={'sca': 5}, bandpass=bandpass,
                                 sed_file_name=sed_files[1],
                                 sed_wave_type='nm',
                                 sed_flux_type='erg cm**(-2) s**(-1) angstrom**(-1)',
                                 sed_tol=0.1).withFlux(flux),
        ]
        # These targets bypass InputFiles, so specify their string-column types for PSF I/O.
        for star in stars:
            star.data.property_types.update(sed_file_name=object, sed_wave_type=object,
                                            sed_flux_type=object)
        bp = bandpass.thin(rel_err=0.05)
        for star, sed in zip(stars, [sed_blue, sed_red]):
            prof = galsim.roman.getPSF(
                5, 'H158',
                SCA_pos=star.image_pos,
                pupil_bin=piff.roman.roman_psf.pupil_bin,
                wcs=star.image.wcs,
                extra_aberrations=psf.model._make_extra_aberrations(truth_params),
                wavelength=None,
            )
            prof = prof * sed.thin(rel_err=0.05).withFlux(flux, bp)
            prof.drawImage(bp, image=star.image, center=star.image_pos)

        # Do the fit
        stars, nremoved = psf.initialize_params(stars, logger=logger)
        assert nremoved == 0

        for _ in range(2):
            stars, nremoved = psf.single_iteration(
                stars,
                logger=logger,
                draw_funcs=None,
            )
            assert nremoved == 0

        p0 = stars[0].fit.params
        p1 = stars[1].fit.params
        print('chromatic p0 = ', p0)
        print('chromatic p1 = ', p1)
        print('       truth = ', truth_params)
        np.testing.assert_allclose(p0, p1, atol=2.0e-6, rtol=0.0)
        np.testing.assert_allclose(psf.interp.sca_mean[5], p0, atol=2.0e-6, rtol=0.0)

        for star in stars:
            model_star = psf.drawStar(star)
            diff = model_star.image.array - star.image.array
            frac_l2 = np.sqrt(np.sum(diff * diff) / np.sum(star.image.array ** 2))
            frac_peak = np.max(np.abs(diff)) / np.max(np.abs(star.image.array))
            print('  frac_l2 = ', frac_l2)
            print('  frac_peak = ', frac_peak)
            assert frac_l2 < 0.01
            assert frac_peak < 0.01

        # Save the solution to a file. The saved file does not include the SED objects, which
        # would take rather a lot of space. But this is ok, since normally users wouldn't need
        # them to use the fitted PSF. To test this, we delete the input SED files before
        # reading the psf back in.
        psf.stars = stars
        psf_file = os.path.join('output', 'chromatic_missing_seds.piff')
        psf.write(psf_file)
        for file_name in sed_files:
            os.remove(file_name)
            assert not os.path.exists(file_name)
        piff.StarData._sed_cache = {}
        restored = piff.read(psf_file)
        assert not piff.StarData._sed_cache

        # Use the restored PSF as a user would, with some specific SED and position,
        # which in general would not have anything directly to do with the stars' data.
        target_sed = galsim.SED('wave', wave_type='nm', flux_type='fphotons')
        target_sed = target_sed.withFlux(1.0, restored.bandpass)
        profile, method = restored.get_profile(x=1234.5, y=2345.6, chipnum=5, sca=5)
        assert isinstance(profile, galsim.ChromaticObject)
        actual = (profile * target_sed).drawImage(
            restored.bandpass, nx=32, ny=32, scale=0.11, method=method)

        # Compare the reloaded PSF's image with direct optics at the known simulation truth,
        # independently of Piff's corner interpolation and fitted parameters. Use the same
        # 1% image-accuracy requirement as for the training positions above.
        truth_profile = galsim.roman.getPSF(
            5, 'H158', SCA_pos=galsim.PositionD(1234.5, 2345.6),
            pupil_bin=piff.roman.roman_psf.pupil_bin, wcs=galsim.PixelScale(0.11),
            extra_aberrations=np.concatenate(([0, 0, 0, 0], truth_params)), wavelength=None)
        truth_image = (truth_profile * target_sed).drawImage(
            restored.bandpass, nx=32, ny=32, scale=0.11, method=method)
        diff = actual.array - truth_image.array
        assert np.linalg.norm(diff) / np.linalg.norm(truth_image.array) < 0.01
        assert np.max(np.abs(diff)) / np.max(truth_image.array) < 0.01
        assert not piff.StarData._sed_cache

        # Rewriting and copying the saved stars also leave their SEDs uninstantiated.
        restored.write(os.path.join('output', 'chromatic_missing_seds_copy.piff'))
        copied_star = restored.stars[0].withProperties(test_property=1).addPoisson(gain=2)
        assert copied_star.data.bandpass == bandpass
        for star in restored.stars + [copied_star]:
            with np.testing.assert_raises(galsim.GalSimValueError):
                star.data.sed_eff

        # Exercise the chromatic reflux branch through a real fit() call. The original
        # training stars retain their already-loaded SEDs after the files are removed.
        psf.fit(stars, logger=logger)
        assert psf.niter == 1
        assert psf.nremoved == 0
        for star in psf.stars:
            print(star.fit.flux, star.fit.center)
            assert flux/2 < star.fit.flux < flux*2  # < factor of 2 change from reflux.
            assert 0 < np.abs(star.fit.center[0]) < 0.05  # centroid shift should be small.
            assert 0 < np.abs(star.fit.center[1]) < 0.05


@timer
def test_bilinear_vs_five_point():
    """Exercise practical fit behavior and quantify bilinear vs five-point differences.
    """
    with fast_pupil_bin():
        # Make 5 stars at various points around an SCA using GalSim.
        filt = 'H158'
        sca = 8
        size = galsim.roman.n_pix

        def make_star(x, y):
            return piff.Star.makeTarget(
                x=x,
                y=y,
                stamp_size=25,
                scale=0.11,
                properties={'sca': sca},
            ).withFlux(1.0, (0.0, 0.0))

        positions = [
            (0.12 * size, 0.18 * size),
            (0.33 * size, 0.74 * size),
            (0.71 * size, 0.21 * size),
            (0.83 * size, 0.66 * size),
            (0.49 * size, 0.52 * size),
        ]
        stars = [make_star(x, y) for x, y in positions]
        truth_params = np.array([0.004, -0.003, 0.005])
        extra_truth = np.concatenate(([0,0,0,0], truth_params))
        wavelength = galsim.roman.getBandpasses()[filt].effective_wavelength
        for st in stars:
            prof = galsim.roman.getPSF(
                int(st['sca']), filt,
                SCA_pos=st.image_pos,
                pupil_bin=piff.roman.roman_psf.pupil_bin,
                wcs=st.image.wcs,
                extra_aberrations=extra_truth,
                wavelength=wavelength,
            )
            prof.drawImage(st.image, center=st.image_pos)

        # Fit these stars with both models in Piff.  Bilinear and 5-point.
        # Note: GalSim internally does bilinear interpolation of the nominal aberrations.
        # This is not the same bilinear that we do in Piff -- we do either bilinear or
        # 5-point interpolation of the profiles.  These are not equivalent.
        model_bilinear = make_roman_model(
            chromatic=False,
            max_zernike=6,
            nominal_interp='bilinear',
            aberration_prior_sigma=1.0e6,
        )
        model_five = make_roman_model(
            chromatic=False,
            max_zernike=6,
            nominal_interp='five_point',
            aberration_prior_sigma=1.0e6,
        )
        fit_bilinear = [model_bilinear.initialize(st) for st in stars]
        fit_five = [model_five.initialize(st) for st in stars]
        for it in range(3):
            fit_bilinear = model_bilinear.fit_many(fit_bilinear)
            fit_five = model_five.fit_many(fit_five)
            print(f'iter {it+1} bilinear fit[0] = ', fit_bilinear[0].fit.params)
            print(f'iter {it+1} five-point fit[0] = ', fit_five[0].fit.params)
            print(
                f'iter {it+1} chisq (bilinear, five-point) = ',
                sum(st.fit.chisq for st in fit_bilinear),
                sum(st.fit.chisq for st in fit_five),
            )

        # Compare the results.
        chisq_bilinear = sum(st.fit.chisq for st in fit_bilinear)
        chisq_five = sum(st.fit.chisq for st in fit_five)
        params_bilinear = fit_bilinear[0].fit.params
        params_five = fit_five[0].fit.params
        print('bilinear chisq = ', chisq_bilinear)
        print('five-point chisq = ', chisq_five)
        print('final bilinear fit[0] = ', params_bilinear)
        print('final five-point fit[0] = ', params_five)
        print('truth params = ', truth_params)

        # With direct GalSim truth generation, both nominal interpolation options should converge
        # to reasonable fits, but neither is expected to recover truth_params exactly
        # for the reason mentioned above.  (Profile interpolation != aberration interpolation.)
        # Interesting that it turns out that bilinear gets the model parameters somewhat
        # closer to the truth, but the chisq for five_point is smaller.
        np.testing.assert_allclose(params_bilinear, truth_params, atol=1.5e-3)
        np.testing.assert_allclose(params_five, truth_params, atol=4.e-3)
        assert chisq_bilinear < 1.0e-6
        assert chisq_five < 4.0e-7
        # Quantify that the two nominal interpolation choices are observably different.
        assert abs(chisq_five - chisq_bilinear) > 1.e-7

        # Quantify direct model-image difference at the same position and params.
        sample = make_star(0.63 * size, 0.37 * size)
        image_b = model_bilinear.draw(model_bilinear.initialize(sample)).image.array
        image_f = model_five.draw(model_five.initialize(sample)).image.array
        mean_abs_diff = np.mean(np.abs(image_b - image_f))
        print('mean abs image difference = ', mean_abs_diff)
        assert mean_abs_diff > 1.e-6


@timer
def test_fit_linear():
    """Check linear-mode convergence with stars spanning the SCA geometry.
    """
    with fast_pupil_bin():
        # Use stars spread across the SCA so the constant and slope terms are constrained.
        pos = [
            (512.0, 512.0),
            (2044.0, 512.0),
            (3576.0, 512.0),
            (512.0, 2044.0),
            (2044.0, 2044.0),
            (3576.0, 2044.0),
            (512.0, 3576.0),
            (2044.0, 3576.0),
            (3576.0, 3576.0),
        ]
        truth_params = np.array([
            0.004, -0.003, 0.005,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ])
        for nominal_interp in ['bilinear', 'five_point']:
            model = make_roman_model(
                chromatic=False,
                max_zernike=6,
                aberration_interp='linear',
                nominal_interp=nominal_interp,
                aberration_prior_sigma=1.0e6,
            )
            stars = [
                piff.Star.makeTarget(
                    x=x,
                    y=y,
                    stamp_size=25,
                    scale=0.11,
                    properties={'sca': 5},
                ).withFlux(1.0, (0.0, 0.0))
                for x, y in pos
            ]
            stars = [model.initialize(star) for star in stars]
            for star in stars:
                prof = model.getProfile(truth_params, star=star)
                (prof * star.fit.flux).drawImage(image=star.image, center=star.image_pos,
                                                method='auto')

            for _ in range(4):
                stars = model.fit_many(stars)

            fitted_params = stars[0].fit.params
            fitted_var = stars[0].fit.params_var

            for star in stars:
                assert star.fit.chisq >= 0
                assert star.fit.dof > 0
                np.testing.assert_allclose(star.fit.params, fitted_params, atol=1.e-12, rtol=0.0)
            print(f'linear {nominal_interp} fit = ', fitted_params)
            print('                truth = ', truth_params)
            np.testing.assert_allclose(fitted_params[:3], truth_params[:3], atol=0.0, rtol=1.e-3)
            np.testing.assert_allclose(fitted_params[3:], truth_params[3:], atol=5.e-9, rtol=0.0)
            assert np.all(fitted_var >= 0)

            for star in stars:
                model_star = model.draw(star)
                np.testing.assert_allclose(
                    model_star.image.array, star.image.array, atol=5.e-5, rtol=0.0
                )


@timer
def test_fit_linear_gradient():
    """Check linear-mode recovery when aberrations vary as a + b x + c y across the SCA.
    """
    with fast_pupil_bin():
        model = make_roman_model(
            chromatic=False,
            max_zernike=6,
            aberration_interp='linear',
            aberration_prior_sigma=1.0e6,
        )
        pos = [
            (512.0, 512.0),
            (2044.0, 512.0),
            (3576.0, 512.0),
            (512.0, 2044.0),
            (2044.0, 2044.0),
            (3576.0, 2044.0),
            (512.0, 3576.0),
            (2044.0, 3576.0),
            (3576.0, 3576.0),
        ]
        stars = [
            piff.Star.makeTarget(
                x=x,
                y=y,
                stamp_size=25,
                scale=0.11,
                properties={'sca': 5},
            ).withFlux(1.0, (0.0, 0.0))
            for x, y in pos
        ]
        stars = [model.initialize(star) for star in stars]

        # Define each Zernike truth as a + b*(x/4088) + c*(y/4088).
        abc = np.array(
            [
                [0.004, 2.e-5, -7.e-5],
                [-0.003, 6.e-5, -2.e-5],
                [0.005, -3.e-5, -5.e-5],
            ]
        )

        def eval_truth(x, y):
            xh = x / model.sca_size
            yh = y / model.sca_size
            return abc[:, 0] + abc[:, 1] * xh + abc[:, 2] * yh

        truth_params = np.concatenate([abc[:, 0], abc[:, 1], abc[:, 2]])
        corner_truth = np.array([
            eval_truth(0.0, 0.0),
            eval_truth(model.sca_size, 0.0),
            eval_truth(0.0, model.sca_size),
            eval_truth(model.sca_size, model.sca_size),
        ])
        assert not np.any(np.isclose(corner_truth[0], corner_truth[1]))
        assert not np.any(np.isclose(corner_truth[0], corner_truth[2]))
        assert not np.any(np.isclose(corner_truth[0], corner_truth[3]))

        # Verify independently that bilinear interpolation of corners reproduces the
        # per-star truth function for a purely planar field.
        ll, lr, ul, ur = corner_truth
        for x, y in pos:
            fx = x / model.sca_size
            fy = y / model.sca_size
            wll = (1.0 - fx) * (1.0 - fy)
            wlr = fx * (1.0 - fy)
            wul = (1.0 - fx) * fy
            wur = fx * fy
            local_from_corners = wll * ll + wlr * lr + wul * ul + wur * ur
            np.testing.assert_allclose(
                local_from_corners, eval_truth(x, y), atol=1.e-12, rtol=0.0
            )

        # Draw the stars to use for fitting using direct GalSim Roman PSFs at each star
        # position, with the local extra-aberration vector from eval_truth.
        for star in stars:
            aber = eval_truth(star.image_pos.x, star.image_pos.y)
            prof = galsim.roman.getPSF(5, 'H158', star.image_pos,
                                       pupil_bin=piff.roman.roman_psf.pupil_bin,
                                       wcs=star.image.wcs,
                                       extra_aberrations=model._make_extra_aberrations(aber),
                                       wavelength=model.bandpass.effective_wavelength)
            prof.drawImage(star.image, method='auto', center=star.image_pos)

        for _ in range(5):
            stars = model.fit_many(stars)

        # Note: these are not expected to match exactly.  The real images include the
        # natural variation within the SCA from the roman aberration pattern, fully separate
        # from the extra_aberrations we're fitting for.  This variation is not quite linear,
        # so the linear approximation is a small model mismatch.  However, it's relatively
        # close in the fitted extra aberrations, and the drawn images are very close.
        fitted_params = stars[0].fit.params
        print('linear gradient fit = ', fitted_params)
        print('           truth = ', truth_params)
        np.testing.assert_allclose(fitted_params, truth_params, atol=3.e-4, rtol=0.3)
        for star in stars:
            np.testing.assert_allclose(star.fit.params, fitted_params)

        for star in stars:
            model_star = model.draw(star)
            np.testing.assert_allclose(
                model_star.image.array, star.image.array, atol=1.e-4, rtol=0.002)


@timer
def test_fit_linear_nproc():
    """Check linear-mode fit_many behavior with multiprocessing enabled.
    """
    with fast_pupil_bin():
        model = make_roman_model(
            chromatic=False,
            max_zernike=6,
            aberration_interp='linear',
            aberration_prior_sigma=1.0e6,
            nproc=2,
        )
        pos = [
            (512.0, 512.0),
            (2044.0, 512.0),
            (3576.0, 512.0),
            (512.0, 3576.0),
            (2044.0, 3576.0),
            (3576.0, 3576.0),
        ]
        stars = [
            piff.Star.makeTarget(
                x=x,
                y=y,
                stamp_size=25,
                scale=0.11,
                properties={'sca': 5},
            ).withFlux(1.0, (0.0, 0.0))
            for x, y in pos
        ]
        stars = [model.initialize(star) for star in stars]
        truth_params = np.array([
            0.004, -0.003, 0.005,
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        ])
        for star in stars:
            prof = model.getProfile(truth_params, star=star)
            (prof * star.fit.flux).drawImage(image=star.image, center=star.image_pos, method='auto')

        for _ in range(4):
            stars = model.fit_many(stars)
        for star in stars:
            np.testing.assert_allclose(star.fit.params[:3], truth_params[:3], atol=0.0, rtol=1.e-3)
            np.testing.assert_allclose(star.fit.params[3:], truth_params[3:], atol=5.e-9, rtol=0.0)


@timer
def test_optics_draw_funcs():
    """Check aberration recovery when fitting with a nontrivial drawing callback (profile shear).
    """
    with fast_pupil_bin():
        bandpass = galsim.roman.getBandpasses()['H158']
        psf = piff.PSF.process(
            {
                'type': 'RomanOptics',
                'chromatic': False,
                'max_zernike': 6,
                'aberration_prior_sigma': 1.0e6,
            }
        )
        psf.set_context(None, None, bandpass)
        logger = piff.config.setup_logger()
        stars = [
            piff.Star.makeTarget(
                x=64.2,
                y=64.1,
                stamp_size=25,
                scale=0.11,
                properties={'sca': 5},
            ).withFlux(1.0, (0.0, 0.0)),
            piff.Star.makeTarget(
                x=71.8,
                y=62.7,
                stamp_size=25,
                scale=0.11,
                properties={'sca': 5},
            ).withFlux(1.0, (0.0, 0.0)),
        ]
        stars, _ = psf.initialize_params(stars, logger=logger)

        truth_params = np.array([0.004, -0.003, 0.005])

        def draw_func(prof, image, center):
            return prof.shear(g1=0.01, g2=-0.005).drawImage(
                image=image, center=center, method='auto')

        draw_funcs = [partial(draw_func, center=star.image_pos) for star in stars]
        for star in stars:
            # True profile is sheared version of optical PSF.
            prof = psf.model.getProfile(truth_params, star=star).shear(g1=0.01, g2=-0.005)
            prof.drawImage(image=star.image, center=star.image_pos, method='auto')

        for _ in range(3):
            stars, nremoved = psf.single_iteration(
                stars,
                logger=logger,
                draw_funcs=draw_funcs,
            )
            assert nremoved == 0
            print('params[0] => ',stars[0].fit.params)

        assert len(stars) == len(draw_funcs)
        print('truth = ',truth_params)
        for i, star in enumerate(stars):
            print(f'star {i} params = ',star.fit.params)
            np.testing.assert_allclose(star.fit.params, truth_params, atol=0.0, rtol=1.e-3)


@timer
def test_sca_interp():
    """Test per-SCA/global interpolation behavior and RomanSCAInterp serialization round-trip.
    """
    with fast_pupil_bin():
        # Start with some basic exercises of interp machinery.
        psf = piff.PSF.process(
            {
                'type': 'RomanOptics',
                'chromatic': False,
                'max_zernike': 6
            }
        )
        assert type(psf.interp).__name__ == 'RomanSCAInterp'

        logger = piff.config.setup_logger()
        p1 = np.array([0.1, 0.0, -0.1])
        p2 = np.array([-0.2, 0.3, 0.0])

        # Solve just computes the mean on each sca as well as a global mean.
        s1 = piff.Star.makeTarget(
            x=10.0, y=20.0, stamp_size=25, scale=0.11, properties={'sca': 2}
        ).withFlux(1.0, (0.0, 0.0))
        s2 = piff.Star.makeTarget(
            x=30.0, y=40.0, stamp_size=25, scale=0.11, properties={'sca': 5}
        ).withFlux(1.0, (0.0, 0.0))

        stars, _ = psf.initialize_params([s1, s2], logger=logger)
        stars[0] = piff.Star(
            stars[0].data,
            stars[0].fit.newParams(p1, params_var=np.zeros_like(p1)),
        )
        stars[1] = piff.Star(
            stars[1].data,
            stars[1].fit.newParams(p2, params_var=np.zeros_like(p2)),
        )
        psf.interp.solve(stars)
        np.testing.assert_equal(psf.interp.sca_mean[2], p1)
        np.testing.assert_equal(psf.interp.sca_mean[5], p2)
        global_mean = np.mean([p1,p2], axis=0)
        np.testing.assert_equal(psf.interp.global_mean, global_mean)

        # RomanOptics does not need fitting-coordinate conversions, but RomanSCAInterp
        # supports them. Scaling makes a skipped forward or reverse conversion observable.
        interp = RomanSCAInterp()
        interp.solve(stars, transform_params=lambda x: x / 2)
        np.testing.assert_equal(interp.sca_mean[2], p1 / 2)
        np.testing.assert_equal(interp.sca_mean[5], p2 / 2)
        np.testing.assert_equal(interp.global_mean, global_mean / 2)

        # interpolate assigns the corresponding sca_mean to the params,
        # or the global mean if the sca wasn't used in the fit (e.g. no stars on an SCA)
        t1 = piff.Star.makeTarget(x=12.0, y=126.0, stamp_size=25, scale=0.11, properties={'sca': 2})
        t2 = piff.Star.makeTarget(x=33.0, y=114.0, stamp_size=25, scale=0.11, properties={'sca': 5})
        t3 = piff.Star.makeTarget(x=98.0, y=453.0, stamp_size=25, scale=0.11, properties={'sca': 7})
        t1 = t1.withFlux(1.0, (0.0, 0.0))
        t2 = t2.withFlux(1.0, (0.0, 0.0))
        t3 = t3.withFlux(1.0, (0.0, 0.0))
        tstars, _ = psf.initialize_params([t1, t2, t3], logger=logger)
        tstars = psf.interpolateStarList(tstars)
        np.testing.assert_allclose(tstars[0].fit.params, p1)
        np.testing.assert_allclose(tstars[1].fit.params, p2)
        np.testing.assert_allclose(tstars[2].fit.params, global_mean)

        # Reconstruct both per-SCA means and the global fallback for an unseen SCA.
        tstars_transformed = interp.interpolateList(tstars, reconstruct_params=lambda x: x * 2)
        for original, reconstructed in zip(tstars, tstars_transformed):
            np.testing.assert_allclose(reconstructed.fit.params, original.fit.params)

        # Check round trip through file.
        fn = os.path.join('output', 'roman_sca_test.piff')
        psf.write(fn)
        psf2 = piff.read(fn)
        tstars2, _ = psf2.initialize_params([t1, t2, t3], logger=logger)
        tstars2 = psf2.interpolateStarList(tstars2)
        np.testing.assert_allclose(tstars2[0].fit.params, p1)
        np.testing.assert_allclose(tstars2[1].fit.params, p2)
        np.testing.assert_allclose(tstars2[2].fit.params, global_mean)

        # Global mode always uses global_mean.
        psf_global = piff.PSF.process(
            {
                'type': 'RomanOptics',
                'chromatic': False,
                'max_zernike': 6,
                'aberration_interp': 'global',
            }
        )
        psf_global.interp.solve(stars)
        np.testing.assert_equal(psf_global.interp.global_mean, np.mean([p1,p2],axis=0))
        assert psf_global.interp.sca_mean == {}

        tstars3, _ = psf_global.initialize_params([t1, t2, t3], logger=logger)
        tstars3 = psf_global.interpolateStarList(tstars)
        np.testing.assert_allclose(tstars3[0].fit.params, global_mean)
        np.testing.assert_allclose(tstars3[1].fit.params, global_mean)
        np.testing.assert_allclose(tstars3[2].fit.params, global_mean)

        # Round trip unsolved interp through real I/O path.  This exercises the
        # _finish_write early-return logic when no solve() has populated means yet.
        fn = os.path.join('output', 'roman_interp_unsolved.fits')
        psf = piff.PSF.process(
            {
                'type': 'RomanOptics',
            }
        )
        psf.write(fn)
        psf2 = piff.read(fn)
        assert isinstance(psf2.interp, RomanSCAInterp)
        assert psf2.interp.global_mean is None
        assert psf2.interp.sca_mean == {}


@timer
def test_roman_diffusion():
    """Test using GaussianMixture for the Roman diffusion component
    """
    # The principal intended use case for adding the GaussianMixture class (and the
    # Fixed interpolation class) is to model diffusion in the Roman sensors.
    # We have lab measurements of the diffusion from MacBeth et al, 2026, where they
    # found that a sech function was a good fit to the diffusion pattern.
    # That profile can be converted rather accurately into a sum of 3 Gaussians with
    # the following weights and sigmas:
    # cf. https://github.com/Roman-HLIS-Cosmology-PIT/pyimcom/blob/main/historical/OpenUniverse2024/genpsf.py
    _MTF_WEIGHTS = (0.17519, 0.53146, 0.29335)
    _MTF_REL_SIGMAS = (0.4522, 0.8050, 1.4329)
    _MTF_BASE_SIGMA = 0.3279  # in native pixels

    # Piff wants these converted to arcsec, which is our standard units for all size measures.
    weights = _MTF_WEIGHTS
    sigmas_arcsec = np.array(_MTF_REL_SIGMAS) * _MTF_BASE_SIGMA * galsim.roman.pixel_scale

    # Include a jitter component, modeled as an elliptical Gaussian.
    jitter_sigma = 0.05
    jitter_g1 = 0.1
    jitter_g2 = -0.05

    config = {
        'type': 'Convolve',
        'max_iter': 30,
        'min_iter': 10,
        'chisq_thresh': 1.e-8,
        'components': [
            {
                'type': 'Simple',
                'model': {
                    'type': 'Gaussian',
                    'init': 'delta',
                },
                'interp': {'type': 'Mean'}
            },
            {
                'type': 'RomanOptics',
                'filter_name': 'F106',
                'chromatic': False,
                'max_zernike': 6,
                'aberration_interp': 'constant',
            },
            {
                'type': 'Simple',
                'model': {
                    'type': 'GaussianMixture',
                    'weights': weights,
                    'sigmas': sigmas_arcsec,
                },
                'interp': {'type': 'Fixed'}
            },
        ]
    }
    with fast_pupil_bin():
        psf = piff.PSF.process(config)
        bandpass = galsim.roman.getBandpasses()['Y106']
        psf.set_context({0: galsim.PixelScale(0.11)}, None, bandpass)
        roman = psf.components[1].model
        mixture = psf.components[2].model

        # The mixture model should have the input weights, sigmas as given in the config dict.
        np.testing.assert_allclose(mixture.sigmas, sigmas_arcsec)
        np.testing.assert_allclose(mixture.weights, weights)

        # Make some stars with this model to fit.
        kernel = galsim.Sum([w * galsim.Gaussian(sigma=s)
                            for w, s in zip(weights, sigmas_arcsec)])
        jitter = galsim.Gaussian(sigma=jitter_sigma).shear(g1=jitter_g1, g2=jitter_g2)
        stars = []
        for x, y in [(800., 800.), (2044., 2044.), (3300., 2900.)]:
            star = piff.Star.makeTarget(
                x=x, y=y, scale=0.11, stamp_size=25,
                properties={'sca': 10, 'chipnum': 0, 'trust_pos': True}).withFlux(100)
            optical = roman.getProfile(np.zeros(3), star=star)
            galsim.Convolve(optical, kernel, jitter).withFlux(100).drawImage(
                image=star.image, center=star.image_pos)
            stars.append(star)

        # After fitting, the fitted model should be a good match to the data, although it's
        # not guaranteed that the parameters match.
        psf.fit(stars)
        expected = np.concatenate([weights, sigmas_arcsec, np.zeros(12)])
        for star in psf.stars:
            assert not star.is_flagged
            np.testing.assert_array_equal(star.fit.get_params(2), expected)
            drawn = psf.drawStar(star)
            # Noiseless images should match to within 0.1% of the peak value.
            peak = np.max(star.image.array)
            np.testing.assert_allclose(drawn.image.array / peak, star.image.array / peak,
                                       atol=0.001)

        # Check a serialization round trip.
        path = os.path.join('output', 'roman_diffusion.piff')
        psf.write(path)
        restored = piff.read(path)
        for star in psf.stars:
            np.testing.assert_allclose(restored.drawStar(star).image.array,
                                       psf.drawStar(star).image.array, atol=1.e-10)

        # Also check at a different position to make sure there is no cache influencing this.
        kwargs = dict(x=1700., y=2300., chipnum=0, sca=10, flux=100., stamp_size=25)
        np.testing.assert_allclose(restored.draw(**kwargs).array, psf.draw(**kwargs).array,
                                   atol=1.e-10)

def test_chromatic_diffusion_transform():
    """Test fitting an overall dilation to a diffusion component in a chromatic fit.
    """
    with fast_pupil_bin():
        config = {
            'type': 'Convolve',
            'max_iter': 3,
            'chisq_thresh': 1.e-5,
            'components': [
                {
                    'type': 'RomanOptics',
                    'chromatic': True,
                    'max_zernike': 4,
                },
                {
                    'type': 'Transform',
                    'dilation': {'init': 0.9, 'fit': True},
                    'interp': {'type': 'Mean'},
                    'base_psf': {
                        'model': {
                            'type': 'GaussianMixture',
                            'weights': [1.0],
                            'sigmas': [0.04],
                        },
                        'interp': {'type': 'Fixed'},
                    },
                },
            ],
        }
        psf = piff.PSF.process(config)

        # The optics component is chromatic, which will make the whole PSF chromatic.
        # This is relevant for the dilation fit, since it will need to draw chromatically,
        # even thought it and it's base_psf are both achromatic.
        optics, diffusion = psf.components
        assert optics.chromatic
        assert not diffusion.base_psf.chromatic
        assert not diffusion.chromatic
        assert psf.chromatic

        # Check the required bandpass and effective SED before starting the fit.
        wcs = galsim.PixelScale(0.11)
        bandpass = galsim.roman.getBandpasses()['H158']
        star = piff.Star.makeTarget(x=800.1, y=950.2, wcs=wcs, stamp_size=25,
                                    sca=5, chipnum=0, trust_pos=True)
        with np.testing.assert_raises(ValueError) as error:
            psf.fit([star])
        assert 'requires a bandpass' in str(error.exception)
        psf.set_context({0: wcs}, None, bandpass)
        with np.testing.assert_raises(ValueError) as error:
            psf.fit([star])
        assert 'requires each star to have an effective SED' in str(error.exception)

        # Draw the profile with a simple linear-slope SED.
        true_dilation = 0.88
        flux = 1000
        flat_bandpass = make_flat(bandpass)
        wave = [bandpass.blue_limit, bandpass.red_limit]
        sed = galsim.SED(galsim.LookupTable(wave, [1.0, 2.0]), 'nm', 'fphotons')
        sed = sed.withFlux(1000, flat_bandpass)
        data = piff.StarData(star.image, star.image_pos, bandpass=bandpass, sed_eff=sed,
                             properties={'sca': 5, 'chipnum': 0, 'trust_pos': True})
        star = piff.Star(data, star.fit)
        optical = optics.model.getProfile(np.zeros(1), star=star)
        expected = galsim.Convolve(optical, galsim.Gaussian(sigma=0.04 * true_dilation))
        (expected * sed).drawImage(flat_bandpass, image=star.image, center=star.image_pos)

        # Fit for the dilation of the diffusion component.
        psf.fit([star])
        fitted = psf.stars[0]
        assert not fitted.is_flagged
        print('fitted dilation = ',fitted.fit.get_params(1))
        np.testing.assert_allclose(fitted.fit.get_params(1), [0.88], rtol=0.005)
        result = psf.drawStar(fitted)
        np.testing.assert_allclose(result.image.array, star.image.array,
                                   atol=0.002 * star.image.array.max())

        # Check that Sum and SingleChip also propagate the chromatic property.
        summed = piff.SumPSF([psf])
        assert summed.chromatic
        single_chip = piff.SingleChipPSF(summed)
        assert single_chip.chromatic
        single_chip.psf_by_chip = {0: summed}
        assert single_chip.chromatic


def test_pixelgrid_sum_io():
    """A fitted RomanOptics + PixelGrid sum must render identically after I/O.
    """
    # Use the commissioning model combination, so the round trip exercises both
    # RomanSCA interpolation and reconstruction of the PixelGrid fitting coordinates.
    with fast_pupil_bin():
        optics = piff.PSF.process({'type': 'RomanOptics', 'chromatic': False,
                                   'max_zernike': 6})
        pixel = piff.SimplePSF(piff.PixelGrid(scale=0.11, size=5, init='zero'),
                               piff.BasisPolynomial(order=0))
        psf = piff.SumPSF([optics, pixel], max_iter=2)
        psf.set_context({0: galsim.PixelScale(0.11)}, None,
                        galsim.roman.getBandpasses()['H158'])
        star = piff.Star.makeTarget(x=64.2, y=64.1, stamp_size=25, scale=0.11,
                                    properties={'sca': 5, 'chipnum': 0, 'trust_pos': True})
        # Inject an optical PSF with a small extra component for the grid to absorb.
        profile = optics.model.getProfile(np.array([0.004, -0.003, 0.005]), star=star)
        profile.drawImage(image=star.image, center=star.image_pos, method='auto')
        galsim.Gaussian(sigma=0.15, flux=0.03).drawImage(
            image=star.image, method='no_pixel', center=star.image_pos, add_to_image=True)
        psf.fit([star])
        expected = psf.draw(x=64.2, y=64.1, stamp_size=25, sca=5)
        path = os.path.join('output', 'roman_pixelgrid_sum.piff')
        psf.write(path)
        restored = piff.read(path)
        result = restored.draw(x=64.2, y=64.1, stamp_size=25, sca=5)
        np.testing.assert_allclose(result.array, expected.array, atol=1.e-12)

if __name__ == '__main__':
    test_roman_optics()
    test_corner_cache()
    test_five_point_weights()
    test_fit()
    test_aberration_prior()
    test_linear_prior_io()
    test_fit_many()
    test_fit_many_nproc()
    test_chromatic()
    test_bilinear_vs_five_point()
    test_fit_linear()
    test_fit_linear_gradient()
    test_fit_linear_nproc()
    test_optics_draw_funcs()
    test_sca_interp()
    test_roman_diffusion()
    test_chromatic_diffusion_transform()
    test_pixelgrid_sum_io()
