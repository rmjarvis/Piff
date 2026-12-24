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
import os
import galsim
import numpy as np
import piff

from piff_test_helper import timer

@timer
def test_transform_gaussian():
    """Fit a spatially varying dilation of a Gaussian profile and check outlier handling.
    """
    config = {
        'type': 'Transform',
        'dilation': {'fit': True},
        'interp': {'type': 'BasisPolynomial', 'order': 1, 'keys': ['x', 'y']},
        'base_psf': {
            'model': {
                # Use GaussianMixture with 1 element so we can specify sigma and fix it.
                'type': 'GaussianMixture',
                'weights': [1.0],
                'sigmas': [0.2],
            },
            'interp': {'type': 'Fixed'},
        },
        'outliers': {'type': 'Chisq', 'nsigma': 5},
        'chisq_thresh': 1.e-10,
    }
    wcs = galsim.PixelScale(0.1)
    psf = piff.PSF.process(config)
    psf.set_context({0: wcs})

    # The dilation varies linearly with x and y. Include a reserve star to test interpolation
    # at a position that is not used in the fit.
    stars = []
    for x, y in [(20, 40), (40, 50), (60, 40), (60, 60), (50, 50)]:
        star = piff.Star.makeTarget(x=x, y=y, wcs=wcs, stamp_size=25, chipnum=0,
                                    trust_pos=True, is_reserve=(x == 50))
        dilation = 0.8 + 0.005 * x + 0.001 * (y - 50)
        galsim.Gaussian(sigma=0.2 * dilation, flux=1000).drawImage(
            image=star.image, center=star.image_pos)
        stars.append(star)
    psf.fit(stars)
    for star in psf.stars:
        assert not star.is_flagged
        dilation = 0.8 + 0.005 * star.x + 0.001 * (star.y - 50)
        np.testing.assert_allclose(star.fit.get_params(0), [dilation], atol=1.e-5)
        np.testing.assert_allclose(psf.drawStar(star).image.array, star.image.array,
                                   atol=1.e-5 * star.image.array.max())

    # Extrapolating this fit too far would make the dilation negative.
    with np.testing.assert_raises(ValueError):
        psf.draw(x=-200, y=50, chipnum=0)

    # Check that the PSF survives a round trip through a file, including its outliers attribute.
    file_name = os.path.join('output', 'transform_gaussian.piff')
    psf.write(file_name)
    restored = piff.read(file_name)
    assert isinstance(restored.outliers[0], piff.ChisqOutliers)
    np.testing.assert_array_equal(restored.draw(x=50, y=50, chipnum=0).array,
                                  psf.draw(x=50, y=50, chipnum=0).array)

    # A star with invalid interpolated parameters is flagged during fitting.
    star = psf.stars[0]
    bad_star = piff.Star(star.data, star.fit.newParams(np.array([-0.1]), num=0))
    logger = piff.config.LoggerWrapper(None)
    fitted, nremoved = psf.single_iteration([bad_star] + psf.stars[1:], logger, None)
    assert fitted[0].is_flagged
    assert nremoved == 1
    with np.testing.assert_raises(RuntimeError):
        psf.single_iteration([bad_star], logger, None)

    # The identity transform leaves the fixed base PSF unchanged.
    del config['interp']
    del config['dilation']
    psf = piff.PSF.process(config)
    psf.set_context({0: wcs})
    psf.fit([stars[1]])  # The star at x=40 has unit dilation.
    star = psf.stars[0]
    np.testing.assert_array_equal(psf.drawStar(star).image.array,
                                  psf.base_psf.drawStar(star).image.array)


@timer
def test_transform_pixelgrid():
    """Fit a transformation of a fixed PixelGrid on a nontrivial WCS.
    """
    scale = 0.2
    interp = galsim.Lanczos(3)
    dilation = 1.12
    shear = [0.08, -0.03]
    rotation = 12 * galsim.degrees
    shift = [0.017, -0.024]
    center = (0.013, -0.007)
    wcs = galsim.JacobianWCS(0.11, 0.004, 0.002, 0.115)

    # This is a little artificial, since it's hard to initialize a PixelGrid to something
    # non-trivial for a fixed base_psf. So we use init=delta, which starts as a single
    # pixel at the center and the rest zeros. The pixel scale of the grid (0.2) is larger than
    # the pixel scale we will use for drawing (0.11), so the profile will look like a
    # parallelogram (after shear and rotation) spanning a few pixels.
    kernel = galsim.InterpolatedImage(galsim.ImageD([[1.0]], scale=scale), x_interpolant=interp)
    truth = kernel.dilate(dilation).rotate(rotation).shear(g1=shear[0], g2=shear[1])
    truth = truth.shift(*shift).shift(*center).withFlux(10000.0)

    def check_fit(psf, stamp_size, expected, trust_pos=False, check_params=True):
        # Fit the PSF and check that the solved params agree with the expected params.
        # Just use one star for simplicity and speed when testing.
        psf.set_context({0: wcs})
        star = piff.Star.makeTarget(x=120.37, y=90.61, wcs=wcs, stamp_size=stamp_size,
                                    chipnum=0, trust_pos=trust_pos).withFlux(10000.0, center)
        truth.drawImage(image=star.image, center=star.image_pos, method='no_pixel')
        psf.fit([star])
        fitted = psf.stars[0]
        assert not fitted.is_flagged
        if trust_pos:
            np.testing.assert_array_equal(fitted.fit.center, center)
        elif check_params:
            np.testing.assert_allclose(fitted.fit.center, center, atol=1.e-8)
        if check_params:
            np.testing.assert_allclose(fitted.fit.get_params(0), expected, atol=1.e-5)
        np.testing.assert_allclose(psf.drawStar(fitted).image.array, star.image.array,
                                   atol=1.e-5 * star.image.array.max())

        # Check that the fitted solution roundtrips through a file.
        # Note -- we use the stamp_size as an easy way to get different file names.
        file_name = os.path.join('output', f'transform_pixelgrid_{stamp_size}.piff')
        psf.write(file_name)
        restored = piff.read(file_name)
        kwargs = dict(x=star.x, y=star.y, chipnum=0, stamp_size=stamp_size)
        np.testing.assert_array_equal(restored.draw(**kwargs).array, psf.draw(**kwargs).array)

    # Use a few non-trivial config strings to exercise the config parsing.
    config = {
        'fit_dilation': True,
        'rotation_angle': '12 degrees',
        'du': shift[0],
        'dv': shift[1],
        'psf': {
            'type': 'Transform',
            'dilation': {'fit': '$(1==1)'},
            'shear': {'fit': True, 'init': [0.1, -0.1]},
            'rotation': {'init': '@rotation_angle'},  # fixed
            'shift': {'init': ['@du', '@dv']}, # fixed
            'base_psf': {
                'model': {
                    'type': 'PixelGrid',
                    'scale': scale,
                    'size': 5,
                    'interp': repr(interp),
                    'init': 'delta',
                },
                'interp': {'type': 'Fixed'},
            },
            'interp': {'type': 'BasisPolynomial', 'order': 0},
            'chisq_thresh': 1.e-8,
        },
    }
    psf1 = piff.PSF.process(config['psf'], config)
    check_fit(psf1, 25, [dilation, *shear])

    # Fit the same transformation with a Mean interpolator.
    config['psf']['interp'] = {'type': 'Mean'}
    psf2 = piff.PSF.process(config['psf'], config)
    check_fit(psf2, 26, [dilation, *shear])

    # A rotation can also be fitted, with its parameter in radians.
    config['psf']['dilation'] = {'init': dilation}
    config['psf']['shear'] = {'init': shear}
    config['psf']['rotation'] = {'init': '4 degrees', 'fit': True}
    psf3 = piff.PSF.process(config['psf'], config)
    check_fit(psf3, 27, [rotation.rad])

    # Fit the shift with the stellar center held fixed by trust_pos=True.
    config['psf']['rotation'] = {'init': '@rotation_angle'}
    config['psf']['shift'] = {'fit': True}
    psf4 = piff.PSF.process(config['psf'], config)
    check_fit(psf4, 28, shift, trust_pos=True)

    # The images can still be fit accurately when the shift and stellar centroid are degenerate.
    check_fit(psf4, 28, shift, trust_pos=False, check_params=False)

    # Fit all four transformations simultaneously, still holding the stellar center fixed.
    config['psf']['dilation'] = {'fit': True}
    config['psf']['shear'] = {'fit': True}
    config['psf']['rotation'] = {'init': '4 degrees', 'fit': True}
    psf5 = piff.PSF.process(config['psf'], config)
    check_fit(psf5, 29, [dilation, rotation.rad, *shear, *shift], trust_pos=True)

    # It's ok to omit interp when every transformation parameter is fixed.
    config['psf']['dilation'] = {'init': dilation}
    config['psf']['shear'] = {'init': shear}
    config['psf']['rotation'] = {'init': '@rotation_angle'}
    config['psf']['shift'] = {'init': ['@du', '@dv']}
    del config['psf']['interp']
    psf6 = piff.PSF.process(config['psf'], config)
    assert psf6.is_fixed
    check_fit(psf6, 30, [])

    # The Fixed interpolator can also be specified explicitly.
    config['psf']['interp'] = {'type': 'Fixed'}
    psf7 = piff.PSF.process(config['psf'], config)
    assert psf7.is_fixed
    check_fit(psf7, 31, [])

    # A non-fixed interpolator cannot be used when all parameters are fixed.
    config['psf']['interp'] = {'type': 'Mean'}
    with np.testing.assert_raises(ValueError) as error:
        piff.PSF.process(config['psf'], config)
    assert 'All Transform parameters are fixed' in str(error.exception)

    # If any parameter is fitted, the interpolator must be non-fixed.
    config['psf']['dilation'] = {'fit': True}
    config['psf']['interp'] = {'type': 'Fixed'}
    with np.testing.assert_raises(ValueError) as error:
        piff.PSF.process(config['psf'], config)
    assert 'requires a non-fixed interp' in str(error.exception)
    del config['psf']['interp']
    with np.testing.assert_raises(ValueError) as error:
        piff.PSF.process(config['psf'], config)
    assert 'requires a non-fixed interp' in str(error.exception)

    # The base PSF must be present and fixed.
    config['psf']['interp'] = {'type': 'Mean'}
    config['psf']['base_psf']['interp'] = {'type': 'Mean'}
    with np.testing.assert_raises(NotImplementedError):
        piff.PSF.process(config['psf'], config)
    config['psf']['base_psf']['interp'] = {'type': 'Fixed'}
    with np.testing.assert_raises(ValueError):
        piff.PSF.process({'type': 'Transform'})

    # Reject invalid initial dilations and shears, and require two values for each pair.
    config['psf']['dilation'] = {'init': -1.0, 'fit': True}
    with np.testing.assert_raises(ValueError):
        piff.PSF.process(config['psf'], config)
    config['psf']['dilation'] = {'fit': True}
    config['psf']['shear'] = {'init': [0.8, 0.6]}
    with np.testing.assert_raises(ValueError):
        piff.PSF.process(config['psf'], config)
    config['psf']['shear'] = {'init': [0.1]}
    with np.testing.assert_raises(ValueError):
        piff.PSF.process(config['psf'], config)


@timer
def test_transform_fail():
    """Check some ways that a Transform fit can fail.
    """
    # Very small dilations can require a large FFT. Such trials should have infinite residuals.
    gsparams = galsim.GSParams(maximum_fft_size=512)
    profile = galsim.Moffat(beta=2.5, half_light_radius=0.4, gsparams=gsparams)
    wcs = galsim.PixelScale(0.2)
    star = piff.Star.makeTarget(x=20, y=20, wcs=wcs, stamp_size=25,
                                trust_pos=True).withFlux(1000)
    (profile * star.fit.flux).drawImage(image=star.image, center=star.image_pos)
    base = piff.SimplePSF(piff.GSObjectModel(profile), piff.Fixed())
    psf = piff.TransformPSF(base, piff.Mean(), dilation={'fit': True})
    psf.set_context({0: wcs})
    logger = piff.config.LoggerWrapper(None)
    stars, _ = psf.initialize_params([star], logger)
    residual = psf._residual_function(stars[0], None)
    assert np.all(np.isfinite(residual([1.0])))
    original = galsim.errors.raise_fft_size_error
    try:
        galsim.errors.raise_fft_size_error = True
        assert np.all(np.isinf(residual([0.01])))
    finally:
        galsim.errors.raise_fft_size_error = original

    # Reject optimizer trials too close to the shear limit. The finite differences of an
    # accepted trial can still sample the small margin inside the physical domain.
    base = piff.SimplePSF(piff.Gaussian(include_pixel=False), piff.Fixed())
    psf = piff.TransformPSF(base, piff.Mean(), shear={'fit': True})
    psf.set_context({0: wcs})
    stars, _ = psf.initialize_params([star], logger)
    residual = psf._residual_function(stars[0], None)
    params = np.array([1 - 1.e-6, 0.0])
    assert np.all(np.isinf(residual(params)))
    params = np.array([1 - 1.05e-4, 0.0])
    assert np.all(np.isfinite(residual(params)))
    A = psf._design_matrix(residual, params, residual(params))
    assert np.all(np.isfinite(A))


@timer
def test_transform_chromatic():
    """Test fitting a TransformPSF that wraps a chromatic object.
    """
    # Make a Gaussian whose size varies with wavelength.
    bandpass = galsim.Bandpass(galsim.LookupTable([500., 700.], [1., 1.]), 'nm')
    sed = galsim.SED(galsim.LookupTable([500., 700.], [1., 2.]),
                     wave_type='nm', flux_type='fphotons').withFlux(1., bandpass)
    chrom = galsim.ChromaticObject(galsim.Gaussian(sigma=0.09)).dilate(lambda w: w / 600)
    wcs = galsim.JacobianWCS(0.055, 0.006, -0.005, 0.052)
    flux = 1000.
    center = (0.025, -0.018)

    # A toy Model class that just returns the chromatic profile.
    class Chrom(piff.Model):
        chromatic = True
        _centered = True
        _method = 'auto'

        def initialize(self, star, logger=None, default_init=None):
            return piff.Star(star.data, star.fit.newParams([], num=self._num))

        def getProfile(self, params, star=None):
            return chrom

    # Draw a star that is this profile dilated by a linear factor of 1.3
    star = piff.Star.makeTarget(x=43.3, y=57.2, wcs=wcs, stamp_size=25).withFlux(
        flux, center)
    data = piff.StarData(star.image, star.image_pos,
                         properties={'chipnum': 0, 'trust_pos': True},
                         bandpass=bandpass, sed_eff=sed)
    star = piff.Star(data, star.fit)
    prof = chrom.dilate(1.3).shift(*center) * flux
    (prof * sed).drawImage(bandpass, image=star.image,
                           center=star.image_pos, method='auto')

    # Fit a single dilation operation acting on the chromatic profile.
    psf = piff.TransformPSF(piff.SimplePSF(Chrom(), piff.Fixed()), piff.Mean(),
                            dilation={'fit': True}, chisq_thresh=1.e-8)
    psf.set_context({0: wcs}, bandpass=bandpass)
    psf.fit([star])
    assert psf.chromatic
    assert not psf.stars[0].is_flagged
    np.testing.assert_allclose(psf.stars[0].fit.get_params(0), [1.3], rtol=1.e-4)
    np.testing.assert_allclose(psf.drawStar(psf.stars[0]).image.array, star.image.array,
                               atol=1.e-4 * star.image.array.max())


if __name__ == '__main__':
    test_transform_pixelgrid()
    test_transform_gaussian()
    test_transform_fail()
    test_transform_chromatic()
