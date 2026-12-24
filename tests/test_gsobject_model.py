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
import galsim
import piff
import numpy as np
import os
import fitsio
import pytest
from unittest import mock

from piff_test_helper import timer, CaptureLog, make_gaussian_data

fiducial_kolmogorov = galsim.Kolmogorov(half_light_radius=1.0)
fiducial_gaussian = galsim.Gaussian(half_light_radius=1.0)
fiducial_moffat = galsim.Moffat(half_light_radius=1.0, beta=3.0)

def make_data(gsobject, scale, g1, g2, u0, v0, flux, noise=0., pix_scale=1., fpu=0., fpv=0.,
              nside=32, nom_u0=0., nom_v0=0., rng=None, include_pixel=True):
    """Make a Star instance filled with a Kolmogorov profile

    :param gsobject     The fiducial gsobject profile to use.
    :param scale:       The scale to apply to the gsobject.
    :param g1, g2:      The shear to apply to the gsobject.
    :param u0, v0:      The sub-pixel offset to apply.
    :param flux:        The flux of the star
    :param noise:       RMS Gaussian noise to be added to each pixel [default: 0]
    :param pix_scale:   pixel size in "wcs" units [default: 1.]
    :param fpu,fpv:     position of this cutout in some larger focal plane [default: 0,0]
    :param nside:       The size of the array [default: 32]
    :param nom_u0, nom_v0:  The nominal u0,v0 in the StarData [default: 0,0]
    :param rng:         If adding noise, the galsim deviate to use for the random numbers
                        [default: None]
    :param include_pixel:  Include integration over pixel.  [default: True]
    """
    k = gsobject.withFlux(flux).dilate(scale).shear(g1=g1, g2=g2).shift(u0, v0)
    if noise == 0.:
        var = 1.e-6
    else:
        var = noise**2
    weight = galsim.Image(nside, nside, dtype=float, init_value=1./var, scale=pix_scale)
    star = piff.Star.makeTarget(x=nside/2+nom_u0/pix_scale, y=nside/2+nom_v0/pix_scale,
                                u=fpu, v=fpv, scale=pix_scale, stamp_size=nside, weight=weight)
    star.image.setOrigin(0,0)
    star.weight.setOrigin(0,0)
    method = 'auto' if include_pixel else 'no_pixel'
    k.drawImage(star.image, method=method,
                offset=galsim.PositionD(nom_u0/pix_scale, nom_v0/pix_scale), use_true_center=False)
    if noise != 0:
        gn = galsim.GaussianNoise(sigma=noise, rng=rng)
        star.image.addNoise(gn)
    return star


@timer
def test_simple():
    """Initial simple test of Gaussian, Kolmogorov, and Moffat PSFs.
    """
    # Here is the true PSF
    scale = 1.3
    g1 = 0.23
    g2 = -0.17
    du = 0.1
    dv = 0.4
    for fiducial in [fiducial_gaussian, fiducial_kolmogorov, fiducial_moffat]:
        print()
        print("fiducial = ", fiducial)
        print()
        psf = fiducial.dilate(scale).shear(g1=g1, g2=g2).shift(du, dv)

        # Draw the PSF onto an image.  Let's go ahead and give it a non-trivial WCS.
        wcs = galsim.JacobianWCS(0.26, 0.05, -0.08, -0.29)
        image = galsim.Image(64, 64, wcs=wcs)

        # This is only going to come out right if we (unphysically) don't convolve by the pixel.
        psf.drawImage(image, method='no_pixel')

        # Make a StarData instance for this image
        stardata = piff.StarData(image, image.true_center)
        fiducial_star = piff.Star(stardata, None)

        # First try fastfit.
        print('Fast fit')
        model = piff.GSObjectModel(fiducial, fastfit=True, include_pixel=False)
        psf1 = piff.SimplePSF(model, None)
        fiducial_star, = psf1.initialize_flux_center([fiducial_star])
        star = model.fit(model.initialize(fiducial_star))

        # Reflux a couple times to get centroid close.
        star = psf1.reflux(star)
        star = psf1.reflux(star)
        fit = star.fit

        print('True scale = ', scale, ', model scale = ', fit.params[0])
        print('True g1 = ', g1, ', model g1 = ', fit.params[1])
        print('True g2 = ', g2, ', model g2 = ', fit.params[2])
        print('True du = ', du, ', model du = ', fit.center[0])
        print('True dv = ', dv, ', model dv = ', fit.center[1])

        # This test is fairly accurate, since we didn't add any noise and didn't convolve by
        # the pixel, so the image is very accurately a sheared GSObject.
        np.testing.assert_allclose(fit.params[0], scale, rtol=1e-6)
        np.testing.assert_allclose(fit.params[1], g1, rtol=0, atol=1e-7)
        np.testing.assert_allclose(fit.params[2], g2, rtol=0, atol=1e-7)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-7)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-7)

        # Now try fastfit=False.
        print('Slow fit')
        model = piff.GSObjectModel(fiducial, fastfit=False, include_pixel=False)
        star = model.fit(model.initialize(fiducial_star))
        star = psf1.reflux(star)
        star = psf1.reflux(star)
        fit = star.fit

        print('True scale = ', scale, ', model scale = ', fit.params[0])
        print('True g1 = ', g1, ', model g1 = ', fit.params[1])
        print('True g2 = ', g2, ', model g2 = ', fit.params[2])
        print('True du = ', du, ', model du = ', fit.center[0])
        print('True dv = ', dv, ', model dv = ', fit.center[1])

        np.testing.assert_allclose(fit.params[0], scale, rtol=1e-6)
        np.testing.assert_allclose(fit.params[1], g1, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.params[2], g2, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-6)

        # Now test running it via the config parser
        config = {
            'model' : {
                'type' : 'GSObject',
                'gsobj': repr(fiducial),
                'include_pixel': False
            }
        }
        if __name__ == '__main__':
            logger = piff.config.setup_logger(verbose=3)
        else:
            logger = piff.config.setup_logger(verbose=1)
        model = piff.Model.process(config['model'], logger=logger)
        star = model.fit(model.initialize(fiducial_star))
        star = psf1.reflux(star)
        star = psf1.reflux(star)
        fit = star.fit

        # Same tests.
        np.testing.assert_allclose(fit.params[0], scale, rtol=1e-6)
        np.testing.assert_allclose(fit.params[1], g1, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.params[2], g2, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-6)

        # Also need to test ability to serialize
        outfile = os.path.join('output', 'gsobject_test.fits')
        with piff.writers.FitsWriter.open(outfile) as w:
            model.write(w, 'psf_model')
        with piff.readers.FitsReader.open(outfile) as r:
            roundtrip_model = piff.GSObjectModel.read(r, 'psf_model')
        assert model.__dict__ == roundtrip_model.__dict__

        # Check the deprecated name in config
        config = {
            'model' : {
                'type' : 'GSObjectModel',
                'gsobj': repr(fiducial),
                'include_pixel': False
            }
        }
        with CaptureLog() as cl:
            model = piff.Model.process(config['model'], logger=cl.logger)
        print(cl.output)
        assert "The name GSObjectModel is deprecated" in cl.output
        fit1 = model.fit(model.initialize(fiducial_star)).fit
        np.testing.assert_array_equal(fit1.params, fit.params)

        # Also check that subclass-specific kwargs are parsed properly.
        base_config = {
            'psf': {
                'type': 'Moffat',
                'beta': '@beta_value',
                'trunc': '$1.5',
                'fastfit': '@use_fastfit',
                'include_pixel': '$2 < 1',
                'scipy_kwargs': {'max_nfev': 10},
            },
            'beta_value': 2.5,
            'use_fastfit': True,
        }
        model = piff.Model.process(base_config['psf'], base_config)
        assert isinstance(model, piff.Moffat)
        assert model.kwargs['beta'] == 2.5
        assert model.kwargs['trunc'] == 1.5
        assert model._fastfit is True
        assert model._method == 'no_pixel'
        assert model._scipy_kwargs == {'max_nfev': 10}

        # With fit_flux=True, not much changes here (this is more relevant to components of
        # a Sum PSF).
        config['model']['type'] = 'GSObject'
        config['model']['fit_flux'] = True
        config['model'] = galsim.config.CleanConfig(config['model'])
        model = piff.Model.process(config['model'])
        psf2 = piff.SimplePSF(model, None)

        # First check when the star has the right flux in star.fit.flux.
        star = fiducial_star.withFlux(1)
        star = model.initialize(star)
        star = model.fit(star)
        star = psf2.reflux(star)
        star = psf2.reflux(star)
        fit = star.fit

        print('flux = ',fit.params[0],'*',fit.flux)
        np.testing.assert_allclose(fit.params[0], 1, rtol=1.e-5)
        np.testing.assert_allclose(fit.params[1], scale, rtol=2.e-6)
        np.testing.assert_allclose(fit.params[2], g1, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.params[3], g2, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-6)

        # If the star flux is not right, then the correction shows up in flux_scaling (params[0]).
        star = fiducial_star.withFlux(100)
        star = model.initialize(star)
        star = model.fit(star)
        star = psf2.reflux(star)
        star = psf2.reflux(star)
        fit = star.fit

        print('flux = ',fit.params[0],'*',fit.flux)
        np.testing.assert_allclose(fit.params[0], 0.01, rtol=1e-5)

        np.testing.assert_allclose(fit.params[1], scale, rtol=2.e-6)
        np.testing.assert_allclose(fit.params[2], g1, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.params[3], g2, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-6)

        # Finally, we should also test with pixel convolution included.  This really only makes
        # sense for fastfit=False, since HSM FindAdaptiveMom doesn't account for the pixel shape
        # in its measurements.

        # Draw the PSF onto an image.  Let's go ahead and give it a non-trivial WCS.
        wcs = galsim.JacobianWCS(0.26, 0.05, -0.08, -0.29)
        image = galsim.Image(64,64, wcs=wcs)

        psf.drawImage(image, method='auto')

        # Make a StarData instance for this image
        stardata = piff.StarData(image, image.true_center)
        fiducial_star = piff.Star(stardata, None)
        fiducial_star, = psf1.initialize_flux_center([fiducial_star])

        print('Slow fit, pixel convolution included.')
        model = piff.GSObjectModel(fiducial, fastfit=False, include_pixel=True)
        star = model.initialize(fiducial_star)
        star = model.fit(star, fastfit=True)  # Get better results with one round of fastfit.
        # A drawing callback produces the same fit as the usual drawing path.
        def draw_func(prof, image):
            return prof.drawImage(image=image, method='auto', center=star.image_pos)
        star = model.fit(star, draw_func=draw_func)
        star = psf1.reflux(star)
        star = psf1.reflux(star)
        fit = star.fit

        print('True scale = ', scale, ', model scale = ', fit.params[0])
        print('True g1 = ', g1, ', model g1 = ', fit.params[1])
        print('True g2 = ', g2, ', model g2 = ', fit.params[2])
        print('True du = ', du, ', model du = ', fit.center[0])
        print('True dv = ', dv, ', model dv = ', fit.center[1])

        # Accuracy goals are a bit looser here since it's harder to fit with the pixel involved.
        np.testing.assert_allclose(fit.params[0], scale, rtol=1e-6)
        np.testing.assert_allclose(fit.params[1], g1, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.params[2], g2, rtol=0, atol=1e-6)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=2e-5)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=2e-5)

        # Explicit init='shape' gives the same initial parameters as the default.
        default_model = piff.Model.process(galsim.config.CleanConfig(config['model']))
        expected = default_model.initialize(fiducial_star).fit.params
        config['model']['init'] = 'shape'
        config['model'] = galsim.config.CleanConfig(config['model'])
        canonical = piff.Model.process(config['model'])
        np.testing.assert_array_equal(canonical.initialize(fiducial_star).fit.params, expected)

        # The old name for this was hsm, which does the same thing, and emits a deprecation warning.
        config['model']['init'] = 'hsm'
        config['model'] = galsim.config.CleanConfig(config['model'])
        with CaptureLog() as cl:
            legacy = piff.Model.process(config['model'], logger=cl.logger)
        assert "init='hsm' is deprecated" in cl.output
        assert legacy.kwargs['init'] == 'shape'
        np.testing.assert_array_equal(legacy.initialize(fiducial_star).fit.params, expected)

        # The deprecated name also works as a caller-supplied default initialization method.
        with CaptureLog() as cl:
            old_default = default_model.initialize(fiducial_star, default_init='hsm',
                                                   logger=cl.logger)
        assert "init='hsm' is deprecated" in cl.output
        np.testing.assert_array_equal(old_default.fit.params, expected)

        # Check that zero initialization still fits the same data.
        print('Initializing with zero')
        config['model']['init'] = 'zero'
        config['model']['fit_flux'] = True
        config['model'] = galsim.config.CleanConfig(config['model'])
        model = piff.Model.process(config['model'], logger=logger)
        psf1 = piff.SimplePSF(model, None)
        fit = model.fit(model.initialize(fiducial_star)).fit

        print('True flux = ', 1, ', model flux = ', fit.params[0])
        print('True scale = ', scale, ', model scale = ', fit.params[1])
        print('True g1 = ', g1, ', model g1 = ', fit.params[2])
        print('True g2 = ', g2, ', model g2 = ', fit.params[3])
        print('True du = ', du, ', model du = ', fit.center[0])
        print('True dv = ', dv, ', model dv = ', fit.center[1])

        np.testing.assert_allclose(fit.params[0], 1, rtol=0.02)
        np.testing.assert_allclose(fit.params[1], scale, rtol=1e-2)
        np.testing.assert_allclose(fit.params[2], g1, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.params[3], g2, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-2)

        # init=zero forces fit_flux=True
        config['model']['fit_flux'] = False
        config['model'] = galsim.config.CleanConfig(config['model'])
        model = piff.Model.process(config['model'], logger=logger)
        psf1 = piff.SimplePSF(model, None)
        with CaptureLog() as cl:
            model.initialize(fiducial_star, logger=cl.logger)
        assert "Setting fit_flux=True" in cl.output

        print('Initializing with delta')
        config['model']['init'] = 'delta'
        config['model']['fit_flux'] = False
        config['model'] = galsim.config.CleanConfig(config['model'])
        model = piff.Model.process(config['model'], logger=logger)
        psf1 = piff.SimplePSF(model, None)
        fit = model.fit(model.initialize(fiducial_star)).fit

        print('True scale = ', scale, ', model scale = ', fit.params[0])
        print('True g1 = ', g1, ', model g1 = ', fit.params[1])
        print('True g2 = ', g2, ', model g2 = ', fit.params[2])
        print('True du = ', du, ', model du = ', fit.center[0])
        print('True dv = ', dv, ', model dv = ', fit.center[1])

        np.testing.assert_allclose(fit.params[0], scale, rtol=1e-2)
        np.testing.assert_allclose(fit.params[1], g1, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.params[2], g2, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-2)

        # GSObject also allows a (flux, size) init
        print('Initializing with (0.2,0.4)')
        config['model']['init'] = '(0.2, 0.4)'
        config['model']['fit_flux'] = True
        config['model'] = galsim.config.CleanConfig(config['model'])
        model = piff.Model.process(config['model'], logger=logger)
        psf1 = piff.SimplePSF(model, None)
        fit = model.fit(model.initialize(fiducial_star)).fit

        print('True flux = ', 1, ', model flux = ', fit.params[0])
        print('True scale = ', scale, ', model scale = ', fit.params[1])
        print('True g1 = ', g1, ', model g1 = ', fit.params[2])
        print('True g2 = ', g2, ', model g2 = ', fit.params[3])
        print('True du = ', du, ', model du = ', fit.center[0])
        print('True dv = ', dv, ', model dv = ', fit.center[1])

        np.testing.assert_allclose(fit.params[0], 1, rtol=0.02)
        np.testing.assert_allclose(fit.params[1], scale, rtol=1e-2)
        np.testing.assert_allclose(fit.params[2], g1, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.params[3], g2, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-2)

        # Or as a tuple
        print('Initializing with (0.2,0.4)')
        config['model']['init'] = (0.2, 0.4)
        config['model']['fit_flux'] = True
        config['model'] = galsim.config.CleanConfig(config['model'])
        model = piff.Model.process(config['model'], logger=logger)
        psf1 = piff.SimplePSF(model, None)
        fit = model.fit(model.initialize(fiducial_star)).fit

        print('True flux = ', 1, ', model flux = ', fit.params[0])
        print('True scale = ', scale, ', model scale = ', fit.params[1])
        print('True g1 = ', g1, ', model g1 = ', fit.params[2])
        print('True g2 = ', g2, ', model g2 = ', fit.params[3])
        print('True du = ', du, ', model du = ', fit.center[0])
        print('True dv = ', dv, ', model dv = ', fit.center[1])

        np.testing.assert_allclose(fit.params[0], 1, rtol=0.02)
        np.testing.assert_allclose(fit.params[1], scale, rtol=1e-2)
        np.testing.assert_allclose(fit.params[2], g1, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.params[3], g2, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-2)

        # Can also do this with fastfit, but takes a couple iterations to get decent accuracy.
        config['model']['fastfit'] = True
        config['model'] = galsim.config.CleanConfig(config['model'])
        model = piff.Model.process(config['model'], logger=logger)
        psf1 = piff.SimplePSF(model, None)
        star = model.initialize(fiducial_star)
        for iter in range(2):
            star = model.fit(star)
        fit = star.fit

        print('True flux = ', 1, ', model flux = ', fit.params[0])
        print('True scale = ', scale, ', model scale = ', fit.params[1])
        print('True g1 = ', g1, ', model g1 = ', fit.params[2])
        print('True g2 = ', g2, ', model g2 = ', fit.params[3])
        print('True du = ', du, ', model du = ', fit.center[0])
        print('True dv = ', dv, ', model dv = ', fit.center[1])

        np.testing.assert_allclose(fit.params[0], 1, rtol=1e-2)
        np.testing.assert_allclose(fit.params[1], scale, rtol=1e-2)
        np.testing.assert_allclose(fit.params[2], g1, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.params[3], g2, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-2)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-2)

        # tuple init also forces fit_flux=True.
        config['model']['fit_flux'] = False
        config['model'] = galsim.config.CleanConfig(config['model'])
        model = piff.Model.process(config['model'], logger=logger)
        psf1 = piff.SimplePSF(model, None)
        with CaptureLog() as cl:
            model.initialize(fiducial_star, logger=cl.logger)
        assert "Setting fit_flux=True" in cl.output

        # Invalid init method raises an error
        config['model']['init'] = 'invalid'
        config['model'] = galsim.config.CleanConfig(config['model'])
        model = piff.Model.process(config['model'], logger=logger)
        with np.testing.assert_raises(ValueError):
            model.initialize(fiducial_star)

@timer
def test_center():
    """Fit with centroid free and PSF center constrained to an initially mis-registered PSF.
    """
    influx = 150.
    scale = 2.0
    u0, v0 = 0.6, -0.4
    g1, g2 = 0.1, 0.2
    for fiducial in [fiducial_gaussian, fiducial_kolmogorov, fiducial_moffat]:
        print()
        print("fiducial = ", fiducial)
        print()
        s = make_data(fiducial, scale, g1, g2, u0, v0, influx, pix_scale=0.5, include_pixel=False)

        mod = piff.GSObjectModel(fiducial, include_pixel=False)
        psf = piff.SimplePSF(mod, None)
        star = mod.initialize(s)
        star, = psf.initialize_flux_center([star])
        print('Flux, ctr after initialize:',star.fit.flux,star.fit.center)
        for i in range(3):
            star = mod.fit(star)
            star = psf.reflux(star)
            print('Flux, ctr, chisq after fit {:d}:'.format(i),
                  star.fit.flux, star.fit.center, star.fit.chisq)
        np.testing.assert_almost_equal(star.fit.flux/influx, 1.0, decimal=8)
        np.testing.assert_allclose(star.fit.center[0], u0)
        np.testing.assert_allclose(star.fit.center[1], v0)

        # Residual image when done should be dominated by structure off the edge of the fitted
        # region.
        mask = star.weight.array > 0
        # This comes out fairly close, but only 2 dp of accuracy, compared to 3 above.
        star2 = mod.draw(star)
        print('max image abs diff = ',np.max(np.abs(star2.image.array-s.image.array)))
        print('max image abs value = ',np.max(np.abs(s.image.array)))
        peak = np.max(np.abs(s.image.array[mask]))
        np.testing.assert_almost_equal(star2.image.array[mask]/peak, s.image.array[mask]/peak,
                                       decimal=8)

        # Measured centroid of PSF model should be close to 0,0
        star3 = mod.draw(star.withFlux(influx, (0,0)))
        flux, cenx, ceny, sigma, e1, e2, flag = star3.hsm
        print('HSM measurements: ',flux, cenx, ceny, sigma, g1, g2, flag)
        np.testing.assert_allclose(cenx, 0, atol=1.e-4)
        np.testing.assert_allclose(ceny, 0, atol=1.e-4)
        np.testing.assert_allclose(e1, g1, rtol=1.e-4)
        np.testing.assert_allclose(e2, g2, rtol=1.e-4)

        # test copy_image
        star_copy = mod.draw(star, copy_image=True)
        star_nocopy = mod.draw(star, copy_image=False)
        star.image.array[0,0] = 132435
        assert star_nocopy.image.array[0,0] == star.image.array[0,0]
        assert star_copy.image.array[0,0] != star.image.array[0,0]
        assert star_copy.image.array[1,1] == star.image.array[1,1]

@timer
def test_uncentered():
    """Fit with centroid shift included in the PSF model.  (I.e. centered=False)
    """
    influx = 150.
    scale = 2.0
    u0, v0 = 0.6, -0.4
    g1, g2 = 0.1, 0.2
    for fiducial in [fiducial_gaussian, fiducial_kolmogorov, fiducial_moffat]:
        print()
        print("fiducial = ", fiducial)
        print()
        s = make_data(fiducial, scale, g1, g2, u0, v0, influx, pix_scale=0.5, include_pixel=False)

        mod = piff.GSObjectModel(fiducial, include_pixel=False, centered=False)
        psf = piff.SimplePSF(mod, None)
        star = mod.initialize(s)
        print('Flux, ctr after reflux:',star.fit.flux,star.fit.center)
        for i in range(3):
            star = mod.fit(star)
            star = psf.reflux(star)
            print('Flux, ctr, chisq after fit {:d}:'.format(i),
                  star.fit.flux, star.fit.center, star.fit.chisq)
            np.testing.assert_allclose(star.fit.flux, influx)
            np.testing.assert_allclose(star.fit.center[0], 0)
            np.testing.assert_allclose(star.fit.center[1], 0)

        # Residual image when done should be dominated by structure off the edge of the fitted
        # region.
        mask = star.weight.array > 0
        # This comes out fairly close, but only 2 dp of accuracy, compared to 3 above.
        star2 = mod.draw(star)
        print('max image abs diff = ',np.max(np.abs(star2.image.array-s.image.array)))
        print('max image abs value = ',np.max(np.abs(s.image.array)))
        peak = np.max(np.abs(s.image.array[mask]))
        np.testing.assert_almost_equal(star2.image.array[mask]/peak, s.image.array[mask]/peak,
                                       decimal=8)

        # Measured centroid of PSF model should be close to u0, v0
        star3 = mod.draw(star.withFlux(influx, (0,0)))
        flux, cenx, ceny, sigma, e1, e2, flag = star3.hsm
        print('HSM measurements: ',flux, cenx, ceny, sigma, g1, g2, flag)
        np.testing.assert_allclose(cenx, u0, rtol=1.e-4)
        np.testing.assert_allclose(ceny, v0, rtol=1.e-4)
        np.testing.assert_allclose(e1, g1, rtol=1.e-4)
        np.testing.assert_allclose(e2, g2, rtol=1.e-4)


@timer
def test_interp():
    """First test of use with interpolator.  Make a bunch of noisy
    versions of the same PSF, interpolate them with constant interp
    to get an average PSF
    """
    influx = 150.
    if __name__ == '__main__':
        fiducial_list = [fiducial_gaussian, fiducial_kolmogorov, fiducial_moffat]
        niter = 3
        npos = 10
    else:
        fiducial_list = [fiducial_moffat]
        niter = 1  # Not actually any need for interating in this case.
        npos = 4
    for fiducial in fiducial_list:
        print()
        print("fiducial = ", fiducial)
        print()
        mod = piff.GSObjectModel(fiducial, include_pixel=False)
        g1 = g2 = u0 = v0 = 0.0

        # Interpolator will be simple mean
        interp = piff.Polynomial(order=0)

        # Draw stars on a 2d grid of "focal plane" with 0<=u,v<=1
        positions = np.linspace(0.,1.,npos)
        stars = []
        rng = galsim.BaseDeviate(1234)
        for u in positions:
            for v in positions:
                s = make_data(fiducial, 1.0, g1, g2, u0, v0, influx,
                              noise=0.1, pix_scale=0.5, fpu=u, fpv=v, rng=rng, include_pixel=False)
                s = mod.initialize(s)
                stars.append(s)

        # Also store away a noiseless copy of the PSF, origin of focal plane
        s0 = make_data(fiducial, 1.0, g1, g2, u0, v0, influx, pix_scale=0.5, include_pixel=False)
        s0 = mod.initialize(s0)

        # Polynomial doesn't need this, but it should work nonetheless.
        interp.initialize(stars)
        psf = piff.SimplePSF(mod, interp)
        stars = psf.initialize_flux_center(stars)

        # Iterate solution using interpolator
        for iteration in range(niter):
            # Refit PSFs star by star:
            for i,s in enumerate(stars):
                stars[i] = mod.fit(s)
            # Run the interpolator
            interp.solve(stars)
            # Install interpolator solution into each
            # star, recalculate flux, report chisq
            chisq = 0.
            dof = 0
            for i,s in enumerate(stars):
                s = interp.interpolate(s)
                s = psf.reflux(s)
                chisq += s.fit.chisq
                dof += s.fit.dof
                stars[i] = s
            print('iteration',iteration,'chisq=',chisq, 'dof=',dof)

        # Now use the interpolator to produce a noiseless rendering
        s1 = interp.interpolate(s0)
        s1 = psf.reflux(s1)
        print('Flux, ctr, chisq after interpolation: ',s1.fit.flux, s1.fit.center, s1.fit.chisq)
        np.testing.assert_almost_equal(s1.fit.flux/influx, 1.0, decimal=3)

        s1 = mod.draw(s1)
        print('max image abs diff = ',np.max(np.abs(s1.image.array-s0.image.array)))
        print('max image abs value = ',np.max(np.abs(s0.image.array)))
        peak = np.max(np.abs(s0.image.array))
        np.testing.assert_almost_equal(s1.image.array/peak, s0.image.array/peak, decimal=3)


@timer
def test_missing():
    """Next: fit mean PSF to multiple images, with missing pixels.
    """
    if __name__ == '__main__':
        fiducial_list = [fiducial_gaussian, fiducial_kolmogorov, fiducial_moffat]
    else:
        fiducial_list = [fiducial_moffat]
    for fiducial in fiducial_list:
        print()
        print("fiducial = ", fiducial)
        print()
        mod = piff.GSObjectModel(fiducial, include_pixel=False)
        psf = piff.SimplePSF(mod, None)
        g1 = g2 = u0 = v0 = 0.0

        # Draw stars on a 2d grid of "focal plane" with 0<=u,v<=1
        positions = np.linspace(0.,1.,4)
        influx = 150.
        stars = []
        np_rng = np.random.RandomState(1234)
        rng = galsim.BaseDeviate(1234)
        for u in positions:
            for v in positions:
                # Draw stars in focal plane positions around a unit ring
                s = make_data(fiducial, 1.0, g1, g2, u0, v0, influx,
                              noise=0.1, pix_scale=0.5, fpu=u, fpv=v, rng=rng, include_pixel=False)
                s = mod.initialize(s)
                # Kill 10% of each star's pixels
                bad = np_rng.rand(*s.image.array.shape) < 0.1
                s.weight.array[bad] = 0.
                s.image.array[bad] = -999.
                s = psf.reflux(s) # Start with a sensible flux
                stars.append(s)

        # Also store away a noiseless copy of the PSF, origin of focal plane
        s0 = make_data(fiducial, 1.0, g1, g2, u0, v0, influx, pix_scale=0.5, include_pixel=False)
        s0 = mod.initialize(s0)

        interp = piff.Polynomial(order=0)
        interp.initialize(stars)
        psf = piff.SimplePSF(mod, interp)
        stars = psf.initialize_flux_center(stars)

        oldchisq = 0.
        # Iterate solution using interpolator
        for iteration in range(40):
            # Refit PSFs star by star:
            for i,s in enumerate(stars):
                stars[i] = mod.fit(s)
            # Run the interpolator
            interp.solve(stars)
            # Install interpolator solution into each
            # star, recalculate flux, report chisq
            chisq = 0.
            dof = 0
            for i,s in enumerate(stars):
                s = interp.interpolate(s)
                s = psf.reflux(s)
                chisq += s.fit.chisq
                dof += s.fit.dof
                stars[i] = s
                ###print('   chisq=',s.fit.chisq, 'dof=',s.fit.dof)
            print('iteration',iteration,'chisq=',chisq, 'dof=',dof)
            if oldchisq>0 and chisq<oldchisq and oldchisq-chisq < dof/10.:
                break
            else:
                oldchisq = chisq

        # Now use the interpolator to produce a noiseless rendering
        s1 = interp.interpolate(s0)
        s1 = psf.reflux(s1)
        print('Flux, ctr after interpolation: ',s1.fit.flux, s1.fit.center, s1.fit.chisq)
        # Less than 2 dp of accuracy here!
        np.testing.assert_almost_equal(s1.fit.flux/influx, 1.0, decimal=3)

        s1 = mod.draw(s1)
        print('max image abs diff = ',np.max(np.abs(s1.image.array-s0.image.array)))
        print('max image abs value = ',np.max(np.abs(s0.image.array)))
        peak = np.max(np.abs(s0.image.array))
        np.testing.assert_almost_equal(s1.image.array/peak, s0.image.array/peak, decimal=3)


@timer
def test_gradient():
    """Next: fit spatially-varying PSF to multiple images.
    """
    print('1')
    if __name__ == '__main__':
        fiducial_list = [fiducial_gaussian, fiducial_kolmogorov, fiducial_moffat]
    else:
        fiducial_list = [fiducial_moffat]
    for fiducial in fiducial_list:
        print()
        print("fiducial = ", fiducial)
        print()
        mod = piff.GSObjectModel(fiducial, include_pixel=False)

        # Interpolator will be linear
        interp = piff.Polynomial(order=1)

        psf = piff.SimplePSF(mod, interp)

        # Draw stars on a 2d grid of "focal plane" with 0<=u,v<=1
        positions = np.linspace(0.,1.,4)
        influx = 150.
        stars = []
        rng = galsim.BaseDeviate(1234)
        for u in positions:
            # Put gradient in pixel size
            for v in positions:
                # Draw stars in focal plane positions around a unit ring
                # spatially-varying fwhm, g1, g2.
                s = make_data(fiducial, 1.0+u*0.1+0.1*v, 0.1*u, 0.1*v, 0.5*u, 0.5*v, influx,
                                         noise=0.1, pix_scale=0.5, fpu=u, fpv=v, rng=rng,
                                         include_pixel=False)
                s = mod.initialize(s)
                stars.append(s)

        # import matplotlib.pyplot as plt
        # fig, axes = plt.subplots(4, 4)
        # for star, ax in zip(stars, axes.ravel()):
        #     ax.imshow(star.data.image.array)
        # plt.show()

        # Also store away a noiseless copy of the PSF, origin of focal plane
        s0 = make_data(fiducial, 1.0, 0., 0., 0., 0., influx, pix_scale=0.5, include_pixel=False)
        s0 = mod.initialize(s0)

        # Polynomial doesn't need this, but it should work nonetheless.
        interp.initialize(stars)
        stars = psf.initialize_flux_center(stars)

        oldchisq = 0.
        # Iterate solution using interpolator
        for iteration in range(40):
            # Refit PSFs star by star:
            for i,s in enumerate(stars):
                stars[i] = mod.fit(s)
            # Run the interpolator
            interp.solve(stars)
            # Install interpolator solution into each
            # star, recalculate flux, report chisq
            chisq = 0.
            dof = 0
            for i,s in enumerate(stars):
                s = interp.interpolate(s)
                s = psf.reflux(s)
                chisq += s.fit.chisq
                dof += s.fit.dof
                stars[i] = s
                print(i,'   chisq=',s.fit.chisq, 'dof=',s.fit.dof)
            print('iteration',iteration,'chisq=',chisq, 'dof=',dof)
            if oldchisq>0 and np.abs(oldchisq-chisq) < dof/10.:
                break
            else:
                oldchisq = chisq

        print('nstars = ',len(stars))
        for i, s in enumerate(stars):
            print(i)
            print(i, s.fit.center)

        # Now use the interpolator to produce a noiseless rendering
        s1 = interp.interpolate(s0)
        s1 = psf.reflux(s1)
        print('Flux, ctr, chisq after interpolation: ',s1.fit.flux, s1.fit.center, s1.fit.chisq)
        np.testing.assert_almost_equal(s1.fit.flux/influx, 1.0, decimal=2)

        s1 = mod.draw(s1)
        print('max image abs diff = ',np.max(np.abs(s1.image.array-s0.image.array)))
        print('max image abs value = ',np.max(np.abs(s0.image.array)))
        peak = np.max(np.abs(s0.image.array))
        np.testing.assert_almost_equal(s1.image.array/peak, s0.image.array/peak, decimal=2)


@timer
def test_gradient_center():
    """Next: fit spatially-varying PSF, with spatially-varying centers to multiple images.
    """
    if __name__ == '__main__':
        fiducial_list = [fiducial_gaussian, fiducial_kolmogorov, fiducial_moffat]
    else:
        fiducial_list = [fiducial_moffat]
    for fiducial in fiducial_list:
        print()
        print("fiducial = ", fiducial)
        print()
        mod = piff.GSObjectModel(fiducial, include_pixel=False)

        # Interpolator will be linear
        interp = piff.Polynomial(order=1)

        psf = piff.SimplePSF(mod, interp)

        # Draw stars on a 2d grid of "focal plane" with 0<=u,v<=1
        positions = np.linspace(0.,1.,4)
        influx = 150.
        stars = []
        rng = galsim.BaseDeviate(1234)
        for u in positions:
            # Put gradient in pixel size
            for v in positions:
                # Draw stars in focal plane positions around a unit ring
                # spatially-varying fwhm, g1, g2.
                s = make_data(fiducial, 1.0+u*0.1+0.1*v, 0.1*u, 0.1*v, 0.5*u, 0.5*v,
                              influx, noise=0.1, pix_scale=0.5, fpu=u, fpv=v, rng=rng,
                              include_pixel=False)
                s = mod.initialize(s)
                stars.append(s)

        # import matplotlib.pyplot as plt
        # fig, axes = plt.subplots(4, 4)
        # for star, ax in zip(stars, axes.ravel()):
        #     ax.imshow(star.data.image.array)
        # plt.show()

        # Also store away a noiseless copy of the PSF, origin of focal plane
        s0 = make_data(fiducial, 1.0, 0., 0., 0., 0., influx, pix_scale=0.5, include_pixel=False)
        s0 = mod.initialize(s0)

        # Polynomial doesn't need this, but it should work nonetheless.
        interp.initialize(stars)
        stars = psf.initialize_flux_center(stars)

        oldchisq = 0.
        # Iterate solution using interpolator
        for iteration in range(40):
            # Refit PSFs star by star:
            for i,s in enumerate(stars):
                stars[i] = mod.fit(s)
            # Run the interpolator
            interp.solve(stars)
            # Install interpolator solution into each
            # star, recalculate flux, report chisq
            chisq = 0.
            dof = 0
            for i,s in enumerate(stars):
                s = interp.interpolate(s)
                s = psf.reflux(s)
                chisq += s.fit.chisq
                dof += s.fit.dof
                stars[i] = s
                ###print('   chisq=',s.fit.chisq, 'dof=',s.fit.dof)
            print('iteration',iteration,'chisq=',chisq, 'dof=',dof)
            if oldchisq>0 and np.abs(oldchisq-chisq) < dof/10.:
                break
            else:
                oldchisq = chisq

        for i, s in enumerate(stars):
            print(i, s.fit.center, s.fit.params[0:2])

        # Now use the interpolator to produce a noiseless rendering
        s1 = interp.interpolate(s0)
        s1 = psf.reflux(s1)
        print('Flux, ctr, chisq after interpolation: ',s1.fit.flux, s1.fit.center, s1.fit.chisq)
        # Less than 2 dp of accuracy here!
        np.testing.assert_almost_equal(s1.fit.flux/influx, 1.0, decimal=2)

        s1 = mod.draw(s1)
        print('max image abs diff = ',np.max(np.abs(s1.image.array-s0.image.array)))
        print('max image abs value = ',np.max(np.abs(s0.image.array)))
        peak = np.max(np.abs(s0.image.array))
        np.testing.assert_almost_equal(s1.image.array/peak, s0.image.array/peak, decimal=2)


@timer
def test_direct():
    """ Simple test for directly instantiated Gaussian, Kolmogorov, and Moffat without going through
    GSObjectModel explicitly.
    """
    # Here is the true PSF
    scale = 1.3
    g1 = 0.23
    g2 = -0.17
    du = 0.1
    dv = 0.4

    gsobjs = [galsim.Gaussian(sigma=1.0),
              galsim.Kolmogorov(half_light_radius=1.0),
              galsim.Moffat(half_light_radius=1.0, beta=3.0),
              galsim.Moffat(half_light_radius=1.0, beta=2.5, trunc=3.0)]

    models = [piff.Gaussian(fastfit=True, include_pixel=False),
              piff.Kolmogorov(fastfit=True, include_pixel=False),
              piff.Moffat(fastfit=True, beta=3.0, include_pixel=False),
              piff.Moffat(fastfit=True, beta=2.5, trunc=3.0, include_pixel=False)]

    for gsobj, model in zip(gsobjs, models):
        print()
        print("gsobj = ", gsobj)
        print()
        psf = gsobj.dilate(scale).shear(g1=g1, g2=g2).shift(du, dv)

        # Draw the PSF onto an image.  Let's go ahead and give it a non-trivial WCS.
        wcs = galsim.JacobianWCS(0.26, 0.05, -0.08, -0.29)
        image = galsim.Image(64,64, wcs=wcs)

        # This is only going to come out right if we (unphysically) don't convolve by the pixel.
        psf.drawImage(image, method='no_pixel')

        # Make a StarData instance for this image
        stardata = piff.StarData(image, image.true_center)
        star = piff.Star(stardata, None)
        star = model.initialize(star)
        psf = piff.SimplePSF(model, None)
        star, = psf.initialize_flux_center([star])

        # First try fastfit.
        print('Fast fit')
        star = model.fit(star)
        star = psf.reflux(star)
        fit = star.fit

        print('True scale = ', scale, ', model scale = ', fit.params[0])
        print('True g1 = ', g1, ', model g1 = ', fit.params[1])
        print('True g2 = ', g2, ', model g2 = ', fit.params[2])
        print('True du = ', du, ', model du = ', fit.center[0])
        print('True dv = ', dv, ', model dv = ', fit.center[1])

        # This test is fairly accurate, since we didn't add any noise and didn't convolve by
        # the pixel, so the image is very accurately a sheared GSObject.
        # These tests are more strict above.  The truncated Moffat included here but not there
        # doesn't work quite as well.
        np.testing.assert_allclose(fit.params[0], scale, rtol=1e-4)
        np.testing.assert_allclose(fit.params[1], g1, rtol=0, atol=2e-5)
        np.testing.assert_allclose(fit.params[2], g2, rtol=0, atol=2e-5)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-5)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-5)

        # Also need to test ability to serialize
        outfile = os.path.join('output', 'gsobject_direct_test.fits')
        with piff.writers.FitsWriter.open(outfile) as w:
            model.write(w, 'psf_model')
        with piff.readers.FitsReader.open(outfile) as r:
            roundtrip_model = piff.GSObjectModel.read(r, 'psf_model')
        assert model.__dict__ == roundtrip_model.__dict__

    # repeat with fastfit=False

    models = [piff.Gaussian(fastfit=False, include_pixel=False),
              piff.Kolmogorov(fastfit=False, include_pixel=False),
              piff.Moffat(fastfit=False, beta=3.0, include_pixel=False),
              piff.Moffat(fastfit=False, beta=2.5, trunc=3.0, include_pixel=False)]

    for gsobj, model in zip(gsobjs, models):
        print()
        print("gsobj = ", gsobj)
        print()
        psf = gsobj.dilate(scale).shear(g1=g1, g2=g2).shift(du, dv)

        # Draw the PSF onto an image.  Let's go ahead and give it a non-trivial WCS.
        wcs = galsim.JacobianWCS(0.26, 0.05, -0.08, -0.29)
        image = galsim.Image(64,64, wcs=wcs)

        # This is only going to come out right if we (unphysically) don't convolve by the pixel.
        psf.drawImage(image, method='no_pixel')

        # Make a StarData instance for this image
        stardata = piff.StarData(image, image.true_center)
        star = piff.Star(stardata, None)
        star = model.initialize(star)
        psf = piff.SimplePSF(model, None)
        star, = psf.initialize_flux_center([star])

        print('Slow fit')
        star = model.fit(star)
        psf = piff.SimplePSF(model, None)
        star = psf.reflux(star)
        fit = star.fit

        print('True scale = ', scale, ', model scale = ', fit.params[0])
        print('True g1 = ', g1, ', model g1 = ', fit.params[1])
        print('True g2 = ', g2, ', model g2 = ', fit.params[2])
        print('True du = ', du, ', model du = ', fit.center[0])
        print('True dv = ', dv, ', model dv = ', fit.center[1])

        # This test is fairly accurate, since we didn't add any noise and didn't convolve by
        # the pixel, so the image is very accurately a sheared GSObject.
        np.testing.assert_allclose(fit.params[0], scale, rtol=1e-5)
        np.testing.assert_allclose(fit.params[1], g1, rtol=0, atol=1e-5)
        np.testing.assert_allclose(fit.params[2], g2, rtol=0, atol=1e-5)
        np.testing.assert_allclose(fit.center[0], du, rtol=0, atol=1e-5)
        np.testing.assert_allclose(fit.center[1], dv, rtol=0, atol=1e-5)

        # Also need to test ability to serialize
        outfile = os.path.join('output', 'gsobject_direct_test.fits')
        with piff.writers.FitsWriter.open(outfile) as w:
            model.write(w, 'psf_model')
        with piff.readers.FitsReader.open(outfile) as r:
            roundtrip_model = piff.GSObjectModel.read(r, 'psf_model')
        assert model.__dict__ == roundtrip_model.__dict__

@timer
def test_var():
    """Check that the variance estimate in params_var is sane.
    """
    # Here is the true PSF
    scale = 1.3
    g1 = 0.23
    g2 = -0.17
    du = 0.1
    dv = 0.4
    flux = 500
    wcs = galsim.JacobianWCS(0.26, 0.05, -0.08, -0.29)
    noise = 0.2

    gsobjs = [galsim.Gaussian(sigma=1.0),
              galsim.Kolmogorov(half_light_radius=1.0),
              galsim.Moffat(half_light_radius=1.0, beta=3.0),
              galsim.Moffat(half_light_radius=1.0, beta=2.5, trunc=3.0)]

    # Mix of centered = True/False,
    #        fastfit = True/False,
    #        include_pixel = True/False
    models = [piff.Gaussian(fastfit=False, include_pixel=False, centered=False),
              piff.Kolmogorov(fastfit=True, include_pixel=True, centered=False),
              piff.Moffat(fastfit=False, beta=4.8, include_pixel=True, centered=True),
              piff.Moffat(fastfit=True, beta=2.5, trunc=3.0, include_pixel=False, centered=True)]

    names = ['Gaussian',
             'Kolmogorov',
             'Moffat3',
             'Moffat2.5']

    for gsobj, model, name in zip(gsobjs, models, names):
        print()
        print("gsobj = ", gsobj)
        print()
        psf = gsobj.dilate(scale).shear(g1=g1, g2=g2).shift(du, dv).withFlux(flux)
        image = psf.drawImage(nx=64, ny=64, wcs=wcs, method='no_pixel')
        weight = image.copy()
        weight.fill(1/noise**2)
        # Save this one without noise.

        image1 = image.copy()
        image1.addNoise(galsim.GaussianNoise(sigma=noise))

        # Make a StarData instance for this image
        stardata = piff.StarData(image, image.true_center, weight)
        star = piff.Star(stardata, None)
        star = model.initialize(star)
        fit = model.fit(star).fit

        file_name = 'input/test_%s_var.npz'%name
        print(file_name)

        if not os.path.isfile(file_name):
            num_runs = 1000
            all_params = []
            for i in range(num_runs):
                image1 = image.copy()
                image1.addNoise(galsim.GaussianNoise(sigma=noise))
                sd = piff.StarData(image1, image1.true_center, weight)
                s = piff.Star(sd, None)
                try:
                    s = model.initialize(s)
                    s = model.fit(s)
                except RuntimeError as e:  # Occasionally hsm fails.
                    print('Caught ',e)
                    continue
                print(s.fit.params)
                all_params.append(s.fit.params)
            var = np.var(all_params, axis=0)
            np.savez(file_name, var=var)
        var = np.load(file_name)['var']
        print('params = ',fit.params)
        print('empirical var = ',var)
        print('piff estimate = ',fit.params_var)
        print('ratio = ',fit.params_var/var)
        print('max ratio = ',np.max(fit.params_var/var))
        print('min ratio = ',np.min(fit.params_var/var))
        print('mean ratio = ',np.mean(fit.params_var/var))
        # Note: The fastfit=False estimates are better -- typically better than 10%
        #       The fastfit=True estimates are much rougher.  Especially size.  Need rtol=0.3.
        np.testing.assert_allclose(fit.params_var, var, rtol=0.3)

def test_fail():
    """Check fit failures and invalid profile parameters."""
    # Some vv noisy images that result in errors in the fit to check the error reporting.

    print('0')
    scale = 1.3
    g1 = 0.33
    g2 = -0.27
    flux = 15
    noise = 2.
    seed = 1234
    print('1')

    psf = galsim.Moffat(half_light_radius=1.0, beta=2.5, trunc=3.0)
    psf = psf.dilate(scale).shear(g1=g1, g2=g2).withFlux(flux)
    image = psf.drawImage(nx=64, ny=64, scale=0.3)
    print('2')

    weight = image.copy()
    weight.fill(1/noise**2)
    noisy_image = image.copy()
    rng = galsim.BaseDeviate(seed)
    noisy_image.addNoise(galsim.GaussianNoise(sigma=noise, rng=rng))
    print('3')

    star1 = piff.Star(piff.StarData(image, image.true_center, weight), None)
    star2 = piff.Star(piff.StarData(noisy_image, image.true_center, weight), None)
    print('4')

    # The moment fitter fails for the noisy star, both initially and with a fitted profile.
    model1 = piff.Moffat(fastfit=True, beta=2.5)
    star2 = model1.initialize(star2)
    with np.testing.assert_raises(RuntimeError) as e:
        model1.fit(star2)
    assert "Error initializing star" in str(e.exception)
    star3 = model1.initialize(star1)
    star3 = model1.fit(star3)
    star3 = piff.Star(star2.data, star3.fit)
    with np.testing.assert_raises(RuntimeError):
        model1.fit(star3)
    psf = piff.SimplePSF(model1, piff.Mean())
    star1, star2, star3 = psf.initialize_flux_center([star1, star2, star3])
    with CaptureLog() as cl:
        stars, _ = psf.initialize_params([star3], logger=cl.logger)
        with np.testing.assert_raises(RuntimeError):
            # Raises an error that all stars were flagged
            psf.single_iteration(stars, logger=cl.logger, draw_funcs=None)
    assert "Failed fitting star" in cl.output
    print('5')

    # When the core of a star is masked, HSM can fail to initialize the profile.
    # However, this star is still successfully fitted, since the wings are sufficiently
    # constraining.
    masked_star = piff.Star.makeTarget(x=100, y=100, scale=0.3, stamp_size=33, chipnum=0)
    truth = galsim.Gaussian(sigma=0.9, flux=10000).shear(g1=0.12, g2=-0.08)
    truth.drawImage(image=masked_star.image, center=masked_star.image_pos)
    x, y = np.meshgrid(np.arange(-16, 17), np.arange(-16, 17))
    masked_star.weight.array[x**2 + y**2 <= 8**2] = 0
    assert masked_star.hsm[-1] != 0
    psf = piff.SimplePSF(piff.Gaussian(), piff.Mean())
    psf.set_context({0: masked_star.image.wcs})
    psf.fit([masked_star])
    assert not psf.stars[0].is_flagged
    np.testing.assert_allclose(psf.stars[0].fit.params, [0.9, 0.12, -0.08], atol=1.e-5)
    np.testing.assert_allclose(psf.stars[0].fit.flux, 10000, rtol=1.e-5)

    # A noisy reference can have no adaptive-moment solution, so initialization rejects it.
    model2 = piff.GSObjectModel(galsim.InterpolatedImage(noisy_image), fastfit=True)
    with np.testing.assert_raises(RuntimeError) as e:
        model2.initialize(star1)
    assert str(e.exception) == "Error computing the size of the reference object"
    psf = piff.SimplePSF(model2, piff.Mean())
    with CaptureLog() as cl:
        stars, nremoved = psf.initialize_params([star1], logger=cl.logger)
    assert "Failed initializing star" in cl.output
    assert stars[0].is_flagged
    assert nremoved == 1
    print('6')

    # The easiest way to make least_squares_fit fail is to give it extra scipy_kwargs
    # that don't let it finish converging.
    model3 = piff.Moffat(fastfit=False, beta=2.5, scipy_kwargs={'max_nfev': 1})
    star3 = model3.initialize(star1)
    with np.testing.assert_raises(RuntimeError) as e:
        model3.fit(star3)
    assert str(e.exception) == "Error finding the full nonlinear solution"

    # Valid data can have an unmeasurable rendered reference: a delta initialization
    # sampled at an integer pixel position has only one nonzero pixel.
    reference_star = piff.Star.makeTarget(x=10, y=10, scale=0.3, stamp_size=33)
    galsim.Gaussian(sigma=1., flux=15.).drawImage(reference_star.image,
                                               center=reference_star.image_pos,
                                               method='no_pixel')
    reference_model = piff.Gaussian(fastfit=True, init='delta', include_pixel=False)
    reference_star = reference_model.initialize(reference_star)
    with np.testing.assert_raises(RuntimeError) as e:
        reference_model.fit(reference_star)
    assert str(e.exception) == "Error calculating model moments for this star."
    print('7')

    # Non-positive scale values are invalid optimizer probes and should be rejected before
    # trying to draw them with GalSim.
    model = piff.Gaussian()
    star = model.initialize(star1)
    params = model._get_params(star)
    params[3] = -0.1
    resid = model._resid(params, star, draw_func=None)
    np.testing.assert_array_equal(resid, np.full(resid.shape, np.inf))
    print('7b')

    # Reject invalid profiles at render time, including parameters that could result from
    # extrapolating the fitted PSF or extreme trial values during fitting.
    for params in [(-0.1, 0, 0), (0, 0, 0), (np.nan, 0, 0),
                   (0, 1.2, 0), (0, 0, -3), (0, 0.6, -0.8)]:
        with np.testing.assert_raises(ValueError):
            model.getProfile(params)

    # reflux is harder to make fail.  Rather than try something even more contrived,
    # just mock np.linalg.solve to simulate the case that AtA ends up singular.
    with mock.patch('numpy.linalg.solve', side_effect=np.linalg.LinAlgError) as raising_solve:
        with CaptureLog(3) as cl:
            stars, nremoved = psf.reflux_stars([star1], logger=cl.logger)
    assert "Failed trying to reflux star" in cl.output
    assert nremoved == 1
    assert stars[0].is_flagged
    print('8')

    # If we repeat reflux with those objects, don't count the same object as failing again.
    # cf. PR #178 where this used to be done wrongly.
    with mock.patch('numpy.linalg.solve', side_effect=np.linalg.LinAlgError) as raising_solve:
        with CaptureLog(3) as cl:
            stars, nremoved = psf.reflux_stars(stars, logger=cl.logger)
    assert "Failed trying to reflux star" not in cl.output
    assert nremoved == 0
    assert stars[0].is_flagged  # Still flagged from before.

    # There is a check for GalSim errors.  The easiest way to make that hit is to
    # use a gsobj with very low maximum_fft_size.
    gsp = galsim.GSParams(maximum_fft_size=2048)
    model4 = piff.GSObjectModel(galsim.Moffat(beta=1.5, gsparams=gsp, half_light_radius=1))
    star2 = model4.initialize(star2, default_init='delta')
    # This one doesn't fail.  But it does hit the except GalSimError line in the fit function
    # (so long as we make it raise the GalSimFFTSizeError).
    galsim.errors.raise_fft_size_error = True
    star3 = model4.fit(star2)
    assert star3.fit.chisq < 1.2 * star3.fit.dof
    print(star3.fit.chisq, star3.fit.dof)
    star3 = model4.initialize(star1)
    # This one also hits the one when calculating chisq, so chisq is set to 1.e300.
    star3 = model4.fit(star3)
    print(star3.fit.chisq, star3.fit.dof)
    assert star3.fit.chisq == 1.e300
    galsim.errors.raise_fft_size_error = False
    print('9')


@timer
def test_wmom_fastfit():
    """Test trying to use fastfit=True with wmom shape method.
    """
    pytest.importorskip('ngmix')
    piff.set_shape_method('wmom', weight_fwhm=0.6)
    try:
        star = make_gaussian_data(0.3, 0.015, -0.012, 1000, du=0.2,
                                  g1=0.12, g2=-0.08, draw_method='no_pixel')

        # We cannot use the wmom shapes with fastfit, because the measured moments don't scale
        # properly when changing the size/shape of the profile.
        # So whenever the user has wmom shapes enabled, the GSObjectModel class automatically
        # sets fastfit=False, emitting a warning if the user had it set to True.
        # First check this when fastfit is set in the constructor.
        with CaptureLog() as cl:
            model = piff.Gaussian(fastfit=True, include_pixel=False, logger=cl.logger)
        assert 'fastfit is not supported' in cl.output
        assert not model._fastfit
        assert not model.kwargs['fastfit']
        star, = piff.SimplePSF(model, None).initialize_flux_center([star])
        initialized = model.initialize(star)
        fitted_stars = [model.fit(initialized)]

        # The user can also set fastfit during at the fit call, so check there too.
        with CaptureLog() as cl:
            fitted_stars.append(model.fit(initialized, fastfit=True, logger=cl.logger))
        assert 'fastfit is not supported' in cl.output

        # Switching to wmom after construction catches a model that still has fastfit enabled.
        piff.set_shape_method('hsm')
        model = piff.Gaussian(fastfit=True, include_pixel=False)
        piff.set_shape_method('wmom', weight_fwhm=0.6)
        with CaptureLog() as cl:
            fitted_stars.append(model.fit(model.initialize(star), logger=cl.logger))
        assert 'fastfit is not supported' in cl.output

        # Every fallback recovers intrinsic Gaussian truth, rather than its windowed moments.
        for fitted in fitted_stars:
            np.testing.assert_allclose(fitted.fit.params, [0.3, 0.12, -0.08],
                                       rtol=1.e-4, atol=1.e-5)
            np.testing.assert_allclose(fitted.fit.flux, 1000, rtol=1.e-4)
            np.testing.assert_allclose(fitted.fit.center, [0.015, -0.012], atol=1.e-5)
    finally:
        # Subsequent GSObjectModel tests must retain their normal HSM fitting behavior.
        piff.set_shape_method('hsm')


if __name__ == '__main__':
    with galsim.utilities.single_threaded():
        test_simple()
        test_center()
        test_uncentered()
        test_interp()
        test_missing()
        test_gradient()
        test_gradient_center()
        test_direct()
        test_var()
        test_fail()
        test_wmom_fastfit()
