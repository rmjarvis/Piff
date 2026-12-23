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
import numpy as np
import piff
import os
import sys
import subprocess
import yaml
import fitsio
import copy
import pytest
import warnings
from unittest import mock

from piff_test_helper import get_script_name, timer, CaptureLog


@timer
def test_Gaussian():
    """This is about the simplest possible model I could think of.  It just uses the
    HSM adaptive moments routine to measure the moments, and then it models the
    PSF as a Gaussian.
    """

    # Here is the true PSF
    sigma = 1.3
    g1 = 0.23
    g2 = -0.17
    psf = galsim.Gaussian(sigma=sigma).shear(g1=g1, g2=g2)

    # Draw the PSF onto an image.  Let's go ahead and give it a non-trivial WCS.
    wcs = galsim.JacobianWCS(0.26, 0.05, -0.08, -0.29)
    image = galsim.Image(64,64, wcs=wcs)
    # This is only going to come out right if we (unphysically) don't convolve by the pixel.
    psf.drawImage(image, method='no_pixel')

    # Make a StarData instance for this image
    stardata = piff.StarData(image, image.true_center)
    star = piff.Star(stardata, None)

    # Fit the model from the image
    model = piff.Gaussian(include_pixel=False)
    star = model.initialize(star)
    fit = model.fit(star).fit

    print('True sigma = ',sigma,', model sigma = ',fit.params[0])
    print('True g1 = ',g1,', model g1 = ',fit.params[1])
    print('True g2 = ',g2,', model g2 = ',fit.params[2])

    # This test is pretty accurate, since we didn't add any noise and didn't convolve by
    # the pixel, so the image is very accurately a sheared Gaussian.
    true_params = [ sigma, g1, g2 ]
    np.testing.assert_almost_equal(fit.params[0], sigma, decimal=7)
    np.testing.assert_almost_equal(fit.params[1], g1, decimal=7)
    np.testing.assert_almost_equal(fit.params[2], g2, decimal=7)
    np.testing.assert_almost_equal(fit.params, true_params, decimal=7)

    # Now test running it via the config parser
    config = {
        'model' : {
            'type' : 'Gaussian',
            'include_pixel': False
        }
    }
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = piff.config.setup_logger(log_file='output/test_Gaussian.log')
    model = piff.Model.process(config['model'], logger=logger)
    fit = model.fit(star).fit

    # Same tests.
    np.testing.assert_almost_equal(fit.params[0], sigma, decimal=7)
    np.testing.assert_almost_equal(fit.params[1], g1, decimal=7)
    np.testing.assert_almost_equal(fit.params[2], g2, decimal=7)
    np.testing.assert_almost_equal(fit.params, true_params, decimal=7)


@timer
def test_Mean():
    """For the interpolation, the simplest possible model is just a mean value, which barely
    even qualifies as doing any kind of interpolating.  But it tests the basic glue software.
    """
    # Make a list of parameter vectors to "interpolate"
    np_rng = np.random.RandomState(1234)
    nstars = 100
    vectors = [ np_rng.random_sample(10) for i in range(nstars) ]
    mean = np.mean(vectors, axis=0)
    print('mean = ',mean)

    # Make some dummy StarData objects to use.  The only thing we really need is the properties,
    # although for the Mean interpolator, even this is ignored.
    target_data = [
            piff.Star.makeTarget(x=np_rng.random_sample()*2048, y=np_rng.random_sample()*2048).data
            for i in range(nstars) ]
    fit = [ piff.StarFit(v) for v in vectors ]
    stars = [ piff.Star(d, f) for d,f in zip(target_data,fit) ]

    # Use the piff.Mean interpolator
    interp = piff.Mean()
    interp.solve(stars)

    print('True mean = ',mean)
    print('Interp mean = ',interp.mean)

    # This should be exactly equal, since we did the same calculation.  But use almost_equal
    # anyway, just in case we decide to do something slightly different, but equivalent.
    np.testing.assert_almost_equal(mean, interp.mean)

    # Now test running it via the config parser
    config = {
        'interp' : {
            'type' : 'Mean'
        }
    }
    logger = piff.config.setup_logger()
    interp = piff.Interp.process(config['interp'], logger=logger)
    interp.solve(stars)
    np.testing.assert_almost_equal(mean, interp.mean)


@timer
def test_single_image():
    """Test the simple case of one image and one catalog.
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = piff.config.setup_logger(log_file='output/test_single_image.log')

    # Make the image
    image = galsim.Image(2048, 2048, scale=0.26)

    # Where to put the stars.  Include some flagged and not used locations.
    x_list = [ 123.12, 345.98, 567.25, 1094.94, 924.15, 1532.74, 1743.11, 888.39, 1033.29, 1409.31 ]
    y_list = [ 345.43, 567.45, 1094.32, 924.29, 1532.92, 1743.83, 888.83, 1033.19, 1409.20, 123.11 ]
    flag_list = [ 1, 1, 13, 1, 1, 4, 1, 1, 0, 1 ]

    # Draw a Gaussian PSF at each location on the image.
    sigma = 1.3
    g1 = 0.23
    g2 = -0.17
    psf = galsim.Gaussian(sigma=sigma).shear(g1=g1, g2=g2)
    for x,y,flag in zip(x_list, y_list, flag_list):
        bounds = galsim.BoundsI(int(x-31), int(x+32), int(y-31), int(y+32))
        offset = galsim.PositionD( x-int(x)-0.5 , y-int(y)-0.5 )
        psf.drawImage(image=image[bounds], method='no_pixel', offset=offset)
        # corrupt the ones that are marked as flagged
        if flag & 4:
            print('corrupting star at ',x,y)
            ar = image[bounds].array
            im_max = np.max(ar) * 0.2
            ar[ar > im_max] = im_max
    image.addNoise(galsim.GaussianNoise(rng=galsim.BaseDeviate(1234), sigma=1e-6))

    # Write out the image to a file
    image_file = os.path.join('output','simple_image.fits')
    image.write(image_file)

    # Write out the catalog to a file
    dtype = [ ('x','f8'), ('y','f8'), ('flag','i2') ]
    data = np.empty(len(x_list), dtype=dtype)
    data['x'] = x_list
    data['y'] = y_list
    data['flag'] = flag_list
    cat_file = os.path.join('output','simple_cat.fits')
    fitsio.write(cat_file, data, clobber=True)

    # Use InputFiles to read these back in
    config = { 'image_file_name' : image_file,
               'cat_file_name': cat_file }
    input = piff.InputFiles(config, logger=logger)

    # Check image
    assert input.nimages == 1
    raw_data = input.getRawImageData(0)
    assert input.image_file_name == [ image_file ]
    assert input.cat_file_name == [ cat_file ]
    image1 = raw_data.image
    image_pos = raw_data.image_pos
    np.testing.assert_equal(image1.array, image.array)

    # Check catalog
    np.testing.assert_equal([pos.x for pos in image_pos], x_list)
    np.testing.assert_equal([pos.y for pos in image_pos], y_list)

    # Repeat, using flag columns this time.
    config = { 'image_file_name' : image_file,
               'cat_file_name': cat_file,
               'flag_col': 'flag',
               'use_flag': '1',
               'skip_flag': '4',
               'stamp_size': 48 }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image_pos = input.getRawImageData(0).image_pos
    assert len(image_pos) == 7

    # Make star data
    orig_stars = input.makeStars()
    assert len(orig_stars) == 7
    assert orig_stars[0].image.array.shape == (48,48)

    # Process the star data
    # can only compare to truth if include_pixel=False
    model = piff.Gaussian(fastfit=True, include_pixel=False)
    interp = piff.Mean()
    fitted_stars = [ model.fit(model.initialize(star)) for star in orig_stars ]
    interp.solve(fitted_stars)
    print('mean = ',interp.mean)

    # Check that the interpolation is what it should be
    # Any position would work here.
    chipnum = 0
    x = 1024
    y = 123
    orig_wcs = input.getWCS()[chipnum]
    orig_pointing = input.getPointing()
    image_pos = galsim.PositionD(x,y)
    world_pos = piff.StarData.calculateFieldPos(image_pos, orig_wcs, orig_pointing)
    u,v = world_pos.x, world_pos.y
    stamp_size = config['stamp_size']

    target = piff.Star.makeTarget(x=x, y=y, u=u, v=v, wcs=orig_wcs, stamp_size=stamp_size,
                                  pointing=orig_pointing)
    true_params = [ sigma, g1, g2 ]
    test_star = interp.interpolate(target)
    np.testing.assert_almost_equal(test_star.fit.params, true_params, decimal=4)

    # Check default values of options
    psf = piff.SimplePSF(model, interp)
    assert psf.chisq_thresh == 0.1
    assert psf.min_iter == 2
    assert psf.max_iter == 30
    assert psf.outliers == None
    assert psf.interp_property_names == ('u','v')

    # Now test running it via the config parser
    psf_file = os.path.join('output','simple_psf.fits')
    config = {
        'input' : {
            'image_file_name' : image_file,
            'cat_file_name' : cat_file,
            'flag_col' : 'flag',
            'use_flag' : 1,
            'skip_flag' : 4,
            'stamp_size' : stamp_size
        },
        'psf' : {
            'model' : { 'type' : 'Gaussian',
                        'fastfit': True,
                        'include_pixel': False},
            'interp' : { 'type' : 'Mean' },
            'min_iter' : 3,
            'max_iter' : 10,
            'chisq_thresh' : 0.2,
        },
        'output' : { 'file_name' : psf_file },
    }
    orig_stars, wcs, pointing, _ = piff.Input.process(config['input'], logger=logger)

    # Use a SimplePSF to process the stars data this time.
    interp = piff.Mean()
    psf = piff.SimplePSF(model, interp, min_iter=3, max_iter=10, chisq_thresh=0.2)
    assert psf.chisq_thresh == 0.2
    assert psf.min_iter == 3
    assert psf.max_iter == 10

    # Error if input has no stars
    with np.testing.assert_raises(RuntimeError):
        psf.fit([], wcs, pointing, logger=logger)

    # Do the fit
    psf.fit(orig_stars, wcs, pointing, logger=logger)
    test_star = psf.interp.interpolate(target)
    np.testing.assert_almost_equal(test_star.fit.params, true_params, decimal=4)

    # test that drawStar and drawStarList work
    test_star = psf.drawStar(target)
    test_star_list = psf.drawStarList([target])[0]
    np.testing.assert_equal(test_star.fit.params, test_star_list.fit.params)
    np.testing.assert_equal(test_star.image.array, test_star_list.image.array)

    # test deprecated copy_image=False option for drawStar
    with pytest.warns(DeprecationWarning):
        test_star2 = psf.drawStar(target, copy_image=False)
    assert test_star.image == test_star2.image
    with pytest.warns(DeprecationWarning):
        test_star3 = psf.drawStarList([target], copy_image=False)[0]
    assert test_star.image == test_star3.image

    # test copy_image property of psf.model.draw
    target_star_copy = psf.interp.interpolate(piff.Star(target.data.copy(), target.fit))

    test_star_copy = psf.model.draw(target_star_copy, copy_image=True)
    test_star_nocopy = psf.model.draw(target_star_copy, copy_image=False)
    # if we modify target_star_copy, then test_star_nocopy should be modified,
    # but not test_star_copy
    target_star_copy.image.array[0,0] = 23456
    assert test_star_nocopy.image.array[0,0] == target_star_copy.image.array[0,0]
    assert test_star_copy.image.array[0,0] != target_star_copy.image.array[0,0]
    # however the other pixels SHOULD still be all the same value
    assert test_star_nocopy.image.array[1,1] == target_star_copy.image.array[1,1]
    assert test_star_copy.image.array[1,1] == target_star_copy.image.array[1,1]

    # test that draw works
    test_image = psf.draw(x=target['x'], y=target['y'], stamp_size=config['input']['stamp_size'],
                          flux=target.fit.flux, offset=target.fit.center)
    # this image should be the same values as test_star
    assert test_image == test_star.image
    # test that draw does not copy the image
    image_ref = psf.draw(x=target['x'], y=target['y'], stamp_size=config['input']['stamp_size'],
                         flux=target.fit.flux, offset=target.fit.center, image=test_image)
    image_ref.array[0,0] = 123456789
    assert test_image.array[0,0] == image_ref.array[0,0]
    assert test_star.image.array[0,0] != test_image.array[0,0]
    assert test_star.image.array[1,1] == test_image.array[1,1]

    # Round trip to a file
    psf.write(psf_file, logger)
    psf2 = piff.read(psf_file, logger)
    assert psf2.piff_version == piff.__version__
    assert type(psf2.model) is piff.Gaussian
    assert type(psf2.interp) is piff.Mean
    assert psf2.chisq == psf.chisq
    assert psf2.last_delta_chisq == psf.last_delta_chisq
    assert psf2.chisq_thresh == psf.chisq_thresh
    assert psf2.min_iter == psf.min_iter
    assert psf2.max_iter == psf.max_iter
    assert psf2.dof == psf.dof
    assert psf2.nremoved == psf.nremoved
    test_star = psf2.interp.interpolate(target)
    np.testing.assert_almost_equal(test_star.fit.params, true_params, decimal=4)

    # The piff version is stored in the header of the first extension
    header = fitsio.read_header(psf_file)
    assert header['PIFF_VERSION'] == piff.__version__

    # Also in ext=1, which is the first one with any real data.
    header = fitsio.read_header(psf_file, ext=1)
    assert header['PIFF_VERSION'] == piff.__version__

    # Also called ext='psf'
    header = fitsio.read_header(psf_file, ext='psf')
    assert header['PIFF_VERSION'] == piff.__version__

    # Do the whole thing with the config parser
    os.remove(psf_file)

    piff.piffify(config, logger)
    psf3 = piff.read(psf_file)
    assert type(psf3.model) is piff.Gaussian
    assert type(psf3.interp) is piff.Mean
    assert psf3.chisq == psf.chisq
    assert psf3.last_delta_chisq == psf.last_delta_chisq
    assert psf3.chisq_thresh == psf.chisq_thresh
    assert psf3.min_iter == psf.min_iter
    assert psf3.max_iter == psf.max_iter
    assert psf3.dof == psf.dof
    assert psf3.nremoved == psf.nremoved
    test_star = psf3.interp.interpolate(target)
    np.testing.assert_almost_equal(test_star.fit.params, true_params, decimal=4)

    # Test using the piffify executable
    os.remove(psf_file)
    # This would be simpler as a direct assignment, but this once, test the way you would set
    # this from the command line, which would call parse_variables.
    piff.config.parse_variables(config, ['verbose=0'], logger=logger)
    #config['verbose'] = 0
    config = galsim.config.CleanConfig(config)
    with open('simple.yaml','w') as f:
        f.write(yaml.dump(config, default_flow_style=False))
    config2 = piff.config.read_config('simple.yaml')
    assert config == config2
    piffify_exe = get_script_name('piffify')
    p = subprocess.Popen( [piffify_exe, 'simple.yaml'] )
    p.communicate()
    psf4 = piff.read(psf_file)
    assert type(psf4.model) is piff.Gaussian
    assert type(psf4.interp) is piff.Mean
    assert psf4.chisq == psf.chisq
    assert psf4.last_delta_chisq == psf.last_delta_chisq
    assert psf4.chisq_thresh == psf.chisq_thresh
    assert psf4.min_iter == psf.min_iter
    assert psf4.max_iter == psf.max_iter
    assert psf4.dof == psf.dof
    assert psf4.nremoved == psf.nremoved
    test_star = psf4.interp.interpolate(target)
    np.testing.assert_almost_equal(test_star.fit.params, true_params, decimal=4)

    # With very low max_iter, we hit the warning about non-convergence
    config['psf']['max_iter'] = 1
    with CaptureLog(level=1) as cl:
        piff.piffify(config, cl.logger)
    assert 'PSF fit did not converge' in cl.output

@timer
def test_trust_pos():
    """Test the option to trust input positions
    """

    # Make the image
    image = galsim.Image(2048, 2048, scale=0.26)

    # Where to put the stars.  Include some flagged and not used locations.
    rng = np.random.default_rng(1234)
    nstars = 20
    x_list = rng.uniform(100,1950, nstars)
    y_list = rng.uniform(100,1950, nstars)
    print('x = ',x_list)
    print('y = ',y_list)

    # Draw a Gaussian PSF at each location on the image.
    sigma = 2.3
    g1 = 0.23
    g2 = -0.17
    psf = galsim.Gaussian(sigma=sigma).shear(g1=g1, g2=g2)
    for x,y in zip(x_list, y_list):
        #bounds = galsim.BoundsI(int(x-31), int(x+32), int(y-31), int(y+32))
        psf.drawImage(image=image, center=(x,y), add_to_image=True)

    # This adds a lot more noise than the above test_simple test did.
    # The effect of that is that the positions will tend to move around, which will bias the fit.
    image.addNoise(galsim.GaussianNoise(rng=galsim.BaseDeviate(1234), sigma=1e-3))

    # Write out the image to a file
    image_file = os.path.join('output','trust_pos_image.fits')
    image.write(image_file)

    # Write out the catalog to a file
    dtype = [ ('x','f8'), ('y','f8') ]
    data = np.empty(len(x_list), dtype=dtype)
    data['x'] = x_list
    data['y'] = y_list
    cat_file = os.path.join('output','trust_pos_cat.fits')
    fitsio.write(cat_file, data, clobber=True)

    stamp_size = 64
    config = {
        'input' : {
            'image_file_name' : image_file,
            'cat_file_name' : cat_file,
            'stamp_size' : stamp_size
        },
        'psf' : {
            'model' : { 'type' : 'Gaussian',
                        'fastfit': True,
                        'include_pixel': False},
            'interp' : { 'type' : 'Mean' },
        },
    }
    psf1 = piff.process(config)

    true_params = (2.3, 0.23, -0.17)
    for i, star in enumerate(psf1.stars):
        #print(i, star.fit.params, star.fit.flux, star.fit.center)
        pos = star.data.image_pos
        center = star.fit.center
        assert pos.x == x_list[i]
        assert pos.y == y_list[i]
        assert star.fit.center[0] != 0
        assert star.fit.center[1] != 0
        assert not star.is_flagged
        np.testing.assert_allclose(star.fit.params, true_params, atol=0.02)
        # With Mean interp, all the params are actually identical.
        np.testing.assert_equal(star.fit.params, psf1.stars[0].fit.params)
    error1 = np.abs(psf1.stars[0].fit.params - true_params)
    print('error when letting positions be fit = ',error1)

    # Repeat with trust_pos=True.
    config['input']['trust_pos'] = 'true'
    psf2 = piff.process(config)

    for i, star in enumerate(psf2.stars):
        #print(i, star.data.properties, star.fit.params, star.fit.flux, star.fit.center)
        pos = star.data.image_pos
        center = star.fit.center
        assert pos.x == x_list[i]
        assert pos.y == y_list[i]
        assert star.fit.center[0] == 0
        assert star.fit.center[1] == 0
        assert not star.is_flagged
        np.testing.assert_allclose(star.fit.params, true_params, atol=0.02)
        # With Mean interp, all the params are actually identical.
        np.testing.assert_equal(star.fit.params, psf2.stars[0].fit.params)
    error2 = np.abs(psf2.stars[0].fit.params - true_params)
    print('error when trusting input positions = ',error2)

    # It's not a huge effect here, but the errors are less when you know the positions are right.
    assert all(error2 < error1)

    # A symmetric size mismatch leaves the center correct but produces nonzero residuals.
    # Both reflux paths should give the same inverse-variance least-squares flux.
    psf = piff.SimplePSF(piff.Gaussian(), piff.Mean())
    star = piff.Star.makeTarget(x=25, y=25, scale=0.2, stamp_size=49).withFlux(1000.)
    star = piff.Star(star.data, star.fit.newParams(np.array([1., 0., 0.])))
    truth = psf.drawStar(star)
    observed = piff.Star(truth.data, truth.fit.newParams(np.array([1.05, 0., 0.])))

    # Independently solve the scalar least-squares problem at the known center.
    template = psf.drawStar(observed.withFlux(1.)).image.array
    weight = observed.weight.array
    expected_flux = np.sum(weight * template * truth.image.array) / np.sum(weight * template**2)
    expected_chisq = np.sum(weight * (truth.image.array - expected_flux * template)**2)
    for trust_pos in [True, False]:
        # Enabling centroid fitting must not undo an already optimal flux at this center.
        observed.data.properties['trust_pos'] = trust_pos
        result = psf.reflux(observed.withFlux(900.))
        np.testing.assert_allclose(result.fit.flux, expected_flux, rtol=0, atol=1.e-6)
        np.testing.assert_allclose(result.fit.center, (0., 0.), rtol=0, atol=1.e-6)
        np.testing.assert_allclose(result.fit.chisq, expected_chisq, rtol=1.e-8)


@timer
def test_invalid_config():
    # Test a few invalid uses of the config parsing.
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = piff.config.setup_logger(log_file='output/test_invalid_config.log')
    image_file = os.path.join('output','simple_image.fits')
    cat_file = os.path.join('output','simple_cat.fits')
    psf_file = os.path.join('output','simple_psf.fits')
    config = {
        'input' : {
            'image_file_name' : image_file,
            'cat_file_name' : cat_file,
            'flag_col' : 'flag',
            'use_flag' : 1,
            'skip_flag' : 4,
        },
        'psf' : {
            'model' : { 'type' : 'Gaussian',
                        'fastfit': True,
                        'include_pixel': False},
            'interp' : { 'type' : 'Mean' },
            'max_iter' : 10,
            'chisq_thresh' : 0.2,
        },
        'output' : { 'file_name' : psf_file },
    }
    # Invalid variable specification
    with np.testing.assert_raises(ValueError):
        piff.parse_variables(config, ['verbose:0'], logger=logger)
    # process needs both input and psf
    with np.testing.assert_raises(ValueError):
        piff.process(config={'input':config['input']}, logger=logger)
    with np.testing.assert_raises(ValueError):
        piff.process(config={'psf':config['psf']}, logger=logger)
    # piffify also needs output
    with np.testing.assert_raises(ValueError):
        piff.piffify(config={'input':config['input']}, logger=logger)
    with np.testing.assert_raises(ValueError):
        piff.piffify(config={'psf':config['psf']}, logger=logger)
    with np.testing.assert_raises(ValueError):
        piff.piffify(config={'input':config['input'], 'psf':config['psf']}, logger=logger)
    # plotify doesn't need psf, but needs a 'file_name' in output
    with np.testing.assert_raises(ValueError):
        piff.plotify(config={'input':config['input']}, logger=logger)
    with np.testing.assert_raises(ValueError):
        piff.plotify(config={'input':config['input'], 'output':{}}, logger=logger)

    # Error if missing either model or interp
    config2 = copy.deepcopy(config)
    del config2['psf']['model']
    with np.testing.assert_raises(ValueError):
        piff.piffify(config2, logger)
    config2['psf']['model'] = config['psf']['model']
    del config2['psf']['interp']
    with np.testing.assert_raises(ValueError):
        piff.piffify(config2, logger)


@timer
def test_reserve():
    """Test the reserve_frac option.
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = piff.config.setup_logger(log_file='output/test_single_reserve.log')

    # Make the image
    image = galsim.Image(2048, 2048, scale=0.26)

    # Where to put the stars.
    x_list = [ 123.12, 345.98, 567.25, 1094.94, 924.15, 1532.74, 1743.11, 888.39, 1033.29, 1409.31 ]
    y_list = [ 345.43, 567.45, 1094.32, 924.29, 1532.92, 1743.83, 888.83, 1033.19, 1409.20, 123.11 ]

    # Draw a Gaussian PSF at each location on the image.
    sigma = 1.3
    g1 = 0.23
    g2 = -0.17
    true_params = [ sigma, g1, g2 ]
    psf = galsim.Gaussian(sigma=sigma).shear(g1=g1, g2=g2)
    for x,y in zip(x_list, y_list):
        bounds = galsim.BoundsI(int(x-31), int(x+32), int(y-31), int(y+32))
        psf.drawImage(image[bounds], center=galsim.PositionD(x,y), method='no_pixel')
    image.addNoise(galsim.GaussianNoise(rng=galsim.BaseDeviate(1234), sigma=1e-6))

    # Write out the image to a file
    image_file = os.path.join('output','test_simple_reserve_image.fits')
    image.write(image_file)

    # Write out the catalog to a file
    dtype = [ ('x','f8'), ('y','f8') ]
    data = np.empty(len(x_list), dtype=dtype)
    data['x'] = x_list
    data['y'] = y_list
    cat_file = os.path.join('output','test_simple_reserve_cat.fits')
    fitsio.write(cat_file, data, clobber=True)

    psf_file = os.path.join('output','test_simple_reserve_psf.fits')
    config = {
        'input' : {
            'image_file_name' : image_file,
            'cat_file_name' : cat_file,
            'stamp_size' : 32,
        },
        'select' : {
            'reserve_frac' : 0.2,
        },
        'psf' : {
            'model' : { 'type' : 'Gaussian',
                        'fastfit': True,
                        'include_pixel': False},
            'interp' : { 'type' : 'Mean' },
        },
        'output' : { 'file_name' : psf_file },
    }

    piff.piffify(config, logger)
    psf = piff.read(psf_file)
    assert type(psf.model) is piff.Gaussian
    assert type(psf.interp) is piff.Mean
    print('chisq = ',psf.chisq)
    print('dof = ',psf.dof)
    nreserve = len([s for s in psf.stars if s.is_reserve])
    ntot = len(psf.stars)
    print('reserve = %s/%s'%(nreserve,ntot))
    assert nreserve == 2
    assert ntot == 10
    print('dof =? ',(32*32 - 3) * (ntot-nreserve))
    assert psf.dof == (32*32 - 3) * (ntot-nreserve)
    for star in psf.stars:
        # Fits should be good for both reserve and non-reserve stars
        np.testing.assert_almost_equal(star.fit.params, true_params, decimal=4)

    # Check the old API of putting reserve_frac in input
    config['input']['reserve_frac'] = 0.2
    del config['select']
    with CaptureLog() as cl:
        piff.piffify(config, cl.logger)
    assert "WARNING: Items ['reserve_frac'] should now be in the 'select' field" in cl.output
    psf = piff.read(psf_file)
    assert type(psf.model) is piff.Gaussian
    assert type(psf.interp) is piff.Mean
    nreserve = len([s for s in psf.stars if s.is_reserve])
    ntot = len(psf.stars)
    assert nreserve == 2
    assert ntot == 10


@timer
def test_model():
    """Test Model base class
    """
    # type is required
    config = { 'include_pixel': False }
    with np.testing.assert_raises(ValueError):
        model = piff.Model.process(config)
    # and it must be a valid name
    config['type'] = 'invalid'
    with np.testing.assert_raises(ValueError):
        model = piff.Model.process(config)

    # Can't do much with a base Model class
    model = piff.Model()
    np.testing.assert_raises(NotImplementedError, model.initialize, None)
    np.testing.assert_raises(NotImplementedError, model.fit, None)
    np.testing.assert_raises(NotImplementedError, model.getProfile, None)

    # Models without a physical constraint retain the original proposal unchanged.
    proposal = np.array([1., 2., 3.])
    assert model.constrain_params(proposal) is proposal

    # Invalid to read a type that isn't a piff.Model type.
    # Mock this by pretending that Gaussian is the only subclass of Model.
    filename = os.path.join('input','D00240560_r_c01_r2362p01_piff.fits')
    with mock.patch('piff.Model.valid_model_types', {'Gaussian': piff.Gaussian}):
        with piff.readers.FitsReader.open(filename) as r:
            np.testing.assert_raises(ValueError, piff.Model.read, r, 'psf_model')

    # But normally this file can be read...
    with piff.readers.FitsReader.open(filename) as r:
        model = piff.Model.read(r, 'psf_model')
        print(model)

    # We don't have any abstract model base classes (as we do for interp for instance),
    # But check that it works correctly in cases someone does this.
    class NoModel1(piff.Model):
        pass
    assert NoModel1 not in piff.Model.valid_model_types.values()
    class NoModel2(piff.Model):
        _type_name = None
    assert NoModel2 not in piff.Model.valid_model_types.values()
    class ValidModel1(piff.Model):
        _type_name = 'valid'
    assert ValidModel1 in piff.Model.valid_model_types.values()
    assert ValidModel1 == piff.Model.valid_model_types['valid']
    with np.testing.assert_raises(ValueError):
        class ValidModel2(piff.Model):
            _type_name = 'valid'
    with np.testing.assert_raises(ValueError):
        class ValidModel3(ValidModel1):
            pass

    # Concrete model classes should parse real-valued config fields through GalSim.
    base = {
        'grid_size': 25,
        'use_flux': True,
        'interp_name': 'Lanczos(5)',
    }
    config = {
        'type': 'PixelGrid',
        'scale': '$0.1 + 0.2',
        'size': '@grid_size',
        'interp': '@interp_name',
        'centered': '$1 == 0',
        'fit_flux': '@use_flux',
    }
    model = piff.Model.process(config, base)
    assert isinstance(model, piff.PixelGrid)
    np.testing.assert_allclose(model.scale, 0.3)
    assert model.size == 25
    assert model._fit_flux is True
    assert model._centered is False
    assert isinstance(model.interp, galsim.Lanczos)
    assert 'Lanczos(5,' in model.kwargs['interp']


@timer
def test_interp():
    """Test Interp base class
    """
    # type is required
    config = { 'order' : 0, }
    with np.testing.assert_raises(ValueError):
        interp = piff.Interp.process(config)
    # and it must be a valid name
    config['type'] = 'invalid'
    with np.testing.assert_raises(ValueError):
        interp = piff.Interp.process(config)

    # Can't do much with a base Interp class
    interp = piff.Interp()
    np.testing.assert_raises(NotImplementedError, interp.solve, None)
    np.testing.assert_raises(NotImplementedError, interp.interpolate, None)
    np.testing.assert_raises(NotImplementedError, interp.interpolateList, [None])

    filename1 = os.path.join('output','test_interp.fits')
    with piff.writers.FitsWriter.open(filename1) as w:
        np.testing.assert_raises(NotImplementedError, interp._finish_write, w.nested('interp'))
    filename2 = os.path.join('input','D00240560_r_c01_r2362p01_piff.fits')
    with piff.readers.FitsReader.open(filename2) as r:
        np.testing.assert_raises(NotImplementedError, interp._finish_read, r.nested('interp'))

    # Invalid to read a type that isn't a piff.Interp type.
    # Mock this by pretending that Mean is the only subclass of Interp.
    with mock.patch('piff.Interp.valid_interp_types', {'Mean': piff.Mean}):
        with piff.readers.FitsReader.open(filename2) as r:
            np.testing.assert_raises(ValueError, piff.Interp.read, r, 'psf_interp')

    # But normally this file can be read...
    with piff.readers.FitsReader.open(filename2) as r:
        interp = piff.Interp.read(r, 'psf_interp')
        print(interp)

    # BasisInterp is an abstract base class, so it shouldn't be in the list of valid types
    assert piff.BasisInterp not in piff.Interp.valid_interp_types.values()

    # Check that registering new types works correctly
    class NoInterp1(piff.Interp):
        pass
    assert NoInterp1 not in piff.Interp.valid_interp_types.values()
    class NoInterp2(piff.Interp):
        _type_name = None
    assert NoInterp2 not in piff.Interp.valid_interp_types.values()
    class ValidInterp1(piff.Interp):
        _type_name = 'valid'
    assert ValidInterp1 in piff.Interp.valid_interp_types.values()
    assert ValidInterp1 == piff.Interp.valid_interp_types['valid']
    with np.testing.assert_raises(ValueError):
        class ValidInterp2(piff.Interp):
            _type_name = 'valid'
    with np.testing.assert_raises(ValueError):
        class ValidInterp3(ValidInterp1):
            pass

    # Concrete interp classes should parse real-valued config fields through GalSim.
    base = {
        'n_neighbors': 15,
        'algorithm': 'ball_tree',
    }
    config = {
        'type': 'KNN',
        'keys': ['u', 'v'],
        'n_neighbors': '@n_neighbors',
        'weights': 'distance',
        'algorithm': '@algorithm',
        'p': '$1 + 1',
    }
    interp = piff.Interp.process(config, base)
    assert isinstance(interp, piff.KNNInterp)
    assert interp.keys == ['u', 'v']
    assert interp.knr_kwargs['n_neighbors'] == 15
    assert interp.knr_kwargs['weights'] == 'distance'
    assert interp.knr_kwargs['algorithm'] == 'ball_tree'
    assert interp.knr_kwargs['p'] == 2


@timer
def test_psf():
    """Test PSF base class
    """
    # type must be a valid name
    config = {'type': 'invalid'}
    with np.testing.assert_raises(ValueError):
        psf = piff.PSF.process(config)

    # Need a dummy star for the below calls
    image = galsim.Image(1,1,scale=1)
    stardata = piff.StarData(image, image.true_center)
    star = piff.Star(stardata, None)

    # Can't do much with a base PSF class
    psf = piff.PSF()
    psf.set_num(None)
    assert not psf.is_fixed
    assert not psf.chromatic
    logger = piff.config.LoggerWrapper(None)
    np.testing.assert_raises(NotImplementedError, psf.parseKwargs, None, None)
    np.testing.assert_raises(NotImplementedError, psf.interpolateStar, star)
    np.testing.assert_raises(NotImplementedError, psf.interpolateStarList, [star])
    np.testing.assert_raises(NotImplementedError, psf.drawStar, star)
    np.testing.assert_raises(NotImplementedError, psf.drawStarList, [star])
    np.testing.assert_raises(NotImplementedError, psf._drawStar, star)
    np.testing.assert_raises(NotImplementedError, psf._getProfile, star)
    np.testing.assert_raises(NotImplementedError, psf.single_iteration, [star], logger, None)
    with np.testing.assert_raises(NotImplementedError):
        psf.fit_center

    # initialize_params doesn't do anything, but works
    stars, nremove = psf.initialize_params([star], logger)
    assert stars == [star]
    assert nremove == 0

    # Invalid to read a type that isn't a piff.PSF type.
    # Mock this by pretending that SingleChip is the only subclass of PSF.
    filename = os.path.join('input','D00240560_r_c01_r2362p01_piff.fits')
    with mock.patch('piff.PSF.valid_psf_types', {'SingleChip': piff.SingleChipPSF}):
        with warnings.catch_warnings():
            if np.__version__ > '2':
                warnings.simplefilter("ignore", np.exceptions.VisibleDeprecationWarning)
            np.testing.assert_raises(ValueError, piff.PSF.read, filename)

    # But normally this file can be read...
    try:
        import pixmappy
    except ImportError:
        # Skip this test, since it requires pixmappy.
        pass
    else:
        with warnings.catch_warnings():
            if np.__version__ > '2':
                warnings.simplefilter("ignore", np.exceptions.VisibleDeprecationWarning)
            psf = piff.PSF.read(filename)
        print(psf)

    # Check that registering new types works correctly
    class NoPSF1(piff.PSF):
        pass
    assert NoPSF1 not in piff.PSF.valid_psf_types.values()
    class NoPSF2(piff.PSF):
        _type_name = None
    assert NoPSF2 not in piff.PSF.valid_psf_types.values()
    class ValidPSF1(piff.PSF):
        _type_name = 'valid'
    assert ValidPSF1 in piff.PSF.valid_psf_types.values()
    assert ValidPSF1 == piff.PSF.valid_psf_types['valid']
    with np.testing.assert_raises(ValueError):
        class ValidPSF2(piff.PSF):
            _type_name = 'valid'
    with np.testing.assert_raises(ValueError):
        class ValidPSF3(ValidPSF1):
            pass

    # Concrete psf classes should parse scalar config fields but leave structural pieces alone.
    base = {'use_fastfit': True}
    config = {
        'type': 'Simple',
        'model': {'type': 'Gaussian', 'fastfit': '@use_fastfit'},
        'interp': {'type': 'Mean'},
        'chisq_thresh': '$0.1 + 0.1',
        'min_iter': '$1 + 1',
        'max_iter': '$5 + 5',
    }
    psf = piff.PSF.process(config, base)
    assert isinstance(psf, piff.SimplePSF)
    assert isinstance(psf.model, piff.Gaussian)
    assert isinstance(psf.interp, piff.Mean)
    assert psf.model._fastfit is True
    assert psf.chisq_thresh == 0.2
    assert psf.min_iter == 2
    assert psf.max_iter == 10

    config = {
        'type': 'SingleChip',
        'single_type': 'Simple',
        'model': {'type': 'Gaussian', 'fastfit': '@use_fastfit'},
        'interp': {'type': 'Mean'},
        'nproc': '$1 + 1',
    }
    psf = piff.PSF.process(config, base)
    assert isinstance(psf, piff.SingleChipPSF)
    assert psf.nproc == 2
    assert isinstance(psf.single_psf, piff.SimplePSF)

    # A SingleChip PSF inherits the fixed status of its per-chip template.
    assert not psf.is_fixed
    assert not psf.chromatic
    fixed = piff.SingleChipPSF(piff.SimplePSF(piff.Gaussian(), piff.Fixed()))
    assert fixed.is_fixed

    # Once there are per-chip solutions, use their properties, ignoring failed chips.
    psf.psf_by_chip = {0: fixed.single_psf, 1: None}
    assert psf.is_fixed
    assert not psf.chromatic
    psf.psf_by_chip[1] = psf.single_psf
    assert not psf.is_fixed

    # Sum and Convolve are fixed only when all their components are fixed.
    for psf_type in (piff.SumPSF, piff.ConvolvePSF):
        assert psf_type([fixed.single_psf]).is_fixed
        assert not psf_type([fixed.single_psf, psf.single_psf]).is_fixed

@timer
def test_load_images():
    """Test the load_images function
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = piff.config.setup_logger(log_file='output/test_load_image2.log')

    # Same setup as test_single_image, but without flags
    image = galsim.Image(2048, 2048, scale=0.26)
    x_list = [ 123.12, 345.98, 567.25, 1094.94, 924.15, 1532.74, 1743.11, 888.39, 1033.29, 1409.31 ]
    y_list = [ 345.43, 567.45, 1094.32, 924.29, 1532.92, 1743.83, 888.83, 1033.19, 1409.20, 123.11 ]
    sigma = 1.3
    g1 = 0.23
    g2 = -0.17
    psf = galsim.Gaussian(sigma=sigma).shear(g1=g1, g2=g2)
    for x,y in zip(x_list, y_list):
        bounds = galsim.BoundsI(int(x-31), int(x+32), int(y-31), int(y+32))
        psf.drawImage(image[bounds], center=galsim.PositionD(x,y), method='no_pixel')
    image.addNoise(galsim.GaussianNoise(rng=galsim.BaseDeviate(1234), sigma=1e-6))
    sky = 10.
    image += sky
    image_file = os.path.join('output','test_load_images_im.fits')
    image.write(image_file)

    dtype = [ ('x','f8'), ('y','f8') ]
    data = np.empty(len(x_list), dtype=dtype)
    data['x'] = x_list
    data['y'] = y_list
    cat_file = os.path.join('output','test_load_images_cat.fits')
    fitsio.write(cat_file, data, clobber=True)

    # Make star data
    config = { 'image_file_name' : image_file,
               'cat_file_name': cat_file,
               'sky': 10
             }
    orig_stars, wcs, pointing, _ = piff.Input.process(config, logger=logger)

    # Fit these with a simple Mean, Gaussian
    model = piff.Gaussian()
    interp = piff.Mean()
    psf = piff.SimplePSF(model, interp)
    psf.fit(orig_stars, wcs, pointing, logger=logger)
    psf_file = os.path.join('output','test_load_images_psf.fits')
    psf.write(psf_file, logger)

    # Read this file back in.  It has the star data, but the images are blank.
    psf2 = piff.read(psf_file, logger)
    assert len(psf2.stars) == 10
    print('chisq = ',[s.fit.chisq for s in psf2.stars])
    print('dof = ',[s.fit.dof for s in psf2.stars])
    print('true chisq = ',[s.fit.chisq for s in psf.stars])
    print('true dof = ',[s.fit.dof for s in psf.stars])
    # chisq and dof should be correct
    np.testing.assert_allclose([s.fit.chisq for s in psf2.stars],
                               [s.fit.chisq for s in psf.stars])
    np.testing.assert_allclose([s.fit.dof for s in psf2.stars],
                               [s.fit.dof for s in psf.stars])
    # But the images are blank
    for star in psf2.stars:
        np.testing.assert_array_equal(star.image.array, 0.)

    # The old API needs an explicit sky because global sky is not stored on each star.
    with CaptureLog() as cl:
        loaded_stars = piff.Star.load_images(psf2.stars, image_file, sky=sky, logger=cl.logger)
    assert "WARNING: The Star.load_images function is deprecated." in cl.output
    for star, orig in zip(loaded_stars, psf.stars):
        np.testing.assert_array_equal(star.image.array, orig.image.array)

    # Can optionally supply a different sky to subtract
    # (This is not allowed by the new API, but it probably doesn't make much sense.)
    loaded_stars = piff.Star.load_images(psf2.stars, image_file, sky=2*sky)
    for star, orig in zip(loaded_stars, psf.stars):
        np.testing.assert_array_equal(star.image.array, orig.image.array - sky)

    # Now the new API:
    psf2 = piff.read(psf_file, logger)  # Reset stars to not have images in them.
    loaded_stars = piff.InputFiles(config).load_images(psf2.stars)
    for star, orig in zip(loaded_stars, psf.stars):
        np.testing.assert_array_equal(star.image.array, orig.image.array)

@timer
def test_draw():
    """Test the various options of the PSF.draw command.
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = piff.config.setup_logger(log_file='output/test_draw.log')

    # Use an existing Piff solution to match as closely as possible how users would actually
    # use this function.
    with warnings.catch_warnings():
        if np.__version__ > '2':
            warnings.simplefilter("ignore", np.exceptions.VisibleDeprecationWarning)
        psf = piff.read('input/test_single_py27.piff', logger=logger)

    # This file was made prior to us adding the piff_version attribute.
    assert psf.piff_version is None

    # Data that was used to make that file.
    wcs = galsim.TanWCS(
            galsim.AffineTransform(0.26, 0.05, -0.08, -0.24, galsim.PositionD(1024,1024)),
            galsim.CelestialCoord(-5 * galsim.arcmin, -25 * galsim.degrees)
            )
    data = fitsio.read('input/test_single_cat1.fits')
    field_center = galsim.CelestialCoord(0 * galsim.degrees, -25 * galsim.degrees)
    chipnum = 1

    for k in range(len(data)):
        x = data['x'][k]
        y = data['y'][k]
        e1 = data['e1'][k]
        e2 = data['e2'][k]
        s = data['s'][k]
        print('k,x,y = ',k,x,y)
        #print('  true s,e1,e2 = ',s,e1,e2)

        # First, the same test with this file that is in test_wcs.py:test_pickle()
        image_pos = galsim.PositionD(x,y)
        star = piff.Star.makeTarget(x=x, y=y, wcs=wcs, stamp_size=48, pointing=field_center,
                                    chipnum=chipnum)
        star = psf.drawStar(star)
        #print('  fitted s,e1,e2 = ',star.fit.params)
        np.testing.assert_almost_equal(star.fit.params, [s,e1,e2], decimal=6)

        # Now use the regular PSF.draw() command.  This version is equivalent to the above.
        # (It's not equal all the way to machine precision, but pretty close.)
        im1 = psf.draw(x, y, chipnum, stamp_size=48)
        np.testing.assert_allclose(im1.array, star.data.image.array, rtol=1.e-14, atol=1.e-14)

        # The wcs in the image is the wcs of the original image
        assert im1.wcs == psf.wcs[1]

        # The image is 48 x 48
        assert im1.array.shape == (48, 48)

        # The bounds are centered close to x,y.  Within 0.5 pixel.
        np.testing.assert_allclose(im1.bounds.true_center.x, x, atol=0.5)
        np.testing.assert_allclose(im1.bounds.true_center.y, y, atol=0.5)

        # This version draws the star centered at (x,y).  Check the hsm centroid.
        hsm = im1.FindAdaptiveMom()
        #print('hsm = ',hsm)
        np.testing.assert_allclose(hsm.moments_centroid.x, x, atol=0.01)
        np.testing.assert_allclose(hsm.moments_centroid.y, y, atol=0.01)

        # The total flux should be close to 1.
        np.testing.assert_allclose(im1.array.sum(), 1.0, rtol=1.e-3)

        # We can center the star at an arbitrary location on the image.
        # The default is equivalent to center=(x,y).  So check that this is equivalent.
        # Also, 48 is the default stamp size, so that can be omitted here.
        im2 = psf.draw(x, y, chipnum, center=(x,y))
        assert im2.bounds == im1.bounds
        np.testing.assert_allclose(im2.array, im1.array, rtol=1.e-14, atol=1.e-14)

        # Moving by an integer number of pixels should be very close to the same image
        # over a different slice of the array.
        im3 = psf.draw(x, y, chipnum, center=(x+1, y+3))
        assert im3.bounds == im1.bounds
        # (Remember -- numpy indexing is y,x!)
        # Also, the FFTs will be different in detail, so only match to 1.e-6.
        #print('im1 argmax = ',np.unravel_index(np.argmax(im1.array),im1.array.shape))
        #print('im3 argmax = ',np.unravel_index(np.argmax(im3.array),im3.array.shape))
        np.testing.assert_allclose(im3.array[3:,1:], im1.array[:-3,:-1], rtol=1.e-6, atol=1.e-6)
        hsm = im3.FindAdaptiveMom()
        np.testing.assert_allclose(hsm.moments_centroid.x, x+1, atol=0.01)
        np.testing.assert_allclose(hsm.moments_centroid.y, y+3, atol=0.01)

        # Can center at other locations, and the hsm centroids should come out centered pretty
        # close to that location.
        # (Of course the array will be different here, so can't test that.)
        im4 = psf.draw(x, y, chipnum, center=(x+1.3,y-0.8))
        assert im4.bounds == im1.bounds
        hsm = im4.FindAdaptiveMom()
        np.testing.assert_allclose(hsm.moments_centroid.x, x+1.3, atol=0.01)
        np.testing.assert_allclose(hsm.moments_centroid.y, y-0.8, atol=0.01)

        # Also allowed is center=True to place in the center of the image.
        im5 = psf.draw(x, y, chipnum, center=True)
        assert im5.bounds == im1.bounds
        assert im5.array.shape == (48,48)
        np.testing.assert_allclose(im5.bounds.true_center.x, x, atol=0.5)
        np.testing.assert_allclose(im5.bounds.true_center.y, y, atol=0.5)
        np.testing.assert_allclose(im5.array.sum(), 1., rtol=1.e-3)
        hsm = im5.FindAdaptiveMom()
        center = im5.true_center
        np.testing.assert_allclose(hsm.moments_centroid.x, center.x, atol=0.01)
        np.testing.assert_allclose(hsm.moments_centroid.y, center.y, atol=0.01)

        # Some invalid ways to try to do this. (Must be either True or a tuple.)
        np.testing.assert_raises(ValueError, psf.draw, x, y, chipnum, center='image')
        np.testing.assert_raises(ValueError, psf.draw, x, y, chipnum, center=im5.true_center)

        # If providing your own image with bounds far away from the star (say centered at 0),
        # then center=True works fine to draw in the center of that image.
        im6 = im5.copy()
        im6.setCenter(0,0)
        psf.draw(x, y, chipnum, center=True, image=im6)
        assert im6.bounds.center == galsim.PositionI(0,0)
        np.testing.assert_allclose(im6.array.sum(), 1., rtol=1.e-3)
        hsm = im6.FindAdaptiveMom()
        center = im6.true_center
        np.testing.assert_allclose(hsm.moments_centroid.x, center.x, atol=0.01)
        np.testing.assert_allclose(hsm.moments_centroid.y, center.y, atol=0.01)
        np.testing.assert_allclose(im6.array, im5.array, rtol=1.e-14, atol=1.e-14)

        # Check non-even stamp size.  Also, not unit flux while we're at it.
        im7 = psf.draw(x, y, chipnum, center=(x+1.3,y-0.8), stamp_size=43, flux=23.7)
        assert im7.array.shape == (43,43)
        np.testing.assert_allclose(im7.bounds.true_center.x, x, atol=0.5)
        np.testing.assert_allclose(im7.bounds.true_center.y, y, atol=0.5)
        np.testing.assert_allclose(im7.array.sum(), 23.7, rtol=1.e-3)
        hsm = im7.FindAdaptiveMom()
        np.testing.assert_allclose(hsm.moments_centroid.x, x+1.3, atol=0.01)
        np.testing.assert_allclose(hsm.moments_centroid.y, y-0.8, atol=0.01)

        # Can't do mixed even/odd shape with stamp_size, but it will respect a provided image.
        im8 = galsim.Image(43,44)
        im8.setCenter(x,y)  # It will respect the given bounds, so put it near the right place.
        psf.draw(x, y, chipnum, center=(x+1.3,y-0.8), image=im8, flux=23.7)
        assert im8.array.shape == (44,43)
        np.testing.assert_allclose(im8.array.sum(), 23.7, rtol=1.e-3)
        hsm = im8.FindAdaptiveMom()
        np.testing.assert_allclose(hsm.moments_centroid.x, x+1.3, atol=0.01)
        np.testing.assert_allclose(hsm.moments_centroid.y, y-0.8, atol=0.01)

        # The offset parameter can add an additional to whatever center is used.
        # Here center=None, so this is equivalent to im4 above.
        im9 = psf.draw(x, y, chipnum, offset=(1.3,-0.8))
        assert im9.bounds == im1.bounds
        hsm = im9.FindAdaptiveMom()
        np.testing.assert_allclose(im9.array, im4.array, rtol=1.e-14, atol=1.e-14)

        # With both, they are effectively added together.  Not sure if there would be a likely
        # use for this, but it's allowed.  (The above with default center is used in unit
        # tests a number of times, so that version at least is useful if only for us.
        # I'm hard pressed to imaging end users wanting to specify things this way though.)
        im10 = psf.draw(x, y, chipnum, center=(x+0.8, y-0.3), offset=(0.5,-0.5))
        assert im10.bounds == im1.bounds
        np.testing.assert_allclose(im10.array, im4.array, rtol=1.e-14, atol=1.e-14)

def test_depr_select():
    """Check a number of select fields that are now deprecated or used to be allowed in input.
    """
    # A bunch of keys used to be allowed in input, but now belong in select.
    # Check that the old way still works, but gives a warning.

    # This is the input from test_stars in test_input.py
    dir = 'input'
    image_file = 'test_input_image_00.fits'
    cat_file = 'test_input_cat_00.fits'
    psf_file = os.path.join('output','test_depr_select.fits')

    config = {
        'input' : {
                'dir' : dir,
                'image_file_name' : image_file,
                'cat_file_name' : cat_file,
                'weight_ext' : 1,
                'sky_col' : 'sky',
                'gain_col' : 'gain',
                'use_partial' : True,
                'nstars': 15,  # Just to make the test faster
             },
        'select': {
                'max_snr_weight' : 200,
                'min_snr' : 20,
                'size_reject' : 20,
                'max_edge_frac': 0.25,
                'stamp_center_size': 10,
                'max_mask_pixels' : 20,
                'reserve_frac' : 0.1,
                'seed': 1234,
        },
        'psf': {
            'model' : {'type': 'Gaussian'},
            'interp' : {'type': 'Mean'},
        },
        'output' : { 'file_name' : psf_file },
    }

    logger = piff.config.setup_logger(log_file='output/test_depr_select.log')

    # This is the new API
    print('config = ',config)
    piff.piffify(config, logger)
    psf1 = piff.read(psf_file)
    im1 = psf1.draw(x=23, y=34, stamp_size=16)
    print('len1 = ',len(psf1.stars))

    # This is the old API
    config['input'].update(config['select'])
    config['input']['hsm_size_reject'] = config['input'].pop('size_reject')
    config['input']['max_snr'] = config['input'].pop('max_snr_weight')
    del config['select']
    config = galsim.config.CleanConfig(config)
    print('config = ',config)
    with CaptureLog(level=1) as cl:
        piff.piffify(config, cl.logger)
    assert "WARNING: Items [" in cl.output
    assert "] should now be in the 'select' field of the config file." in cl.output
    assert 'hsm_size_reject is deprecated as of version 1.8' in cl.output
    assert 'max_snr is deprecated as of version 1.7' in cl.output
    assert 'hsm_size_reject' not in config['input']
    assert 'hsm_size_reject' not in config['select']
    assert config['select']['size_reject'] == 20.
    assert 'max_snr' not in config['input']
    assert 'max_snr' not in config['select']
    assert config['select']['max_snr_weight'] == 200.
    psf2 = piff.read(psf_file)
    print('len2 = ',len(psf2.stars))
    assert len(psf1.stars) == len(psf2.stars)
    im2 = psf2.draw(x=23, y=34, stamp_size=16)
    np.testing.assert_allclose(im2.array, im1.array)

    # Also ok for some items to be in select, but erroneously put some in input.
    config['input']['min_snr'] = config['select'].pop('min_snr')
    config['input']['max_snr_weight'] = config['select'].pop('max_snr_weight')
    config = galsim.config.CleanConfig(config)
    print('config = ',config)
    with CaptureLog(level=1) as cl:
        piff.piffify(config, cl.logger)
    assert "WARNING: Items ['max_snr_weight', 'min_snr'] should now be in the 'select' field of the config file." in cl.output
    psf3 = piff.read(psf_file)
    print('len3 = ',len(psf3.stars))
    assert len(psf1.stars) == len(psf3.stars)
    im3 = psf3.draw(x=23, y=34, stamp_size=16)
    np.testing.assert_allclose(im3.array, im1.array)


if __name__ == '__main__':
    test_Gaussian()
    test_Mean()
    test_single_image()
    test_trust_pos()
    test_invalid_config()
    test_reserve()
    test_model()
    test_interp()
    test_psf()
    test_load_images()
    test_draw()
    test_depr_select()
