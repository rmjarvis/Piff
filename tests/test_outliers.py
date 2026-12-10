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
import math
import galsim
import numpy as np
import piff
import os
import sys
import fitsio
from unittest import mock

from piff_test_helper import timer

@timer
def test_chisq():
    """Test the Chisq outlier class
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = piff.config.setup_logger(log_file='output/test_single_image.log')

    # Make the image
    image = galsim.Image(512, 512, scale=0.26)

    nstars = 1000  # enough that there could be some overlaps.  Also, some over the edge.
    rng = np.random.RandomState(1234)
    x = rng.random_sample(nstars) * 512
    y = rng.random_sample(nstars) * 512
    sigma = np.ones_like(x) * 0.4   # Most have this sigma
    g1 = np.ones_like(x) * 0.023    # Most are pretty round.
    g2 = np.ones_like(x) * 0.012
    flux = np.exp(rng.normal(size=nstars))
    print('flux range = ',np.min(flux),np.max(flux),np.median(flux),np.mean(flux))

    # Make a few intentionally wrong.
    g1[35] = 0.29
    g1[188] = -0.15
    sigma[239] = 0.2
    g2[347] = -0.15
    sigma[551] = 1.3
    g2[809] = 0.05
    g1[922] = -0.03

    # Draw a Gaussian PSF at each location on the image.
    for i in range(nstars):
        psf = galsim.Gaussian(sigma=sigma[i]).shear(g1=g1[i], g2=g2[i])
        stamp = psf.drawImage(scale=0.26, center=galsim.PositionD(x[i],y[i]))
        b = stamp.bounds & image.bounds
        image[b] += stamp[b]

    noise = 0.02
    image.addNoise(galsim.GaussianNoise(rng=galsim.BaseDeviate(1234), sigma=noise))

    image_file = os.path.join('output','test_chisq_im.fits')
    image.write(image_file)

    # Write out the catalog to a file
    dtype = [ ('x','f8'), ('y','f8') ]
    data = np.empty(len(x), dtype=dtype)
    data['x'] = x
    data['y'] = y
    cat_file = os.path.join('output','test_chisq_cat.fits')
    fitsio.write(cat_file, data, clobber=True)

    # Read the catalog in as stars.
    config = { 'image_file_name' : image_file,
               'cat_file_name': cat_file,
               'noise': noise**2,  # Variance here is sigma^2
               'stamp_size' : 15,
               'use_partial' : True,
             }
    input = piff.InputFiles(config, logger=logger)
    stars = input.makeStars()

    # Skip the solve step.  Just give it the right answer and see what it finds for outliers
    model = piff.Gaussian()
    interp = piff.Mean()
    interp.mean = np.array([0.4, 0.023, 0.012])
    psf = piff.SimplePSF(model, interp)
    stars = psf.interpolateStarList(stars)
    stars = [ psf.reflux(s,logger=logger) for s in stars ]
    # Rejection must use the chi-squared of the returned rendered model, including
    # nonlinear effects of the fitted position, rather than a linearized residual.
    for star in stars:
        residual = star.image.array - psf.drawStar(star).image.array
        np.testing.assert_allclose(star.fit.chisq, np.sum(residual**2 * star.weight.array))

    outliers1 = piff.ChisqOutliers(nsigma=5)
    stars1, nremoved1 = outliers1.removeOutliers(stars,logger=logger)
    print('nremoved1 = ',nremoved1)
    assert len(stars1) == len(stars)
    assert nremoved1 == np.sum([s.is_flagged for s in stars1])

    # This is what nsigma=5 means in terms of probability
    outliers2 = piff.ChisqOutliers(prob=5.733e-7)
    stars2, nremoved2 = outliers2.removeOutliers(stars,logger=logger)
    print('nremoved2 = ',nremoved2)
    assert len(stars2) == len(stars)
    assert nremoved2 == np.sum([s.is_flagged for s in stars2])
    assert nremoved2 == nremoved1

    # The following is nearly equivalent for this particular data set.
    # For dof=222 (what most of these have, this probability converts to
    # thresh = 455.40143379
    # or ndof = 2.0513578
    # But note that when using the above prop or nsigma, the code uses a tailored threshold
    # different for each star's particular dof, which varies (since some are off the edge).
    outliers3 = piff.ChisqOutliers(thresh=455.401)
    stars3, nremoved3 = outliers3.removeOutliers(stars,logger=logger)
    print('nremoved3 = ',nremoved3)
    assert len(stars3) == len(stars)
    assert nremoved3 == np.sum([s.is_flagged for s in stars3])

    outliers4 = piff.ChisqOutliers(ndof=2.05136)
    stars4, nremoved4 = outliers4.removeOutliers(stars,logger=logger)
    print('nremoved4 = ',nremoved4)
    assert len(stars4) == len(stars)
    assert nremoved4 == np.sum([s.is_flagged for s in stars4])
    assert nremoved4 == nremoved3

    # Regression tests.  If these change, make sure we understand why.
    assert nremoved1 == nremoved2 == 55
    assert nremoved3 == nremoved4 == 14  # Much less, since edge objects aren't being removed
                                         # nearly as often as when they have a custom thresh.

    # Can't provide multiple thresh specifications
    np.testing.assert_raises(TypeError, piff.ChisqOutliers, nsigma=5, prob=1.e-3)
    np.testing.assert_raises(TypeError, piff.ChisqOutliers, nsigma=5, thresh=100)
    np.testing.assert_raises(TypeError, piff.ChisqOutliers, nsigma=5, ndof=3)
    np.testing.assert_raises(TypeError, piff.ChisqOutliers, prob=1.e-3, thresh=100)
    np.testing.assert_raises(TypeError, piff.ChisqOutliers, prob=1.e-3, ndof=3)
    np.testing.assert_raises(TypeError, piff.ChisqOutliers, thresh=100, ndof=3)

    # Need to specifiy it somehow.
    np.testing.assert_raises(TypeError, piff.ChisqOutliers)

@timer
def test_mad():
    """Test the MAD outlier class
    """
    rng = np.random.RandomState(1234)
    nstars = 200
    template = piff.Star.makeTarget(x=20.0, y=20.0, scale=0.2, stamp_size=11)
    dof = 100

    def make_stars(rchisq, reserve=()):
        stars = []
        for i, r in enumerate(rchisq):
            data = template.data.withNew(properties=dict(template.data.properties,
                                                          is_reserve=(i in reserve)))
            stars.append(piff.Star(data, piff.StarFit(params=None, chisq=r*dof, dof=dof)))
        return stars

    # A population with per-star reduced chisq ~ N(1.5, 0.1), i.e. the noise is globally
    # misestimated, plus a few real outliers.  Chisq with the usual threshold would
    # reject everything after scaling by the mean, MAD only rejects the real outliers.
    rchisq = rng.normal(1.5, 0.1, nstars)
    bad = [3, 50, 77, 150]
    rchisq[bad] = [3., 2.5, 10., 2.2]
    stars = make_stars(rchisq)

    outliers = piff.MADOutliers(nsigma=5)
    stars1, nremoved = outliers.removeOutliers(stars)
    print('MAD nsigma=5: nremoved = ', nremoved)
    assert nremoved == len(bad)
    assert sorted(np.nonzero([s.is_flagged for s in stars1])[0]) == sorted(bad)
    # nmad is the same thing as nsigma.
    outliers2 = piff.MADOutliers(nmad=5)
    stars2, nremoved2 = outliers2.removeOutliers(stars)
    assert nremoved2 == nremoved
    assert outliers2.kwargs == outliers.kwargs

    # max_remove as a count and as a fraction: the worst ones go first.
    outliers = piff.MADOutliers(nsigma=5, max_remove=2)
    stars3, nremoved = outliers.removeOutliers(stars)
    assert nremoved == 2
    assert sorted(np.nonzero([s.is_flagged for s in stars3])[0]) == [3, 77]
    outliers = piff.MADOutliers(nsigma=5, max_remove=0.01)  # ceil(0.01 * 200) = 2
    stars3, nremoved = outliers.removeOutliers(stars)
    assert nremoved == 2
    assert sorted(np.nonzero([s.is_flagged for s in stars3])[0]) == [3, 77]
    # Then the rest on the next call.
    stars4, nremoved = outliers.removeOutliers(stars3)
    assert nremoved == 2
    assert sorted(np.nonzero([s.is_flagged for s in stars4])[0]) == sorted(bad)
    stars5, nremoved = outliers.removeOutliers(stars4)
    assert nremoved == 0
    assert sorted(np.nonzero([s.is_flagged for s in stars5])[0]) == sorted(bad)

    # Low chisq is not an outlier by default, unless upper_only=False.
    rchisq2 = rchisq.copy()
    rchisq2[10] = 0.1
    stars = make_stars(rchisq2)
    stars6, nremoved = piff.MADOutliers(nsigma=5).removeOutliers(stars)
    assert nremoved == len(bad)
    assert not stars6[10].is_flagged
    stars7, nremoved = piff.MADOutliers(nsigma=5, upper_only=False).removeOutliers(stars)
    assert nremoved == len(bad) + 1
    assert stars7[10].is_flagged

    # Reserve stars are flagged with the same threshold, but don't count toward nremoved
    # or max_remove, and don't contribute to the median/MAD.
    stars = make_stars(rchisq, reserve=[77, 120])
    stars8, nremoved = piff.MADOutliers(nsigma=5).removeOutliers(stars)
    assert nremoved == len(bad) - 1
    assert stars8[77].is_flagged and stars8[77].is_reserve
    assert not stars8[120].is_flagged
    # Also when nothing else is removed (the nremoved == 0 branch).
    rchisq3 = rng.normal(1.5, 0.1, nstars)
    rchisq3[120] = 10.
    stars = make_stars(rchisq3, reserve=[120])
    stars9, nremoved = piff.MADOutliers(nsigma=5).removeOutliers(stars)
    assert nremoved == 0
    assert stars9[120].is_flagged
    # Already flagged stars are ignored (and stay flagged).
    stars10, nremoved = piff.MADOutliers(nsigma=5).removeOutliers(stars8)
    assert nremoved == 0
    assert [s.is_flagged for s in stars10] == [s.is_flagged for s in stars8]
    # A star with dof = 0 (e.g. a failed reflux) is treated as bad.
    stars = make_stars(rchisq3)  # Star 120 is a regular outlier here.
    stars[5] = piff.Star(stars[5].data, piff.StarFit(params=None, chisq=0., dof=0))
    stars11, nremoved = piff.MADOutliers(nsigma=5).removeOutliers(stars)
    assert nremoved == 2
    assert stars11[5].is_flagged
    assert stars11[120].is_flagged
    # Nothing to check.
    stars12, nremoved = piff.MADOutliers(nsigma=5).removeOutliers(
        [s.flag_if(True) for s in stars])
    assert nremoved == 0

    # Invalid constructions
    np.testing.assert_raises(TypeError, piff.MADOutliers)
    np.testing.assert_raises(TypeError, piff.MADOutliers, nsigma=5, nmad=5)
    np.testing.assert_raises(ValueError, piff.MADOutliers, nsigma=-1)

    # Config and file round trip
    config = {'type': 'MAD', 'nsigma': 4, 'max_remove': 0.05}
    outliers = piff.Outliers.process(config)
    assert isinstance(outliers, list) and len(outliers) == 1
    outliers = outliers[0]
    assert isinstance(outliers, piff.MADOutliers)
    assert outliers.nmad == 4
    assert outliers.max_remove == 0.05
    assert outliers.upper_only
    file_name = os.path.join('output', 'test_mad_outliers.fits')
    with piff.writers.FitsWriter.open(file_name) as w:
        outliers.write(w, 'outliers')
    with piff.readers.FitsReader.open(file_name) as r:
        outliers2 = piff.Outliers.read(r, 'outliers')
    assert isinstance(outliers2, piff.MADOutliers)
    assert outliers2.kwargs == outliers.kwargs

@timer
def test_sizemag():
    """Test the size-magnitude outlier class
    """
    rng = np.random.RandomState(1234)
    nstars = 300
    psf_sigma = 0.8  # arcsec

    class FakePSF(object):
        # The model is a round Gaussian of fixed size, drawn on the star's stamp.
        def drawStar(self, star):
            prof = galsim.Gaussian(sigma=psf_sigma).withFlux(star.flux)
            image = star.image.copy()
            prof.drawImage(image, method='no_pixel', center=star.image_pos)
            return piff.Star(star.data.withNew(image=image), star.fit)

    def make_stars(sizes, fluxes, reserve=()):
        stars = []
        for i, (size, flux) in enumerate(zip(sizes, fluxes)):
            star = piff.Star.makeTarget(x=20.0, y=20.0, scale=0.2, stamp_size=31,
                                        properties=dict(is_reserve=(i in reserve)))
            image = star.image.copy()
            galsim.Gaussian(sigma=size).withFlux(flux).drawImage(
                image, method='no_pixel', center=star.image_pos)
            stars.append(piff.Star(star.data.withNew(image=image),
                                   piff.StarFit(params=None, flux=flux, chisq=1., dof=1)))
        return stars

    # Sizes scattered by 1% at the bright end, 4% at the faint end (cf. RTN-126), plus a few
    # extended objects (galaxies, binaries) at 15-30% larger than the PSF.
    mags = rng.uniform(17, 22, nstars)
    fluxes = 10**(-0.4 * (mags - 30))
    scatter = 0.01 + 0.03 * (mags - 17) / 5
    sizes = psf_sigma * np.sqrt(1 + scatter * rng.normal(size=nstars))
    bad = [3, 50, 77, 150, 299]
    sizes[bad] = psf_sigma * np.sqrt([1.3, 1.2, 1.15, 1.25, 1.3])
    stars = make_stars(sizes, fluxes)
    psf = FakePSF()

    outliers = piff.SizeMagOutliers(nsigma=4)
    stars2, nremoved = outliers.removeOutliers(stars, psf=psf)
    flagged = [i for i, s in enumerate(stars2) if s.is_flagged]
    print('SizeMag nsigma=4: flagged = ', flagged)
    assert set(bad) <= set(flagged)
    assert nremoved == len(flagged)
    assert nremoved <= len(bad) + 3

    # The envelope follows the magnitude-dependent scatter: at 3 sigma, ~0.3% of the clean
    # stars are flagged.
    stars3, nremoved3 = piff.SizeMagOutliers(nsigma=3).removeOutliers(stars, psf=psf)
    assert len(bad) <= nremoved3 <= len(bad) + 6

    # T_star is cached on the StarData, so a second pass gives the same answer.
    stars4, nremoved4 = piff.SizeMagOutliers(nsigma=4).removeOutliers(stars, psf=psf)
    assert nremoved4 == nremoved

    # max_remove keeps the worst ones.
    stars5, nremoved5 = piff.SizeMagOutliers(nsigma=4, max_remove=2).removeOutliers(stars, psf=psf)
    assert nremoved5 == 2
    flagged5 = [i for i, s in enumerate(stars5) if s.is_flagged]
    assert set(flagged5) <= {3, 299, 150, 50}

    # upper_only: a compact object (smaller than the PSF) is not flagged.
    sizes6 = sizes.copy()
    sizes6[10] = psf_sigma * np.sqrt(0.8)
    stars6 = make_stars(sizes6, fluxes)
    s6, _ = piff.SizeMagOutliers(nsigma=4).removeOutliers(stars6, psf=psf)
    assert s6[10].is_flagged
    s6u, _ = piff.SizeMagOutliers(nsigma=4, upper_only=True).removeOutliers(stars6, psf=psf)
    assert not s6u[10].is_flagged

    # Reserve stars are flagged with the same envelope but do not count in nremoved.
    stars7 = make_stars(sizes, fluxes, reserve=[3, 50])
    s7, n7 = piff.SizeMagOutliers(nsigma=4).removeOutliers(stars7, psf=psf)
    assert s7[3].is_flagged and s7[50].is_flagged
    assert n7 == nremoved - 2

    # Too few stars: nothing is done.
    s8, n8 = piff.SizeMagOutliers(nsigma=4, min_per_bin=30).removeOutliers(stars[:20], psf=psf)
    assert n8 == 0

    # Errors
    np.testing.assert_raises(ValueError, piff.SizeMagOutliers, nsigma=-1)
    np.testing.assert_raises(ValueError, piff.SizeMagOutliers, min_per_bin=1)
    np.testing.assert_raises(TypeError, outliers.removeOutliers, stars)
    assert piff.SizeMagOutliers.needs_psf
    assert not piff.MADOutliers.needs_psf and not piff.ChisqOutliers.needs_psf

    # Config, write and read
    config = [{'type': 'MAD', 'nsigma': 4, 'max_remove': 0.05},
              {'type': 'SizeMag', 'nsigma': 3, 'min_per_bin': 25}]
    handlers = piff.Outliers.process(config)
    assert isinstance(handlers[1], piff.SizeMagOutliers)
    assert handlers[1].nsigma == 3 and handlers[1].min_per_bin == 25
    filename = os.path.join('output', 'sizemag_outliers.fits')
    with piff.writers.FitsWriter.open(filename) as w:
        piff.Outliers.write_all(w, 'outliers', handlers)
    with piff.readers.FitsReader.open(filename) as r:
        handlers2 = piff.Outliers.read_all(r, 'outliers')
    assert isinstance(handlers2[1], piff.SizeMagOutliers)
    assert handlers2[1].kwargs == handlers[1].kwargs


@timer
def test_sizemag_fit():
    """SizeMag inside a full SimplePSF fit flags the wide stars.
    """
    rng = np.random.RandomState(5678)
    nstars = 120
    image = galsim.ImageF(1024, 1024, scale=0.2)
    psf_prof = galsim.Gaussian(sigma=0.8)
    # Stars on a grid (with a small jitter) so that no stamp contains a neighbour: blends are
    # (rightly) flagged by SizeMag too.
    grid = np.arange(12) * 80. + 70.
    xs = np.tile(grid, 10)[:nstars] + rng.uniform(-5, 5, nstars)
    ys = np.repeat(grid[:10], 12)[:nstars] + rng.uniform(-5, 5, nstars)
    fluxes = 10**rng.uniform(4, 5.5, nstars)
    bad = [5, 17, 60]
    for i, (x, y, f) in enumerate(zip(xs, ys, fluxes)):
        prof = psf_prof if i not in bad else galsim.Convolve(psf_prof, galsim.Gaussian(sigma=0.5))
        prof.withFlux(f).drawImage(image, center=galsim.PositionD(x, y), add_to_image=True)
    noise = 10.
    image.addNoise(galsim.GaussianNoise(rng=galsim.BaseDeviate(1), sigma=noise))
    weight = image.copy(); weight.fill(1. / noise**2)
    stars = [piff.Star.makeTarget(x=x, y=y, scale=0.2, stamp_size=21) for x, y in zip(xs, ys)]
    stars = [piff.Star(s.data.withNew(image=image[s.image.bounds].copy(),
                                      weight=weight[s.image.bounds].copy()), None)
             for s in stars]
    config = {'type': 'Simple',
              'model': {'type': 'PixelGrid', 'scale': 0.2, 'size': 15, 'centered': False},
              'interp': {'type': 'BasisPolynomial', 'order': 1},
              'outliers': {'type': 'SizeMag', 'nsigma': 4},
              'max_iter': 6}
    psf = piff.PSF.process(config)
    wcs = {0: galsim.PixelScale(0.2)}
    psf.fit(stars, wcs, None)
    flagged = [i for i, s in enumerate(psf.stars) if s.is_flagged]
    print('flagged in fit: ', flagged)
    assert set(bad) <= set(flagged)
    assert len(flagged) <= len(bad) + 3


@timer
def test_base():
    """Test Outliers base class
    """
    # type is required
    config = { 'nsigma' : 4, }
    with np.testing.assert_raises(ValueError):
        out = piff.Outliers.process(config)
    # and it must be a valid name
    config['type'] = 'invalid'
    with np.testing.assert_raises(ValueError):
        out = piff.Outliers.process(config)

    # A list of outlier handlers should build a list in the same order.
    config = [
        {'type': 'Chisq', 'nsigma': 4},
        {'type': 'Centroid', 'max_offset': 0.2},
    ]
    out = piff.Outliers.process(config)
    assert isinstance(out, list)
    assert len(out) == 2
    assert isinstance(out[0], piff.ChisqOutliers)
    assert isinstance(out[1], piff.CentroidOutliers)

    # Can use GalSim's config parsing if desired to get the values.
    config = {
        'chisq_nsigma': 4.5,
        'centroid_limit': 0.3,
        'outliers': [
            {'type': 'Chisq', 'nsigma': '@chisq_nsigma'},
            {'type': 'Centroid', 'max_offset': '$@centroid_limit'},
        ],
    }
    out = piff.Outliers.process(config['outliers'], config)
    assert isinstance(out[0], piff.ChisqOutliers)
    assert isinstance(out[1], piff.CentroidOutliers)
    assert out[0].prob == math.erfc(config['chisq_nsigma'] / 2**0.5)
    assert out[1].max_offset == config['centroid_limit']

    # A null list is fine.  It means there will be no outlier rejections applied.
    out0 = piff.Outliers.process([])
    assert isinstance(out0, list)
    assert len(out0) == 0

    # Invalid to read a type that isn't a piff.Outliers type.
    # Mock this by pretending that MADOutliers is the only subclass of Outliers.
    filename = os.path.join('input','D00240560_r_c01_r2362p01_piff.fits')
    with mock.patch('piff.Outliers.valid_outliers_types', {'MAD': piff.outliers.MADOutliers}):
        with piff.readers.FitsReader.open(filename) as r:
            np.testing.assert_raises(ValueError, piff.Outliers.read, r, 'psf_outliers')

    with piff.readers.FitsReader.open(filename) as r:
        out = piff.Outliers.read(r, 'psf_outliers')
        print(out)

    # Check that registering new types works correctly
    class NoOutliers1(piff.Outliers):
        pass
    assert NoOutliers1 not in piff.Outliers.valid_outliers_types.values()
    class NoOutliers2(piff.Outliers):
        _type_name = None
    assert NoOutliers2 not in piff.Outliers.valid_outliers_types.values()
    class ValidOutliers1(piff.Outliers):
        _type_name = 'valid'
    assert ValidOutliers1 in piff.Outliers.valid_outliers_types.values()
    assert ValidOutliers1 == piff.Outliers.valid_outliers_types['valid']
    with np.testing.assert_raises(ValueError):
        class ValidOutliers2(piff.Outliers):
            _type_name = 'valid'
    with np.testing.assert_raises(ValueError):
        class ValidOutliers3(ValidOutliers1):
            pass


@timer
def test_centroid():
    """Test the Centroid outlier class."""
    out = piff.Outliers.process({'type': 'Centroid', 'max_offset': 0.2})
    assert isinstance(out, list)
    assert len(out) == 1
    assert type(out[0]) is piff.CentroidOutliers
    assert out[0].max_offset == 0.2

    # max_offset is required and must be positive.
    np.testing.assert_raises(TypeError, piff.CentroidOutliers)
    np.testing.assert_raises(ValueError, piff.CentroidOutliers, max_offset=0)
    np.testing.assert_raises(ValueError, piff.CentroidOutliers, max_offset=-0.1)

    stars = [
        # Good non-reserve star
        piff.Star.makeTarget(x=10, y=10, scale=0.2).withFlux(1.0, (0.05, 0.05)),
        # Bad non-reserve star (counts toward nremoved)
        piff.Star.makeTarget(x=20, y=20, scale=0.2).withFlux(1.0, (0.25, 0.0)),
        # Bad reserve star (not flagged if usable stars are removed this iteration)
        piff.Star.makeTarget(x=30, y=30, scale=0.2, properties={'is_reserve': True})
        .withFlux(1.0, (0.0, 0.25)),
        # Already-flagged bad star (stays flagged, not counted)
        piff.Star.makeTarget(x=40, y=40, scale=0.2).withFlux(1.0, (0.3, 0.0)).flag_if(True),
    ]

    stars2, nremoved = out[0].removeOutliers(stars)
    assert nremoved == 1
    assert stars2[0].is_flagged is False
    assert stars2[1].is_flagged is True
    assert stars2[2].is_flagged is False
    assert stars2[3].is_flagged is True

    # No removals among usable stars should still allow reserve-star flagging.
    stars3 = [
        piff.Star.makeTarget(x=11, y=11, scale=0.2).withFlux(1.0, (0.05, 0.05)),
        piff.Star.makeTarget(x=31, y=31, scale=0.2, properties={'is_reserve': True})
        .withFlux(1.0, (0.0, 0.3)),
    ]
    stars4, nremoved2 = out[0].removeOutliers(stars3)
    assert nremoved2 == 0
    assert stars4[0].is_flagged is False
    assert stars4[1].is_flagged is True

    # Verify PSF.remove_outliers runs multiple outlier handlers in sequence and
    # reports the total number of newly flagged non-reserve stars.
    stars5_input = [
        # Good star (survives both checks)
        piff.Star.makeTarget(x=12, y=12, scale=0.2).withFlux(1.0, (0.05, 0.05)),
        # Bad chisq, good centroid
        piff.Star.makeTarget(x=22, y=22, scale=0.2).withFlux(1.0, (0.05, 0.05)),
        # Good chisq, bad centroid
        piff.Star.makeTarget(x=32, y=32, scale=0.2).withFlux(1.0, (5., 0.00)),
    ]
    stars5 = [
        piff.Star(s.data, s.fit.withNew(chisq=chisq, dof=10))
        for s, chisq in zip(stars5_input, [0.1, 5.0, 0.1])
    ]
    psf = piff.SimplePSF(
        model=piff.Gaussian(),
        interp=piff.Mean(),
        outliers=[
            piff.ChisqOutliers(thresh=4.0),
            piff.CentroidOutliers(max_offset=1.0),
        ],
    )
    logger = piff.config.setup_logger(log_file='output/test_single_image.log')
    stars5, nremoved3 = piff.PSF.remove_outliers(psf, stars5, iteration=0, logger=logger)
    assert nremoved3 == 2
    assert stars5[0].is_flagged is False
    assert stars5[1].is_flagged is True
    assert stars5[2].is_flagged is True

    # Check that outliers round trip properly through file.
    fn = os.path.join('output', 'outliers_writelist_test.piff')
    psf.interp.mean = [0]
    psf.write(fn)
    psf2 = piff.read(fn)
    assert isinstance(psf2.outliers, list)
    assert len(psf2.outliers) == len(psf.outliers)
    assert psf2.outliers[0]._type_name == 'Chisq'
    assert psf2.outliers[1]._type_name == 'Centroid'

    # No outliers also round trip correctly.
    psf.outliers = None
    fn = os.path.join('output', 'outliers_writenone_test.piff')
    psf.write(fn)
    psf2 = piff.read(fn)
    assert psf2.outliers is None
    with piff.readers.FitsReader.open(fn) as r:
        out2 = piff.Outliers.read_all(r, 'outliers')
    assert out2 is None
    with piff.readers.FitsReader.open(fn) as r:
        out3 = piff.Outliers.read(r, 'outliers')
    assert out3 is None

@timer
def test_dof_outlier_rejection():
    """Test rejection of stars that fail reflux due to a singular matrix."""
    model = piff.PixelGrid(scale=0.05, size=23, init='delta')
    psf = piff.SimplePSF(model, piff.Mean())
    logger = piff.config.setup_logger(log_file='output/test_single_image.log')

    # Make a blank stamp whose zero weights produce a singular reflux fit.
    star = piff.Star.makeTarget(
        x=20.0, y=20.0, scale=0.039, stamp_size=33,
        properties={'is_reserve': False},
    )
    star.weight.array[:] = 0.0
    star = model.initialize(star)

    np.testing.assert_raises(np.linalg.LinAlgError, psf.reflux, star)

    # The PSF should flag the star when reflux fails.
    stars, nremoved = psf.reflux_stars([star], logger=logger)
    failed = stars[0]
    assert nremoved == 1
    assert failed.is_flagged
    assert failed.fit.dof is None  # The star never completed a fit.
    assert failed.fit.chisq is None

    # Supply valid fit statistics so ChisqOutliers can calculate thresholds.
    # The low-chi-square star prevents global threshold scaling from hiding
    # the high-chi-square outlier.
    template = piff.Star.makeTarget(x=20.0, y=20.0, scale=0.039, stamp_size=33)
    low = piff.Star(
        template.data, piff.StarFit(params=None, chisq=100.0, dof=1086)
    )
    high = piff.Star(
        template.data, piff.StarFit(params=None, chisq=3000.0, dof=1086)
    )
    outliers = piff.ChisqOutliers(nsigma=5, max_remove=0.05)

    # The control sample removes the high-chi-square star.
    checked, nremoved = outliers.removeOutliers([low, high])
    assert nremoved == 1
    assert not checked[0].is_flagged
    assert checked[1].is_flagged

    # Including the failed star does not change the number removed.
    checked, nremoved = outliers.removeOutliers([low, high, failed])
    assert nremoved == 1
    assert not checked[0].is_flagged
    assert checked[1].is_flagged
    assert checked[2].is_flagged

    # Now check flagged reserve stars in outlier rejection --
    
    # Turn the failed fit into a reserve star.  It is already flagged and has
    # no valid chisq/dof, so ChisqOutliers must not try to evaluate it.
    failed_reserve = failed.withProperties(is_reserve=True)

    # With no usable outliers, the special nremoved == 0 branch runs.
    # It must leave the already-flagged reserve star alone without trying
    # to compare its None chisq/dof values to the threshold.
    checked, nremoved = outliers.removeOutliers([low, failed_reserve])
    assert nremoved == 0
    assert not checked[0].is_flagged
    assert checked[1].is_flagged

    # With a usable outlier, the ordinary rejection branch runs.  The
    # flagged reserve star still does not count as a newly removed star.
    checked, nremoved = outliers.removeOutliers([low, high, failed_reserve])
    assert nremoved == 1
    assert not checked[0].is_flagged
    assert checked[1].is_flagged
    assert checked[2].is_flagged
  

if __name__ == '__main__':
    test_chisq()
    test_mad()
    test_base()
    test_centroid()
    test_dof_outlier_rejection()
