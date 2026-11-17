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
import numpy as np
import piff
import galsim
import yaml
import subprocess
import time
import os
import fitsio

from piff_test_helper import get_script_name, timer, CaptureLog, make_gaussian_data


@timer
def test_simplest():
    """Fit a PSF to noiseless Gaussian data at same sampling
    """
    influx = 150.
    du = 0.5
    s = make_gaussian_data(2.0, 0., 0., influx, du=du)

    # Pixelized model with Lanczos 3 interp
    interp = piff.Lanczos(3)
    mod = piff.PixelGrid(du, 32, interp, centered=False)
    star = mod.initialize(s).withFlux(flux=np.sum(s.image.array))
    psf = piff.SimplePSF(mod, None)

    # The default init method is 'gauss'. Giving it explicitly is equivalent.
    expected = mod.initialize(s).fit.params
    canonical = piff.PixelGrid(du, 32, interp, centered=False, init='gauss')
    np.testing.assert_array_equal(canonical.initialize(s).fit.params, expected)

    # The old name, 'hsm' is now deprecated.
    with CaptureLog() as cl:
        legacy = piff.PixelGrid(du, 32, interp, centered=False, init='hsm', logger=cl.logger)
    assert "init='hsm' is deprecated" in cl.output
    assert legacy.kwargs['init'] == 'gauss'
    np.testing.assert_array_equal(legacy.initialize(s).fit.params, expected)

    # It is also deprecated in the initialize call.
    with CaptureLog() as cl:
        old_default = mod.initialize(s, default_init='hsm', logger=cl.logger)
    assert "init='hsm' is deprecated" in cl.output
    np.testing.assert_array_equal(old_default.fit.params, expected)

    # Check that fitting the star can recover the right flux.
    # Note: this shouldn't match perfectly, since SimpleData draws this as a surface
    # brightness image, not integrated over pixels.  With GalSim drawImage, we can do better
    # by drawing the real flux image.  But even with this, we get 3 dp of accuracy.
    star = mod.fit(star)
    star = psf.reflux(star)
    print('Flux after fit 1:',star.fit.flux)
    np.testing.assert_almost_equal(star.fit.flux/influx, 1.0, decimal=3)
    flux1 = star.fit.flux

    # It doesn't get any better after another iteration.
    # Also check a trivial convert_func that it does the same thing.
    convert_func = lambda prof: prof
    star = mod.fit(star, convert_func=convert_func)
    star = psf.reflux(star)
    print('Flux after fit 2:',star.fit.flux)
    np.testing.assert_almost_equal(star.fit.flux/influx, 1.0, decimal=3)
    np.testing.assert_almost_equal(star.fit.flux/flux1, 1.0, decimal=7)

    # Drawing the star should produce a nearly identical image to the original.
    star2 = mod.draw(star)
    print('max image abs diff = ',np.max(np.abs(star2.image.array-s.image.array)))
    print('max image abs value = ',np.max(np.abs(s.image.array)))
    np.testing.assert_almost_equal(star2.image.array, s.image.array, decimal=7)

    # size <= 0 is invalid
    np.testing.assert_raises(ValueError, piff.PixelGrid, du, 0)
    np.testing.assert_raises(ValueError, piff.PixelGrid, du, -32)

    # Check with init=zero
    mod = piff.PixelGrid(du, 32, interp, centered=False, init='zero')
    star = mod.initialize(s)
    # This one needs a few iterations, since zero is a pretty bad initial guess.
    for iter in range(3):
        star = mod.fit(star)
    star = psf.reflux(star)
    print('Flux when init=zero:', star.fit.flux)
    np.testing.assert_allclose(star.fit.flux, influx, rtol=1.e-3)

    # Check with init=delta
    mod = piff.PixelGrid(du, 32, interp, centered=False, init='delta')
    star = mod.initialize(s)
    star = mod.fit(star)
    star = psf.reflux(star)
    print('Flux when init=delta:', star.fit.flux)
    np.testing.assert_allclose(star.fit.flux, influx, rtol=1.e-3)

    # Check with fit_flux=True
    mod = piff.PixelGrid(du, 32, interp, centered=False, fit_flux=True)
    star = mod.initialize(star)
    star = mod.fit(star)
    print('Flux when fit_flux=True:', star.fit.flux, np.sum(star.fit.params))
    np.testing.assert_allclose(star.fit.flux, influx, rtol=1.e-3)
    np.testing.assert_allclose(np.sum(star.fit.params), 1, rtol=1.e-3)
    np.testing.assert_allclose(mod.getProfile(star.fit.params).flux, 1, rtol=1.e-3)

    star = star.withFlux(100 * influx)
    star = mod.initialize(star)
    star = mod.fit(star)
    print('Flux when fit_flux=True, star flux = 100X:', star.fit.flux, np.sum(star.fit.params))
    np.testing.assert_allclose(star.fit.flux, 100*influx, rtol=1.e-3)
    np.testing.assert_allclose(np.sum(star.fit.params), 0.01, rtol=1.e-3)
    np.testing.assert_allclose(mod.getProfile(star.fit.params).flux, 0.01, rtol=1.e-3)

    # Invalid init method raises an error
    mod = piff.PixelGrid(du, 32, interp, init='invalid')
    with np.testing.assert_raises(ValueError):
        mod.initialize(star)


@timer
def test_oversample():
    """Fit to oversampled data, decentered PSF.
    """
    influx = 150.
    du = 0.25
    nside = 64
    s = make_gaussian_data(2.0, 0.5, -0.25, influx, du=du, nside=nside)

    # Pixelized model with Lanczos 3 interp, coarser pix scale
    interp = 'Lanczos(3)'  # eval the string
    mod = piff.PixelGrid(2*du, nside//2, interp, centered=False)
    star = mod.initialize(s).withFlux(flux=np.sum(s.image.array))
    psf = piff.SimplePSF(mod, None)

    for i in range(2):
        star = mod.fit(star)
        star = psf.reflux(star)
        print('Flux after fit {:d}:'.format(i),star.fit.flux)
        np.testing.assert_almost_equal(star.fit.flux/influx, 1.0, decimal=3)

    # Residual image should be checkeboard from limitations of interpolator.
    # So only agree to 3 dp.
    star2 = mod.draw(star)
    #print('star2 image = ',star2.image.array)
    #print('star.image = ',s.image.array)
    #print('diff = ',star2.image.array-s.image.array)
    print('max image abs diff = ',np.max(np.abs(star2.image.array-s.image.array)))
    print('max image abs value = ',np.max(np.abs(s.image.array)))
    peak = np.max(np.abs(s.image.array))
    np.testing.assert_almost_equal(star2.image.array/peak, s.image.array/peak, decimal=3)


@timer
def test_center():
    """Fit with centroid free and PSF center constrained to an initially mis-registered PSF.
    """
    influx = 150.

    # Start with the centroid shift being an exact integer number of pixels, so the solution should
    # work out quite precisely.
    x0 = 1.0  # 2 pixels off from center.
    y0 = -1.0
    du = 0.5
    s = make_gaussian_data(1.7, x0, y0, influx, du=du)

    if __name__ == '__main__':
        logger = piff.config.setup_logger(2)
    else:
        logger = None
    # Want an odd-sized model when center=True
    mod = piff.PixelGrid(0.5, 21, centered=True, logger=logger)
    star = mod.initialize(s, logger=logger)
    psf = piff.SimplePSF(mod, None)
    star, = psf.initialize_flux_center([star])
    print('Flux, ctr after init:',star.fit.flux,star.fit.center)
    for i in range(4):
        star = mod.fit(star, logger=logger)
        print('Flux, ctr, chisq after fit {:d}:'.format(i),
              star.fit.flux, star.fit.center, star.fit.chisq)
        star = psf.reflux(star, logger=logger)
        print('Flux, ctr, chisq after reflux {:d}:'.format(i),
              star.fit.flux, star.fit.center, star.fit.chisq)

    np.testing.assert_allclose(star.fit.flux, influx, rtol=1.e-2)
    np.testing.assert_allclose(star.fit.center[0], x0, rtol=5.e-3)
    np.testing.assert_allclose(star.fit.center[1], y0, rtol=5.e-3)

    # Residual image when done should be dominated by structure off the edge of the fitted region.
    mask = star.weight.array > 0
    # This comes out fairly close, but only 2 dp of accuracy, compared to 3 above.
    star2 = mod.draw(star)
    print('max image abs diff = ',np.max(np.abs(star2.image.array-s.image.array)))
    print('max image abs value = ',np.max(np.abs(s.image.array)))
    peak = np.max(np.abs(s.image.array[mask]))
    np.testing.assert_almost_equal(star2.image.array[mask]/peak, s.image.array[mask]/peak,
                                   decimal=2)

    # Repeat with the centroid shift not an integer number of pixels.
    # be more exact.
    x0 = 0.6
    y0 = -0.4
    du = 0.7
    s = make_gaussian_data(2.0, x0, y0, influx, du=du)

    mod = piff.PixelGrid(0.8, 27, centered=True)
    star = mod.initialize(s)
    psf = piff.SimplePSF(mod, None)
    star, = psf.initialize_flux_center([star])
    print('Flux, ctr after reflux:',star.fit.flux,star.fit.center)
    for i in range(3):
        star = mod.fit(star)
        print('Flux, ctr, chisq after fit {:d}:'.format(i),
              star.fit.flux, star.fit.center, star.fit.chisq)
        star = psf.reflux(star)
        print('Flux, ctr, chisq after reflux {:d}:'.format(i),
              star.fit.flux, star.fit.center, star.fit.chisq)

    np.testing.assert_allclose(star.fit.flux, influx, rtol=5.e-3)
    np.testing.assert_allclose(star.fit.center[0], x0, rtol=5.e-3)
    np.testing.assert_allclose(star.fit.center[1], y0, rtol=5.e-3)

    # Residual image when done should be dominated by structure off the edge of the fitted region.
    mask = star.weight.array > 0
    star2 = mod.draw(star)
    print('max image abs diff = ',np.max(np.abs(star2.image.array-s.image.array)))
    print('max image abs value = ',np.max(np.abs(s.image.array)))
    peak = np.max(np.abs(s.image.array[mask]))
    np.testing.assert_almost_equal(star2.image.array[mask]/peak, s.image.array[mask]/peak,
                                   decimal=2)


@timer
def test_interp():
    """First test of use with interpolator.  Make a bunch of noisy
    versions of the same PSF, interpolate them with constant interp
    to get an average PSF
    """
    if __name__ == '__main__':
        npos = 10
        size = 25
    else:
        npos = 5
        size = 15

    # Pixelized model with Lanczos 3 interpolation, slightly smaller than data
    # than the data
    pixinterp = piff.Lanczos(3)
    mod = piff.PixelGrid(0.5, size, pixinterp)

    # Interpolator will be simple mean
    interp = piff.Polynomial(order=0)

    # Draw stars on a 2d grid of "focal plane" with 0<=u,v<=1
    positions = np.linspace(0.,1.,npos)
    influx = 150.
    stars = []
    rng = galsim.BaseDeviate(1234)
    for u in positions:
        for v in positions:
            # Draw stars in focal plane positions around a unit ring
            s = make_gaussian_data(1.0, 0., 0., influx, noise=0.1, du=0.5, fpu=u, fpv=v, rng=rng)
            s = mod.initialize(s)
            stars.append(s)

    # Also store away a noiseless copy of the PSF, origin of focal plane
    s0 = make_gaussian_data(1.0, 0., 0., influx, du=0.5)
    s0 = mod.initialize(s0)

    # Polynomial doesn't need this, but it should work nonetheless.
    interp.initialize(stars, transform_params=mod.transform_params,
                      reconstruct_params=mod.reconstruct_params)

    psf = piff.SimplePSF(mod, interp)
    stars = psf.initialize_flux_center(stars)

    # Iterate solution using interpolator
    for iteration in range(3):
        # Refit PSFs star by star:
        for i,s in enumerate(stars):
            stars[i] = mod.fit(s)
        # Run the interpolator
        interp.solve(stars, transform_params=mod.transform_params)
        # Install interpolator solution into each
        # star, recalculate flux, report chisq
        chisq = 0.
        dof = 0
        for i,s in enumerate(stars):
            s = interp.interpolate(s, reconstruct_params=mod.reconstruct_params)
            s = psf.reflux(s)
            chisq += s.fit.chisq
            dof += s.fit.dof
            stars[i] = s
        print('iteration',iteration,'chisq=',chisq, 'dof=',dof)

    # Now use the interpolator to produce a noiseless rendering
    s1 = interp.interpolate(s0, reconstruct_params=mod.reconstruct_params)
    s1 = psf.reflux(s1)
    assert interp.nparam == size**2-2
    for fitted in stars + [s1]:
        profile = mod.getProfile(fitted.fit.params)
        np.testing.assert_allclose([profile.centroid.x, profile.centroid.y], 0., atol=1.e-12)
    print('Flux, ctr after interpolation: ',s1.fit.flux, s1.fit.center, s1.fit.chisq)
    np.testing.assert_almost_equal(s1.fit.flux/influx, 1.0, decimal=2)

    s1 = mod.draw(s1)
    print('max image abs diff = ',np.max(np.abs(s1.image.array-s0.image.array)))
    print('max image abs value = ',np.max(np.abs(s0.image.array)))
    peak = np.max(np.abs(s0.image.array))
    np.testing.assert_almost_equal(s1.image.array/peak, s0.image.array/peak, decimal=2)


@timer
def test_basis_interp():
    """Test BasisInterp class
    """
    # Most of the correctness tests are interspersed with the PixelGrid tests, since they
    # are pretty coupled, at least in terms of how they were developed.
    # Here we just check some interface details about the base class.

    # Users shouldn't ever make a BasisInterp base class directly.
    # But it's not actually an error until they try to do something non-trivial.
    basis = piff.BasisInterp()
    assert not basis.solver == "qr"
    assert basis.q == None

    np.testing.assert_raises(NotImplementedError, basis.basis, None)
    np.testing.assert_raises(NotImplementedError, basis.constant)

    # The BaisPolynomial class is the real thing that gets made in practice
    basis = piff.BasisPolynomial(order=0)
    assert not basis.solver == "qr"

    # Test exeption of API:
    with np.testing.assert_raises(ValueError):
        basis = piff.BasisPolynomial(order=2, solver="42")

    with np.testing.assert_raises(NotImplementedError):
        basis = piff.BasisPolynomial(order=2, solver="cpp", use_qr=True)

    star = make_gaussian_data(2.0, 0., 0., flux=100, du=0.2, fpu=2, fpv=3)
    assert star.u == 2
    assert star.v == 3
    assert basis.basis(star) == [1]  # order=0 is just a constant == u^0 v^0

    # Invalid to do much of anything without initializing.
    np.testing.assert_raises(RuntimeError, basis.solve, [star])
    np.testing.assert_raises(RuntimeError, basis.interpolate, star)
    file_name = os.path.join('output','test_basis_interp.fits')
    with piff.writers.FitsWriter.open(file_name) as w:
        with np.testing.assert_raises(RuntimeError):
            basis.write(w, 'basis')

    # Other options for order
    basis = piff.BasisPolynomial(order=2)
    print('basis = ',basis.basis(star))
    np.testing.assert_equal(basis.basis(star), [1, 3, 9, 2, 6, 4])
    basis = piff.BasisPolynomial(order=[2,2])
    print('basis = ',basis.basis(star))
    np.testing.assert_equal(basis.basis(star), [1, 3, 9, 2, 6, 4])
    basis = piff.BasisPolynomial(order=[2,2], max_order=2)
    print('basis = ',basis.basis(star))
    np.testing.assert_equal(basis.basis(star), [1, 3, 9, 2, 6, 4])
    basis = piff.BasisPolynomial(order=[2,2], max_order=4)
    np.testing.assert_equal(basis.basis(star), [1, 3, 9, 2, 6, 18, 4, 12, 36])
    basis = piff.BasisPolynomial(order=[2,2], max_order=3)
    np.testing.assert_equal(basis.basis(star), [1, 3, 9, 2, 6, 18, 4, 12])

    np.testing.assert_raises(ValueError, piff.BasisPolynomial, order=[3,3,3])
    np.testing.assert_raises(ValueError, piff.BasisPolynomial, order=[-1,0])
    np.testing.assert_raises(ValueError, piff.BasisPolynomial, order=[-4,-1])
    np.testing.assert_raises(ValueError, piff.BasisPolynomial, order=-2)

    # pcg is a valid solver, but not compatible with use_qr.
    basis = piff.BasisPolynomial(order=2, solver="pcg", pcg_tol=1.e-10, pcg_max_iter=50)
    assert basis.solver == "pcg"
    assert basis.pcg_tol == 1.e-10
    assert basis.pcg_max_iter == 50
    assert basis.kwargs['pcg_tol'] == 1.e-10
    with np.testing.assert_raises(NotImplementedError):
        basis = piff.BasisPolynomial(order=2, solver="pcg", use_qr=True)
    # The pcg options can be given in a config dict as well.
    config = {'type': 'BasisPolynomial', 'order': 2, 'solver': 'pcg', 'pcg_tol': 1.e-9,
              'pcg_max_iter': 77}
    basis = piff.Interp.process(config)
    assert basis.solver == "pcg"
    assert basis.pcg_tol == 1.e-9
    assert basis.pcg_max_iter == 77
    # The pcg options are not written for other solvers.
    basis = piff.BasisPolynomial(order=2, solver="cpp")
    assert 'pcg_tol' not in basis.kwargs


def _make_quadratic_stars(nstars, npix, nparams, rng, A0=None):
    """Make stars with random (A, b) design matrices, as left by Model.chisq, for testing
    the BasisInterp solvers without running a full PSF fit.
    """
    stars = []
    for i in range(nstars):
        x, y = rng.uniform(0., 4000., 2)
        color = rng.uniform(0., 2.)
        target = piff.Star.makeTarget(x=x, y=y, scale=0.2, stamp_size=5,
                                      properties={'color': color})
        if A0 is None:
            A = rng.normal(size=(npix, nparams))
        else:
            # Realistic case: similar design matrices up to a scale and a small perturbation.
            A = rng.uniform(0.3, 3.) * (A0 + 0.3 * rng.normal(size=(npix, nparams)))
        b = rng.normal(size=npix)
        fit = piff.StarFit(np.zeros(nparams), A=np.asfortranarray(A), b=b)
        stars.append(piff.Star(target.data, fit))
    return stars


@timer
def test_pcg_solver():
    """Test the pcg solver against the direct solvers on small random problems.
    """
    rng = np.random.RandomState(1234)
    nstars, npix, nparams = 40, 60, 20
    A0 = rng.normal(size=(npix, nparams))
    stars = _make_quadratic_stars(nstars, npix, nparams, rng, A0=A0)

    # Use pixel coordinates with a 4th order polynomial and a linear color term, like Rubin.
    # The basis values then span many orders of magnitude (x^4 with x ~ 4000).
    results = {}
    for solver in ['scipy', 'cpp', 'pcg']:
        interp = piff.BasisPolynomial(order=[4,4,1], keys=['x','y','color'], solver=solver)
        interp.initialize(stars)
        interp.solve(stars)
        results[solver] = interp.q.copy()
        if solver == 'pcg':
            print('pcg iterations = ', interp.last_cg_iterations)
            print('pcg residual = ', interp.last_cg_residual)
            assert not interp.last_pcg_fallback
            assert 0 < interp.last_cg_iterations <= interp.pcg_max_iter
            assert interp.last_cg_residual < interp.pcg_tol
    print('nq = ', results['pcg'].size)
    scale = np.max(np.abs(results['scipy']))
    np.testing.assert_allclose(results['cpp'], results['scipy'], rtol=0, atol=1.e-8 * scale)
    np.testing.assert_allclose(results['pcg'], results['scipy'], rtol=0, atol=1.e-8 * scale)
    # The data-space predictions A_i q K_i should agree even better.
    for s in stars:
        K = interp.basis(s)
        pred_pcg = s.fit.A.dot(results['pcg'].dot(K))
        pred_ref = s.fit.A.dot(results['scipy'].dot(K))
        np.testing.assert_allclose(pred_pcg, pred_ref, rtol=0, atol=1.e-9 * np.max(np.abs(pred_ref)))

    # Totally unrelated design matrices are a hard case for the Kronecker preconditioner,
    # but CG still converges (in at most nq iterations in exact arithmetic).
    stars2 = _make_quadratic_stars(nstars, npix, nparams, rng)
    interp = piff.BasisPolynomial(order=2, keys=['x','y'], solver='pcg')
    interp.initialize(stars2)
    interp.solve(stars2)
    print('pcg iterations (random A) = ', interp.last_cg_iterations)
    assert not interp.last_pcg_fallback
    ref = piff.BasisPolynomial(order=2, keys=['x','y'], solver='scipy')
    ref.initialize(stars2)
    ref.solve(stars2)
    scale = np.max(np.abs(ref.q))
    np.testing.assert_allclose(interp.q, ref.q, rtol=0, atol=1.e-8 * scale)

    # If CG doesn't converge in time, pcg falls back to the cpp solver, so the answer is
    # identical to that solver.
    interp = piff.BasisPolynomial(order=[4,4,1], keys=['x','y','color'], solver='pcg',
                                  pcg_max_iter=2)
    interp.initialize(stars)
    with CaptureLog() as cl:
        interp.solve(stars, logger=cl.logger)
    assert 'did not converge' in cl.output
    assert interp.last_pcg_fallback
    np.testing.assert_array_equal(interp.q, results['cpp'])

    # Too few stars for the polynomial makes the whitening fail; also falls back.
    few = stars[:5]
    interp = piff.BasisPolynomial(order=[4,4,1], keys=['x','y','color'], solver='pcg')
    interp.initialize(few)
    with CaptureLog() as cl:
        interp.solve(few, logger=cl.logger)
    assert interp.last_pcg_fallback
    ref = piff.BasisPolynomial(order=[4,4,1], keys=['x','y','color'], solver='cpp')
    ref.initialize(few)
    ref.solve(few)
    np.testing.assert_array_equal(interp.q, ref.q)

    # Fully masked stars (A = 0) are fine.
    masked = _make_quadratic_stars(nstars, npix, nparams, rng, A0=A0)
    masked[3] = piff.Star(masked[3].data, piff.StarFit(np.zeros(nparams),
                                                       A=np.zeros((0, nparams), order='F'),
                                                       b=np.zeros(0)))
    results = {}
    for solver in ['cpp', 'pcg']:
        interp = piff.BasisPolynomial(order=2, keys=['x','y'], solver=solver)
        interp.initialize(masked)
        interp.solve(masked)
        results[solver] = interp.q.copy()
    assert not interp.last_pcg_fallback
    scale = np.max(np.abs(results['cpp']))
    np.testing.assert_allclose(results['pcg'], results['cpp'], rtol=0, atol=1.e-8 * scale)

    # A zero right-hand side gives no update.
    zero = [piff.Star(s.data, piff.StarFit(np.zeros(nparams), A=s.fit.A, b=np.zeros(npix)))
            for s in stars]
    interp = piff.BasisPolynomial(order=2, keys=['x','y'], solver='pcg')
    interp.initialize(zero)
    q0 = interp.q.copy()
    interp.solve(zero)
    np.testing.assert_array_equal(interp.q, q0)

    # The matrix-free code path (used when the alpha matrices would take too much memory)
    # gives the same answer.
    try:
        piff.BasisInterp.pcg_alpha_memory_budget = 0
        interp = piff.BasisPolynomial(order=[4,4,1], keys=['x','y','color'], solver='pcg')
        interp.initialize(stars)
        interp.solve(stars)
    finally:
        piff.BasisInterp.pcg_alpha_memory_budget = 5.e8
    assert not interp.last_pcg_fallback
    ref = piff.BasisPolynomial(order=[4,4,1], keys=['x','y','color'], solver='pcg')
    ref.initialize(stars)
    ref.solve(stars)
    scale = np.max(np.abs(ref.q))
    np.testing.assert_allclose(interp.q, ref.q, rtol=0, atol=1.e-10 * scale)

    # Stars carrying a design cache instead of A, b (cf. PixelGrid cache_design=True) give
    # the same answer: alpha = flux^2 alpha0, beta = flux (c - flux/sum(p) alpha0 p).
    # Here b = sqrt(w) (data - model) with model = A0 p flux / sum(p), so we build a cache
    # whose beta reproduces A^T b for the chosen flux and params.
    def _cached_star(s, flux, params):
        A0 = s.fit.A / flux
        c = A0.T.dot(s.fit.b) + A0.T.dot(A0.dot(params)) * flux / np.sum(params)
        cache = piff.pixelgrid.PixelGridDesignCache(
            s.data, (0.,0.), nparams, None, None, A0.T.dot(A0), c, 0., npix,
            np.zeros((0, nparams)), np.zeros(0), npix)
        fit = piff.StarFit(params, flux=flux, A=None, b=None, design_cache=cache)
        return piff.Star(s.data, fit)
    cached = [_cached_star(s, flux, params) for s, flux, params in
              zip(stars, rng.uniform(0.5, 2., nstars), rng.uniform(0.1, 1., (nstars, nparams)))]
    for s, c in zip(stars, cached):
        np.testing.assert_allclose(c.fit.alpha, s.fit.alpha, rtol=0,
                                   atol=1.e-12 * np.max(np.abs(s.fit.alpha)))
        np.testing.assert_allclose(c.fit.beta, s.fit.beta, rtol=0,
                                   atol=1.e-12 * np.max(np.abs(s.fit.beta)))
    # (initialize sets q from the stars' params, which are not zero here, so compare dq.)
    interp = piff.BasisPolynomial(order=[4,4,1], keys=['x','y','color'], solver='pcg')
    interp.initialize(cached)
    q0 = interp.q.copy()
    interp.solve(cached)
    assert not interp.last_pcg_fallback
    np.testing.assert_allclose(interp.q - q0, ref.q, rtol=0, atol=1.e-10 * scale)
    # A mix of cached and explicit stars works too.
    mixed = [c if i % 2 else s for i, (s, c) in enumerate(zip(stars, cached))]
    interp = piff.BasisPolynomial(order=[4,4,1], keys=['x','y','color'], solver='pcg')
    interp.initialize(mixed)
    q0 = interp.q.copy()
    interp.solve(mixed)
    np.testing.assert_allclose(interp.q - q0, ref.q, rtol=0, atol=1.e-10 * scale)
    # The direct solvers need the explicit A.
    for solver in ['cpp', 'qr']:
        interp = piff.BasisPolynomial(order=[4,4,1], keys=['x','y','color'], solver=solver)
        interp.initialize(cached)
        with np.testing.assert_raises(ValueError):
            interp.solve(cached)
    # Non-convergence with cached stars raises PCGFallbackNeeded rather than silently
    # falling back (SimplePSF catches it and rebuilds the explicit matrices).
    interp = piff.BasisPolynomial(order=[4,4,1], keys=['x','y','color'], solver='pcg',
                                  pcg_max_iter=2)
    interp.initialize(cached)
    with np.testing.assert_raises(piff.basis_interp.PCGFallbackNeeded):
        interp.solve(cached)
    assert interp.last_pcg_fallback


@timer
def test_cache_design():
    """PixelGrid(cache_design=True) must reproduce the explicit chisq / solve / reflux results.
    """
    _check_cache_design(True)


@timer
def test_cache_design_separable():
    """Same as test_cache_design for PixelGrid(cache_design='separable').
    """
    _check_cache_design('separable')


def _check_cache_design(cache_design):
    import pickle
    rng = galsim.BaseDeviate(4321)
    # Stamps (32 pixels) bigger than the grid (15 x 0.5 = 7.5 -> maxuv = 4.0 = 8 pixels), so
    # there are pixels with non-zero weight outside the fitting mask.
    nside = 32
    stars = []
    for u0, v0, flux in [(0., 0., 200.), (0.3, -0.2, 500.), (-0.4, 0.1, 50.), (0.1, 0.1, 1000.)]:
        stars.append(make_gaussian_data(1.2, u0, v0, flux, du=0.5, noise=0.1, rng=rng,
                                        nside=nside))
    # Zero-weight pixels inside and outside the mask.
    stars[0].weight.array[14:16, 10:12] = 0
    stars[0].weight.array[0:2, :] = 0
    # A float32 image.
    s = stars[1]
    img32 = galsim.Image(s.image, dtype=np.float32)
    stars[1] = piff.Star(s.data.withNew(image=img32), s.fit)
    mod_ref = piff.PixelGrid(0.5, 15, galsim.Lanczos(3), centered=False)
    mod = piff.PixelGrid(0.5, 15, galsim.Lanczos(3), centered=False, cache_design=cache_design)
    interp = piff.BasisPolynomial(order=1, solver='pcg')
    psf_ref = piff.SimplePSF(mod_ref, interp)
    psf = piff.SimplePSF(mod, interp)
    stars = psf_ref.initialize_flux_center(stars)
    stars = [mod_ref.initialize(s) for s in stars]
    # A fully masked star (masked after the initialization, which needs some pixels).
    s = make_gaussian_data(1.2, 0., 0., 100., du=0.5, noise=0.1, rng=rng, nside=nside)
    s = mod_ref.initialize(s)
    s.weight.array[:] = 0
    stars.append(s)
    # Perturb the parameters so sum(p) != 1 and they are not just the initial Gaussian.
    for s in stars:
        p = s.fit.params * 1.1
        p[::7] += 0.01 * p.max()
        s.fit.updateParams(p)

    def check_same(s_cached, s_ref, tol=1.e-8):
        # Note: the explicit path draws the model in the image's dtype, so for a float32
        # image its chisq and b carry float32 rounding, while the cache always uses doubles.
        # Hence the looser tolerance for that star.
        assert s_cached.fit.A is None
        assert s_cached.fit.b is None
        assert s_cached.fit.design_cache is not None
        assert s_ref.fit.A is not None
        assert s_cached.fit.dof == s_ref.fit.dof
        np.testing.assert_allclose(s_cached.fit.chisq, s_ref.fit.chisq, rtol=tol)
        scale = np.max(np.abs(s_ref.fit.alpha))
        np.testing.assert_allclose(s_cached.fit.alpha, s_ref.fit.alpha, rtol=0, atol=1.e-12*scale)
        scale = np.max(np.abs(s_ref.fit.beta))
        np.testing.assert_allclose(s_cached.fit.beta, s_ref.fit.beta, rtol=0,
                                   atol=max(tol, 1.e-12)*scale)

    for s in stars:
        tol = 1.e-6 if s.image.array.dtype == np.float32 else 1.e-8
        s_ref = mod_ref.chisq(s)
        s_cached = mod.chisq(s)
        check_same(s_cached, s_ref, tol)
        print('chisq: ', s_ref.fit.chisq, s_cached.fit.chisq, s_ref.fit.dof)

        # A flux change hits the same cache, and matches a fresh explicit calculation.
        s2 = s_cached.withFlux(s_cached.fit.flux * 1.7)
        s2_cached = mod.chisq(s2)
        assert s2_cached.fit.design_cache is s_cached.fit.design_cache
        check_same(s2_cached, mod_ref.chisq(s2), tol)

        # Reflux without drawing matches PSF.reflux.
        r_ref = psf_ref.reflux(s_ref)
        r = psf.reflux(s_cached)
        assert r.fit.design_cache is s_cached.fit.design_cache
        np.testing.assert_allclose(r.fit.flux, r_ref.fit.flux, rtol=1.e-12)
        np.testing.assert_allclose(r.fit.chisq, r_ref.fit.chisq, rtol=tol)
        assert r.fit.dof == r_ref.fit.dof
        assert r.fit.center == r_ref.fit.center
        print('reflux: ', r_ref.fit.flux, r.fit.flux, r_ref.fit.chisq, r.fit.chisq)
        # And the next chisq after reflux still uses the cache.
        assert mod.chisq(r).fit.design_cache is s_cached.fit.design_cache

        # Invalidation: a different center, new weights (addPoisson with a gain), or a new
        # data object (flag_if) rebuild the cache, with the right answer.
        s3 = piff.Star(s_cached.data, s_cached.fit.withNew(center=(0.1, -0.05)))
        s3_cached = mod.chisq(s3)
        assert s3_cached.fit.design_cache is not s_cached.fit.design_cache
        check_same(s3_cached, mod_ref.chisq(s3), tol)
        s4 = s_cached.addPoisson(gain=2.)
        assert s4.data is not s_cached.data
        s4_cached = mod.chisq(s4)
        assert s4_cached.fit.design_cache is not s_cached.fit.design_cache
        check_same(s4_cached, mod_ref.chisq(s4), tol)
        s5 = s_cached.flag_if(True)
        s5_cached = mod.chisq(s5)
        assert s5_cached.fit.design_cache is not s_cached.fit.design_cache
        check_same(s5_cached, mod_ref.chisq(s5), tol)

        # The cache is not pickled.
        assert pickle.loads(pickle.dumps(s_cached)).fit.design_cache is None

        # Explicit A, b on request (used by PixelGrid.fit), bitwise equal to the reference.
        s6 = mod.chisq(s_cached, _explicit=True)
        np.testing.assert_array_equal(s6.fit.A, s_ref.fit.A)
        np.testing.assert_array_equal(s6.fit.b, s_ref.fit.b)
        assert s6.fit.chisq == s_ref.fit.chisq
        if s.fit.dof is None or np.count_nonzero(s.weight.array) > 0:
            f_ref = mod_ref.fit(s)
            f = mod.fit(s)
            np.testing.assert_array_equal(f.fit.params, f_ref.fit.params)
            np.testing.assert_array_equal(f.fit.params_var, f_ref.fit.params_var)

    # A convert_func bypasses the cache (and gives the usual explicit A).
    s = stars[2]
    s_conv = mod.chisq(s, convert_func=lambda prof: prof)
    assert s_conv.fit.A is not None
    s_conv_ref = mod_ref.chisq(s, convert_func=lambda prof: prof)
    np.testing.assert_array_equal(s_conv.fit.A, s_conv_ref.fit.A)

    # centered=True ignores cache_design (with a warning), and gives the explicit A.
    with CaptureLog(1) as cl:
        mod_c = piff.PixelGrid(0.5, 15, galsim.Lanczos(3), centered=True, cache_design=True,
                               logger=cl.logger)
    assert 'ignored' in cl.output
    mod_c_ref = piff.PixelGrid(0.5, 15, galsim.Lanczos(3), centered=True)
    s = mod_c_ref.initialize(stars[2])
    sc = mod_c.chisq(s)
    sc_ref = mod_c_ref.chisq(s)
    assert sc.fit.A is not None
    np.testing.assert_array_equal(sc.fit.A, sc_ref.fit.A)
    np.testing.assert_array_equal(sc.fit.b, sc_ref.fit.b)
    assert mod_c.reflux_from_cache(sc) is None

    # The cache needs the pcg solver.
    psf_bad = piff.SimplePSF(mod, piff.BasisPolynomial(order=1, solver='scipy'))
    with np.testing.assert_raises(ValueError):
        psf_bad.initialize_params(stars)
    # But a non-basis interpolator is fine (it uses PixelGrid.fit, which is explicit).
    psf_poly = piff.SimplePSF(mod, piff.Polynomial(order=0))
    psf_poly.initialize_params(stars)

    # A full fit (with outlier rejection) gives the same PSF as the explicit path, with the
    # same iterations and outlier decisions.  The stars have no gain, so the weights are
    # constant and the caches survive the whole fit.
    stars = []
    rng = galsim.BaseDeviate(1111)
    for u in np.linspace(0., 1., 4):
        for v in np.linspace(0., 1., 4):
            flux = 100. + 900. * (u + v) / 2.
            s = make_gaussian_data(1.0 + 0.1*u, 0.1*v, -0.1*u, flux, noise=0.1, du=0.5,
                                   fpu=u, fpv=v, rng=rng, nside=nside)
            stars.append(s)
    # One star with a different (wrong) shape, to be rejected.
    stars[5] = make_gaussian_data(1.6, 0., 0., 500., noise=0.1, du=0.5, fpu=0.25, fpv=0.5,
                                  rng=rng, nside=nside)
    results = {}
    for cache in [False, cache_design]:
        mod = piff.PixelGrid(0.5, 15, galsim.Lanczos(3), centered=False, cache_design=cache)
        # (A small pcg_precond_nstars so the subset preconditioner is exercised.)
        interp = piff.BasisPolynomial(order=1, keys=['u','v'], solver='pcg',
                                      pcg_precond_nstars=5)
        outliers = piff.ChisqOutliers(nsigma=4, max_remove=1)
        psf = piff.SimplePSF(mod, interp, outliers=[outliers], max_iter=10)
        with CaptureLog(2) as cl:
            psf.fit(stars, logger=cl.logger)
        assert 'did not converge' not in cl.output
        print('cache_design=%s: niter=%d nremoved=%d chisq=%f dof=%d' % (
            cache, psf.niter, psf.nremoved, psf.chisq, psf.dof))
        # No cache is left on the stars after the fit.
        assert all(s.fit.design_cache is None for s in psf.stars)
        assert all((s.fit.A is None) == bool(cache) for s in psf.stars if not s.is_flagged)
        target = make_gaussian_data(1.05, 0., 0., 100., du=0.5, fpu=0.5, fpv=0.5, nside=nside)
        results[cache] = (psf.drawStar(target).image.array, psf.interp.q.copy(), psf.niter,
                          psf.nremoved, [s.is_flagged for s in psf.stars], psf.chisq, psf.dof)
    assert psf.nremoved >= 1
    res = results[cache_design]
    np.testing.assert_allclose(res[0], results[False][0], rtol=1.e-7)
    scale = np.max(np.abs(results[False][1]))
    np.testing.assert_allclose(res[1], results[False][1], rtol=0, atol=1.e-8*scale)
    assert res[2:5] == results[False][2:5]
    np.testing.assert_allclose(res[5], results[False][5], rtol=1.e-8)
    assert res[6] == results[False][6]


@timer
def test_separable_design():
    """The C++ separable design kernels against the explicit design matrix.
    """
    from piff._piff import SeparableDesign, apply_alpha_batch
    rng = galsim.BaseDeviate(2468)
    # A stamp larger than the grid, so some windows are clipped at the grid edges and some
    # pixels (outside the mask, but we feed them anyway) lie outside the grid support.
    nside = 40
    mod = piff.PixelGrid(0.3, 17, galsim.Lanczos(5), centered=False)
    stars = []
    for u0, v0, flux in [(0., 0., 200.), (0.37, -0.21, 500.), (-0.44, 0.13, 50.)]:
        s = make_gaussian_data(1.0, u0, v0, flux, du=0.3, noise=0.1, rng=rng, nside=nside)
        s = mod.initialize(s)
        stars.append(s)
    designs = []
    ys = []
    for s in stars:
        data, weight, u, v = s.data.getDataVector()
        u0, v0 = s.fit.center
        u = u - u0
        v = v - v0
        flux_scaling = s.data.pixel_area / mod.pixel_area
        uwt, vwt, ui, vi = mod._design_factors(u, v, flux_scaling)
        A_py = mod._unweighted_design_python(uwt, vwt, ui, vi)
        A_cpp = mod._unweighted_design(u, v, flux_scaling)
        # The C++ fill is bitwise the Python fill.
        np.testing.assert_array_equal(A_cpp, A_py)
        assert A_cpp.flags['F_CONTIGUOUS']
        assert np.any(np.all(A_py == 0, axis=1))  # some rows outside the support

        w = weight * (1. + 0.1 * np.arange(len(weight)) % 3)  # non-uniform weights
        d = SeparableDesign(uwt, vwt, ui, vi, w, mod.size, mod._origin)
        assert d.npix == len(u)
        assert d.nparams == mod.size**2
        assert d.nk == 10
        assert d.nbytes < A_py.nbytes / 5
        np.testing.assert_array_equal(d.weights, w)
        np.testing.assert_array_equal(d.design(), A_py)
        alpha0 = (A_py * w[:, np.newaxis]).T.dot(A_py)
        p = s.fit.params * (1. + 0.3 * np.sin(np.arange(mod.size**2)))
        r = np.cos(np.arange(len(u)) / 7.)
        np.testing.assert_allclose(d.forward(p), A_py.dot(p), rtol=1.e-13, atol=1.e-13)
        np.testing.assert_allclose(d.adjoint(r), A_py.T.dot(r), rtol=1.e-13, atol=1.e-13)
        np.testing.assert_allclose(d.quad(p), p.dot(alpha0.dot(p)), rtol=1.e-12)
        np.testing.assert_allclose(d.trace(), np.trace(alpha0), rtol=1.e-12)
        np.testing.assert_allclose(d.apply_alpha(p, 1.7), 1.7 * alpha0.dot(p), rtol=1.e-12,
                                   atol=1.e-12 * np.max(np.abs(alpha0.dot(p))))
        # Bad inputs
        with np.testing.assert_raises(ValueError):
            d.forward(p[:-1])
        with np.testing.assert_raises(ValueError):
            d.adjoint(r[:-1])
        with np.testing.assert_raises(ValueError):
            SeparableDesign(uwt, vwt[:-1], ui, vi, w, mod.size, mod._origin)
        with np.testing.assert_raises(ValueError):
            SeparableDesign(uwt[:, :-1], vwt[:, :-1], ui, vi, w, mod.size, mod._origin)
        with np.testing.assert_raises(ValueError):
            SeparableDesign(uwt, vwt, ui, vi, w[:-1], mod.size, mod._origin)
        with np.testing.assert_raises(ValueError):
            SeparableDesign(uwt, vwt, ui, vi, w, 0, mod._origin)
        designs.append((d, alpha0))
        ys.append(p)

    # The batched operator used by the pcg solver.
    YT = np.array(ys)
    scales = np.array([1., 2.5, 0.3])
    ZT = apply_alpha_batch([d for d, _ in designs], scales, YT)
    for i, (d, alpha0) in enumerate(designs):
        np.testing.assert_allclose(ZT[i], scales[i] * alpha0.dot(YT[i]), rtol=1.e-12,
                                   atol=1.e-12 * np.max(np.abs(alpha0.dot(YT[i]))))
    with np.testing.assert_raises(ValueError):
        apply_alpha_batch([d for d, _ in designs], scales[:-1], YT)
    with np.testing.assert_raises(ValueError):
        apply_alpha_batch([d for d, _ in designs], scales, YT[:-1])

    # A window size without a compiled template (Lanczos(17) -> 34) uses the generic kernel.
    mod2 = piff.PixelGrid(0.3, 17, galsim.Lanczos(17), centered=False)
    s = mod2.initialize(stars[1])
    data, weight, u, v = s.data.getDataVector()
    u0, v0 = s.fit.center
    uwt, vwt, ui, vi = mod2._design_factors(u - u0, v - v0, 1.)
    A_py = mod2._unweighted_design_python(uwt, vwt, ui, vi)
    d = SeparableDesign(uwt, vwt, ui, vi, weight, mod2.size, mod2._origin)
    assert d.nk == 34
    np.testing.assert_array_equal(d.design(), A_py)
    p = s.fit.params
    alpha0 = (A_py * weight[:, np.newaxis]).T.dot(A_py)
    np.testing.assert_allclose(d.apply_alpha(p), alpha0.dot(p), rtol=1.e-12,
                               atol=1.e-12 * np.max(np.abs(alpha0.dot(p))))

    # Option validation and the cache classes.
    with np.testing.assert_raises(ValueError):
        piff.PixelGrid(0.3, 17, cache_design='bogus')
    mod_a = piff.PixelGrid(0.3, 17, galsim.Lanczos(5), centered=False, cache_design='alpha')
    mod_s = piff.PixelGrid(0.3, 17, galsim.Lanczos(5), centered=False, cache_design='separable')
    assert mod_a._cache_design == 'alpha'
    assert mod_s._cache_design == 'separable'
    assert 'cache_design' not in mod_s.kwargs
    sa = mod_a.chisq(stars[0])
    ss = mod_s.chisq(stars[0])
    assert isinstance(ss.fit.design_cache, piff.pixelgrid.SeparablePixelGridDesignCache)
    assert not isinstance(sa.fit.design_cache, piff.pixelgrid.SeparablePixelGridDesignCache)
    assert ss.fit.design_cache.nbytes < sa.fit.design_cache.nbytes / 5
    np.testing.assert_allclose(ss.fit.design_cache.alpha0, sa.fit.design_cache.alpha0,
                               rtol=0, atol=1.e-12 * np.max(np.abs(sa.fit.design_cache.alpha0)))
    np.testing.assert_allclose(ss.fit.chisq, sa.fit.chisq, rtol=1.e-10)
    # A model with a different cache mode does not accept the other's cache.
    assert not ss.fit.design_cache.is_valid_for(ss, mod_a._cache_signature)
    assert mod_a.chisq(ss).fit.design_cache is not ss.fit.design_cache

    # pcg_precond_nstars: config parsing and kwargs (only written when non-default).
    config = {'type': 'BasisPolynomial', 'order': 1, 'solver': 'pcg', 'pcg_precond_nstars': 7}
    interp = piff.Interp.process(config)
    assert interp.pcg_precond_nstars == 7
    assert interp.kwargs['pcg_precond_nstars'] == 7
    interp = piff.BasisPolynomial(order=1, solver='pcg')
    assert interp.pcg_precond_nstars == 50
    assert 'pcg_precond_nstars' not in interp.kwargs


@timer
def test_missing():
    """Next: fit mean PSF to multiple images, with missing pixels.
    """
    if __name__ == '__main__':
        bad_frac = 0.1
        size = 25
        interps = [piff.Polynomial(order=0), piff.BasisPolynomial(order=0)]
    else:
        bad_frac = 0.05
        size = 15
        # The Polynomial interpolator works, but it's slow.  For the nosetests runs, skip it.
        interps = [piff.BasisPolynomial(order=0)]

    # Pixelized model with Lanczos 3 interpolation, slightly smaller than data
    # than the data
    pixinterp = piff.Lanczos(3)
    mod = piff.PixelGrid(0.5, size, pixinterp, centered=False)
    psf = piff.SimplePSF(mod, None)

    # Draw stars on a 2d grid of "focal plane" with 0<=u,v<=1
    positions = np.linspace(0.,1.,4)
    influx = 150.
    stars = []
    np_rng = np.random.RandomState(1234)
    rng = galsim.BaseDeviate(1234)
    for u in positions:
        for v in positions:
            # Draw stars in focal plane positions around a unit ring
            s = make_gaussian_data(1.0, 0., 0., influx, noise=0.1, du=0.5, fpu=u, fpv=v, rng=rng)
            s = mod.initialize(s)
            # Kill 10% of each star's pixels
            bad = np_rng.rand(*s.image.array.shape) < bad_frac
            s.weight.array[bad] = 0.
            s.image.array[bad] = -999.
            s = psf.reflux(s) # Start with a sensible flux
            stars.append(s)

    # Also store away a noiseless copy of the PSF, origin of focal plane
    s0 = make_gaussian_data(1.0, 0., 0., influx, du=0.5)
    s0 = mod.initialize(s0)

    stars = psf.initialize_flux_center(stars)

    for interp in interps:
        # Interpolator will be simple mean
        interp = piff.Polynomial(order=0)
        interp.initialize(stars)
        psf = piff.SimplePSF(mod, interp)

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
        np.testing.assert_almost_equal(s1.fit.flux/influx, 1.0, decimal=1)

        s1 = mod.draw(s1)
        print('max image abs diff = ',np.max(np.abs(s1.image.array-s0.image.array)))
        print('max image abs value = ',np.max(np.abs(s0.image.array)))
        peak = np.max(np.abs(s0.image.array))
        np.testing.assert_almost_equal(s1.image.array/peak, s0.image.array/peak, decimal=1)


@timer
def test_gradient():
    """Next: fit spatially-varying PSF to multiple images.
    """
    if __name__ == '__main__':
        size = 25
    else:
        size = 15

    # Pixelized model with Lanczos 3 interpolation, slightly smaller than data
    # than the data
    pixinterp = piff.Lanczos(3)
    mod = piff.PixelGrid(0.5, size, pixinterp, centered=False)

    # Interpolator will be linear
    interp = piff.Polynomial(order=1)

    # Draw stars on a 2d grid of "focal plane" with 0<=u,v<=1
    positions = np.linspace(0.,1.,4)
    influx = 150.
    stars = []
    rng = galsim.BaseDeviate(1234)
    for u in positions:
        # Put gradient in pixel size
        for v in positions:
            # Draw stars in focal plane positions around a unit ring
            s = make_gaussian_data(1.0+u*0.1, 0., 0., influx, noise=0.1, du=0.5, fpu=u, fpv=v,
                                   rng=rng)
            s = mod.initialize(s)
            stars.append(s)

    # Also store away a noiseless copy of the PSF, origin of focal plane
    s0 = make_gaussian_data(1.0, 0., 0., influx, du=0.5)
    s0 = mod.initialize(s0)

    # Polynomial doesn't need this, but it should work nonetheless.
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
        if oldchisq>0 and np.abs(oldchisq-chisq) < dof/10.:
            break
        else:
            oldchisq = chisq

    # Now use the interpolator to produce a noiseless rendering
    s1 = interp.interpolate(s0)
    s1 = psf.reflux(s1)
    print('Flux, ctr after interpolation: ',s1.fit.flux, s1.fit.center, s1.fit.chisq)
    # Less than 2 dp of accuracy here!
    np.testing.assert_almost_equal(s1.fit.flux/influx, 1.0, decimal=1)

    s1 = mod.draw(s1)
    print('max image abs diff = ',np.max(np.abs(s1.image.array-s0.image.array)))
    print('max image abs value = ',np.max(np.abs(s0.image.array)))
    peak = np.max(np.abs(s0.image.array))
    np.testing.assert_almost_equal(s1.image.array/peak, s0.image.array/peak, decimal=1)


@timer
def test_undersamp():
    """Next: fit PSF to undersampled, dithered data with fixed centroids
    ***Doesn't work well! Need to work on the SV pruning***
    """
    if __name__ == '__main__':
        size = 25
    else:
        size = 15

    # Pixelized model with Lanczos 3 interpolation
    # Model pixels are about 2/3 the size of the real pixels.
    pixinterp = piff.Lanczos(3)
    du = 0.5
    mod = piff.PixelGrid(0.33, size, pixinterp)

    # Interpolator will be constant
    interp = piff.Polynomial(order=0)

    # Draw stars on a 2d grid of "focal plane" with 0<=u,v<=1
    positions = np.linspace(0.,1.,4)
    influx = 150.
    stars = []
    np_rng = np.random.RandomState(1234)
    rng = galsim.BaseDeviate(1234)
    for u in positions:
        for v in positions:
            # Dither centers by 1 pixel
            phase = (0.5 - np_rng.rand(2))*du
            if u==0. and v==0.:
                phase=(0.,0.)
            s = make_gaussian_data(1.0, 0., 0., influx, noise=0.1, du=du, fpu=u, fpv=v,
                                   nom_u0=phase[0], nom_v0=phase[1], rng=rng)
            s = mod.initialize(s)
            print("phase:",phase,'flux',s.fit.flux)
            stars.append(s)

    # Also store away a noiseless copy of the PSF, origin of focal plane
    s0 = make_gaussian_data(1.0, 0., 0., influx, du=0.5)
    s0 = mod.initialize(s0)

    # Initialize the shared coefficient solution.
    interp.initialize(stars, transform_params=mod.transform_params,
                      reconstruct_params=mod.reconstruct_params)

    psf = piff.SimplePSF(mod, interp)
    stars = psf.initialize_flux_center(stars)
    s0, = psf.initialize_flux_center([s0])

    # Work on one star alone first
    b = galsim.BoundsI(16-size//3,16+size//3,16-size//3,16+size//3)
    s1 = mod.draw(s0)
    chisq1 = np.sum((s0.image[b].array - s1.image[b].array)**2*s0.weight[b].array)
    print('chisq after initialize = ',chisq1)
    print('nominal chisq = ',s1.fit.chisq)
    if __name__ == '__main__':
        assert chisq1 > 1.e3
    else:
        assert chisq1 > 5.e5  # Pretty large at the start before fitting.

    s2 = mod.fit(s0)
    image = mod.draw(s2).image
    chisq2 = np.sum((s0.image[b].array - image[b].array)**2*s0.weight[b].array)
    print('chisq after fit = ',chisq2)
    print('nominal chisq = ',s2.fit.chisq)
    # It's not zero yet because of the flux flexibility, so the sum doesn't end up equal to 1.
    assert chisq2 < 5.e4
    # The nominal thinks it got it right though.
    assert s2.fit.chisq < 1.e-6

    s3 = psf.reflux(s2)
    image = mod.draw(s3).image
    chisq3 = np.sum((s0.image[b].array - image[b].array)**2*s0.weight[b].array)
    print('chisq after reflux = ',chisq3)
    print('nominal chisq = ',s3.fit.chisq)
    # After refluxing, the chisq over the bounds where we are fitting is much better.
    assert chisq3 < 1.0
    # Over the full image, it's still not great, but this is expected, since the pixelgrid
    # is only really fitting the central area.
    assert s3.fit.chisq < 1.e6

    s4 = mod.fit(s3)
    image = mod.draw(s4).image
    chisq = np.sum((s0.image[b].array - image[b].array)**2*s0.weight[b].array)
    print('chisq after fit = ',chisq)
    print('nominal chisq = ',s4.fit.chisq)
    # Fitting again doesn't mess it up, but it's not any better.
    assert chisq < 1.0

    s5 = psf.reflux(s4)
    image = mod.draw(s5).image
    chisq = np.sum((s0.image[b].array - image[b].array)**2*s0.weight[b].array)
    print('chisq after reflux = ',chisq)
    print('nominal chisq = ',s5.fit.chisq)
    assert chisq < 1.0

    oldchisq = 0.
    # Iterate solution using interpolator
    for iteration in range(1):
        # Refit PSFs star by star:
        stars = [mod.fit(s) for s in stars]
        # Run the interpolator
        interp.solve(stars, transform_params=mod.transform_params)
        # Install interpolator solution into each
        # star, recalculate flux, report chisq
        chisq = 0.
        dof = 0
        for i,s in enumerate(stars):
            s = interp.interpolate(s, reconstruct_params=mod.reconstruct_params)
            s = psf.reflux(s)
            chisq += s.fit.chisq
            dof += s.fit.dof
            stars[i] = s
            print('   chisq=',s.fit.chisq, 'dof=',s.fit.dof, 'flux=',s.fit.flux)
        print('iteration',iteration,'chisq=',chisq, 'dof=',dof)
        if oldchisq>0 and np.abs(oldchisq-chisq) < dof/10.:
            break
        else:
            oldchisq = chisq

    # Now use the interpolator to produce a noiseless rendering
    s1 = interp.interpolate(s0, reconstruct_params=mod.reconstruct_params)
    s1 = psf.reflux(s1)
    print('Flux, ctr after interpolation: ',s1.fit.flux, s1.fit.center, s1.fit.chisq)

    # The results aren't great here, largely because of the undersampled image.
    # Undersampling leaves poorly constrained structure in each of the individual PixelGrid fits.
    # These modeling errors bias the fitted normalization -- matching the measured pixel values
    # in the core ends up favoring a flux below the true integrated flux.
    # As a result, after reflux, the flux is only accurate to 6%, and individual pixel
    # residuals can reach 20% of the peak.
    np.testing.assert_allclose(s1.fit.flux/influx, 1.0, rtol=0.06)

    image = mod.draw(s1).image
    print('max image abs diff = ',np.max(np.abs(image.array-s0.image.array)))
    print('max image abs value = ',np.max(np.abs(s0.image.array)))
    peak = np.max(np.abs(s0.image.array))
    np.testing.assert_allclose(image.array/peak, s0.image.array/peak, rtol=0, atol=0.2)


@timer
def test_undersamp_shift():
    """Next: fit PSF to undersampled, dithered data with variable centroids,
    this time using chisq() and summing alpha,beta instead of fit() per star
    """
    if __name__ == '__main__':
        size = 25
    else:
        size = 15

    # Pixelized model with Lanczos 3 interpolation, slightly smaller than data
    # than the data
    pixinterp = piff.Lanczos(3)
    influx = 150.
    du = 0.5
    mod = piff.PixelGrid(0.3, size, pixinterp, centered=True)

    # Make a sample star just so we can pass the initial PSF into interpolator
    # Also store away a noiseless copy of the PSF, origin of focal plane
    s0 = make_gaussian_data(1.0, 0., 0., influx, du=0.5)
    s0 = mod.initialize(s0)

    # Interpolator will be constant
    interp = piff.BasisPolynomial(0)

    # Draw stars on a 2d grid of "focal plane" with 0<=u,v<=1
    positions = np.linspace(0.,1.,8)
    stars = []
    np_rng = np.random.RandomState(1234)
    rng = galsim.BaseDeviate(1234)
    for u in positions:
        for v in positions:
            # Nominal star centers move by +-1/2 pix, real centers another 1/2 pix
            phase1 = (0.5 - np_rng.rand(2))*du
            phase2 = (0.5 - np_rng.rand(2))*du
            if u==0. and v==0.:
                phase1 = phase2 =(0.,0.)
            s = make_gaussian_data(1.0, phase2[0], phase2[1], influx, noise=0.1, du=du,
                                   fpu=u, fpv=v, nom_u0=phase1[0], nom_v0=phase1[1], rng=rng)
            s = mod.initialize(s)
            ###print("phase:",phase2,'flux',s.fit.flux)###
            stars.append(s)

    # BasisInterp needs to be initialized before solving.
    interp.initialize(stars, transform_params=mod.transform_params,
                      reconstruct_params=mod.reconstruct_params)

    psf = piff.SimplePSF(mod, interp)
    stars = psf.initialize_flux_center(stars)

    oldchisq = 0.
    # Iterate solution using mean of chisq
    for iteration in range(10):
        # Refit PSFs star by star:
        stars = [mod.chisq(s) for s in stars]
        # Solve for interpolated PSF function
        interp.solve(stars)
        # Refit and recenter all stars
        stars = [psf.reflux(interp.interpolate(s, reconstruct_params=mod.reconstruct_params)) for s in stars]
        chisq = np.sum([s.fit.chisq for s in stars])
        dof   = np.sum([s.fit.dof for s in stars])
        print('iteration',iteration,'chisq=',chisq, 'dof=',dof)
        if oldchisq>0 and np.abs(oldchisq-chisq) < dof/10.:
            break
        else:
            oldchisq = chisq

    # Now use the interpolator to produce a noiseless rendering
    s1 = interp.interpolate(s0, reconstruct_params=mod.reconstruct_params)
    s1 = psf.reflux(s1)
    print('Flux, ctr after interpolation: ',s1.fit.flux, s1.fit.center, s1.fit.chisq)
    # Less than 2 dp of accuracy here!
    np.testing.assert_almost_equal(s1.fit.flux/influx, 1.0, decimal=1)

    s1 = mod.draw(s1)
    print('max image abs diff = ',np.max(np.abs(s1.image.array-s0.image.array)))
    print('max image abs value = ',np.max(np.abs(s0.image.array)))
    peak = np.max(np.abs(s0.image.array))
    np.testing.assert_almost_equal(s1.image.array/peak, s0.image.array/peak, decimal=1)


def do_undersamp_drift(fit_centers=False):
    """Draw stars whose size and position vary across FOV.
    Fit to oversampled model with linear dependence across FOV.

    Argument fit_centers decides whether we are letting the PSF model
    center drift, or whether we re-fit the center positions of the stars.
    """
    if __name__ == '__main__':
        size = 25
    else:
        size = 15

    # Pixelized model with Lanczos 3 interpolation, slightly smaller than data
    # than the data
    pixinterp = piff.Lanczos(3)
    influx = 150.
    du = 0.5
    mod = piff.PixelGrid(0.3, size, pixinterp, centered=fit_centers)

    # Make a sample star just so we can pass the initial PSF into interpolator
    # Also store away a noiseless copy of the PSF, origin of focal plane
    s0 = make_gaussian_data(1.0, 0., 0., influx, du=0.5)
    s0 = mod.initialize(s0)

    # Interpolator will be linear
    # Normally max order would be 1, but set it to 2 here, just to check that option.
    interp = piff.BasisPolynomial(order=1, max_order=2)

    # Draw stars on a 2d grid of "focal plane" with 0<=u,v<=1
    positions = np.linspace(0.,1.,8)
    stars = []
    np_rng = np.random.RandomState(1234)
    rng = galsim.BaseDeviate(1234)
    for u in positions:
        for v in positions:
            # Nominal star centers move by +-1/2 pix
            phase1 = (0.5 - np_rng.rand(2))*du
            phase2 = (0.5 - np_rng.rand(2))*du
            if u==0. and v==0.:
                phase1 = phase2 =(0.,0.)
            # PSF center will drift with v; size drifts with u
            s = make_gaussian_data(1.0+0.1*u, 0., 0.5*du*v, influx, noise=0.1, du=du,
                                   fpu=u, fpv=v, nom_u0=phase1[0], nom_v0=phase1[1], rng=rng)
            s = mod.initialize(s)
            ###print("phase:",phase2,'flux',s.fit.flux)###
            stars.append(s)

    # BasisInterp needs to be initialized before solving.
    interp.initialize(stars, transform_params=mod.transform_params,
                      reconstruct_params=mod.reconstruct_params)

    psf = piff.SimplePSF(mod, interp)
    stars = psf.initialize_flux_center(stars)

    oldchisq = 0.
    # Iterate solution using mean of chisq
    for iteration in range(20):
        # Refit PSFs star by star:
        stars = [mod.chisq(s) for s in stars]
        # Solve for interpolated PSF function
        interp.solve(stars)
        # Refit and recenter all stars
        stars = [psf.reflux(interp.interpolate(s, reconstruct_params=mod.reconstruct_params)) for s in stars]
        chisq = np.sum([s.fit.chisq for s in stars])
        dof   = np.sum([s.fit.dof for s in stars])
        print('iteration',iteration,'chisq=',chisq, 'dof=',dof)
        if oldchisq>0 and np.abs(oldchisq-chisq) < dof/10.:
            break
        else:
            oldchisq = chisq

    # Now use the interpolator to produce a noiseless rendering
    s1 = interp.interpolate(s0, reconstruct_params=mod.reconstruct_params)
    s1 = psf.reflux(s1)
    print('Flux, ctr after interpolation: ',s1.fit.flux, s1.fit.center, s1.fit.chisq)
    # Less than 2 dp of accuracy here!
    np.testing.assert_almost_equal(s1.fit.flux/influx, 1.0, decimal=1)

    s1 = mod.draw(s1)
    print('max image abs diff = ',np.max(np.abs(s1.image.array-s0.image.array)))
    print('max image abs value = ',np.max(np.abs(s0.image.array)))
    peak = np.max(np.abs(s0.image.array))
    np.testing.assert_almost_equal(s1.image.array/peak, s0.image.array/peak, decimal=1)


@timer
def test_undersamp_drift():
    do_undersamp_drift(True)
    if __name__ == '__main__':
        do_undersamp_drift(False)


@timer
def test_single_image():
    """Test the whole process with a single image.

    Note: This test is based heavily on test_single_image in test_simple.py.
    """
    import os
    import fitsio
    np_rng = np.random.RandomState(1234)

    # Make the image
    image = galsim.Image(2048, 2048, scale=0.2)

    # The (x,y) values will be on a grid 5 x 5 stars with a random sub-pixel offset.
    xvals = np.linspace(50., 1950., 5)
    yvals = np.linspace(50., 1950., 5)
    x_list, y_list = np.meshgrid(xvals, yvals)
    x_list = x_list.flatten()
    y_list = y_list.flatten()
    x_list = x_list + (np_rng.rand(len(x_list)) - 0.5)
    y_list = y_list + (np_rng.rand(len(x_list)) - 0.5)
    print('x_list = ',x_list)
    print('y_list = ',y_list)
    # Range of fluxes from 100 to 15000
    flux_list = 100. * np.exp(5. * np_rng.rand(len(x_list)))
    print('fluxes range from ',np.min(flux_list),np.max(flux_list))

    # Draw a Moffat PSF at each location on the image.
    # Have the truth values vary quadratically across the image.
    beta_fn = lambda x,y: 3.5 - 0.1*(x/1000) + 0.08*(y/1000)**2
    fwhm_fn = lambda x,y: 0.9 + 0.05*(x/1000) - 0.03*(y/1000) + 0.02*(x/1000)*(y/1000)
    e1_fn = lambda x,y: 0.02 - 0.01*(x/1000)
    e2_fn = lambda x,y: -0.03 + 0.02*(x/1000)**2 - 0.01*(y/1000)*2

    for x,y,flux in zip(x_list, y_list, flux_list):
        beta = beta_fn(x,y)
        fwhm = fwhm_fn(x,y)
        e1 = e1_fn(x,y)
        e2 = e2_fn(x,y)
        print(x,y,beta,fwhm,e1,e2)
        moffat = galsim.Moffat(fwhm=fwhm, beta=beta, flux=flux).shear(e1=e1, e2=e2)
        bounds = galsim.BoundsI(int(x-31), int(x+32), int(y-31), int(y+32))
        offset = galsim.PositionD( x-int(x)-0.5 , y-int(y)-0.5 )
        moffat.drawImage(image=image[bounds], offset=offset, method='no_pixel')
    print('drew image')

    # Add sky level and noise
    sky_level = 1000
    noise_sigma = 0.1  # Not much noise to keep this an easy test.
    image += sky_level
    rng = galsim.BaseDeviate(1234)
    image.addNoise(galsim.GaussianNoise(sigma=noise_sigma, rng=rng))

    # Write out the image to a file
    image_file = os.path.join('output','pixel_moffat_image.fits')
    image.write(image_file)
    print('wrote image')

    # Write out the catalog to a file
    dtype = [ ('x','f8'), ('y','f8') ]
    data = np.empty(len(x_list), dtype=dtype)
    data['x'] = x_list
    data['y'] = y_list
    cat_file = os.path.join('output','pixel_moffat_cat.fits')
    fitsio.write(cat_file, data, clobber=True)
    print('wrote catalog')

    # Use InputFiles to read these back in
    config = { 'image_file_name': image_file,
               'cat_file_name': cat_file,
               'stamp_size': 32,
               'noise' : noise_sigma**2,
               'sky' : sky_level,
             }
    input = piff.InputFiles(config)

    # Check image
    assert input.nimages == 1
    raw_data = input.getRawImageData(0)
    assert input.image_file_name == [image_file]
    assert input.cat_file_name == [cat_file]
    image1 = raw_data.image
    image_pos = raw_data.image_pos
    np.testing.assert_equal(image1.array, image.array - sky_level)

    # Check catalog
    assert len(image_pos) == len(x_list)
    np.testing.assert_equal([pos.x for pos in image_pos], x_list)
    np.testing.assert_equal([pos.y for pos in image_pos], y_list)

    # Make stars
    orig_stars = input.makeStars()
    assert len(orig_stars) == len(x_list)
    assert orig_stars[0].image.array.shape == (32,32)

    # Make a test star, not at the location of any of the model stars to use for each of the
    # below tests.
    x0 = 1024  # Some random position, not where a star was originally.
    y0 = 133
    beta = beta_fn(x0,y0)
    fwhm = fwhm_fn(x0,y0)
    e1 = e1_fn(x0,y0)
    e2 = e2_fn(x0,y0)
    moffat = galsim.Moffat(fwhm=fwhm, beta=beta).shear(e1=e1, e2=e2)
    target_star = piff.Star.makeTarget(x=x0, y=y0, scale=image.scale)
    test_im = galsim.ImageD(bounds=target_star.image.bounds, scale=image.scale)
    moffat.drawImage(image=test_im, method='no_pixel', use_true_center=False)
    print('made test star')

    if __name__ == '__main__':
        logger = piff.config.setup_logger(2)
        order = 2
    else:
        logger = None
        order = 1

    # These tests are slow, and it's really just doing the same thing three times, so
    # only do the second one when running via nosetests.
    psf_file = os.path.join('output','pixel_psf.fits')
    if __name__ == '__main__':
        # Process the star data
        model = piff.PixelGrid(0.2, 16)
        interp = piff.BasisPolynomial(order=order)
        psf = piff.SimplePSF(model, interp)
        psf.set_context(wcs={0:image1.wcs})
        psf.fit(orig_stars, logger=logger)

        # Check that the interpolation is what it should be
        print('target.flux = ',target_star.fit.flux)
        test_star = psf.drawStar(target_star)
        print('flux = ', test_im.array.sum(), test_star.image.array.sum())
        print('max diff = ',np.max(np.abs(test_star.image.array-test_im.array)))
        np.testing.assert_almost_equal(test_star.image.array/2, test_im.array/2, decimal=3)

        # Check the convenience function that an end user would typically use
        image = psf.draw(x=x0, y=y0)
        np.testing.assert_almost_equal(image.array/2, test_im.array/2, decimal=3)

        # Round trip through a file
        psf.write(psf_file, logger)
        psf = piff.read(psf_file, logger)
        assert type(psf.model) is piff.PixelGrid
        assert type(psf.interp) is piff.BasisPolynomial
        test_star = psf.drawStar(target_star)
        np.testing.assert_almost_equal(test_star.image.array/2, test_im.array/2, decimal=3)

        # Check the convenience function that an end user would typically use
        image = psf.draw(x=x0, y=y0)
        np.testing.assert_almost_equal(image.array/2., test_im.array/2., decimal=3)

    # Do the whole thing with the config parser
    config = {
        'input' : {
            'image_file_name' : image_file,
            'cat_file_name' : cat_file,
            'x_col' : 'x',
            'y_col' : 'y',
            'noise' : noise_sigma**2,
            'sky' : sky_level,
            'stamp_size' : 48  # Bigger than we drew, but should still work.
        },
        'output' : {
            'file_name' : psf_file
        },
        'psf' : {
            'model' : {
                'type' : 'PixelGrid',
                'scale' : 0.2,
                'size' : 16,  # Much smaller than the input stamps, but this is plenty here.
            },
            'interp' : {
                'type' : 'BasisPolynomial',
                'order' : order,
            },
        },
    }

    if __name__ == '__main__':
        config['verbose'] = 2
    else:
        config['verbose'] = 0

    test_star_solver = []

    solvers = ["scipy", "qr", "jax", "cpp", "pcg"]

    for solver in solvers:
        print("Running piffify function")
        config['psf']['interp']['solver'] = solver
        piff.piffify(config)
        psf = piff.read(psf_file)
        test_star = psf.drawStar(target_star)
        test_star_solver.append(test_star)
        print("Max abs diff = ",np.max(np.abs(test_star.image.array - test_im.array)))
        np.testing.assert_allclose(test_star.image.array, test_im.array, atol=0.005)

        # Test using the piffify executable
        with open('pixel_moffat.yaml','w') as f:
            f.write(yaml.dump(config, default_flow_style=False))
        if __name__ == '__main__':
            print("Running piffify executable")
            if os.path.exists(psf_file):
                os.remove(psf_file)
            piffify_exe = get_script_name('piffify')
            p = subprocess.Popen( [piffify_exe, 'pixel_moffat.yaml'] )
            p.communicate()
            psf = piff.read(psf_file)
            test_star = psf.drawStar(target_star)
            np.testing.assert_almost_equal(test_star.image.array/2., test_im.array/2., decimal=3)

        # test copy_image property of draw
        target_star_copy = psf.interpolateStar(target_star)
        test_star_copy = psf.model.draw(target_star_copy, copy_image=True)
        test_star_nocopy = psf.model.draw(target_star_copy, copy_image=False)
        # if we modify target_star_copy, then test_star_nocopy should be modified, but not test_star_copy
        target_star_copy.image.array[0,0] = 23456
        assert test_star_nocopy.image.array[0,0] == target_star_copy.image.array[0,0]
        assert test_star_copy.image.array[0,0] != target_star_copy.image.array[0,0]
        # however the other pixels SHOULD still be all the same value
        assert test_star_nocopy.image.array[1,1] == target_star_copy.image.array[1,1]
        assert test_star_copy.image.array[1,1] == target_star_copy.image.array[1,1]

        # check that drawing onto an image does not return a copy
        image = psf.draw(x=x0, y=y0)
        image_reference = psf.draw(x=x0, y=y0, image=image)
        image_reference.array[0,0] = 123456
        assert image.array[0,0] == image_reference.array[0,0]

    # check that the solver versions (jax/cpp/pcg vs numpy/scipy) of the test star are the same
    # Don't include QR in this check. It seems to be flaky on some systems. Not sure yet what
    # is going on, and I don't want to take the time to investigate, since no one really ever
    # uses the QR fitter. So punt on this for now.
    for i in [2,3,4]:
        np.testing.assert_allclose(test_star_solver[0].image.array,
                                   test_star_solver[i].image.array,
                                   rtol=1.e-7)

    # The cached design path (PixelGrid cache_design=True with the pcg solver) gives the same
    # PSF as the explicit pcg run, with the same iterations and outlier decisions.
    config['psf']['interp']['solver'] = 'pcg'
    config['psf']['model']['centered'] = False
    config['psf']['outliers'] = {'type': 'Chisq', 'nsigma': 4, 'max_remove': 0.05}
    results = {}
    for cache in [False, True, 'separable']:
        config['psf']['model']['cache_design'] = cache
        piff.piffify(config)
        psf = piff.read(psf_file)
        assert 'cache_design' not in psf.model.kwargs  # Not part of the file format.
        results[cache] = (psf.drawStar(target_star).image.array, psf.interp.q.copy(),
                          psf.niter, psf.nremoved, psf.chisq, psf.dof)
    # (The pcg solver stops at a 1e-12 relative residual, so two runs with different rounding
    # in the operator agree to ~1e-8 of the peak, not bitwise.)
    peak = np.max(np.abs(results[False][0]))
    scale = np.max(np.abs(results[False][1]))
    for cache in [True, 'separable']:
        np.testing.assert_allclose(results[cache][0], results[False][0], rtol=0, atol=1.e-7*peak)
        np.testing.assert_allclose(results[cache][1], results[False][1], rtol=0, atol=1.e-6*scale)
        assert results[cache][2:4] == results[False][2:4]
        np.testing.assert_allclose(results[cache][4], results[False][4], rtol=1.e-8)
        assert results[cache][5] == results[False][5]
    # The cache needs the pcg solver.
    config['psf']['interp']['solver'] = 'cpp'
    with np.testing.assert_raises(ValueError):
        piff.piffify(config)
    del config['psf']['model']['cache_design']
    del config['psf']['model']['centered']
    del config['psf']['outliers']

@timer
def test_des_image():
    """Test the whole process with a DES CCD.
    """
    import os
    import fitsio

    image_file = 'input/DECam_00241238_01.fits.fz'
    cat_file = 'input/DECam_00241238_01_psfcat_tb_maxmag_17.0_magcut_3.0_findstars.fits'
    orig_image = galsim.fits.read(image_file)
    psf_file = os.path.join('output','pixel_des_psf.fits')

    if __name__ == '__main__':
        # These match what Gary used in fit_des.py
        nstars = 117  # This is all of them.
        scale = 0.15
        size = 31
        order = 2
        nsigma = 4
    else:
        # These are faster and good enough for the unit tests.
        nstars = 25
        scale = 0.26
        size = 15
        order = 1
        nsigma = 1.  # This needs to be low to make sure we do test outlier rejection here.
    stamp_size = 25

    # The configuration dict with the right input fields for the file we're using.
    config = {
        'input' : {
            'nstars': nstars,
            'image_file_name' : image_file,
            'image_ext' : 1,
            'weight_ext' : 3,
            'badpix_ext' : 2,
            'fix_ushort_badpix': True,  # GalSim reads this mask with a 32768 offset.
            'cat_file_name' : cat_file,
            'cat_ext' : 2,
            'x_col' : 'XWIN_IMAGE',
            'y_col' : 'YWIN_IMAGE',
            'sky_col' : 'BACKGROUND',
            'stamp_size' : stamp_size,
            'ra' : 'TELRA',
            'dec' : 'TELDEC',
            'gain' : { 'type': 'ImageHeaderValue', 'key': 'GAINA' },
            # Test explicitly specifying the wcs (although it is the same here as what is in the
            # image anyway).
            'wcs' : {
                'type': 'Fits',
                'file_name': image_file
            },
        },
        'select' : {
            'reserve_frac' : 0.2,
            'seed' : 1234,
        },
        'output' : {
            'file_name' : psf_file,
        },
        'psf' : {
            'model' : {
                'type' : 'PixelGrid',
                'scale' : scale,
                'size' : size,
                'interp' : 'Lanczos(5)',
            },
            'interp' : {
                'type' : 'BasisPolynomial',
                'order' : order,
            },
            'outliers' : {
                'type' : 'Chisq',
                'nsigma' : nsigma,
                'max_remove' : 3,
            },
        },
    }
    if __name__ == '__main__':
        config['verbose'] = 2
    else:
        config['verbose'] = 0

    # These tests are slow, and it's really just doing the same thing three times, so
    # only do the first one when running via nosetests.
    if __name__ == '__main__':
        # Start by doing things manually:
        logger = piff.config.setup_logger(2)

        # Largely copied from Gary's fit_des.py, but using the Piff input_handler to
        # read the input files.
        stars, wcs, pointing, _ = piff.Input.process(config['input'], logger=logger)
        if nstars is not None:
            stars = stars[:nstars]

        # Make model, force PSF centering
        model = piff.PixelGrid(scale=scale, size=size, interp=piff.Lanczos(3),
                               centered=True, logger=logger)

        # Interpolator will be zero-order polynomial.
        # Find u, v ranges
        interp = piff.BasisPolynomial(order=order, logger=logger)

        # Make a psf
        psf = piff.SimplePSF(model, interp)
        psf.set_context(wcs, pointing)
        psf.fit(stars, logger=logger)

        # The difference between the images of the fitted stars and the originals should be
        # consistent with noise.  Keep track of how many don't meet that goal.
        n_bad = 0  # chisq/dof > 2
        n_marginal = 0  # chisq/dof > 1.1
        n_good = 0 # chisq/dof <= 1.1
        # Note: The 2 and 1.1 values here are very arbitrary!

        for s in psf.stars:
            fitted = psf.drawStar(s)
            orig_stamp = orig_image[fitted.image.bounds] - s['sky']
            fit_stamp = fitted.image

            x0 = int(s['x']+0.5)
            y0 = int(s['y']+0.5)
            b = galsim.BoundsI(x0-3,x0+3,y0-3,y0+3)
            #print('orig center = ',orig_stamp[b].array)
            #print('flux = ',orig_stamp.array.sum())
            #print('fit center = ',fit_stamp[b].array)
            #print('flux = ',fit_stamp.array.sum())
            flux = fitted.fit.flux
            #print('max diff/flux = ',np.max(np.abs(orig_stamp.array-fit_stamp.array))/flux)
            #np.testing.assert_almost_equal(fit_stamp.array/flux, orig_stamp.array/flux, decimal=2)
            weight = s.weight  # These should be 1/var_pix
            resid = fit_stamp - orig_stamp
            chisq = np.sum(resid.array**2 * weight.array)
            dof = np.sum(weight.array != 0)
            print('chisq, dof = ',chisq,dof)
            print('cf. star.chisq, dof = ',s.fit.chisq, s.fit.dof)
            # These don't match up, since we have the full image now, not just the part that
            # overlaps the model. However, they should more or less match when chisq > dof.
            # And in both cases most of the solutions should have chisq < dof or so.
            if chisq > 2. * dof:
                n_bad += 1
            elif chisq > 1.1 * dof:
                n_marginal += 1
            else:
                n_good += 1

            # Check the convenience function that an end user would typically use
            offset = s.center_to_offset(s.fit.center)
            image = psf.draw(x=s['x'], y=s['y'], stamp_size=stamp_size,
                             flux=s.fit.flux, offset=offset)
            np.testing.assert_allclose(image.array, fit_stamp.array, rtol=1.e-6,
                                       atol=1.e-6 * s.fit.flux)

        print('n_good, marginal, bad = ',n_good,n_marginal,n_bad)
        # The real counts are 10 and 2.  So this says make sure any updates to the code don't make
        # things much worse.
        assert n_marginal <= 12
        assert n_bad <= 3

    # Use piffify function
    print('start piffify')
    piff.piffify(config)
    print('read stars')
    stars, wcs, pointing, _ = piff.Input.process(config['input'])
    print('read psf')
    psf = piff.read(psf_file)
    nreserve = len([s for s in psf.stars if s.is_reserve])
    nflagged = len([s for s in psf.stars if s.is_flagged])
    nflagged1 = len([s for s in psf.stars if s.is_flagged and not s.is_reserve])
    ntot = len(psf.stars)
    print('nremoved = ',psf.nremoved)
    print('nreserve = ',nreserve)
    print('nflagged = ',nflagged, nflagged1)
    print('ntot = ',ntot)
    print('niter = ',psf.niter)
    assert nreserve == int(0.2 * nstars)
    assert nflagged1 == psf.nremoved
    assert nflagged >= nflagged1
    assert ntot == nstars

    stars = psf.initialize_flux_center(stars)
    flux = stars[0].fit.flux
    offset = stars[0].center_to_offset(stars[0].fit.center)
    fit_stamp = psf.draw(x=stars[0]['x'], y=stars[0]['y'], stamp_size=stamp_size,
                         flux=flux, offset=offset)
    orig_stamp = orig_image[stars[0].image.bounds] - stars[0]['sky']
    # The first star happens to be a good one, so go ahead and test the arrays directly.
    np.testing.assert_almost_equal(fit_stamp.array/flux, orig_stamp.array/flux, decimal=2)

    # Test using the piffify executable
    with open('pixel_des.yaml','w') as f:
        f.write(yaml.dump(config, default_flow_style=False))
    if __name__ == '__main__':
        if os.path.exists(psf_file):
            os.remove(psf_file)
        piffify_exe = get_script_name('piffify')
        print('start piffify executable')
        p = subprocess.Popen( [piffify_exe, 'pixel_des.yaml'] )
        p.communicate()
        print('read stars')
        stars, wcs, pointing, _ = piff.Input.process(config['input'])
        print('read psf')
        psf = piff.read(psf_file)
        stars = [psf.model.initialize(s) for s in stars]
        flux = stars[0].fit.flux
        offset = stars[0].center_to_offset(stars[0].fit.center)
        fit_stamp = psf.draw(x=stars[0]['x'], y=stars[0]['y'], stamp_size=stamp_size,
                             flux=flux, offset=offset)
        orig_stamp = orig_image[stars[0].image.bounds] - stars[0]['sky']
        np.testing.assert_almost_equal(fit_stamp.array/flux, orig_stamp.array/flux, decimal=2)

    # Repeat with max_remove as a fraction of total.  Make it small, so effectively max_remove=1.
    config['psf']['outliers']['max_remove'] = 0.01
    # We used to have an include_reserve=True option, which we got rid of.
    config['psf']['outliers']['include_reserve'] = True
    config = galsim.config.CleanConfig(config)
    with CaptureLog(1) as cl:
        piff.piffify(config, logger=cl.logger)
    print(cl.output)
    assert "WARNING: include_reserve is no longer used." in cl.output

    psf2 = piff.read(psf_file)
    nreserve = len([s for s in psf2.stars if s.is_reserve])
    nflagged2 = len([s for s in psf2.stars if s.is_flagged])
    nflagged3 = len([s for s in psf2.stars if s.is_flagged and not s.is_reserve])
    ntot = len(psf2.stars)
    print('nremoved = ',psf2.nremoved)
    print('nreserve = ',nreserve)
    print('nflagged = ',nflagged, nflagged1)
    print('ntot = ',ntot)
    print('niter = ',psf2.niter)
    assert nreserve == int(0.2 * nstars)
    assert nflagged3 == psf2.nremoved
    assert nflagged2 >= nflagged3
    assert ntot == nstars

    # Different rejection rates can follow different fitting trajectories. Both
    # final samples must be stable under another application of the rejection rule.
    for result in (psf, psf2):
        _, nnew = result.outliers[0].removeOutliers(result.stars)
        assert nnew == 0
    # But it took more iterations to get there.
    assert psf2.niter > psf.niter


@timer
def test_des2():
    """Test a troublesome DES Y3 image that was producing bad results originally.
    """
    import os
    import fitsio

    if __name__ == '__main__':
        verbose = 2
        nstars_qr = None
        order_qr = 3
        tol = 1.e-3
        nstars_qrp = 6
        order_qrp = 2
        tol_qrp = 0.1
    else:
        # When running from nosetests, use fewer stars and lower order to speed up the
        # non-standard (and much slower) ways of running the code.
        # We still run the main test that the checkerboard isn't present at the full
        # order and using all stars to make that a fair regression test.
        verbose = 0
        nstars_qr = 10
        order_qr = 1
        tol = 0.03
        nstars_qrp = 3
        order_qrp = 1
        tol_qrp = 0.1

    image_file = 'input/D00362921_r_c57_r2331p02_immasked.fits.fz'
    cat_file = 'input/D00362921_r_c57_r2331p02_use_stars.fits'
    orig_image = galsim.fits.read(image_file)
    psf_file = os.path.join('output','pixel_des2_psf.fits')

    # The configuration dict corresponding to y3a1-v21, which originally had problems with this.
    config = {
        'input' : {
            'image_file_name' : image_file,
            'image_ext' : 1,
            'badpix_ext' : 2,
            'weight_ext' : 3,
            'cat_file_name' : cat_file,
            'cat_ext' : 1,
            'x_col' : 'x',
            'y_col' : 'y',
            'sky_col' : 'sky',
            'ra' : {
                'type': 'ImageHeaderValue',
                'key': 'TELRA',
            },
            'dec' : {
                'type': 'ImageHeaderValue',
                'key': 'TELDEC',
            },
            'gain' : 1.0,
            # Real version uses pixmappy WCS, but that's not important for this test, so skip it
            'stamp_size' : 25
        },
        'select' : {
            'max_snr_weight' : 100,
            'min_snr' : 20,
        },
        'output' : {
            'file_name' : psf_file,
        },
        'psf' : {
            'model' : {
                'type' : 'PixelGrid',
                'scale' : 0.26,
                'size' : 17,
                # Preserve the unconstrained model used by the historical reference.
                'centered' : False,
            },
            'interp' : {
                'type' : 'BasisPolynomial',
                'order' : 3,
            },
            'outliers' : {
                'type' : 'Chisq',
                'nsigma' : 4,
                'max_remove' : 0.01
            }
        },
        'verbose' : verbose,
    }

    t0 = time.time()
    piff.piffify(config)
    t1 = time.time()
    print('Time for direct ATA solution = ',t1-t0)
    stars, wcs, pointing, _ = piff.Input.process(config['input'])
    psf = piff.read(psf_file)
    stars = psf.initialize_flux_center(stars)

    # Check the first star is basically identical
    flux = stars[0].fit.flux
    offset = stars[0].center_to_offset(stars[0].fit.center)
    fit_stamp = psf.draw(x=stars[0]['x'], y=stars[0]['y'], stamp_size=25, flux=flux, offset=offset)
    orig_stamp = orig_image[stars[0].image.bounds] - stars[0]['sky']
    np.testing.assert_almost_equal(fit_stamp.array/flux, orig_stamp.array/flux, decimal=2)

    # Test the offset_to_center function, which we don't use in code anymore.
    # Not sure if it's still particularly useful, but might as well test it.
    np.testing.assert_allclose(stars[0].fit.center, stars[0].offset_to_center(offset))

    # Now check a location far from any input stars where this used to get a checkerboard pattern.
    test_x = 2200
    test_y = 0
    test_stamp = psf.draw(x=test_x, y=test_y, stamp_size=25)
    # This is a regression test to compare to the result at commit 8b15bab.
    # This commit involved a significant refactoring of the PixelGrid class, which fixed
    # the checkerboard failure mode, at least for this specific test.
    check_stamp = galsim.fits.read('input/des2_8b15bab.fits')
    np.testing.assert_almost_equal(test_stamp.array, check_stamp.array, decimal=2)

    # For comparison, this is the result for the prior commit, before the fix, which fails.
    # And if you open both images in ds9, you can see the checkerboard pattern I'm talking about.
    bad_stamp = galsim.fits.read('input/des2_a9e0969.fits')
    with np.testing.assert_raises(AssertionError):
        np.testing.assert_almost_equal(bad_stamp.array, check_stamp.array, decimal=2)

    # Repeat with QR solution
    config['psf']['interp']['use_qr'] = True
    config['psf']['interp']['order'] = order_qr
    config['input']['nstars'] = nstars_qr
    config = galsim.config.CleanConfig(config)
    t2 = time.time()
    with CaptureLog(1) as cl:
        piff.piffify(config, logger=cl.logger)
    t3 = time.time()
    print('Time for QR solution = ',t3-t2)
    assert "WARNING: use_qr=True is deprecated" in cl.output
    psf = piff.read(psf_file)
    test_stamp = psf.draw(x=test_x, y=test_y, stamp_size=25)
    np.testing.assert_allclose(test_stamp.array, check_stamp.array, rtol=tol, atol=tol)

    # Repeat with the new solver usage, rather than the deprecated use_qr=True
    del config['psf']['interp']['use_qr']
    config['psf']['interp']['solver'] = 'qr'
    config = galsim.config.CleanConfig(config)
    t2 = time.time()
    with CaptureLog(1) as cl:
        piff.piffify(config, logger=cl.logger)
    t3 = time.time()
    print('Time for QR solution = ',t3-t2)
    assert "WARNING" not in cl.output
    psf = piff.read(psf_file)
    test_stamp = psf.draw(x=test_x, y=test_y, stamp_size=25)
    np.testing.assert_allclose(test_stamp.array, check_stamp.array, rtol=tol, atol=tol)

    # With only 9 stars (or fewer), there are not enough constraints for a 3rd order solution
    config['input']['nstars'] = 9
    config['psf']['interp']['order'] = 3
    config = galsim.config.CleanConfig(config)
    with np.testing.assert_raises(RuntimeError):
        piff.piffify(config)

    # A contrived example to hit the QRP option
    # I manually duplicated some of the entries in the catalog, so the solution is singular.
    # Also, reduce the order to only 2 and nstars to 6 so it doesn't take too long.
    config['input']['cat_file_name'] = 'input/des2_qrp_cat.fits'
    config['psf']['interp']['order'] = order_qrp
    config['input']['nstars'] = nstars_qrp
    config = galsim.config.CleanConfig(config)
    t4 = time.time()
    piff.piffify(config)
    t5 = time.time()
    print('Time for QRP solution (with order=%s and nstars=%s) = %s'%(order_qrp,nstars_qrp,t5-t4))
    psf = piff.read(psf_file)
    test_stamp = psf.draw(x=test_x, y=test_y, stamp_size=25)
    # This wouldn't be expected to match precisely anymore, but at 1 d.p. it still does.
    # Basically saying the solution doesn't go completely haywire.
    np.testing.assert_allclose(test_stamp.array, check_stamp.array, rtol=tol_qrp, atol=tol_qrp)

    # Also exercise the SVD fallback to the non-QR method.
    config['psf']['interp']['solver'] = 'scipy'
    config = galsim.config.CleanConfig(config)
    t6 = time.time()
    piff.piffify(config)
    t7 = time.time()
    print('Time for SVD solution (with order=%s and nstars=%s) = %s'%(order_qrp,nstars_qrp,t7-t6))
    psf = piff.read(psf_file)
    test_stamp = psf.draw(x=test_x, y=test_y, stamp_size=25)
    # This wouldn't be expected to match precisely anymore, but at 1 d.p. it still does.
    # Basically saying the solution doesn't go completely haywire.
    np.testing.assert_allclose(test_stamp.array, check_stamp.array, rtol=tol_qrp, atol=tol_qrp)

@timer
def test_var():
    """Check that the estimate of params_var is sane
    """
    rng = galsim.BaseDeviate(123456)
    noise = 0.17
    star = make_gaussian_data(2.0, 0., 0., 200, du=0.5, noise=noise, rng=rng)

    # Pixelized model with Lanczos 3 interp
    mod = piff.PixelGrid(0.5, 20, centered=False)
    star = mod.initialize(star)

    psf = piff.SimplePSF(mod, None)
    star, = psf.initialize_flux_center([star])

    star = mod.fit(star)
    star = psf.reflux(star)
    print('Flux after fit 1:',star.fit.flux)

    # Make an empirical estimate of the real variance from many runs.
    file_name = 'input/test_pixelgrid_var.npz'
    print(file_name)
    if not os.path.isfile(file_name):
        num_runs = 1000
        all_params = []
        for i in range(num_runs):
            s = make_gaussian_data(2.0, 0., 0., 200, du=0.5, noise=noise)
            s = mod.initialize(s)
            s = mod.fit(s)
            print(s.fit.params.max())
            all_params.append(s.fit.params)
        var = np.var(all_params, axis=0)
        np.savez(file_name, var=var)

    var = np.load(file_name)['var']
    #print('empirical var = ',var)
    #print('pixelgrid estimate = ',star.fit.params_var)
    #print('ratio = ',star.fit.params_var/var)
    print('max ratio = ',np.max(star.fit.params_var/var))
    print('min ratio = ',np.min(star.fit.params_var/var))
    print('mean ratio = ',np.mean(star.fit.params_var/var))
    np.testing.assert_allclose(star.fit.params_var, var, rtol=0.2)

    # Mask half the stamp so some grid pixels have no data within the interpolant's
    # support. With centered=False these give exactly zero columns in the design matrix:
    # least squares still works, but the covariance is singular.
    star.weight.array[:, :16] = 0
    with CaptureLog(2) as cl:
        masked_star = mod.fit(star, logger=cl.logger)
    assert 'Setting all to 1.e100' in cl.output
    np.testing.assert_array_equal(masked_star.fit.params_var, np.full(20**2, 1.e100))
    assert np.all(np.isfinite(masked_star.fit.params))

@timer
def test_color():
    """Test having a color-dependent size.
    """
    pixel_scale = 0.3

    image = galsim.ImageF(1024,1024, scale=pixel_scale)

    # Draw stars in a grid so we know they don't overlap.
    x_list = []
    y_list = []
    color_list = []
    np_rng = np.random.RandomState(1234)
    rng = galsim.UniformDeviate(1234)
    for x in range(50,1000,100):
        for y in range(50,1000,100):
            # color is random between -1 and +1.
            color = np_rng.uniform(-1,1)
            # Add a +- 1 pixel offset to nominal position.
            xcen = x + np_rng.uniform(-1,1)
            ycen = y + np_rng.uniform(-1,1)
            sigma = 1.0 + 0.1 * color
            influx = 150.
            star = galsim.Gaussian(sigma=sigma, flux=influx)
            b = galsim.BoundsI(x-16,x+16,y-16,y+16)
            star.drawImage(image=image[b], center=galsim.PositionD(xcen,ycen))
            x_list.append(xcen)
            y_list.append(ycen)
            color_list.append(color)

    noise_sigma = 0.1
    image.addNoise(galsim.GaussianNoise(sigma=noise_sigma, rng=rng))

    # Write out the image and catalog
    image_file = os.path.join('output','pixel_color_image.fits')
    image.write(image_file)
    dtype = [ ('x','f8'), ('y','f8'), ('color','f8') ]
    data = np.empty(len(x_list), dtype=dtype)
    data['x'] = x_list
    data['y'] = y_list
    data['color'] = color_list
    cat_file = os.path.join('output','pixel_color_cat.fits')
    fitsio.write(cat_file, data, clobber=True)

    # Use InputFiles to read these back in
    config = { 'image_file_name': image_file,
               'cat_file_name': cat_file,
               'stamp_size': 32,
               'noise' : noise_sigma**2,
               'property_cols' : ['color']
             }
    input = piff.InputFiles(config)
    assert input.nimages == 1
    image1, _, image_pos, props, _ = input.getRawImageData(0)
    assert input.image_file_name == [image_file]
    assert input.cat_file_name == [cat_file]
    np.testing.assert_equal(image1.array, image.array)
    assert len(image_pos) == len(x_list)
    np.testing.assert_equal([pos.x for pos in image_pos], x_list)
    np.testing.assert_equal([pos.y for pos in image_pos], y_list)
    np.testing.assert_equal(props['color'], color_list)

    # Make stars
    orig_stars = input.makeStars()
    assert len(orig_stars) == len(x_list)
    assert orig_stars[0].image.array.shape == (32,32)

    if __name__ == '__main__':
        logger = piff.config.setup_logger(2)
    else:
        #logger = piff.config.setup_logger(3)
        logger = None

    psf_file = os.path.join('output','pixel_color.fits')

    # 2nd order in u,v, 1st order in color
    size = 15
    mod = piff.PixelGrid(pixel_scale, size)
    interp = piff.BasisPolynomial(order=[2,2,1], keys=['u','v','color'])
    psf = piff.SimplePSF(mod, interp)
    psf.fit(orig_stars, {0:image1.wcs}, None, logger=logger)

    Tstar_list = []
    Tpsf_list = []
    dT_list = []
    for s in psf.stars:
        fitted = psf.drawStar(s)
        fit_stamp = fitted.image
        orig_stamp = s.image
        weight = s.weight
        resid = fit_stamp - orig_stamp
        chisq = np.sum(resid.array**2 * weight.array)
        dof = np.sum(weight.array != 0)
        print('color = ',s['color'],'chisq = ',chisq,'dof = ',dof)
        assert chisq < dof * 1.5  # In fact, chisq < dof in all cases here.

        # Check the convenience function that an end user would typically use
        offset = s.center_to_offset(s.fit.center)
        image = psf.draw(x=s['x'], y=s['y'], color=s['color'],
                         stamp_size=32, flux=s.fit.flux, offset=offset)
        # They may be up to 1 pixel off in either direction, so find the common bounds.
        b = image.bounds & fit_stamp.bounds
        np.testing.assert_allclose(image[b].array, fit_stamp[b].array, rtol=1.e-6, atol=1.e-4)

        # Measure the size of star and psf
        Tstar = orig_stamp.FindAdaptiveMom(weight=weight, strict=False).moments_sigma**2 * 2
        Tpsf = fit_stamp.FindAdaptiveMom(weight=weight, strict=False).moments_sigma**2 * 2
        Tstar_list.append(Tstar)
        Tpsf_list.append(Tpsf)
        dT_list.append(Tpsf - Tstar)

    # An error if color is not provided.
    with np.testing.assert_raises(TypeError):
        image = psf.draw(x=s['x'], y=s['y'], stamp_size=32, flux=s.fit.flux, offset=offset)
    # Also error if extra or wrong color parameter
    with np.testing.assert_raises(TypeError):
        image = psf.draw(x=s['x'], y=s['y'], color_ri=s['color'],
        stamp_size=32, flux=s.fit.flux, offset=offset)
    with np.testing.assert_raises(TypeError):
        image = psf.draw(x=s['x'], y=s['y'], color=s['color'], color_ri=0.5,
        stamp_size=32, flux=s.fit.flux, offset=offset)

    m, b = np.polyfit(color_list, Tstar_list, deg=1)
    print(f'Tstar vs color: m = {m}, b = {b}')
    # Expected slope = 0.1  (explicit coefficient in sigma vs color)
    #                  * 2  (because sigma**2)
    #                  * 2  (because T = 2 * sigma**2)
    #                  /0.3**2  (because T was measured in pixels, not arcsec)
    #                = 4.45
    # Check fits of size vs color
    assert np.isclose(m, 4.45, rtol=0.01)  # This is very close
    m, b = np.polyfit(color_list, Tpsf_list, deg=1)
    print(f'Tpsf vs color: m = {m}, b = {b}')
    assert np.isclose(m, 4.45, rtol=0.2)   # This has noise, so only approximate
    m, b = np.polyfit(color_list, dT_list, deg=1)
    print(f'dT vs color: m = {m}, b = {b}')
    assert np.isclose(m, 0., atol=1)   # The noise in Tpsf here is still here as atol.

    # Do the whole thing with the config parser
    psf_file = os.path.join('output','pixel_color.piff')
    config = {
        'input' : {
            'image_file_name' : image_file,
            'cat_file_name' : cat_file,
            'x_col' : 'x',
            'y_col' : 'y',
            'property_cols' : ['color'],
            'noise' : noise_sigma**2,
            'stamp_size' : 32,
        },
        'output' : {
            'file_name' : psf_file
        },
        'psf' : {
            'model' : {
                'type' : 'PixelGrid',
                'scale' : pixel_scale,
                'size' : size,
            },
            'interp' : {
                'type' : 'BasisPolynomial',
                'order' : [2, 2, 1],
                'keys': ['u', 'v', 'color'],
            },
        },
    }
    if __name__ == '__main__':
        config['verbose'] = 2
    else:
        config['verbose'] = 0

    print("Running piffify function")
    piff.piffify(config)
    psf = piff.read(psf_file)

    # Show that the basis includes cross terms:
    np.testing.assert_equal(psf.interp._orders, [2,2,1])
    assert psf.interp._max_order == 2
    s = psf.stars[0]
    np.testing.assert_allclose(
        psf.interp.basis(s),
        [ 1, s['color'], s['v'], s['v']*s['color'], s['v']**2,
            s['u'], s['u']*s['color'], s['u']*s['v'], s['u']**2 ])

    for s in psf.stars:
        orig_stamp = s.image
        weight = s.weight
        offset = s.center_to_offset(s.fit.center)
        image = psf.draw(x=s['x'], y=s['y'], color=s['color'],
                         stamp_size=32, flux=s.fit.flux, offset=offset)
        resid = image - orig_stamp
        chisq = np.sum(resid.array**2 * weight.array)
        dof = np.sum(weight.array != 0)
        print('color = ',s['color'],'chisq = ',chisq,'dof = ',dof)
        assert chisq < dof * 1.5  # These chisq are even (a lot) smaller.  Not sure why...
                                  # Anyway, I think the fit is working, just this test doesn't
                                  # seem quite the right thing.

    # Repeat without the cross-terms between color and u/v.
    config['psf']['interp']['max_order'] = { ('u','v') : 2 }
    config = galsim.config.CleanConfig(config)
    piff.piffify(config)
    psf = piff.read(psf_file)

    # Show that the basis now doesn't include cross terms:
    np.testing.assert_equal(psf.interp._orders, [2,2,1])
    assert psf.interp._max_order ==  { ('u','v') : 2 }
    s = psf.stars[0]
    print(s['u'], s['v'], s['color'])
    print('basis = ',psf.interp.basis(s))
    np.testing.assert_allclose(
        psf.interp.basis(s),
        [ 1, s['color'], s['v'], s['v']**2, s['u'], s['u']*s['v'], s['u']**2 ])

    # Still works just as well without the cross terms.
    for s in psf.stars:
        orig_stamp = s.image
        weight = s.weight
        offset = s.center_to_offset(s.fit.center)
        image = psf.draw(x=s['x'], y=s['y'], color=s['color'],
                         stamp_size=32, flux=s.fit.flux, offset=offset)
        resid = image - orig_stamp
        chisq = np.sum(resid.array**2 * weight.array)
        dof = np.sum(weight.array != 0)
        print('color = ',s['color'],'chisq = ',chisq,'dof = ',dof)
        assert chisq < dof * 1.5


@timer
def test_convert_func():
    """Test PixelGrid fitting with a non-trivial convert_func
    """

    # This is the kind of convert_func that might be used by ConvolvePSF
    # Start without noise and where the image is exactly representable by the converted PixelGrid.

    optics = galsim.OpticalPSF(lam=500, diam=8,
                               aberrations=[0.0,0.0,0.0,0.0,0.7,-0.8,0.7,0.5,0.7,-0.6,0.5,0.8],
                               obscuration=0.4)
    gauss = galsim.Gaussian(sigma=0.2)
    delta = galsim.DeltaFunction()

    convert_funcs = [
        lambda prof: prof,
        lambda prof: prof.shear(g1=0.2, g2=-0.05),
        lambda prof: prof.dilate(1.12),
        lambda prof: prof.shift(dx=0.1, dy=-0.05),
        lambda prof: galsim.Convolve(prof, delta),
        lambda prof: galsim.Convolve(prof, gauss),
        lambda prof: galsim.Convolve(prof, optics),
        lambda prof: prof + galsim.Convolve(gauss, optics),
    ]

    size = 5
    scale = 0.2
    flux = 1.e5
    interp = galsim.Lanczos(7)
    model_im = galsim.Gaussian(sigma=0.3).drawImage(nx=size,ny=size, scale=scale, method='no_pixel')
    model_im /= model_im.array.sum()
    model_ii = galsim.InterpolatedImage(model_im, x_interpolant=interp, use_true_center=False)

    for k, convert_func in enumerate(convert_funcs):
        print('Test convert_func #',k)
        prof = convert_func(model_ii)

        star = piff.Star.makeTarget(x=0, y=0, u=0, v=0, scale=0.2, stamp_size=32, flux=flux)
        prof.withFlux(flux).drawImage(image=star.image, center=star.image_pos, method='no_pixel')

        mod = piff.PixelGrid(scale, size, interp)
        star1 = mod.initialize(star).withFlux(flux=np.sum(star.image.array))
        star1 = mod.fit(star1, convert_func=convert_func)
        print('true params = ',model_im.array.ravel())
        print('fitted params = ',star1.fit.params)
        np.testing.assert_allclose(star1.fit.params, model_im.array.ravel(), rtol=2.e-3)

@timer
def test_convergence_centering_failed():

    # Before https://rubinobs.atlassian.net/browse/DM-49152, it was
    # running an infinite number of time. Reason is because fitting center
    # looks to fail in some cases. So now it should converge if center fail.
    # It should converged now and exclude properly stars that were not
    # able to be get a good center fit and then being reflux. If centering,
    # is fixed, this test might need to be removed.

    piffConfig = {
        'type': 'Simple',
        'model': {
            'type': 'PixelGrid',
            'scale': 0.2,
            'size': 25,
            'interp': 'Lanczos(11)'
        },
        'interp': {
            'type': 'BasisPolynomial',
            'order': 1,
            'solver': 'scipy'
        },
        'outliers': {
            'type': 'Chisq',
            'nsigma': 4.0,
            'max_remove': 0.05
        },
        'max_iter': 30
    }

    starData = fitsio.read('input/testStarsRubin.fits')
    image = starData["IMAGE"][0]
    weight = starData["WEIGHT"][0]
    x = starData["X"][0]
    y = starData["Y"][0]
    xmin = starData["XMIN"][0]
    xmax = starData["XMAX"][0]
    ymin = starData["YMIN"][0]
    ymax = starData["YMAX"][0]

    nstars = len(x)
    stars = []

    gswcs = galsim.PixelScale(0.20038369063248057)
    wcs = {0: gswcs}
    pointing = None

    stars = []

    for i in range(nstars):

        bds = galsim.BoundsI(
                    galsim.PositionI(xmin[i], ymin[i]),
                    galsim.PositionI(xmax[i], ymax[i])
                )
        gsImage = galsim.Image(bds, wcs=gswcs, dtype=float)
        gsImage.array[:] = image[i]

        gsWeight = galsim.Image(bds, wcs=gswcs, dtype=float)
        gsWeight.array[:] = weight[i]

        image_pos = galsim.PositionD(x[i], y[i])
        data = piff.StarData(
            gsImage,
            image_pos,
            weight=gsWeight,
            pointing=pointing
        )
        stars.append(piff.Star(data, None))

    piffResult = piff.PSF.process(piffConfig)
    piffResult.set_context(wcs)
    piffResult.fit(stars)

    assert piffResult.niter <= 6, 'Must converge within 6 iterations'
    # This star gets rejected after initialization, so it doesn't ever
    # construct its fit equations.
    assert piffResult.stars[28].is_flagged
    assert piffResult.stars[28].fit.A is None

    # It's possible for a fully masked star to get past that rejection check if it
    # uses init=delta and trust_pos=True.
    # It gets through to the fit stage before being rejected there.
    # In this case, it has an A parameter with 0 equations.
    stars[28].weight.setZero()
    stars[28].data.properties['trust_pos'] = True
    piffConfig['model']['init'] = 'delta'
    piffResult = piff.PSF.process(piffConfig)
    piffResult.set_context(wcs)
    piffResult.fit(stars)
    assert piffResult.stars[28].is_flagged
    assert np.shape(piffResult.stars[28].fit.A) == (0, 623)


@timer
def test_too_small():
    """Test that PixelGrid fails gracefully if the data images are too small to constrain
    the full extent of the pixel grid."""

    # This test comes directly from the bug report in issue #131
    import pickle
    stars = pickle.load(open("input/stars_131.pickle", "rb"))
    # This historical fixture predates the SED and gain fields initialized by StarData.__init__.
    for star in stars:
        star.data.bandpass = None
        star.data._sed_eff = None
        star.data.gain_image = None

    piffConfig = {
        'type': "Simple",
        'model': {
            'type': 'PixelGrid',
            'scale': 1.0,
            # The input data images are 21x21.
            # NOTE: size <= 23 worked here in Piff 1.5.
            #       But now requires size <= 21 to avoid exatrapolation around the edges.
            'size': 25
        },
        'interp': {
            'type': 'BasisPolynomial',
            'order': 1
        },
        'outliers': {
            'type': 'Chisq',
            'nsigma': 4,
            'max_remove': 0.05
        }
    }

    # Run on a single CCD, and in image coords rather than sky coords.
    wcs = {0: galsim.PixelScale(1.0)}
    piffResult = piff.PSF.process(piffConfig)
    piffResult.set_context(wcs)

    # The original behavior was to complete successfully, but the model had crazy values
    # off the edge of the constrained region.
    with CaptureLog(2) as cl:
        with np.testing.assert_raises(RuntimeError):
            piffResult.fit(stars, logger=cl.logger)
    assert "Image size (21,21) is too small to constrain this PixelGrid." in cl.output
    assert "Removed 12 stars in initialize" in cl.output

    # This configuration works.
    piffConfig['model']['size'] = 21
    piffResult = piff.PSF.process(piffConfig)
    piffResult.set_context(wcs)
    piffResult.fit(stars)
    im = piffResult.draw(10, 10)
    assert im(10,10) > 0


@timer
def test_matching_pixelgrid():
    """Reflux must preserve an exact fit at every detector pixel phase.
    """
    # An undersampled, continuously centered profile can have a nonzero sampled
    # centroid. Reflux must not mistake that sampling effect for a position error.
    model = piff.PixelGrid(scale=.055, size=11)
    x = (np.arange(11)-5)*model.scale
    u, v = np.meshgrid(x, x)
    params = np.exp(-(u*u+v*v)/(2*.06**2))
    params = (params / params.sum()).ravel()
    psf = piff.SimplePSF(model, piff.Mean())
    for phase in [(0., 0.), (.2, .3), (.4, .1)]:
        star = piff.Star.makeTarget(x=25+phase[0], y=25+phase[1], scale=.11,
                                    stamp_size=25).withFlux(1000.)
        star = piff.Star(star.data, star.fit.newParams(params, center=(0., 0.)))
        truth = model.draw(star)
        result = psf.reflux(truth)
        # The continuous model is already centered and fits exactly at every pixel phase.
        np.testing.assert_allclose(model.getProfile(params).centroid.x, 0., atol=1.e-15)
        np.testing.assert_allclose(result.fit.center, (0., 0.), atol=1.e-10)
        np.testing.assert_allclose(result.fit.flux, 1000., rtol=1.e-10)
        np.testing.assert_allclose(psf.drawStar(result).image.array, truth.image.array, atol=1.e-7)
        assert result.fit.chisq < 1.e-12


@timer
def test_single_pixel():
    """Check that the size=1 grid does not break the centering machinery.

    This is not a realistic PSF model, but it is an allowed grid size with no
    independent first-moment constraints, so it bypasses the usual centering transform.
    """
    # There are no independent first-moment constraints for this grid. Its sole
    # coefficient should recover the observed amplitude without reducing its dimension.
    model = piff.PixelGrid(scale=1., size=1, fit_flux=True)
    assert model.transform_params is None
    assert model.reconstruct_params is None
    star = piff.Star.makeTarget(x=20, y=20, scale=1., stamp_size=9).withFlux(10.)
    star.image.array[4, 4] = 7.
    star = piff.Star(star.data, star.fit.newParams(np.ones(1)))
    fitted = model.fit(star)
    np.testing.assert_allclose(fitted.fit.params, [.7], atol=1.e-12)


@timer
def test_solution_io():
    """Preserve rendered profiles through I/O for full and reduced parameter coordinates.
    """
    for interp_type in ['BasisPolynomial', 'Polynomial', 'Mean', 'KNN', 'Fixed']:
        model = piff.PixelGrid(scale=1., size=3, fit_flux=True)
        if interp_type == 'Mean':
            interp = piff.Mean()
        elif interp_type == 'KNN':
            interp = piff.KNNInterp(n_neighbors=1)
        elif interp_type == 'Fixed':
            interp = piff.Fixed()
        else:
            interp = getattr(piff, interp_type)(order=0)
        psf = piff.SimplePSF(model, interp)
        psf.set_context({0: galsim.PixelScale(1.)})

        # Keep an offset full-coordinate solution unchanged, including its centroid.
        params = np.array([.01, .02, .03, .04, .5, .08, .02, .03, .04])
        star = piff.Star.makeTarget(x=20, y=20, scale=1., stamp_size=9,
                                    properties={'chipnum': 0})
        star = piff.Star(star.data, star.fit.newParams(params))
        psf.stars = psf.interp.initialize([star])
        if interp_type in ['Mean', 'KNN', 'Fixed']:
            interp.solve([star])
        image = psf.draw(x=20, y=20, stamp_size=9)
        assert abs(model.getProfile(params).centroid.x) > .01
        file_name = os.path.join('output', 'pixel_existing.piff')
        psf.write(file_name)
        restored = piff.read(file_name)
        np.testing.assert_allclose(restored.draw(x=20, y=20, stamp_size=9).array,
                                   image.array, atol=1.e-12)
        interpolated = restored.interpolateStar(star)
        np.testing.assert_allclose(interpolated.fit.params, params, atol=1.e-12)

        # Remove the metadata to mimic a file written before fitting-coordinate transforms.
        from astropy.io import fits
        with fits.open(file_name, mode='update') as hdus:
            del hdus['psf_interp_param_coordinates']
        restored = piff.read(file_name)
        np.testing.assert_allclose(restored.draw(x=20, y=20, stamp_size=9).array,
                                   image.array, atol=1.e-12)
        interpolated = restored.interpolateStar(star)
        np.testing.assert_allclose(interpolated.fit.params, params, atol=1.e-12)

        # Now fit in reduced coordinates and verify reconstruction after a round trip.
        # Note -- Fixed doesn't transform the parameters to the reduced coordinates.
        #         It just keeps the full parameter array intact.
        star = piff.Star.makeTarget(x=20, y=20, scale=1., stamp_size=9,
                                    properties={'chipnum': 0}).withFlux(10.)
        star.image.array[3:6, 3:6] = [[.2, .4, .2], [.4, 6., .4], [.2, .4, .2]]
        initialized, _ = psf.initialize_params([star])
        psf.stars, _ = psf.single_iteration(initialized, None, None, None)
        assert psf.stars[0].fit.params.shape == (9,)
        if interp_type == 'Fixed':
            np.testing.assert_array_equal(interp.mean, initialized[0].fit.params)
        expected = psf.draw(x=20, y=20, stamp_size=9)
        file_name = os.path.join('output', 'pixel_transformed.piff')
        psf.write(file_name)
        restored = piff.read(file_name)
        result = restored.draw(x=20, y=20, stamp_size=9)
        np.testing.assert_allclose(result.array, expected.array, atol=1.e-12)


if __name__ == '__main__':
    #import cProfile, pstats
    #pr = cProfile.Profile()
    #pr.enable()
    test_simplest()
    test_oversample()
    test_center()
    test_interp()
    test_basis_interp()
    test_missing()
    test_gradient()
    test_undersamp()
    test_undersamp_shift()
    test_undersamp_drift()
    test_single_image()
    test_des_image()
    test_des2()
    test_var()
    test_color()
    test_convert_func()
    test_convergence_centering_failed()
    test_too_small()
    test_matching_pixelgrid()
    test_single_pixel()
    test_solution_io()
    #pr.disable()
    #ps = pstats.Stats(pr).sort_stats('tottime')
    #ps.print_stats(20)
