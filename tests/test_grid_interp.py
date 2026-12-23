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

import numpy as np
import galsim
import piff
import os

from piff_test_helper import timer


def make_star(u, v, params, params_var=None):
    """Make a Star at (u,v) with the given fit parameters (no image content).
    """
    star = piff.Star.makeTarget(x=None, y=None, u=u, v=v, scale=0.26, stamp_size=16)
    fit = piff.StarFit(np.array(params, dtype=float),
                       params_var=None if params_var is None else np.array(params_var),
                       flux=1.)
    return piff.Star(star.data, fit)


def smooth_field(u, v):
    """A smooth 3-parameter field: linear, quadratic, and sinusoidal components.
    """
    return np.array([0.5 + 0.1*u - 0.05*v,
                     0.01*u*v + 0.002*u**2,
                     np.sin(0.3*u) * np.cos(0.2*v)])


@timer
def test_freeze_polynomial():
    """Freezing an order-1 Polynomial onto a grid reproduces it exactly (bilinear
    interpolation is exact for linear fields), and the grid clamps outside its bounds.
    """
    rng = np.random.RandomState(1234)
    nstars = 60
    u = rng.uniform(-10, 10, nstars)
    v = rng.uniform(-10, 10, nstars)
    stars = [make_star(u[i], v[i], smooth_field(u[i], v[i])) for i in range(nstars)]

    poly = piff.Polynomial(order=1)
    poly.initialize(stars)
    poly.solve(stars)

    # Evaluate the polynomial at the nodes and install the values in a GridInterp.
    bounds = (-12., 12., -11., 11.)
    nx, ny = 7, 5
    grid = piff.GridInterp(keys=('u','v'), bounds=bounds, nx=nx, ny=ny)
    assert grid.property_names == ('u','v')
    np.testing.assert_allclose(grid.center, (0., 0.))
    xs = np.linspace(bounds[0], bounds[1], nx)
    ys = np.linspace(bounds[2], bounds[3], ny)
    targets = [make_star(x, y, np.zeros(3)) for y in ys for x in xs]
    targets = poly.interpolateList(targets)
    values = np.array([t.fit.params for t in targets]).reshape(ny, nx, 3)
    grid.set_node_values(values)
    assert grid.nparams == 3

    # Random positions inside the grid: exact agreement with the polynomial.
    test = [make_star(rng.uniform(-12, 12), rng.uniform(-11, 11), np.zeros(3))
            for i in range(50)]
    p_poly = np.array([s.fit.params for s in poly.interpolateList(test)])
    p_grid = np.array([s.fit.params for s in grid.interpolateList(test)])
    np.testing.assert_allclose(p_grid, p_poly, rtol=1.e-10, atol=1.e-10)

    # interpolate (single star) and inplace semantics.
    s1 = grid.interpolate(test[0])
    np.testing.assert_allclose(s1.fit.params, p_grid[0], rtol=1.e-10)
    s2 = grid.interpolate(test[0], inplace=True)
    assert s2 is test[0]
    np.testing.assert_allclose(test[0].fit.params, p_grid[0], rtol=1.e-10)

    # Outside the bounds, the interpolation is clamped to the edge.
    far = make_star(100., 0.3, np.zeros(3))
    edge = make_star(bounds[1], 0.3, np.zeros(3))
    np.testing.assert_allclose(grid.interpolate(far).fit.params,
                               grid.interpolate(edge).fit.params, rtol=1.e-10)

    # A quadratic field is reproduced with an error that scales as the cell size squared.
    poly2 = piff.Polynomial(order=2)
    poly2.initialize(stars)
    poly2.solve(stars)
    errors = []
    for n in [5, 9, 17]:
        grid2 = piff.GridInterp(bounds=bounds, nx=n, ny=n)
        xs = np.linspace(bounds[0], bounds[1], n)
        ys = np.linspace(bounds[2], bounds[3], n)
        targets = [make_star(x, y, np.zeros(3)) for y in ys for x in xs]
        values = np.array([t.fit.params for t in poly2.interpolateList(targets)]).reshape(n, n, 3)
        grid2.set_node_values(values)
        p2 = np.array([s.fit.params for s in poly2.interpolateList(test)])
        g2 = np.array([s.fit.params for s in grid2.interpolateList(test)])
        errors.append(np.max(np.abs(g2 - p2)))
    # Halving the cell size divides the error by ~4.
    assert errors[1] < 0.35 * errors[0]
    assert errors[2] < 0.35 * errors[1]


@timer
def test_solve():
    """Fit the grid to scattered stars, including a half-covered domain.
    """
    rng = np.random.RandomState(4321)
    nstars = 2000
    u = rng.uniform(-10, 10, nstars)
    v = rng.uniform(-10, 10, nstars)
    noise = 0.01
    stars = []
    for i in range(nstars):
        params = smooth_field(u[i], v[i]) + rng.normal(0, noise, 3)
        stars.append(make_star(u[i], v[i], params, params_var=[noise**2]*3))

    grid = piff.GridInterp(keys=('u','v'), nx=21, ny=21)
    grid.initialize(stars)
    assert grid.nparams == 3
    grid.solve(stars)
    # Bounds were set from the stars, padded by half a cell.
    assert grid.bounds[0] < np.min(u) and grid.bounds[1] > np.max(u)
    assert grid.bounds[2] < np.min(v) and grid.bounds[3] > np.max(v)

    test = [make_star(rng.uniform(-9, 9), rng.uniform(-9, 9), np.zeros(3)) for i in range(200)]
    truth = np.array([smooth_field(s.data['u'], s.data['v']) for s in test])
    pred = np.array([s.fit.params for s in grid.interpolateList(test)])
    # The bilinear approximation of the sinusoid at this resolution is accurate to a
    # few percent of its amplitude; the linear component is exact up to the noise.
    np.testing.assert_allclose(pred[:,0], truth[:,0], atol=5*noise)
    np.testing.assert_allclose(pred, truth, atol=0.05)

    # Stars without errors are weighted uniformly.
    stars_noerr = [piff.Star(s.data, piff.StarFit(s.fit.params)) for s in stars]
    grid2 = piff.GridInterp(keys=('u','v'), nx=21, ny=21)
    grid2.initialize(stars_noerr)
    grid2.solve(stars_noerr)
    pred2 = np.array([s.fit.params for s in grid2.interpolateList(test)])
    np.testing.assert_allclose(pred2, pred, atol=1.e-8)

    # Half-covered domain: the empty half is filled smoothly (finite everywhere), and
    # the covered half is still accurate.
    half = [s for s in stars if s.data['u'] < 0]
    grid3 = piff.GridInterp(keys=('u','v'), bounds=(-10, 10, -10, 10), nx=21, ny=21)
    grid3.initialize(half)
    grid3.solve(half)
    assert np.all(np.isfinite(grid3.values))
    test_left = [s for s in test if s.data['u'] < -1]
    truth_left = np.array([smooth_field(s.data['u'], s.data['v']) for s in test_left])
    pred_left = np.array([s.fit.params for s in grid3.interpolateList(test_left)])
    np.testing.assert_allclose(pred_left, truth_left, atol=0.05)

    # Invalid construction arguments.
    with np.testing.assert_raises(ValueError):
        piff.GridInterp(keys=('u',))
    with np.testing.assert_raises(ValueError):
        piff.GridInterp(nx=1)
    with np.testing.assert_raises(ValueError):
        piff.GridInterp(bounds=(0, 1, 2))
    with np.testing.assert_raises(ValueError):
        piff.GridInterp(bounds=(1, 0, 0, 1))
    with np.testing.assert_raises(ValueError):
        piff.GridInterp(regularization=-1)
    with np.testing.assert_raises(RuntimeError):
        piff.GridInterp().interpolateList(test)
    with np.testing.assert_raises(RuntimeError):
        piff.GridInterp().set_node_values(np.zeros((3,3,1)))
    with np.testing.assert_raises(ValueError):
        piff.GridInterp(bounds=(0,1,0,1), nx=4, ny=3).set_node_values(np.zeros((4,4,1)))


@timer
def test_io():
    """Config construction and FITS round trip.
    """
    os.makedirs('output', exist_ok=True)
    rng = np.random.RandomState(999)

    config = {'type': 'Grid', 'keys': ['x', 'y'], 'bounds': [0., 100., 0., 200.],
              'nx': 6, 'ny': 11, 'regularization': 1.e-2}
    grid = piff.Interp.process(config)
    assert isinstance(grid, piff.GridInterp)
    assert grid.property_names == ('x', 'y')
    assert grid.nx == 6 and grid.ny == 11
    values = rng.normal(size=(11, 6, 2))
    grid.set_node_values(values)

    # Keys 'x','y' use the image position of the star.
    star = piff.Star.makeTarget(x=33.3, y=120.7, scale=0.2, stamp_size=8)
    star = piff.Star(star.data, piff.StarFit(np.zeros(2)))
    p = grid.interpolate(star).fit.params

    file_name = os.path.join('output', 'test_grid.fits')
    with piff.writers.FitsWriter.open(file_name) as w:
        grid.write(w, 'grid')
    with piff.readers.FitsReader.open(file_name) as r:
        grid2 = piff.Interp.read(r, 'grid')
    assert isinstance(grid2, piff.GridInterp)
    assert grid2.property_names == ('x', 'y')
    assert grid2.nx == 6 and grid2.ny == 11
    np.testing.assert_allclose(grid2.bounds, grid.bounds)
    np.testing.assert_allclose(grid2.values, values)
    np.testing.assert_allclose(grid2.interpolate(star).fit.params, p)

    # Writing before the values are set is an error.
    with np.testing.assert_raises(RuntimeError):
        with piff.writers.FitsWriter.open(file_name) as w:
            piff.GridInterp(bounds=(0,1,0,1)).write(w, 'grid')


if __name__ == '__main__':
    test_freeze_polynomial()
    test_solve()
    test_io()
