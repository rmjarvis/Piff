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

"""
.. module:: grid_interp
"""

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from .interp import Interp
from .star import Star

class GridInterp(Interp):
    """
    An interpolator that stores the parameter vector on a regular grid of nodes in two
    star properties and interpolates bilinearly between the nodes.

    This is a cheap, local interpolation scheme with no assumption on the functional form
    of the parameter field beyond smoothness at the scale of the grid spacing.  It has two
    main uses:

    1. As a regular interpolator: `solve` fits the node values to the stars by weighted
       least squares, with a small Laplacian regularization so that grid cells without any
       star get a smooth fill from their neighbors.
    2. As a "frozen" version of a more expensive interpolator: evaluate the other
       interpolator on target stars placed exactly at the nodes (e.g. with
       `Star.makeTarget`) and install the results with `set_node_values`.  The grid then
       reproduces the other interpolator at the nodes exactly and is cheap to evaluate and
       to serialize.  This is how a Gaussian process fit over a full focal plane can be
       distributed as small per-chip PSF objects.

    Positions outside the grid are clamped to its edges, i.e. the interpolation is
    extrapolated as a constant along each axis.

    Use type name "Grid" in a config field to use this interpolant.

    :param keys:            A list of two keys for properties that will be interpolated.
                            [default: ('u','v')]
    :param bounds:          The extent of the grid, as (min1, max1, min2, max2) in the units
                            of the two keys.  [default: None, which means use the extent of
                            the stars given to `solve`, padded by half a grid cell on each side]
    :param nx:              The number of nodes along the first key. [default: 16]
    :param ny:              The number of nodes along the second key. [default: 16]
    :param regularization:  The strength of the Laplacian regularization of the node values
                            in `solve`, relative to the mean diagonal of the normal matrix.
                            [default: 1.e-3]
    :param logger:          A logger object for logging debug info. [default: None]
    """
    _type_name = 'Grid'

    def __init__(self, keys=('u','v'), bounds=None, nx=16, ny=16, regularization=1.e-3,
                 logger=None):
        if len(keys) != 2:
            raise ValueError("GridInterp requires exactly 2 keys. Got %r"%(keys,))
        if nx < 2 or ny < 2:
            raise ValueError("nx and ny must be at least 2. Got %s, %s"%(nx, ny))
        if regularization < 0:
            raise ValueError("regularization must be >= 0. Got %s"%regularization)
        self.keys = tuple(keys)
        self.nx = int(nx)
        self.ny = int(ny)
        self.regularization = float(regularization)
        self.kwargs = {
            'keys': keys,
            'nx': self.nx,
            'ny': self.ny,
            'regularization': self.regularization,
        }
        self.bounds = None
        if bounds is not None:
            self._set_bounds(bounds)
            self.kwargs['bounds'] = list(self.bounds)
        self.values = None
        self.nparams = None
        self.set_num(None)

    def _set_bounds(self, bounds):
        bounds = tuple(float(b) for b in bounds)
        if len(bounds) != 4:
            raise ValueError("bounds must have 4 elements (min1, max1, min2, max2). "
                             "Got %r"%(bounds,))
        if bounds[1] <= bounds[0] or bounds[3] <= bounds[2]:
            raise ValueError("bounds must have min < max in both directions. Got %r"%(bounds,))
        self.bounds = bounds
        self.x_nodes = np.linspace(bounds[0], bounds[1], self.nx)
        self.y_nodes = np.linspace(bounds[2], bounds[3], self.ny)

    @property
    def property_names(self):
        """List of properties used by this interpolant.
        """
        return self.keys

    @property
    def center(self):
        """The center of the grid, as a tuple in the units of the two keys.
        """
        if self.bounds is None:
            raise RuntimeError("The grid bounds are not set yet.")
        return (0.5*(self.bounds[0]+self.bounds[1]), 0.5*(self.bounds[2]+self.bounds[3]))

    @property
    def degenerate_points(self):
        return False

    def getProperties(self, star, logger=None):
        """Extract the appropriate properties to use as the independent variables for the
        interpolation.

        Take self.keys from star.data

        :param star:    A Star instances from which to extract the properties to use.

        :returns:       A np vector of these properties.
        """
        return np.array([star.data[key] for key in self.keys])

    def _basis(self, X):
        """The bilinear interpolation weights of the nodes at the given positions.

        :param X:   The positions. (n_samples, 2)

        :returns: a scipy sparse matrix of shape (n_samples, nx*ny)
        """
        if self.bounds is None:
            raise RuntimeError("The grid bounds are not set yet.")
        X = np.atleast_2d(X)
        n = X.shape[0]
        dx = (self.bounds[1] - self.bounds[0]) / (self.nx - 1)
        dy = (self.bounds[3] - self.bounds[2]) / (self.ny - 1)
        # Positions outside the grid are clamped to its edges.
        gx = np.clip((X[:,0] - self.bounds[0]) / dx, 0., self.nx - 1.)
        gy = np.clip((X[:,1] - self.bounds[2]) / dy, 0., self.ny - 1.)
        ix = np.clip(np.floor(gx).astype(int), 0, self.nx - 2)
        iy = np.clip(np.floor(gy).astype(int), 0, self.ny - 2)
        tx = gx - ix
        ty = gy - iy
        # The four corners of the cell containing each position, grouped by corner.
        cols = np.concatenate([iy*self.nx + ix, iy*self.nx + ix + 1,
                               (iy+1)*self.nx + ix, (iy+1)*self.nx + ix + 1])
        vals = np.concatenate([(1.-tx)*(1.-ty), tx*(1.-ty), (1.-tx)*ty, tx*ty])
        rows = np.concatenate([np.arange(n)]*4)
        return scipy.sparse.csr_matrix((vals, (rows, cols)), shape=(n, self.nx*self.ny))

    def _laplacian(self):
        """The 5-point Laplacian operator on the node grid (with Neumann edges), as a
        scipy sparse matrix of shape (nx*ny, nx*ny).
        """
        nx, ny = self.nx, self.ny
        index = np.arange(nx*ny).reshape(ny, nx)
        rows = []
        cols = []
        vals = []
        for shift in [(0,1), (1,0)]:
            a = index[:ny-shift[0], :nx-shift[1]].ravel()
            b = index[shift[0]:, shift[1]:].ravel()
            # Each neighbor pair contributes +1 on the diagonal of both and -1 off-diagonal.
            rows.extend([a, b, a, b])
            cols.extend([a, b, b, a])
            vals.extend([np.ones_like(a), np.ones_like(b),
                         -np.ones_like(a), -np.ones_like(b)])
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        vals = np.concatenate(vals).astype(float)
        return scipy.sparse.csr_matrix((vals, (rows, cols)), shape=(nx*ny, nx*ny))

    def set_node_values(self, values):
        """Install the parameter vectors at the nodes directly (no fit).

        :param values:  The node values, with shape (ny, nx, nparams).
        """
        if self.bounds is None:
            raise RuntimeError("The grid bounds must be set to use set_node_values.")
        values = np.asarray(values, dtype=float)
        if values.ndim != 3 or values.shape[0] != self.ny or values.shape[1] != self.nx:
            raise ValueError("values must have shape (ny, nx, nparams) = (%d, %d, nparams). "
                             "Got %s"%(self.ny, self.nx, values.shape))
        self.values = values
        self.nparams = values.shape[2]

    def initialize(self, stars, logger=None):
        """Initialize both the interpolator to some state prefatory to any solve iterations and
        initialize the stars for use with this interpolator.

        :param stars:   A list of Star instances to interpolate between
        :param logger:  A logger object for logging debug info. [default: None]

        :returns: the input stars (unchanged)
        """
        params = stars[0].fit.get_params(self._num)
        if params is not None:
            self.nparams = len(params)
        return stars

    def solve(self, stars, logger=None):
        """Solve for the node values given a list of stars, by weighted least squares with a
        Laplacian regularization.

        The weights are the inverse parameter variances (``star.fit.params_var``) when
        available, else uniform.  If the bounds were not given at construction, they are
        set from the extent of the stars, padded by half a grid cell on each side.

        :param stars:       A list of Star instances to interpolate between
        :param logger:      A logger object for logging debug info. [default: None]
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)

        X = np.array([self.getProperties(star) for star in stars])
        Y = np.array([star.fit.get_params(self._num) for star in stars])
        self.nparams = Y.shape[1]
        params_var = [star.fit.get_params_var(self._num) for star in stars]
        if any(pv is None for pv in params_var):
            W = np.ones(Y.shape)
        else:
            params_var = np.array(params_var, dtype=float)
            W = np.ones(Y.shape)
            good = np.isfinite(params_var) & (params_var > 0)
            W[good] = 1./params_var[good]
            # Normalize to a mean weight of 1 per parameter, so the regularization strength
            # (relative to the normal matrix) does not depend on the error scale.
            W /= np.mean(W, axis=0)

        if self.bounds is None:
            xmin, xmax = np.min(X[:,0]), np.max(X[:,0])
            ymin, ymax = np.min(X[:,1]), np.max(X[:,1])
            # Pad by half a cell; guard against a degenerate (zero-width) extent.
            dx = (xmax - xmin) / (self.nx - 1) if xmax > xmin else 1.
            dy = (ymax - ymin) / (self.ny - 1) if ymax > ymin else 1.
            self._set_bounds((xmin - 0.5*dx, xmax + 0.5*dx, ymin - 0.5*dy, ymax + 0.5*dy))
            self.kwargs['bounds'] = list(self.bounds)
        logger.debug("GridInterp: %d x %d nodes over bounds %s", self.nx, self.ny, self.bounds)

        B = self._basis(X)
        L = self._laplacian()
        LtL = (L.T @ L).tocsr()
        values = np.zeros((self.ny, self.nx, self.nparams))
        for j in range(self.nparams):
            Wj = scipy.sparse.diags(W[:,j])
            BtW = B.T @ Wj
            A = (BtW @ B).tocsr()
            lam = self.regularization * np.mean(A.diagonal())
            if lam > 0:
                A = A + lam * LtL
            rhs = BtW @ Y[:,j]
            c = scipy.sparse.linalg.spsolve(A.tocsc(), rhs)
            values[:,:,j] = c.reshape(self.ny, self.nx)
        self.values = values

    def interpolate(self, star, logger=None, inplace=False):
        """Perform the interpolation to find the interpolated parameter vector at some position.

        :param star:        A Star instance to which one wants to interpolate
        :param logger:      A logger object for logging debug info. [default: None]
        :param inplace:     Whether to update the parameters in place, in which case the
                            returned star is the same object as the input star. [default: False]

        :returns: a Star instance with its StarFit member holding the interpolated parameters
        """
        return self.interpolateList([star], logger=logger, inplace=inplace)[0]

    def interpolateList(self, stars, logger=None, inplace=False):
        """Perform the interpolation for a list of stars.

        :param stars:       A list of Star instances to which to interpolate.
        :param logger:      A logger object for logging debug info. [default: None]
        :param inplace:     Whether to update the parameters in place, in which case the
                            returned stars are the same objects as the input stars. [default: False]

        :returns: a list of Star instances with interpolated parameters
        """
        if self.values is None:
            raise RuntimeError("The node values are not set yet (call solve or set_node_values).")
        X = np.array([self.getProperties(star) for star in stars])
        Y = self._basis(X) @ self.values.reshape(self.nx*self.ny, self.nparams)
        fitted_stars = []
        for y, star in zip(Y, stars):
            if inplace:
                star.fit.updateParams(y, num=self._num)
            else:
                star = Star(star.data, star.fit.newParams(y, num=self._num))
            fitted_stars.append(star)
        return fitted_stars

    def _finish_write(self, writer):
        """Finish the writing process with any class-specific steps.

        Write the node coordinates and values, one row per node.

        :param writer:      A writer object that encapsulates the serialization format.
        """
        if self.values is None:
            raise RuntimeError("The node values are not set yet (call solve or set_node_values).")
        xx, yy = np.meshgrid(self.x_nodes, self.y_nodes)
        dtypes = [('IX', int), ('IY', int), ('XNODE', float), ('YNODE', float),
                  ('VALUES', float, (self.nparams,))]
        data = np.empty(self.nx*self.ny, dtype=dtypes)
        iy, ix = np.indices((self.ny, self.nx))
        data['IX'] = ix.ravel()
        data['IY'] = iy.ravel()
        data['XNODE'] = xx.ravel()
        data['YNODE'] = yy.ravel()
        data['VALUES'] = self.values.reshape(self.nx*self.ny, self.nparams)
        writer.write_table('nodes', data)

    def _finish_read(self, reader):
        """Finish the reading process with any class-specific steps.

        :param reader:      A reader object that encapsulates the serialization format.
        """
        data = reader.read_table('nodes')
        assert data is not None
        ix = data['IX']
        iy = data['IY']
        nx = int(np.max(ix)) + 1
        ny = int(np.max(iy)) + 1
        if nx != self.nx or ny != self.ny:
            raise ValueError("Inconsistent grid size in file: %d x %d vs %d x %d"%(
                             nx, ny, self.nx, self.ny))
        self._set_bounds((np.min(data['XNODE']), np.max(data['XNODE']),
                          np.min(data['YNODE']), np.max(data['YNODE'])))
        self.kwargs['bounds'] = list(self.bounds)
        vals = np.asarray(data['VALUES']).reshape(len(data), -1)
        values = np.zeros((ny, nx, vals.shape[1]))
        values[iy, ix, :] = vals
        self.set_node_values(values)
