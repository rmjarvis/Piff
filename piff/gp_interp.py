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
.. module:: gp_interp
"""

import numpy as np
import warnings
import copy
import galsim
import treegp

from .interp import Interp
from .star import Star

class GPInterp(Interp):
    """
    An interpolator that models the underlying field as a Gaussian process.

    Gaussian process regression, also known as “Kriging,” assumes that the parameters
    are drawn from a multi-dimensional Gaussian random field across the (u, v) space.
    It requires an estimate of the spatial covariance function of p, commonly referred to
    as the kernel.

    The interpolation estimate at an arbitrary location (u, v) is the minimum variance
    unbiased estimate from the Gaussian distribution at that location conditioned on the
    values of the parameters measured at all the PSF stars.

    The implemention of this class use the treegp module. (https://github.com/PFLeget/treegp)
    It can use any of the kernels defined in scikit-learn (https://scikit-learn.org/)
    to define the covariance matrix as well as a custom VonKarman kernel defined in treegp.
    The default kernel is the so-called "squared exponential" or "radial basis function" kernel,
    known as RBF in scikit-learn.

    The default behavior involves measuring the radial two-point correlation function with
    TreeCorr (https://github.com/rmjarvis/TreeCorr) and then fitting the hyper-parameters of
    the kernel that best fits this measurement.  This can be done either isotropically
    or anisotropically.  There are also options to use the traditional maximum likelihood
    optimization or no optimization if preferred.  See the ``optimizer`` parameter below.

    The "empirical-2pcf" optimizer (TURBO-GP, cf. RTN-129 and Gomes et al. 2025) does not
    fit any kernel at all: the measured two-dimensional 2-point correlation function is
    cleaned (apodized, Fourier-thresholded) and used directly as the kernel, and the
    Gaussian process is solved on a grid with FFTs and conjugate gradient.  This scales to
    tens of thousands of stars (e.g. a full focal plane) in a few seconds per parameter.
    It needs enough stars to measure a 2-point correlation function (typically several
    hundred at least), so it is best suited to multi-chip fits.  Note that the kernel
    argument is ignored by this optimizer (it must be left to its default value).

    Use type name "GP" or "GaussianProcess" in a config field to use this interpolant.

    :param keys:         A list of keys for properties that will be interpolated.  Must be 2
                         properties, which can be used to calculate a 2-point correlation
                         function. [default: ('u','v')]
    :param kernel:       A string that can be evaled to make a
                         ``sklearn.gaussian_process.kernels.Kernel`` object. Could be also a list
                         of Kernels objects (one per PSF param).  The reprs of sklear Kernels
                         will work, as well as the repr of a custom treegp VonKarman object.
                         Ignored (and must be left to its default) if optimizer is
                         "empirical-2pcf".  [default: 'RBF(1)']
    :param optimizer:    Indicates which techniques to use for optimizing the kernel. Five options
                         are available:

                            * "isotropic" = use an isotropic radial 2-point correlation function
                              estimated by TreeCorr.
                            * "anisotropic" = use an anisotropic two-dimensional 2-point
                              correlation function estimated by TreeCorr.
                            * "likelihood" = use the classical Gaussian process maximum
                              likelihood method.
                            * "empirical-2pcf" = use the measured two-dimensional 2-point
                              correlation function directly as the kernel, with no
                              hyperparameter fit (TURBO-GP).
                            * "none" = don't do any kernal optimization.

                         [default: "isotropic"]
    :param rows:         A list of integer which indicates which rows of Star.fit.param
                         need to be interpolated using GPs. [default: None, which means all rows]
    :param normalize:    Whether to normalize the interpolation parameters to have a mean of 0.
                         Normally, the parameters being interpolated are not mean 0, so you would
                         want this to be True, but if your parameters have an a priori mean of 0,
                         then subtracting off the realized mean would be invalid.  [default: True]
    :param white_noise:  A float value that indicate the ammount of white noise that you want to
                         use during the gp interpolation. This is an additional uncorrelated noise
                         added in quadrature to the measured uncertainties of the PSF parameters.
                         This should be given as a "sigma" value, not a variance.  If the stars
                         carry no parameter uncertainties (``star.fit.params_var`` is None), this
                         is the only noise term, and it should be set to a non-zero value.
                         [default: 0.]
    :param nbins:        Number of bins (in each direction using a 2D correlation function)
                         used in TreeCorr to compute the 2-point correlation function. Used only if
                         optimizer is "isotropic" or "anisotropic". [default: 20]
    :param min_sep:      Minimum separation between pairs when computing 2-point correlation
                         function in arcsec (or more generally the same units as the keys).
                         Compute automaticaly if it is not given. Used only if optimizer is
                         "isotropic" or "anisotropic".  [default: None]
    :param max_sep:      Maximum separation between pairs when computing 2-point correlation
                         function in arcsec (or more generally the same units as the keys).
                         Compute automaticaly if it is not given. Used only if optimizer is
                         "isotropic", "anisotropic" or "empirical-2pcf".  For "empirical-2pcf",
                         this is also the half width of the 2-point correlation function grid
                         used as the kernel (the kernel is zero beyond this separation).
                         [default: None]
    :param l0:           Initial guess for correlation length when optimzer is "anisotropic" in
                         arcsec (or more generally the same units as the keys). [default: 3000.]
    :param average_fits: A fits file that have the spatial average functions of PSF parameters
                         build in it. Build using meanify and piff output across different
                         exposures. See meanify documentation for details. [default: None]
    :param n_neighbors:  Number of neighbors to use for interpolating the spatial average using
                         a KNeighbors interpolation. Used only if average_fits is not None.
                         [defaulf: 4]
    :param pixel_size:   Pixel size of the 2-point correlation function grid used as the kernel,
                         in the same units as the keys.  Used only if optimizer is
                         "empirical-2pcf".  [default: None, which means treegp picks it from the
                         star density]
    :param power_threshold: Signal-to-noise threshold below which Fourier modes of the measured
                         2-point correlation function are set to zero.  Used only if optimizer
                         is "empirical-2pcf".  [default: 2.5]
    :param apodize:      Whether to apodize the measured 2-point correlation function before
                         taking its Fourier transform.  Used only if optimizer is
                         "empirical-2pcf".  [default: True]
    :param apod_window:  Apodization window function: "blackman-harris" or "hann".  Used only
                         if optimizer is "empirical-2pcf".  [default: "blackman-harris"]
    :param apod_radius:  Separation (same units as the keys) where the apodization window
                         reaches zero.  Used only if optimizer is "empirical-2pcf".
                         [default: None, which means max_sep]
    :param apod_anisotropy: Anisotropy of the apodization window: None (isotropic) or "auto"
                         (measure the anisotropy of the 2-point correlation function with
                         adaptive moments and use a matched elliptical window).  Used only if
                         optimizer is "empirical-2pcf".  [default: None]
    :param apod_g_scale: Factor multiplying the measured anisotropy of the apodization window
                         when apod_anisotropy is "auto".  Used only if optimizer is
                         "empirical-2pcf".  [default: 1.]
    :param solve_method: How to solve the Gaussian process for the "empirical-2pcf" optimizer:
                         "spectral" (grid convolution with FFTs and conjugate gradient; fast
                         and memory-light) or "direct" (dense Cholesky).  Used only if
                         optimizer is "empirical-2pcf".  [default: None, which means "spectral"]
    :param cg_rtol:      Relative tolerance of the conjugate gradient solve when solve_method
                         is "spectral".  [default: 1.e-7]
    :param cg_maxiter:   Maximum number of conjugate gradient iterations when solve_method is
                         "spectral".  [default: 500]
    :param logger:       A logger object for logging debug info. [default: None]
    """
    _type_name = 'GP'

    # treegp currently uses slightly different names for these
    treegp_alias = {
        'none' : 'none',
        'likelihood' : 'log-likelihood',
        'isotropic' : 'two-pcf',
        'anisotropic' : 'anisotropic',
        'empirical-2pcf' : 'empirical-2pcf',
    }

    def __init__(self, keys=('u','v'), kernel='RBF(1)',
                 optimizer='isotropic', normalize=True, l0=3000.,
                 white_noise=0., n_neighbors=4, average_fits=None,
                 nbins=20, min_sep=None, max_sep=None,
                 pixel_size=None, power_threshold=2.5, apodize=True,
                 apod_window='blackman-harris', apod_radius=None,
                 apod_anisotropy=None, apod_g_scale=1.,
                 solve_method=None, cg_rtol=1.e-7, cg_maxiter=500,
                 rows=None, logger=None):

        self.keys = keys
        self.optimizer = optimizer
        self.l0 = l0
        self.n_neighbors = n_neighbors
        self.average_fits = average_fits
        self.nbins = nbins
        self.min_sep = min_sep
        self.max_sep = max_sep
        self.normalize = normalize
        self.white_noise = white_noise
        self.kernel = kernel
        self.rows = rows
        self.pixel_size = pixel_size
        self.power_threshold = power_threshold
        self.apodize = apodize
        self.apod_window = apod_window
        self.apod_radius = apod_radius
        # Allow the string 'none' (convenient in config files) as a synonym for None.
        if isinstance(apod_anisotropy, str) and apod_anisotropy.lower() == 'none':
            apod_anisotropy = None
        self.apod_anisotropy = apod_anisotropy
        self.apod_g_scale = apod_g_scale
        self.solve_method = solve_method
        self.cg_rtol = cg_rtol
        self.cg_maxiter = cg_maxiter

        # All the constructor arguments (except rows and logger) are saved, so that a
        # serialized interpolator can be rebuilt with the same settings.
        self.kwargs = {
            'keys': keys,
            'kernel': kernel,
            'optimizer': optimizer,
            'normalize': normalize,
            'l0': l0,
            'white_noise': white_noise,
            'n_neighbors': n_neighbors,
            'average_fits': average_fits,
            'nbins': nbins,
            'min_sep': min_sep,
            'max_sep': max_sep,
            'pixel_size': pixel_size,
            'power_threshold': power_threshold,
            'apodize': apodize,
            'apod_window': apod_window,
            'apod_radius': apod_radius,
            'apod_anisotropy': self.apod_anisotropy,
            'apod_g_scale': apod_g_scale,
            'solve_method': solve_method,
            'cg_rtol': cg_rtol,
            'cg_maxiter': cg_maxiter,
        }
        self.set_num(None)

        if isinstance(kernel,str):
            self.kernel_template = [kernel]
        elif isinstance(kernel, (list, np.ndarray)):
            self.kernel_template = [ker for ker in kernel]
        else:
            raise TypeError("kernel should be a string a list or a numpy.ndarray of string")

        if self.optimizer not in self.treegp_alias:
            raise ValueError("Only %s are supported for optimizer. Current value: %s"%(
                             ", ".join(self.treegp_alias.keys()), self.optimizer))

        if self.optimizer == 'empirical-2pcf':
            if not hasattr(treegp, 'empirical_2pcf'):
                raise ImportError("The empirical-2pcf optimizer requires treegp >= 1.5. "
                                  "Current version: %s"%treegp.__version__)
            if any(ker != 'RBF(1)' for ker in self.kernel_template):
                raise ValueError("The empirical-2pcf optimizer builds its own kernel from the "
                                 "measured 2-point correlation function, so the kernel argument "
                                 "must be left to its default value. Current value: %r"%(kernel,))
            if self.apod_anisotropy not in (None, 'auto'):
                raise ValueError("apod_anisotropy must be None or 'auto'. Current value: %r"%(
                                 apod_anisotropy,))
            if self.solve_method not in (None, 'spectral', 'direct'):
                raise ValueError("solve_method must be None, 'spectral' or 'direct'. "
                                 "Current value: %r"%(solve_method,))

    @property
    def property_names(self):
        """List of properties used by this interpolant.
        """
        return self.keys

    def _make_gp(self, kernel, indice_meanify):
        """Build the treegp.GPInterpolation object for one parameter.

        :param kernel:          The kernel string for this parameter.
        :param indice_meanify:  The index of this parameter in the average_fits file.

        :returns: a treegp.GPInterpolation instance.
        """
        # Note: the white noise is added in quadrature to the parameter errors by solve()
        # (so it is part of the stored Y_ERR), so treegp must not add it a second time.
        kwargs = dict(kernel=kernel,
                      optimizer=self.treegp_alias[self.optimizer],
                      normalize=self.normalize,
                      p0=[self.l0, 0, 0], white_noise=0.,
                      n_neighbors=self.n_neighbors,
                      average_fits=self.average_fits, indice_meanify=indice_meanify,
                      nbins=self.nbins,
                      min_sep=self.min_sep, max_sep=self.max_sep)
        if self.optimizer == 'empirical-2pcf':
            # Only pass these for the empirical optimizer, so the other optimizers keep
            # working with older treegp versions.
            kwargs.update(pixel_size=self.pixel_size,
                          power_threshold=self.power_threshold,
                          apodize=self.apodize,
                          apod_window=self.apod_window,
                          apod_radius=self.apod_radius,
                          apod_anisotropy=self.apod_anisotropy,
                          apod_g_scale=self.apod_g_scale,
                          solve_method=self.solve_method,
                          cg_rtol=self.cg_rtol,
                          cg_maxiter=self.cg_maxiter)
        return treegp.GPInterpolation(**kwargs)

    def _fit(self, X, y, y_err=None, logger=None):
        """Update the GaussianProcess with data

        :param X:  The independent covariates.  (n_samples, n_features)
        :param y:  The dependent responses.  (n_samples, n_targets)
        :param y_err: Error of y. (n_samples, n_targets)
        :param logger:  A logger object for logging debug info. [default: None]
        """
        # If the treecorr libomp is different from galsim's libomp linkage, then
        # calling treecorr from here can result in a seg fault.  I couldn't figure
        # out a reliable way to avoid thiss -- it happened on GHA's MacOs system.
        # But the parallel computation in TreeCorr here isn't actually particularly
        # useful -- it's not a tall pole in this calculation.  So to be safe, just
        # set the treecorr max_threads to 1 during this calculation.
        from treecorr import set_max_omp_threads
        set_max_omp_threads(1)
        try:
            for i in range(self.nparams):
                self.gps[i].initialize(X, y[:,i], y_err=y_err[:,i])
                self.gps[i].solve()
        finally:
            set_max_omp_threads(None)

    def _predict(self, Xstar):
        """ Predict responses given covariates.
        :param X:  The independent covariates at which to interpolate.  (n_samples, n_features).
        :returns:  Regressed parameters  (n_samples, n_targets)
        """
        ystar = np.array([gp.predict(Xstar) for gp in self.gps]).T
        return ystar

    def getProperties(self, star, logger=None):
        """Extract the appropriate properties to use as the independent variables for the
        interpolation.

        Take self.keys from star.data

        :param star:    A Star instances from which to extract the properties to use.

        :returns:       A np vector of these properties.
        """
        return np.array([star.data[key] for key in self.keys])

    def initialize(self, stars, logger=None):
        """Initialize both the interpolator to some state prefatory to any solve iterations and
        initialize the stars for use with this interpolator.

        :param stars:   A list of Star instances to interpolate between
        :param logger:  A logger object for logging debug info. [default: None]
        """
        if self.rows is None:
            self.nparams = len(stars[0].fit.get_params(self._num))
            self.rows = np.arange(0, self.nparams, 1).astype(int)
        else:
            self.nparams = len(self.rows)
            self.rows = np.array(self.rows)

        if len(self.kernel_template)==1:
            self.kernels = [self.kernel_template[0] for i in range(self.nparams)]
        elif len(self.kernel_template) == self.nparams:
            self.kernels = [ker for ker in self.kernel_template]
        else:
            raise ValueError("numbers of kernel provided should be 1 (same for all parameters) "
                             "or equal to the number of params (%i), number kernel provided: %i"
                                %((self.nparams,len(self.kernel_template))))
        self.gps = []

        for i in range(self.nparams):
            gp = self._make_gp(self.kernels[i], i)
            self.gps.append(gp)

        self._init_theta = np.array([gp.kernel_template.theta for gp in self.gps])

        return stars

    def solve(self, stars=None, logger=None):
        """Set up this GPInterp object.

        :param stars:    A list of Star instances to interpolate between
        :param logger:   A logger object for logging debug info. [default: None]
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)

        X = np.array([self.getProperties(star) for star in stars])
        y = np.array([star.fit.get_params(self._num) for star in stars])
        params_var = [star.fit.get_params_var(self._num) for star in stars]
        if any(pv is None for pv in params_var):
            # Some models (e.g. AIPSF) do not estimate parameter uncertainties.  Use zero
            # errors; the white_noise term is then the only noise in the GP.
            y_err = np.zeros_like(y, dtype=float)
            if self.white_noise == 0:
                logger.warning("The stars carry no parameter uncertainties and white_noise "
                               "is 0: the Gaussian process will be solved without any noise "
                               "term, which may be ill-conditioned.  Consider setting "
                               "white_noise > 0.")
        else:
            y_err = np.sqrt(np.array(params_var))

        y = np.array([y[:,i] for i in self.rows]).T
        y_err = np.array([y_err[:,i] for i in self.rows]).T

        self._X = X
        self._y = y

        if self.white_noise > 0:
            y_err = np.sqrt(y_err**2 + self.white_noise**2)
        self._y_err = y_err

        self._fit(X, y, y_err=y_err, logger=logger)
        self.kernels = [gp.kernel for gp in self.gps]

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

        :param star_list:   A list of Star instances to which to interpolate.
        :param logger:      A logger object for logging debug info. [default: None]
        :param inplace:     Whether to update the parameters in place, in which case the
                            returned stars are the same objects as the input stars. [default: False]

        :returns: a list of Star instances with interpolated parameters
        """
        Xstar = np.array([self.getProperties(star) for star in stars])
        gp_y = self._predict(Xstar)
        fitted_stars = []
        for y0, star in zip(gp_y, stars):
            if star.fit.get_params(self._num) is None:
                y0_updated = np.zeros(self.nparams)
            else:
                y0_updated = star.fit.get_params(self._num)
            for j in range(self.nparams):
                y0_updated[self.rows[j]] = y0[j]
            if inplace:
                star.fit.updateParams(y0_updated, num=self._num)
            else:
                star = Star(star.data, star.fit.newParams(y0_updated, num=self._num))
            fitted_stars.append(star)
        return fitted_stars

    def _finish_write(self, writer):
        """Finish the writing process with any class-specific steps.

        :param writer:      A writer object that encapsulates the serialization format.
        """
        # Note, we're only storing the training data and hyperparameters here, which means the
        # Cholesky decomposition will have to be re-computed when this object is read back from
        # disk.  For the empirical-2pcf optimizer, the kernel has no hyperparameters (it is
        # a tabulated correlation function), and it is re-measured from the training data
        # when reading back.
        init_theta = np.array([self._init_theta[i] for i in range(self.nparams)])
        if self.optimizer == 'empirical-2pcf':
            fit_theta = init_theta
        else:
            fit_theta = np.array([ker.theta for ker in self.kernels])
        dtypes = [('INIT_THETA', init_theta.dtype, init_theta.shape),
                  ('FIT_THETA', fit_theta.dtype, fit_theta.shape),
                  ('X', self._X.dtype, self._X.shape),
                  ('Y', self._y.dtype, self._y.shape),
                  ('Y_ERR', self._y_err.dtype, self._y_err.shape),
                  ('ROWS', self.rows.dtype,  self.rows.shape),
                  ('OPTIMIZER', str, len(self.optimizer))]

        data = np.empty(1, dtype=dtypes)
        data['INIT_THETA'] = init_theta
        data['FIT_THETA'] = fit_theta
        data['X'] = self._X
        data['Y'] = self._y
        data['Y_ERR'] = self._y_err
        data['ROWS'] = self.rows
        data['OPTIMIZER'] = self.optimizer

        writer.write_table('kernel', data)

    def _finish_read(self, reader):
        """Finish the reading process with any class-specific steps.

        :param reader:      A reader object that encapsulates the serialization format.
        """
        data = reader.read_table('kernel')
        assert data is not None
        # Run fit to set up GP, but don't actually do any hyperparameter optimization. Just
        # set the GP up using the stored hyperparameters.  (The empirical-2pcf kernel is
        # re-measured from the stored training data, which is deterministic.)

        init_theta = np.atleast_1d(data['INIT_THETA'][0])
        fit_theta = np.atleast_1d(data['FIT_THETA'][0])

        self._X = np.atleast_1d(data['X'][0])
        self._y = np.atleast_1d(data['Y'][0])
        self._y_err = np.atleast_1d(data['Y_ERR'][0])
        self.rows = np.atleast_1d(data['ROWS'][0])

        self._init_theta = init_theta
        self.nparams = len(init_theta)
        self.optimizer = data['OPTIMIZER'][0]

        if len(self.kernel_template)==1:
            self.kernels = [self.kernel_template[0] for i in range(self.nparams)]
        else:
            self.kernels = [ker for ker in self.kernel_template]

        self.gps = []
        from treecorr import set_max_omp_threads
        set_max_omp_threads(1)
        try:
            for i in range(self.nparams):
                gp = self._make_gp(self.kernels[i], i)
                # The stored Y_ERR already includes the white_noise term.
                gp.initialize(self._X, self._y[:,i], y_err=self._y_err[:,i])
                if self.optimizer == 'empirical-2pcf':
                    gp.solve()
                else:
                    # treegp.initialize resets the kernel from the template, so install the
                    # fitted hyperparameters afterwards.  (clone_with_theta returns a copy.)
                    gp.kernel = gp.kernel_template.clone_with_theta(np.atleast_1d(fit_theta[i]))
                self.gps.append(gp)
        finally:
            set_max_omp_threads(None)
        self.kernels = [gp.kernel for gp in self.gps]

class GaussianProcess(GPInterp):
    # An alternate name for GPInterp for people who like clearer, more verbose names
    _type_name = 'GaussianProcess'

class GPInterpDepr(GPInterp):
    _type_name = 'GPInterp'

    def __init__(self, *args, logger=None, **kwargs):
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)
        logger.error("WARNING: The name GPInterp is deprecated. Use GP or GaussianProcess instead.")
        super().__init__(*args, logger=logger, **kwargs)
