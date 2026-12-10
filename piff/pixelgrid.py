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
.. module:: pixelmodel
"""

import numpy as np
import galsim
import scipy.linalg
import warnings

from galsim import Lanczos
from .model import Model
from .star import Star
from .util import HouseholderTransform

from ._piff import SeparableDesign


class PixelGridDesignCache:
    r"""The quadratic form of a star's chisq for a PixelGrid model with centered=False,
    kept on the star across the iterations of the PSF fit.

    Without a centroid constraint and with fit_flux=False, the model drawn on the star's pixels
    is linear in the parameters p, model = f A0 p / sum(p), where A0 is the unweighted,
    flux-free design matrix and f the star's flux.  With W the pixel weights, d the data,
    g = f / sum(p), alpha0 = A0^T W A0 and c = A0^T W d:

        chisq = d^T W d - 2 g p.c + g^2 p^T alpha0 p
        A^T A = f^2 alpha0
        A^T b = f (c - g alpha0 p)

    alpha0 and c depend only on the data, the weights and the star center, so they do not
    change between iterations.  Row j of A0 is the outer product of the 1-d interpolation
    weights of pixel j in v and u, so A0 is stored as those factors in a C++
    ``SeparableDesign``, from which alpha0 p and p^T alpha0 p are computed without forming
    alpha0.

    The fit uses the pixels within maxuv of the center (the "mask"), while the reflux uses all
    the pixels with non-zero weight, so the other pixels are kept in a second SeparableDesign.

    :param data:        The StarData the cache was built from.
    :param center:      The star center used to build it.
    :param nparams:     The number of model parameters.
    :param signature:   The PixelGrid signature (size, scale, interp).
    :param num:         The model number for star.fit.get_params.
    :param design:      A SeparableDesign for the masked pixels (weights included).
    :param c:           A0^T W d on the masked pixels.
    :param dd:          d^T W d on the masked pixels.
    :param nmask:       The number of masked pixels.
    :param extra:       A SeparableDesign for the other pixels with non-zero weight, or None.
    :param c_extra:     A0^T W d on those pixels.
    :param dd_extra:    d^T W d on those pixels.
    :param nfull:       The total number of pixels with non-zero weight.
    """
    def __init__(self, data, center, nparams, signature, num,
                 design, c, dd, nmask, extra, c_extra, dd_extra, nfull):
        self.data = data
        self.center = tuple(center)
        self.nparams = nparams
        self.signature = signature
        self.num = num
        self.design = design
        self.trace0 = design.trace()
        self.c = c
        self.dd = dd
        self.nmask = nmask
        self.extra = extra
        self.c_full = c if extra is None else c + c_extra
        self.dd_full = dd + dd_extra
        self.nfull = nfull
        self._alpha0_lower = None

    @property
    def nbytes(self):
        n = self.design.nbytes + 2 * self.c.nbytes
        if self.extra is not None:
            n += self.extra.nbytes
        if self._alpha0_lower is not None:
            n += self._alpha0_lower.nbytes
        return n

    def is_valid_for(self, star, signature):
        """Whether this cache applies to the given star (same data, center and model).
        """
        if star.data is not self.data or signature != self.signature:
            return False
        if tuple(star.fit.center) != self.center:
            return False
        params = star.fit.get_params(self.num)
        return params is not None and len(params) == self.nparams

    @property
    def alpha0(self):
        """The dense, symmetric A0^T W A0.
        """
        lower = self.alpha0_lower()
        return lower + np.tril(lower, -1).T

    def alpha0_lower(self):
        """The lower triangle of A0^T W A0 (the upper triangle is zero).

        It is kept once computed, since the pcg solver uses it for the same stars in every
        iteration to build its preconditioner.
        """
        if self._alpha0_lower is None:
            A = self.design.design()
            if A.shape[0] == 0:
                # BLAS does not accept an empty matrix.
                self._alpha0_lower = np.zeros((self.nparams, self.nparams))
            else:
                A *= np.sqrt(self.design.weights)[:, np.newaxis]
                self._alpha0_lower = scipy.linalg.blas.dsyrk(1., A, trans=1, lower=1)
        return self._alpha0_lower

    @property
    def has_alpha0(self):
        """Whether alpha0_lower has already been computed."""
        return self._alpha0_lower is not None

    def _scale(self, fit):
        params = fit.get_params(self.num)
        sp = np.sum(params)
        if sp == 0.:
            raise ValueError("PixelGrid parameters sum to zero")
        # float() so that a float32 flux does not make the arithmetic single precision.
        return params, float(fit.flux) / sp

    def chisq_dof(self, fit):
        """The chisq and dof on the masked pixels, as PixelGrid.chisq computes them.
        """
        p, g = self._scale(fit)
        chisq = self.dd - 2.*g*p.dot(self.c) + g*g*self.design.quad(p)
        return chisq, self.nmask

    def alpha(self, fit):
        """A^T A for the star's current flux.
        """
        return float(fit.flux)**2 * self.alpha0

    def beta(self, fit):
        """A^T b for the star's current flux and parameters.
        """
        p, g = self._scale(fit)
        return float(fit.flux) * (self.c - g*self.design.apply_alpha(p))

    def reflux(self, fit):
        """The flux-only reflux on all the pixels with non-zero weight, as PSF.reflux computes
        it when the center is not fit.

        :returns: (new_flux, new_chisq, new_dof)
        """
        p, g = self._scale(fit)
        pc = p.dot(self.c_full)
        pap = self.design.quad(p)
        if self.extra is not None:
            pap += self.extra.quad(p)
        # Same as PSF.reflux: flux_ratio = sum(w model data) / sum(w model^2)
        f_data = g * pc
        f_model = g*g*pap or 1  # Don't let f_model = 0
        new_flux = float(fit.flux) * (f_data / f_model)
        g2 = new_flux / np.sum(fit.get_params(self.num))
        new_chisq = self.dd_full - 2.*g2*pc + g2*g2*pap
        return new_flux, new_chisq, self.nfull - 1


class PixelGrid(Model):
    """A PSF modeled as interpolation between a grid of points.

    The parameters of the model are the values at the grid points, although the sum of the
    values is constrained to be 1/scale**2, to give it unit total flux. The grid is in uv
    space, with the scale and size specified on construction.  Interpolation will always
    assume values of zero outside of grid.

    PixelGrid also needs to specify an interpolant to define how to values between grid points
    are determined from the pixelated model.  Any galsim.Interpolant type is allowed.
    The default interpolant is galsim.Lanczos(7)

    The following initialization methods are available for the ``init`` parameter.

    * gauss:        Start with a Gaussian based on the measured size.
    * zero:         Start with a Gaussian, but with flux = 1.e-10 x the measured flux.
    * delta:        Start with just a single flux=1 pixel at the center.

    All initialization methods start with zero shear and zero centroid offset.

    Use type name "PixelGrid" in a config field to use this model.

    :param scale:       Pixel scale of the PSF model (in arcsec)
    :param size:        Number of pixels on each side of square grid.
    :param interp:      An Interpolant to be used [default: Lanczos(7)]
    :param centered:    If True, PSF model centroid is forced to be (0,0), and the
                        PSF fitting will marginalize over stellar position.  If False, stellar
                        position is fixed at input value and the fitted PSF may be off-center.
                        [default: True]
    :param init:        Initialization method.  [default: None, which uses gauss unless a
                        composite PSF class specifies a different default.]
    :param fit_flux:    If True, the PSF model will include the flux value.  This is useful when
                        this model is an element of a Sum composite PSF. [default: False,
                        unless init=='zero', in which case it is automatically True.]
    :param logger:      A logger object for logging debug info. [default: None]
    """

    _type_name = 'PixelGrid'
    _method = 'no_pixel'

    def __init__(self, scale, size, interp=None, centered=True, init=None, fit_flux=False,
                 logger=None):
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)
        if init == 'hsm':
            logger.warning("PixelGrid init='hsm' is deprecated. Use init='gauss' instead.")
            init = 'gauss'
        logger.debug("Building Pixel model with the following parameters:")
        logger.debug("scale = %s",scale)
        logger.debug("size = %s",size)
        logger.debug("interp = %s",interp)
        logger.debug("centered = %s",centered)
        logger.debug("init = %s",init)
        logger.debug("fit_flux = %s",fit_flux)

        self.scale = scale
        self.size = size
        self.pixel_area = self.scale*self.scale
        if interp is None: interp = Lanczos(7)
        elif isinstance(interp, str): interp = eval(interp)
        self.interp = interp
        self._centered = centered
        self._init = init
        self._fit_flux = fit_flux
        # Set by SimplePSF when the interpolator's solver works from A^T A and A^T b only
        # (solver='pcg').  Then chisq keeps the star's quadratic form in a PixelGridDesignCache
        # when it can (see _can_cache_design) instead of building A and b.
        self._use_design_cache = False
        # Everything the design cache depends on besides the star itself.
        self._cache_signature = (size, scale, repr(self.interp))

        # We will limit the calculations to |u|, |v| <= maxuv
        self.maxuv = (self.size+1)/2. * self.scale

        # The origin of the model in image coordinates
        # (Same for both u and v directions.)
        self._origin = self.size//2

        # These are the kwargs that can be serialized easily.
        self.kwargs = {
            'scale' : scale,
            'size' : size,
            'centered' : centered,
            'interp' : repr(self.interp),
            'init': init,
            'fit_flux': fit_flux,
        }
        self.set_num(None)

        if size <= 0:
            raise ValueError("Non-positive PixelGrid size {:d}".format(size))

        self._nparams = size*size
        if centered and size > 1:
            # Build the constraint matrix to keep the profile centroid = (0,0).
            # The constraints are sum(u * p) = sum(v * p) = 0.
            # We cast this as a 2-row matrix C, so C @ p = 0.
            coords = np.arange(size) - self._origin
            u, v = np.meshgrid(coords, coords)
            self._centroid_constraint_matrix = np.array([u.ravel(), v.ravel()], dtype=float)

            # The use of this constraint matrix is handled by HouseholderTransform
            # which applies the constraints efficiently to A, b, and the fitting parameters.
            self._centroid_transform = HouseholderTransform(self._centroid_constraint_matrix)
            self.transform_params = self._centroid_transform.project_parameters
            self.reconstruct_params = self._centroid_transform.reconstruct_parameters
        else:
            self._centroid_transform = None
        logger.debug("nparams = %d",self._nparams)

        # Save these to use when making InterpolatedImage.
        # For the first star in an iteration, we let GalSim figure out good values, but then
        # for later usage, we use force_maxk and force_stepk to save time.
        self._maxk = 0.
        self._stepk = 0.

    def initialize_iteration(self):
        """Do any required initialization at the start of an iteration of fitting.

        Usually a no op, but in PixelGrid, it resets the cached stepk/maxk, so they can
        potentially adapt to a new size for this iteration.
        """
        self._maxk = 0.
        self._stepk = 0.


    def initialize(self, star, logger=None, default_init=None):
        """Initialize a star to work with the current model.

        :param star:            The Star to initialize.
        :param logger:          A logger object for logging debug info. [default: None]
        :param default_init:    The default initilization method if the user doesn't specify one.
                                [default: None]

        :returns: a star instance with the appropriate initial fit values
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)
        init = self._init if self._init is not None else default_init
        if init is None: init = 'gauss'
        if init == 'hsm':
            logger.warning("PixelGrid init='hsm' is deprecated. Use init='gauss' instead.")
            init = 'gauss'
        logger.debug("initializing PixelGrid with method %s",init)

        # Check if the star's image data is large enough to adequately fit the PixelGrid.
        ny, nx = star.image.array.shape
        pixel_scale = star.image.wcs.maxLinearScale(star.image.center)
        min_xy_size = self.size * self.scale / pixel_scale
        if max(nx,ny) < min_xy_size:
            logger.warning(f"Image size ({nx},{ny}) is too small to constrain this PixelGrid. "
                           f"Minimum size required for this grid is {min_xy_size} pixels.")
            raise RuntimeError("Star's image is too small.")

        if init == 'gauss' or init == 'zero':
            # Calculate the second moment to initialize an initial Gaussian profile.
            # Measurements return: flux, x, y, sigma, g1, g2, flag.
            sigma = star.measure_size_shape()[3]

            # Create an initial parameter array using a Gaussian profile.
            u = np.arange( -self._origin, self.size-self._origin) * self.scale
            v = np.arange( -self._origin, self.size-self._origin) * self.scale
            rsq = (u*u)[:,np.newaxis] + (v*v)[np.newaxis,:]
            gauss = np.exp(-rsq / (2.* sigma**2))
            params = gauss.ravel()

            # Normalize to get unity flux
            params /= np.sum(params)

            if init == 'zero':
                # Setting to exactly 0 doesn't work, since InterpolatedImages need to have a
                # valid flux.  But 1.e-10 x smaller than the image should be a good starting
                # point for most uses of the zero initialization.
                params *= 1.e-10

                # Also, make sure fit_flux=True.  Otherwise, this won't work properly.
                if not self._fit_flux:
                    logger.verbose('Setting fit_flux=True, since init=zero')
                    self._fit_flux = True
                    self.kwargs['fit_flux'] = True

        elif init == 'delta':
            params = np.zeros(self.size**2)
            icenter = self._origin * self.size + self._origin
            params[icenter] = 1.0

        else:
            raise ValueError("init = %s is invalid for PixelGrid"%init)

        fit = star.fit.newParams(params=params, num=self._num)
        return Star(star.data, fit)

    def fit(self, star, logger=None, convert_func=None, draw_method=None):
        """Fit the Model to the star's data to yield iterative improvement on its PSF parameters
        and uncertainties.

        :param star:            A Star instance
        :param logger:          A logger object for logging debug info. [default: None]
        :param convert_func:    An optional function to apply to the profile being fit before
                                drawing it onto the image.  This is used by composite PSFs to
                                isolate the effect of just this model component. [default: None]
        :param draw_method:     The method to use with the GalSim drawImage command to determine
                                the residuals. [PixelGrid always uses 'no_pixel'; this parameter
                                is only present for API compatibility.  It must be either None
                                or 'no_pixel'.]

        :returns: a new Star instance with updated fit information
        """
        from .config import LoggerWrapper
        assert draw_method in (None, 'no_pixel')
        logger = LoggerWrapper(logger)
        # Get chisq Taylor expansion for linearized model
        star1 = self.chisq(star, logger=logger, convert_func=convert_func, _explicit=True)

        # The chisq function calculates A and b where
        #
        #    chisq = chisq_0 - 2 bT A dp + dpT AT A dp
        #
        # is the linearized variation in chisq with respect to changes in the parameter values.
        # The minimum of this linearized functional form is
        #
        #    dp = (AT A)^-1 AT b
        #
        # This is just the least squares solution of
        #
        #    A dp = b
        #
        # Even if the solution is degenerate, gelsy works fine using QRP decomposition.
        # And it's much faster than SVD.
        params = star.fit.get_params(self._num)
        A, b = star1.fit.A, star1.fit.b
        dparam = scipy.linalg.lstsq(A, b,
                                    check_finite=False, cond=1.e-6,
                                    lapack_driver='gelsy')[0]
        logger.debug('dparam = %s',dparam)

        # Create new StarFit, update the chisq value.  Note no beta is returned as
        # the quadratic Taylor expansion was about the old parameters, not these.
        Adp = star1.fit.A.dot(dparam)
        new_chisq = star1.fit.chisq + Adp.dot(Adp) - 2 * Adp.dot(star1.fit.b)
        logger.debug('chisq = %s',new_chisq)

        # covariance of dp is C = (AT A)^-1
        # params_var = diag(C)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                covariance = scipy.linalg.inv(A.T.dot(A))
                if self._centroid_transform is not None:
                    covariance = self._centroid_transform.reconstruct_covariance(covariance)
                params_var = np.diagonal(covariance)
        except np.linalg.LinAlgError as e:
            # If we get an error, set the variance to "infinity".
            logger.verbose("Caught error %s making params_var.  Setting all to 1.e100",e)
            params_var = np.ones_like(params) * 1.e100

        if self.transform_params is not None:
            params = self.transform_params(params)
        params = params + dparam
        if self.reconstruct_params is not None:
            params = self.reconstruct_params(params)
        star = Star(star1.data, star1.fit.newParams(params=params, params_var=params_var,
                                                    num=self._num, chisq=new_chisq))
        self.normalize(star)
        return star

    def chisq(self, star, logger=None, convert_func=None, draw_method=None, _explicit=False):
        """Calculate dependence of chi^2 = -2 log L(D|p) on PSF parameters for single star.
        as a quadratic form chi^2 = dp^T AT A dp - 2 bT A dp + chisq,
        where dp is the shift in fitting coordinates (the full grid if transform_params is None).
        The returned Star holds (A, b, chisq), while its full params vector is unchanged.
        Use transform_params and reconstruct_params when interpolating these fitting
        coordinates.

        When the design cache is in use (see _can_cache_design), the returned Star instead
        holds ``A = b = None`` and a ``fit.design_cache`` from which ``fit.alpha`` (= A^T A)
        and ``fit.beta`` (= A^T b) are computed.  ``_explicit=True`` forces the explicit A, b.

        :param star:            A Star instance
        :param logger:          A logger object for logging debug info. [default: None]
        :param convert_func:    An optional function to apply to the profile being fit before
                                drawing it onto the image.  This is used by composite PSFs to
                                isolate the effect of just this model component. [default: None]
        :param draw_method:     The method to use with the GalSim drawImage command to determine
                                the residuals. [PixelGrid always uses 'no_pixel'; this parameter
                                is only present for API compatibility.  It must be either None
                                or 'no_pixel'.]

        :returns: a new Star instance with updated fit parameters. (esp. A,b)
        """
        from .config import LoggerWrapper
        assert draw_method in (None, 'no_pixel')
        logger = LoggerWrapper(logger)
        logger.debug('Start chisq function')
        logger.debug('initial params = %s',star.fit.get_params(self._num))

        if not _explicit and self._can_cache_design(convert_func):
            cache = self._get_design_cache(star)
            chisq, dof = cache.chisq_dof(star.fit)
            logger.debug('chisq,dof = %s,%s (from design cache)',chisq,dof)
            return Star(star.data, star.fit.withNew(chisq=chisq, dof=dof, A=None, b=None,
                                                    design_cache=cache))

        data, weight, u, v = star.data.getDataVector()

        prof = self.getProfile(star.fit.get_params(self._num))._shift(*star.fit.center)
        logger.debug('prof.flux = %s',prof.flux)

        # My idea for doing composite functions is that at this point in the calculation, we
        # could apply a function to prof to convert it to the full effective PSF profile.
        # This function could be passed as an optional extra argument to the fit and chisq
        # functions.  (The default would just be `lambda prof:prof`.)
        # E.g. in a Sum context, this function could be
        #    convert_func = `lambda prof: galsim.Sum(prof, *other_profiles)`
        # Then at this point in the chisq function (and comparable places for other profiles),
        # we would call:
        #    prof = convert_func(prof)
        # The draw function below would then draw the full composite profile, not just the
        # PixelGrid profile.

        if convert_func is not None:
            prof = convert_func(prof)
            logger.debug(f'converted prof = {prof}')

        # Adjust the image now so that we can draw it in pixel coordinates, rather than letting
        # galsim.drawImage do the adjustment each time for each component, which would be
        # incredibly slow.
        image = star.image.copy()
        offset = prof._adjust_offset(image.bounds, galsim.PositionD(0,0), star.image_pos, False)
        image._shift(-image.center)
        image.wcs = galsim.PixelScale(1.0)

        # Draw the profile.
        prof = star.data.local_wcs.profileToImage(prof, offset=offset)
        if (convert_func is None or
                (prof.is_analytic_x and not isinstance(prof, galsim.Convolution))):
            draw_real = True
            prof._drawReal(image)
        else:
            # If the convert func turns this into a Convolution, or something else that isn't
            # analytic in real space, then use FFT drawing.
            draw_real = False
            prof.drawFFT(image)
        logger.debug('drawn flux = %s',image.array.sum())
        model = image.array.ravel() * star.fit.flux

        # Only use data points where model gives reasonable support
        u0, v0 = star.fit.center
        u -= u0
        v -= v0
        mask = (np.abs(u) <= self.maxuv) & (np.abs(v) <= self.maxuv) & (weight != 0)
        nmask = np.sum(mask)
        data = data[mask]
        model = model[mask]
        weight = weight[mask]

        # Calculate A = d(model)/dp
        # A[i,k] = d(model_i)/dp_k
        # b[i] = resid_i
        # Solution to A x = b will be the desired dparams
        b = data - model

        # The PixelGrid model basis can be represented as a 1x1 InterpolatedImage with flux=1,
        # shifted and scaled appropriately.  The _getBasisProfile method returns a single
        # InterpolatedImage we can use for all the pixels, with arrays of shifts (du,dv) to use
        # for each of the individual pixels.
        basis_profile, basis_shifts = self._getBasisProfile()
        du, dv = basis_shifts

        if convert_func is not None:
            A = np.zeros((nmask, self._nparams), dtype=float, order='F')
            # In this case we need the basis_profile to have the right scale (rather than
            # incorporate it into the jacobian) so that convert_func will have the right size.
            basis_profile = basis_profile.dilate(self.scale)
            logger.debug(f'basis_profile = {basis_profile}')
            # Find the net shift from the star.fit.center and the offset.
            jac = star.data.local_wcs.jacobian().inverse().getMatrix()
            jac_det = abs(jac[0,0]*jac[1,1] - jac[0,1]*jac[1,0])
            dx = jac[0,0]*u0 + jac[0,1]*v0 + offset.x
            dy = jac[1,0]*u0 + jac[1,1]*v0 + offset.y
            du = du.ravel() * self.scale
            dv = dv.ravel() * self.scale
            for k, duk, dvk in zip(range(self._nparams), du,dv):
                prof = basis_profile._shift(duk,dvk)
                prof = convert_func(prof)
                if draw_real:
                    prof._drawReal(image, jac, (dx,dy), 1.)
                    # Equivalent to:
                    #prof = galsim._Transform(prof, jac, (dx,dy), 1./jac_det)
                    #prof.drawReal(image)
                else:
                    prof = galsim._Transform(prof, jac, (dx,dy), 1./jac_det)
                    prof.drawFFT(image)
                A[:,k] = image.array.ravel()[mask]
        else:
            if 0:  # pragma: no cover
                A = np.zeros((nmask, self._nparams), dtype=float, order='F')
                # When we don't have the convert_func step, this calculation can be sped up
                # fairly significantly.  If we wanted to use only GalSim method, then this is
                # how we would do it.  We can combine both the scale and the initial shift
                # into the parameters that we pass to _drawReal, which saves time.
                # This is reasonably straightforward.  However, when we don't have any convert
                # function, there is a further speed up that is available to us by using the
                # fact that each kernel weight value is used multiple times for different
                # output pixels.  GalSim uses this fact when drawing the full PixelGrid model,
                # but there's no way to get that efficiency gain when doing one model pixel at
                # a time.  So we do the equivalent calculation below, outside of GalSim.

                jac = star.data.local_wcs.jacobian().inverse().getMatrix()
                # Incorporate scale into jac for _drawReal call.
                # Also for the du = du * scale and dv = dv * scale steps.
                jac2 = jac * self.scale
                dx = jac2[0,0]*du.ravel() + jac2[0,1]*dv.ravel()
                dx += jac[0,0]*u0 + jac[0,1]*v0 + offset.x
                dy = jac2[1,0]*du.ravel() + jac2[1,1]*dv.ravel()
                dy += jac[1,0]*u0 + jac[1,1]*v0 + offset.y

                for k, dxk, dyk in zip(range(self._nparams), dx,dy):
                    basis_profile._drawReal(image, jac2, (dxk,dyk), 1.)
                    A[:,k] = image.array.ravel()[mask]
            else:
                # This is even faster, but less easy to follow how it works.
                # See _unweighted_design for the details.
                flux_scaling = star.data.pixel_area / self.pixel_area
                A = self._unweighted_design(u[mask], v[mask], flux_scaling)

        # Account for the current flux estimate.
        A *= star.fit.flux

        # Actually, do weighted least squares.
        # Multiply A and b by sqrt(weight).
        sw = np.sqrt(weight)
        A *= sw[:,np.newaxis]
        b *= sw
        # If we are constraining the model to be centered (which we usually do),
        # then restrict the A,b arrays to the null space of the constraint matrix.
        # We do the fit in that space and then project back when we're done.
        if self._centroid_transform is not None:
            A, b = self._centroid_transform.restrict_least_squares(
                A, b, star.fit.get_params(self._num))
        chisq = np.sum(b**2)
        dof = np.count_nonzero(weight)
        logger.debug('chisq,dof = %s,%s',chisq,dof)

        return Star(star.data, star.fit.withNew(chisq=chisq, dof=dof, A=A, b=b))

    def _design_factors(self, u, v, flux_scaling):
        """The separable factors of the unweighted design matrix A0.

        Row i of A0 is the outer product of the 1-d interpolation weights
        ``vwt[i]`` (v direction) and ``uwt[i]`` (u direction), placed on the (2 xr)^2 window
        of grid pixels starting at ``(vi[i] - xr + origin + 1, ui[i] - xr + origin + 1)``
        and clipped at the grid edges.

        :param u, v:        Positions of the image pixels relative to the star center, in the
                            model's uv units.
        :param flux_scaling: The ratio of the image pixel area to the model pixel area.

        :returns: uwt, vwt (npix x 2xr), ui, vi (npix, int)
        """
        # We need to evaluate the interpolation coefficient using self.interp.xval
        # at any integer multiples of self.scale that are sufficiently near u or v.
        # More simply, we need to evaluate at integer locations that are near u/scale
        # or v/scale.  The argument to xval needs to be the distance this integer location
        # is from u or v.
        # The maximum argument is given by self.interp.xrange.
        u = u / self.scale
        v = v / self.scale
        ui,uf = np.divmod(u,1)
        vi,vf = np.divmod(v,1)
        xr = int(np.ceil(self.interp.xrange))
        # Note arguments are basis pixel position minus image pixel position.
        # Hence the minus sign in front of uf.
        argu = -uf[:,np.newaxis] + np.arange(-xr+1,xr+1)[np.newaxis,:]
        argv = -vf[:,np.newaxis] + np.arange(-xr+1,xr+1)[np.newaxis,:]
        uwt = self.interp.xval(argu.ravel()).reshape(argu.shape)
        vwt = self.interp.xval(argv.ravel()).reshape(argv.shape)

        # The interpolation coefficients are uwt * vwt * flux_ratio
        # We need one factor the pixel area ratio so arbitratily choose uwt to
        # multiply by this (constant) factor so it gets applied to the product.
        uwt *= flux_scaling
        return uwt, vwt, ui.astype(int), vi.astype(int)

    def _unweighted_design(self, u, v, flux_scaling):
        """Build the design matrix A0[i,k] = d(model_i)/dp_k for unit flux and unit weights.

        :param u, v:        Positions of the image pixels relative to the star center, in the
                            model's uv units.
        :param flux_scaling: The ratio of the image pixel area to the model pixel area.

        :returns: A0, an (npix, nparams) Fortran-ordered array.
        """
        # This is faster than drawing each basis pixel with GalSim because the interpolation
        # xvals are only computed npix * (2*xr) * 2 times, rather than npix * (2*xr)**2:
        # each one is shared by a row or a column of the (2*xr)^2 window.
        uwt, vwt, ui, vi = self._design_factors(u, v, flux_scaling)
        design = SeparableDesign(uwt, vwt, ui, vi, np.ones(len(ui)), self.size, self._origin)
        return design.design()

    def _can_cache_design(self, convert_func=None):
        """Whether chisq and reflux can use a PixelGridDesignCache.

        This requires the model to be linear in the parameters (no centroid constraint, no
        flux parameter, no convert_func), and SimplePSF to have enabled the cache, which it
        does for solver='pcg'.
        """
        return (self._use_design_cache and convert_func is None
                and self._centroid_transform is None and not self._fit_flux)

    def _get_design_cache(self, star):
        """Return the star's design cache, building it if it is missing or out of date.
        """
        cache = star.fit.design_cache
        if cache is None or not cache.is_valid_for(star, self._cache_signature):
            cache = self._build_design_cache(star)
        return cache

    def _build_design_cache(self, star):
        """Build the PixelGridDesignCache of a star.
        """
        data, weight, u, v = star.data.getDataVector()
        u0, v0 = star.fit.center
        u = u - u0
        v = v - v0
        good = weight != 0
        mask = (np.abs(u) <= self.maxuv) & (np.abs(v) <= self.maxuv) & good
        extra = good & ~mask
        data = np.asarray(data, dtype=float)
        flux_scaling = star.data.pixel_area / self.pixel_area

        def build(sel):
            w = weight[sel]
            d = data[sel]
            design = SeparableDesign(*self._design_factors(u[sel], v[sel], flux_scaling),
                                     w, self.size, self._origin)
            return design, design.adjoint(w * d), np.sum(w * d * d)

        design, c, dd = build(mask)
        if np.any(extra):
            ext, c_extra, dd_extra = build(extra)
        else:
            ext, c_extra, dd_extra = None, 0., 0.
        return PixelGridDesignCache(
            star.data, star.fit.center, self._nparams, self._cache_signature, self._num,
            design, c, dd, int(np.sum(mask)), ext, c_extra, dd_extra, int(np.sum(good)))

    def reflux_from_cache(self, star):
        """The flux-only reflux of a star (PSF.reflux with fit_center=False) computed from its
        design cache, which is built if needed.

        :param star:    A Star instance.

        :returns: (flux, chisq, dof, cache), or None if the design cache is not in use.
        """
        if not self._can_cache_design():
            return None
        cache = self._get_design_cache(star)
        return cache.reflux(star.fit) + (cache,)

    def getProfile(self, params):
        """Get a version of the model as a GalSim GSObject

        :param params:      The fit parameters for a given star.

        :returns: a galsim.GSObject instance
        """
        im = galsim.Image(params.reshape(self.size,self.size), scale=self.scale)
        flux = None if self._fit_flux else 1.
        ii = galsim.InterpolatedImage(im, x_interpolant=self.interp,
                                      use_true_center=False, flux=flux,
                                      _force_maxk=self._maxk,
                                      _force_stepk=self._stepk)
        self._maxk = ii.maxk
        self._stepk = ii.stepk
        return ii

    def _getBasisProfile(self):
        if not hasattr(self, '_basis_profile'):
            self._basis_profile = []
            # Note: Things are faster if the underlying InterpolatedImage has scale=1.
            # We apply the dilation and shifts separately in chisq2.
            im = galsim.Image(np.array([[1.]]), scale=1.)
            self._basis_profile = galsim.InterpolatedImage(im, x_interpolant=self.interp)

            self._basis_shifts = np.meshgrid(
                np.arange(-self._origin, -self._origin+self.size),
                np.arange(-self._origin, -self._origin+self.size))

        return self._basis_profile, self._basis_shifts

    def normalize(self, star):
        """Make sure star.fit.params are normalized properly.

        Note: This modifies the input star in place.
        """
        # Backwards compatibility check.
        # We used to only keep nparams - 1 or nparams - 3 values in fit.params.
        # If this is the case, fix it up to match up with our new convention.
        params = star.fit.get_params(self._num)
        nparams1 = len(params)
        nparams2 = self.size**2
        if nparams1 < nparams2:
            # Difference is either 1 or 3.  If not, something very weird happened.
            assert nparams2 - nparams1 in [1,3]

            # First copy over the parameters into the full array
            temp = np.zeros((self.size,self.size))
            mask = np.ones((self.size,self.size), dtype=bool)
            origin = (self.size//2, self.size//2)
            mask[origin] = False
            if nparams2 == nparams1 + 3:  # pragma: no branch
                # Note: the only regression we test is with centroids free, so we always hit
                #       this branch.
                mask[origin[0]+1,origin[1]] = False
                mask[origin[0],origin[1]+1] = False
            temp[mask] = params

            # Now populate the masked pixels
            delta_u = np.arange(-origin[0], self.size-origin[0])
            delta_v = np.arange(-origin[1], self.size-origin[1])
            u, v = np.meshgrid(delta_u, delta_v)
            if nparams2 == nparams1 + 3:  # pragma: no branch
                # Do off-origin pixels first so that the centroid is 0,0.
                temp[origin[0]+1, origin[1]] = -np.sum(v*temp)
                temp[origin[0], origin[1]+1] = -np.sum(u*temp)

            # Now the center from the total flux == 1
            # Note: This uses the old scheme of sb normalization, not flux normalization.
            temp[origin] = 1./self.pixel_area - np.sum(temp)

            params = temp.flatten()
            star.fit.params = None  # Remove the old one with the wrong size, so newParams
                                    # doesn't complain about the size changing.

        # Normally this is all that is required.
        # Note: this is done in place for efficiency.
        if not self._fit_flux:
            params /= np.sum(params)
            star.fit.updateParams(params, num=self._num)

    @classmethod
    def _fix_kwargs(cls, kwargs):
        # Old (v1.0 and earlier) versions included two parameters that are now obsoloete.
        # Remove them if they are present.
        kwargs.pop('degenerate', None)
        kwargs.pop('start_sigma', None)

        # Some (even older -- v0.2.x) files don't include the interp.  The default back then
        # was Lanczos(3), so if it's not present, set it to that.
        if 'interp' not in kwargs:
            kwargs['interp'] = galsim.Lanczos(3)
