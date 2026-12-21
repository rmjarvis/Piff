# Copyright (c) 2026 by Mike Jarvis and the other collaborators on GitHub at
# https://github.com/rmjarvis/Piff  All rights reserved.
#
# Piff is free software: Redistribution and use in source and binary forms
# with or without modification, are permitted provided that the following
# list of conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the disclaimer given in the accompanying LICENSE
#    file.
# 2. Redistributions in binary form must retain the above copyright notice, this
#    list of conditions and the disclaimer given in the documentation
#    and/or other materials provided with the distribution.

import galsim
import numpy as np
from scipy.optimize import least_squares

from .fixed_interp import Fixed
from .interp import Interp
from .outliers import Outliers
from .psf import PSF
from .star import Star



class TransformPSF(PSF):
    """A PSF class that transforms another PSF.

    The transformation can be any combination of dilation, rotation, shear, shift,
    applied in that order when there are multiple non-trivial values for each.
    We follow the GalSim definitions of these where the transformation preserves flux,
    so a dilation for instance reduces the amplitude of the profile when making it larger
    such that the total integral is preserved. Likewise the shear is defined similarly.

    The base PSF being transformed currently must be a fixed PSF. We plan to add functionality
    to let that be fitted in addition to fitting the transformation, but that has not yet
    been implemented.

    Each type of transformation defaults to the identity transformation and being fixed.
    You can specify an initial value of each and specify whether to fit for the value.
    E.g. to set a constant shear and a fitted dilation, with a GaussianMixture base PSF,
    you could write::

        type: Transform
        dilation:
            fit: true
        shear:
            init: [0.05, -0.03]  # (g1,g2)
        interp:
            type: Mean
        base_psf:
            model:
                type: GaussianMixture
                weights: [0.17519, 0.53146, 0.29335]
                sigmas: [0.0163104018, 0.029035545, 0.0516832701]
            interp:
                type: Fixed

    The shear would be fixed at the given values of g1,g2, and the dilation would be fitted,
    with an initial value of 1.0.

    Each operation should be given as a dict in the config file with two fields, both optional.
    The ``init`` field specifies the initial value to use for that operation, and ``fit``
    is a boolean specifying whether the value should be fitted or fixed at its initial value.

    .. warning::

        A shift here can be degenerate with the PSF centroiding, depending on where the
        Transform is used. E.g. if the transformation applies to the whole PSF or if it
        applies to a component in a ConvolvePSF. In this case, the data constrain only the
        sum of these two offsets, which can lead to centroid drift even when the solution
        is producing accurate fitted images. If you want the PSF to include a shift, and you
        trust the input positions, use ``trust_pos: True`` in the input configuration.
        A shift in a component of a Sum PSF would not be degenerate, so it could be fitted
        as a shift relative to other components.

    :param base_psf:      A PSF whose parameters are fixed at initialization.
    :param interp:        Interpolator for the fitted transformation. [default: Fixed if all
                          transformation parameters are fixed; otherwise required]
    :param dilation:      Positive linear scale. [default init: 1.0]
    :param rotation:      GalSim Angle (e.g. ``2 degrees`` in the config). Fitted values are
                          interpolated in radians. [default init: 0 degrees]
    :param shear:         Reduced shear pair ``(g1, g2)``. [default init: (0, 0)]
    :param shift:         Translation in sky coords ``(du, dv)`` in arcsec. [default init: (0, 0)]
    :param outliers:      Optionally, an Outliers instance used to remove outliers. [default: None]
    :param chisq_thresh:  Change in reduced chisq at which iteration will terminate. [default: 0.1]
    :param min_iter:      Minimum number of iterations. [default: 2]
    :param max_iter:      Maximum number of iterations. [default: 30]
    """
    _type_name = 'Transform'
    _transform_types = {
        'dilation': float,
        'rotation': galsim.Angle,
        'shear': list,
        'shift': list,
    }

    def __init__(self, base_psf, interp=None, dilation=None, rotation=None, shear=None, shift=None,
                 outliers=None, chisq_thresh=0.1, min_iter=2, max_iter=30):
        # PSF._read supplies placeholders for the nested objects until _finish_read.
        if base_psf != 0 and (not isinstance(base_psf, PSF) or not base_psf.is_fixed):
            raise NotImplementedError('Transform currently requires a fixed base_psf')
        self.base_psf = base_psf
        self.outliers = outliers
        self.chisq_thresh = chisq_thresh
        self.min_iter = min_iter
        self.max_iter = max_iter

        dilation = dilation or {}
        rotation = rotation or {}
        shear = shear or {}
        shift = shift or {}
        scale = dilation.get('init', 1.0)
        theta = rotation.get('init', 0 * galsim.radians)
        g1, g2 = shear.get('init', (0, 0))
        du, dv = shift.get('init', (0, 0))
        self.initial = [scale, theta, g1, g2, du, dv]
        fit_shear = shear.get('fit', False)
        fit_shift = shift.get('fit', False)
        self.free_indices = np.flatnonzero([dilation.get('fit', False), rotation.get('fit', False),
                                            fit_shear, fit_shear, fit_shift, fit_shift])
        self._check_params(self.initial)

        # Check that the interpolator is consistent with the fitting specs.
        if interp == 0:
            # PSF._read will replace the placeholder in _finish_read.
            pass
        elif len(self.free_indices) == 0:
            if interp is None:
                # If all params are fixed, no need to also specify a Fixed interp field.
                interp = Fixed()
            elif not interp.is_fixed:
                raise ValueError('All Transform parameters are fixed. '
                                 'Cannot use a non-fixed interp')
        elif interp is None or interp.is_fixed:
            raise ValueError('Transform requires a non-fixed interp when fitting '
                             'transformation parameters')
        self.interp = interp

        self.kwargs = dict(base_psf=0, interp=0, outliers=0, chisq_thresh=chisq_thresh,
                           min_iter=min_iter, max_iter=max_iter, dilation=dilation,
                           rotation=rotation, shear=shear, shift=shift)
        self.chisq = 0.
        self.last_delta_chisq = 0.
        self.dof = 0
        self.nremoved = 0
        self.niter = 0
        self.set_num(None)

    @property
    def chromatic(self):
        return self.base_psf.chromatic

    @property
    def is_fixed(self):
        return self.interp.is_fixed

    @property
    def degenerate_points(self):
        return self.interp.degenerate_points

    @classmethod
    def _parse_operation(cls, name, config, base):
        # Use the GalSim config parsing machinery to parse the init and fit fields
        # in case they have any complex Eval or simillar stuff going on. (Probably rare.)
        # The GalSim parser also checks that the values have the correct type ane such.
        opt = {
            'init': cls._transform_types[name],
            'fit': bool
        }
        values = galsim.config.GetAllParams(config, base, opt=opt)[0]
        if cls._transform_types[name] is list and 'init' in values:
            pair = values['init']
            if len(pair) != 2:
                raise ValueError(f'Transform {name} init requires a pair of values')
            values['init'] = [galsim.config.ParseValue(pair, k, base, float)[0] for k in range(2)]
        return values

    @classmethod
    def parseKwargs(cls, config, base, logger):
        kwargs = galsim.config.GetAllParams(
            config, base, opt={'chisq_thresh': float, 'min_iter': int, 'max_iter': int},
            ignore=['base_psf', 'interp', 'outliers', *cls._transform_types])[0]
        if 'base_psf' not in config:
            raise ValueError('base_psf field is required in psf field for type=Transform')
        kwargs['base_psf'] = PSF.process(config['base_psf'], base, logger=logger)
        if 'interp' in config:
            kwargs['interp'] = Interp.process(config['interp'], base, logger=logger)
        if 'outliers' in config:
            kwargs['outliers'] = Outliers.process(config['outliers'], base, logger=logger)
        for name in cls._transform_types:
            if name in config:
                kwargs[name] = cls._parse_operation(name, config[name], base)
        return kwargs

    @property
    def num_components(self):
        return 1 + self.base_psf.num_components

    def set_num(self, num):
        num = 0 if num is None else num
        super().set_num(num)
        if isinstance(self.interp, Interp):
            self.interp.set_num(num)
        if isinstance(self.base_psf, PSF):
            self.base_psf.set_num(num + 1)

    def set_context(self, wcs, pointing=None, bandpass=None):
        super().set_context(wcs, pointing, bandpass)
        if isinstance(self.base_psf, PSF):
            self.base_psf.set_context(wcs, pointing, bandpass)

    @property
    def fit_center(self):
        return self.base_psf.fit_center

    @property
    def interp_property_names(self):
        return tuple(dict.fromkeys((*self.interp.property_names,
                                    *self.base_psf.interp_property_names)))

    @staticmethod
    def _valid_params(values):
        # In some places, it's an error to have invalid params.
        # But during fitting, they can happen, in which case we set the resid to np.inf.
        scale, theta, g1, g2, du, dv = values
        return (np.all(np.isfinite([scale, theta.rad, g1, g2, du, dv]))
                and scale > 0 and np.hypot(g1, g2) < 1)

    @classmethod
    def _check_params(cls, values):
        if not cls._valid_params(values):
            raise ValueError('Transform requires finite parameters, positive dilation, '
                             'and reduced shear with |g| < 1')

    def _full_params(self, free_params):
        # A helper to fill in the fixed values at their initialization values so the returned
        # values list is the full set: [scale, theta, g1, g2, du, dv]
        values = self.initial.copy()
        for k, value in zip(self.free_indices, free_params):
            values[k] = value * galsim.radians if k == 1 else value
        return values

    @staticmethod
    def _transform_jacobian(values, jac):
        # Turn the non-shift transformation operations into a single total jacobian.
        # Compose the starting Jacobian with shear, rotation, and dilation, in reverse order
        # of their application to the profile coordinates. None represents the identity.
        scale, theta, g1, g2, _, _ = values
        if g1 != 0 or g2 != 0:
            shear = galsim._Shear(g1 + 1j * g2).getMatrix()
            jac = shear if jac is None else jac @ shear
        if theta.rad != 0:
            s, c = theta.sincos()
            rotation = np.array([[c, -s], [s, c]])
            jac = rotation if jac is None else jac @ rotation
        if scale != 1:
            jac = np.array([[scale, 0.0], [0.0, scale]]) if jac is None else jac * scale
        return jac

    @classmethod
    def _transform(cls, profile, values, center, flux):
        scale, _, _, _, du, dv = values
        jac = cls._transform_jacobian(values, None)
        du += center[0]
        dv += center[1]
        if jac is None and du == 0 and dv == 0 and flux == 1:
            return profile
        # For achromatic profiles, galsim._Transform is more efficient, so use that.
        # (It's not allowed for chromatic profiles.)
        if isinstance(profile, galsim.ChromaticObject):
            transform = galsim.Transform
        else:
            transform = galsim._Transform
        # Dilation changes the area by scale**2, so compensate when scaling the flux.
        return transform(profile, jac=jac, offset=(du, dv), flux_ratio=flux / scale**2)

    def _getRawProfile(self, star):
        profile, method = self.base_psf._getRawProfile(star)
        values = self._full_params(star.fit.get_params(self._num))
        # In case extrapolation has made the parameters invalid, check them here.
        self._check_params(values)
        return self._transform(profile, values, (0.0, 0.0), 1.0), method

    def _residual_function(self, star, draw_func):
        # Reuse the fixed input profile and image buffer for all evaluations at this star.
        profile, method = self.base_psf._getRawProfile(star)
        mask = star.weight.array > 0
        data = star.image.array[mask]
        sqrt_weight = np.sqrt(star.weight.array[mask])
        image = galsim.Image(star.image.bounds, wcs=star.image.wcs, dtype=float)
        bandpass = self.flat_bandpass

        # If the transformation is simple and the base PSF can be drawn in real space, it is
        # more efficient to keep the profile fixed and pass the transformation Jacobian
        # to _drawReal, rather than transform the profile.
        draw_real = (draw_func is None and method == 'no_pixel'
                     and isinstance(profile, galsim.GSObject) and profile.is_analytic_x)
        if draw_real:
            profile._prepareDraw()
            wcs_jac = star.data.local_wcs.jacobian().inverse().getMatrix()
            center = image.center
            offset = star.image_pos - center
            u0, v0 = star.fit.center
            dx0 = offset.x + wcs_jac[0,0] * u0 + wcs_jac[0,1] * v0
            dy0 = offset.y + wcs_jac[1,0] * u0 + wcs_jac[1,1] * v0
            bounds = image.bounds.shift(-center)
            pixel_image = galsim._Image(image.array, bounds, galsim.PixelScale(1.0))

        def residual(params):
            values = self._full_params(params)
            if not self._valid_params(values):
                return np.full(data.size, np.inf)
            try:
                if draw_real:
                    trial_jac = self._transform_jacobian(values, wcs_jac)
                    du, dv = values[4:]
                    # The translation is applied after the other operations, so only the WCS
                    # Jacobian acts on it. _drawReal uses integrated flux scaling.
                    dx = dx0 + wcs_jac[0,0] * du + wcs_jac[0,1] * dv
                    dy = dy0 + wcs_jac[1,0] * du + wcs_jac[1,1] * dv
                    profile._drawReal(pixel_image, trial_jac, (dx, dy), star.fit.flux)
                else:
                    trial = self._transform(profile, values, star.fit.center, star.fit.flux)
                    if draw_func is None:
                        self._draw_profile(trial, image, method, star, bandpass)
                    else:
                        draw_func(trial, image)
            except galsim.GalSimFFTSizeError:
                return np.full(data.size, np.inf)
            return (image.array[mask] - data) * sqrt_weight

        return residual

    @staticmethod
    def _design_matrix(residual, params, baseline):
        # A[i,j] = d(residual[i])/d(params[j]), evaluated by finite differences.
        A = np.empty((baseline.size, params.size))
        for index, value in enumerate(params):
            step = 1.e-5 * max(1, abs(value))
            plus = params.copy()
            minus = params.copy()
            # At the edge of the physical domain, use a feasible one-sided difference.
            # Near the shear boundary a tangential perturbation may need a smaller step.
            while True:
                plus[index] = value + step
                minus[index] = value - step
                above = residual(plus)
                below = residual(minus)
                valid_above = np.all(np.isfinite(above))
                valid_below = np.all(np.isfinite(below))
                if valid_above and valid_below:
                    A[:, index] = (above - below) / (2 * step)
                elif valid_above:
                    A[:, index] = (above - baseline) / step
                elif valid_below:
                    A[:, index] = (baseline - below) / step
                else:
                    step *= 0.5
                    continue
                break
        return A

    def _residual(self, star, draw_func):
        residual = self._residual_function(star, draw_func)
        return residual(star.fit.get_params(self._num))

    def _chisq(self, star, logger, draw_func):
        params = star.fit.get_params(self._num)
        residual = self._residual_function(star, draw_func)
        baseline = residual(params)
        if not np.all(np.isfinite(baseline)):
            raise ValueError('Cannot linearize an invalid Transform profile')
        A = self._design_matrix(residual, params, baseline)
        fit = star.fit.withNew(A=A, b=-baseline, chisq=baseline @ baseline, dof=baseline.size)
        return Star(star.data, fit)

    def _fit_star(self, star, logger, draw_func):
        params = star.fit.get_params(self._num)
        residual = self._residual_function(star, draw_func)

        def design_matrix(trial):
            return self._design_matrix(residual, trial, residual(trial))

        result = least_squares(residual, params, jac=design_matrix)
        if not result.success:
            raise RuntimeError(result.message)
        # Estimate the parameter variances from the diagonal of (A.T A)^-1.
        inverse = np.linalg.pinv(result.jac)
        variance = np.sum(inverse**2, axis=1)
        fit = star.fit.newParams(result.x, params_var=variance, num=self._num,
                                 chisq=result.fun @ result.fun, dof=result.fun.size)
        return Star(star.data, fit)

    def _setup_params(self, star, inplace):
        # Make sure the star's fit.params is set up correctly with the right size.
        if star.fit.params is not None:
            return star
        params = [None] * self.num_components
        params_var = [None] * self.num_components
        if inplace:
            star.fit.params = params
            star.fit.params_var = params_var
            return star
        return Star(star.data, star.fit.withNew(params=params, params_var=params_var))

    def initialize_params(self, stars, logger, default_init=None):
        stars = [self._setup_params(star, inplace=False) for star in stars]
        # A fixed base starts with its configured profile, regardless of its place in a composite.
        stars, nremoved = self.base_psf.initialize_params(stars, logger, default_init=None)
        # The interpolator and optimizer use numeric parameters. Only a fitted rotation
        # needs to be represented in radians in this vector.
        params = np.array([self.initial[k].rad if k == 1 else self.initial[k]
                           for k in self.free_indices], dtype=float)
        stars = [Star(star.data, star.fit.newParams(params.copy(), num=self._num)) for star in stars]
        stars = self.interp.initialize(stars, logger=logger)
        return stars, nremoved

    def single_iteration(self, stars, logger, draw_funcs):
        # Note: This function is very similar to the SimplePSF version of this function.
        # For now, we are duplicating the code rather than trying to do any class hierarchy
        # or helper functions to DRY this. But it may be worth thinking about that if we
        # get another class that also needs a similar pattern.

        if self.interp.is_fixed:
            return self.interp.interpolateList(stars), 0

        # Fit the transformation, or linearize chisq for a joint fit across stars.
        fit_fn = self._chisq if self.degenerate_points else self._fit_star
        nremoved = 0
        use_stars = []
        use_draw_funcs = []
        all_stars = []
        for k, star in enumerate(stars):
            if not star.is_flagged and not star.is_reserve:
                try:
                    draw_func = None if draw_funcs is None else draw_funcs[k]
                    star = fit_fn(star, logger=logger, draw_func=draw_func)
                    use_stars.append(star)
                    use_draw_funcs.append(draw_func)
                except Exception as e:
                    logger.warning("Failed fitting star at %s.", star.image_pos)
                    logger.warning("Excluding it from this iteration.")
                    logger.warning("  -- Caught exception: %s", e)
                    nremoved += 1
                    star = star.flag_if(True)
            all_stars.append(star)

        if not use_stars:
            raise RuntimeError("No stars left to fit.  Cannot find PSF model.")

        logger.debug("             Calculating the interpolation")
        if self.degenerate_points:
            # Transformations are nonlinear in the fitted parameters, so a joint fit
            # needs a line search to evaluate chisq at trial interpolated parameters.
            def chisq_func(interp):
                trial_stars = interp.interpolateList(use_stars)
                chisq = 0.
                for star, draw_func in zip(trial_stars, use_draw_funcs):
                    resid = self._residual(star, draw_func)
                    chisq += np.dot(resid, resid)
                return chisq

            self.interp.solve(use_stars, logger=logger, chisq_func=chisq_func)
        else:
            self.interp.solve(use_stars, logger=logger)

        # Interpolate the transformation parameters to all stars, including reserves.
        return self.interp.interpolateList(all_stars), nremoved

    def interpolateStar(self, star, inplace=False):
        star = self._setup_params(star, inplace)
        star = self.interp.interpolate(star, inplace=inplace)
        return self.base_psf.interpolateStar(star, inplace=True)

    def interpolateStarList(self, stars, inplace=False):
        stars = [self._setup_params(star, inplace) for star in stars]
        stars = self.interp.interpolateList(stars, inplace=inplace)
        return self.base_psf.interpolateStarList(stars, inplace=True)

    def _finish_write(self, writer, logger):
        """Write the fit statistics, base PSF, interpolator, and outliers."""
        chisq_dict = {
            'chisq': self.chisq,
            'last_delta_chisq': self.last_delta_chisq,
            'dof': self.dof,
            'nremoved': self.nremoved,
            'niter': self.niter,
        }
        writer.write_struct('chisq', chisq_dict)
        logger.debug("Wrote the chisq info to %s", writer.get_full_name('chisq'))
        self.base_psf._write(writer, 'base_psf', logger=logger)
        logger.debug("Wrote the base PSF to %s", writer.get_full_name('base_psf'))
        self.interp.write(writer, 'interp')
        logger.debug("Wrote the PSF interp to %s", writer.get_full_name('interp'))
        if self.outliers:
            Outliers.write_all(writer, 'outliers', self.outliers)
            logger.debug("Wrote the PSF outliers to %s", writer.get_full_name('outliers'))

    def _finish_read(self, reader, logger):
        """Restore the fitted transformation and its base PSF."""
        chisq_dict = reader.read_struct('chisq')
        for key in chisq_dict:
            setattr(self, key, chisq_dict[key])
        self.base_psf = PSF._read(reader, 'base_psf', logger=logger)
        self.interp = Interp.read(reader, 'interp')
        self.outliers = Outliers.read_all(reader, 'outliers')
        self.set_num(None)
