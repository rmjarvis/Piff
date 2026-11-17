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
.. module:: psf
"""

import numpy as np
import galsim

from .model import Model
from .interp import Interp
from .outliers import Outliers
from .psf import PSF
from .star import Star
from .basis_interp import PCGFallbackNeeded
from .config import LoggerWrapper

class SimplePSF(PSF):
    """A PSF class that uses a single model and interpolator.

    A SimplePSF is built from a Model and an Interp object.
    The model defines the functional form of the surface brightness profile, and the
    interpolator defines how the parameters of the model vary across the field of view.

    Use type name "Simple" in a config field to use this psf type, or leave off the type
    name, as this is the default PSF type.

    :param model:       A Model instance used for modeling the surface brightness profile.
    :param interp:      An Interp instance used to interpolate across the field of view.
    :param outliers:    Optionally, an Outliers instance used to remove outliers.
                        [default: None]
    :param chisq_thresh: Change in reduced chisq at which iteration will terminate.
                        [default: 0.1]
    :param min_iter:    Minimum number of iterations to try. [default: 2]
    :param max_iter:    Maximum number of iterations to try. [default: 30]
    """
    _type_name = 'Simple'

    def __init__(self, model, interp, outliers=None, chisq_thresh=0.1, min_iter=2, max_iter=30):
        self.model = model
        self.interp = interp
        self.outliers = outliers
        self.chisq_thresh = chisq_thresh
        self.min_iter = min_iter
        self.max_iter = max_iter
        self.kwargs = {
            # Use 0 here for things that will get overwritten in _finish_read.
            'model': 0,
            'interp': 0,
            'outliers': 0,
            'chisq_thresh': self.chisq_thresh,
            'min_iter': self.min_iter,
            'max_iter': self.max_iter,
        }
        self.chisq = 0.
        self.last_delta_chisq = 0.
        self.dof = 0
        self.nremoved = 0
        self.niter = 0

        # Run this by default on construction.
        # If this is a component, it will be overwritten by a higher level composite class.
        self.set_num(None)

    def set_num(self, num):
        """If there are multiple components involved in the fit, set the number to use
        for this model.
        """
        from .model import Model
        from .interp import Interp
        self._num = num
        # Note: they might be 0 if this is part of a read process, and they haven't been
        # overwritten yet.
        if isinstance(self.model, Model):
            self.model.set_num(num)
        if isinstance(self.interp, Interp):
            self.interp.set_num(num)

    @property
    def interp_property_names(self):
        return self.interp.property_names

    @classmethod
    def parseKwargs(cls, config, base, logger):
        """Parse the psf field of a configuration dict and return the kwargs to use for
        initializing an instance of the class.

        :param config:      The psf field of the configuration dict, config['psf']
        :param base:        The base configuration dict.
        :param logger:      A logger object for logging debug info. [default: None]

        :returns: a kwargs dict to pass to the initializer
        """
        from .model import Model
        from .interp import Interp
        from .outliers import Outliers

        req = {}
        opt = {
            'chisq_thresh': float,
            'min_iter': int,
            'max_iter': int,
        }
        kwargs = galsim.config.GetAllParams(
            config, base, req=req, opt=opt, ignore=['model', 'interp', 'outliers']
        )[0]

        for key in ['model', 'interp']:
            if key not in config:  # pragma: no cover
                # This actually is covered, but for some reason, codecov thinks it isn't.
                raise ValueError("%s field is required in psf field for type=Simple"%key)

        # make a Model object to use for the individual stellar fitting
        model = Model.process(config['model'], base, logger=logger)
        kwargs['model'] = model

        # make an Interp object to use for the interpolation
        interp = Interp.process(config['interp'], base, logger=logger)
        kwargs['interp'] = interp

        if 'outliers' in config:
            outliers = Outliers.process(config['outliers'], base, logger=logger)
            kwargs['outliers'] = outliers

        return kwargs

    def initialize_params(self, stars, logger=None, default_init=None):
        logger = LoggerWrapper(logger)
        nremoved = 0

        logger.debug("Initializing models")
        # model.initialize may fail
        new_stars = []
        for star in stars:
            try:
                star = self.model.initialize(star, logger=logger, default_init=default_init)
            except Exception as e:
                logger.warning("Failed initializing star at %s. Excluding it.", star.image_pos)
                logger.warning("  -- Caught exception: %s",e)
                nremoved += 1
                star = star.flag_if(True)
            new_stars.append(star)
        if nremoved == 0:
            logger.debug("No stars removed in initialize step")
        else:
            logger.verbose("Removed %d stars in initialize", nremoved)

        logger.debug("Initializing interpolator")
        stars = self.interp.initialize(new_stars, logger=logger,
                                       transform_params=self.model.transform_params,
                                       reconstruct_params=self.model.reconstruct_params)

        # For basis models, we can compute a quadratic form for chisq, and if we are using
        # a basis interpolator, then we can use it.  It's kind of ugly to query this, but
        # the double dispatch makes it tricky to implement this with class heirarchy, so for
        # now we just check if we have all the required parts to use the quadratic form
        if hasattr(self.interp, 'degenerate_points'):
            self.quadratic_chisq = hasattr(self.model, 'chisq') and self.interp.degenerate_points
            self.degenerate_points = self.interp.degenerate_points
        else:
            self.quadratic_chisq = False
            self.degenerate_points = False

        # PixelGrid(cache_design=True) stars carry no explicit design matrix, which only the
        # pcg solver can handle.
        if (self.quadratic_chisq and getattr(self.model, '_cache_design', False)
                and getattr(self.interp, 'solver', None) != 'pcg'):
            raise ValueError("PixelGrid(cache_design=True) requires BasisPolynomial(solver='pcg'), "
                             "not solver=%r" % self.interp.solver)

        return stars, nremoved

    def single_iteration(self, stars, logger, convert_funcs, draw_method):
        logger = LoggerWrapper(logger)

        if not self.interp.fit_parameters:
            return self.interp.interpolateList(stars), 0

        # Perform the fit or compute design matrix as appropriate using just non-reserve stars
        fit_fn = self.model.chisq if self.quadratic_chisq else self.model.fit

        self.model.initialize_iteration()

        nremoved = 0  # For this iteration
        use_stars = []  # Just the stars we want to use for fitting.
        use_convert_funcs = []  # Conversion functions corresponding to use_stars.
        all_stars = []  # All the stars (with appropriate flags as necessary)
        for k, star in enumerate(stars):
            if not star.is_flagged and not star.is_reserve:
                try:
                    convert_func = None if convert_funcs is None else convert_funcs[k]
                    star = fit_fn(star, logger=logger, convert_func=convert_func,
                                  draw_method=draw_method)
                    use_stars.append(star)
                    use_convert_funcs.append(convert_func)
                except Exception as e:
                    logger.warning("Failed fitting star at %s.", star.image_pos)
                    logger.warning("Excluding it from this iteration.")
                    logger.warning("  -- Caught exception: %s", e)
                    nremoved += 1
                    star = star.flag_if(True)
            all_stars.append(star)

        if len(use_stars) == 0:
            raise RuntimeError("No stars left to fit.  Cannot find PSF model.")

        # Perform the interpolation, again using just non-reserve stars
        logger.debug("             Calculating the interpolation")
        solve_kwargs = {}
        if self.quadratic_chisq and self.model.nonlinear_chisq:
            # When the interpolator is doing a full joint solution across all stars
            # (e.g. BasisPolynomial) and the model is not linear, then it will need to
            # do a line search for the best step. This requires a callback to compute the
            # chisq at each proposed step.
            def chisq_func(interp):
                trial_stars = interp.interpolateList(
                    use_stars, reconstruct_params=self.model.reconstruct_params)
                chisq = 0.
                for star, convert_func in zip(trial_stars, use_convert_funcs):
                    resid = self.model.residual(star, convert_func, draw_method)
                    chisq += np.dot(resid, resid)
                return chisq
            solve_kwargs['chisq_func'] = chisq_func

        try:
            self.interp.solve(use_stars, logger=logger,
                              transform_params=self.model.transform_params, **solve_kwargs)
        except PCGFallbackNeeded as e:
            # The stars only carry a design cache (PixelGrid cache_design=True).  Build the
            # explicit design matrices and run the direct solver on them, exactly as the pcg
            # solver would have done on its own otherwise.
            logger.warning("%s  Rebuilding the explicit design matrices and falling back to "
                           "the direct solver.", e)
            explicit_stars = [self.model.chisq(s, logger=logger, _explicit=True)
                              for s in use_stars]
            self.interp._solve_direct_cpp(explicit_stars, logger)

        # Propagate that solution to all the stars' parameters, including reserve stars.
        all_stars = self.interp.interpolateList(
            all_stars, reconstruct_params=self.model.reconstruct_params)

        return all_stars, nremoved

    @property
    def fit_center(self):
        """Whether to fit the center of the star in reflux.

        This is generally set in the model specifications.
        If all component models includes a shift, then this is False.
        Otherwise it is True.
        """
        return self.model._centered

    def reflux(self, star, logger=None):
        """Fit the PSF to the star's data, varying only the flux (and center, if it is free).

        Same as PSF.reflux, except that a star carrying a valid design cache (cf.
        PixelGrid(cache_design=True)) is refluxed from the cache without drawing the model.

        :param star:        A Star instance
        :param logger:      A logger object for logging debug info. [default: None]

        :returns:           New Star instance, with updated flux, center, chisq, dof
        """
        if not self.fit_center and hasattr(self.model, 'reflux_from_cache'):
            result = self.model.reflux_from_cache(star)
            if result is not None:
                new_flux, new_chisq, new_dof, cache = result
                logger = LoggerWrapper(logger)
                logger.debug("Reflux from design cache: flux = %s, chisq = %s, dof = %s",
                             new_flux, new_chisq, new_dof)
                return Star(star.data, star.fit.withNew(flux=new_flux, chisq=new_chisq,
                                                        dof=new_dof, design_cache=cache))
        return super().reflux(star, logger=logger)

    def interpolateStarList(self, stars, inplace=False):
        """Update the stars to have the current interpolated fit parameters according to the
        current PSF model.

        :param stars:       List of Star instances to update.
        :param inplace:     Whether to update the parameters in place, in which case the
                            returned stars are the same objects as the input stars. [default: False]

        :returns:           List of Star instances with their fit parameters updated.
        """
        stars = self.interp.interpolateList(
            stars, inplace=inplace, reconstruct_params=self.model.reconstruct_params)
        for star in stars:
            self.model.normalize(star)
        return stars

    def interpolateStar(self, star, inplace=False):
        """Update the star to have the current interpolated fit parameters according to the
        current PSF model.

        :param star:        Star instance to update.
        :param inplace:     Whether to update the parameters in place, in which case the
                            returned star is the same object as the input star. [default: False]

        :returns:           Star instance with its fit parameters updated.
        """
        star = self.interp.interpolate(
            star, inplace=inplace, reconstruct_params=self.model.reconstruct_params)
        self.model.normalize(star)
        return star

    def _drawStar(self, star):
        return self.model.draw(star)

    def _getRawProfile(self, star):
        return self.model.getProfile(star.fit.get_params(self._num)), self.model._method

    def _finish_write(self, writer, logger):
        """Finish the writing process with any class-specific steps.

        :param writer:      A writer object that encapsulates the serialization format.
        :param logger:      A logger object for logging debug info.
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)
        chisq_dict = {
            'chisq' : self.chisq,
            'last_delta_chisq' : self.last_delta_chisq,
            'dof' : self.dof,
            'nremoved' : self.nremoved,
            'niter' : self.niter,
        }
        writer.write_struct('chisq', chisq_dict)
        logger.debug("Wrote the chisq info to %s", writer.get_full_name('chisq'))
        self.model.write(writer, 'model')
        logger.debug("Wrote the PSF model to %s", writer.get_full_name('model'))
        self.interp.write(writer, 'interp')
        logger.debug("Wrote the PSF interp to %s", writer.get_full_name('interp'))
        if self.outliers:
            Outliers.write_all(writer, 'outliers', self.outliers)
            logger.debug("Wrote the PSF outliers to %s", writer.get_full_name('outliers'))

    def _finish_read(self, reader, logger):
        """Finish the reading process with any class-specific steps.

        :param reader:      A reader object that encapsulates the serialization format.
        :param name:        Name associated with this PSF in the serialized output.
        :param logger:      A logger object for logging debug info.
        """
        chisq_dict = reader.read_struct('chisq')
        for key in chisq_dict:
            setattr(self, key, chisq_dict[key])
        self.model = Model.read(reader, 'model')
        self.interp = Interp.read(reader, 'interp')
        self.outliers = Outliers.read_all(reader, 'outliers')
