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
.. module:: input
"""

import numpy as np
import scipy
import glob
import os
import galsim

from .util import run_multi, calculateSNR
from .star import Star
from .input import InputFiles

class Select(object):
    """The base class for selecting which stars to use for characterizing the PSF.

    This is essentially an abstract base class intended to define the methods that should be
    implemented by any derived class.
    """
    # This class-level dict will store all the valid select types.
    # Each subclass should set a cls._type_name, which is the name that should
    # appear in a config dict.  These will be the keys of valid_select_types.
    # The values in this dict will be the Select sub-classes.
    valid_select_types = {}

    # Parameters that derived classes should ignore if they appear in the config dict
    # (since they are handled by the base class).
    base_keys= ['min_snr', 'max_snr_weight', 'size_reject', 'max_pixel_cut', 'reject_where',
                'max_edge_frac', 'stamp_center_size', 'max_mask_pixels', 'min_sep',
                'reserve_frac', 'nstars', 'nstars_per_chip', 'seed']

    _migrate_keys = {
        'max_snr': ('max_snr_weight', '1.7'),
        'hsm_size_reject': ('size_reject', '1.8'),
    }

    def __init__(self, config, base=None, logger=None):
        from .config import _migrate_config
        _migrate_config(config, self._migrate_keys, logger)
        base = base if base is not None else {'select': config}
        opt = {
            'min_snr': float,
            'max_snr_weight': float,
            'max_edge_frac': float,
            'stamp_center_size': int,
            'max_mask_pixels': int,
            'min_sep': float,
            'size_reject': float,
            'max_pixel_cut': float,
            'reject_where': str,
            'reserve_frac': float,
            'nstars': int,
            'nstars_per_chip': int,
            'seed': int,
        }
        ignore = [key for key in config if key not in opt]
        params = galsim.config.GetAllParams(config, base, opt=opt, ignore=ignore)[0]
        # Pop the _get function GalSim created here, since we'll do different parsing later,
        # and if this is still there, GalSim will assume nothing changed about req, opt, etc.
        config.pop('_get')

        # Read the optional parameters that are used by the base class.
        self.min_snr = params.get('min_snr', None)
        self.max_snr_weight = params.get('max_snr_weight', 100)
        self.max_edge_frac = params.get('max_edge_frac', None)
        self.stamp_center_size = params.get('stamp_center_size', 13)
        self.max_mask_pixels = params.get('max_mask_pixels', None)
        self.min_sep = params.get('min_sep', None)
        self.size_reject = params.get('size_reject', 0.)
        self.max_pixel_cut = params.get('max_pixel_cut', None)
        self.reject_where = params.get('reject_where', None)
        self.reserve_frac = params.get('reserve_frac', 0.)
        self.nstars = params.get('nstars', None)
        self.nstars_per_chip = params.get('nstars_per_chip', None)
        self.rng = np.random.default_rng(params.get('seed', None))

        if self.nstars is not None and self.nstars_per_chip is not None:
            raise ValueError('Cannot set both nstars and nstars_per_chip')
        if self.nstars is not None and self.nstars <= 0:
            raise ValueError('nstars must be positive')
        if self.nstars_per_chip is not None and self.nstars_per_chip <= 0:
            raise ValueError('nstars_per_chip must be positive')
        if self.min_sep is not None and self.min_sep <= 0:
            raise ValueError('min_sep must be positive')
        if not 0 <= self.reserve_frac < 1:
            raise ValueError('reserve_frac must be between 0 and 1')

        if self.size_reject == 1:
            # Enable True to be equivalent to 10.  True comes in as 1.0, which would be a
            # silly value to use, so it shouldn't be a problem to turn 1.0 -> 10.0.
            self.size_reject = 10.

    @property
    def hsm_size_reject(self):
        """Deprecated alias for size_reject."""
        import warnings
        warnings.warn("hsm_size_reject is deprecated. Use size_reject instead.",
                      DeprecationWarning, stacklevel=2)
        return self.size_reject

    @hsm_size_reject.setter
    def hsm_size_reject(self, value):
        import warnings
        warnings.warn("hsm_size_reject is deprecated. Use size_reject instead.",
                      DeprecationWarning, stacklevel=2)
        self.size_reject = value

    @classmethod
    def __init_subclass__(cls):
        # Classes that don't want to register a type name can either not define _type_name
        # or set it to None.
        if hasattr(cls, '_type_name') and cls._type_name is not None:
            if cls._type_name in Select.valid_select_types:
                raise ValueError('Select type %s already registered'%cls._type_name +
                                 'Maybe you subclassed and forgot to set _type_name?')
            Select.valid_select_types[cls._type_name] = cls

    @classmethod
    def process(cls, config, objects, base=None, logger=None, select_only=False):
        """Parse the select field of the config dict.

        This stage handles three somewhat separate actions:

        1. Select which objects in the input catalog are likely to be stars.
        2. Reject stars according to a number of possible criteria.
        3. Reserve some fraction of the remaining stars to not use for PSF fitting.

        The first step is handled by the derived classes.  There are a number of possible
        algorithms for doing that.  The default select type (Flag) selects objects that
        are not flagged, or if no flag property is specified, then uses all input objects.

        The second and third steps are common to all types and are handled by the base class.

        The following parameters are relevant to steps 2 and 3 and are allowed for all
        select types:

            :min_snr:       The minimum S/N ratio to use.  If an input star is too faint, it is
                            removed from the input list of PSF stars.
            :max_snr_weight: The maximum effective S/N ratio to use for the weights of any star.
                            If an input star is too bright, it can have too large an influence on
                            the interpolation, so this parameter limits the effective S/N of any
                            single star.  Basically, it adds noise to bright stars to lower their
                            S/N down to this value.  [default: 100]
            :max_edge_frac: Cutoff on the fraction of the flux comming from pixels on the edges of
                            the postage stamp. [default: None]
            :stamp_center_size: Distance from center of postage stamp (in pixels) to consider as
                            defining the edge of the stamp for the purpose of the max_edge_fact cut.
                            The default value of 13 is most of the radius of a 32x32 stamp size.
                            If you change stamp_size, you should consider what makes sense here.
                            [default 13].
            :max_mask_pixels: If given, reject stars with more than this many masked pixels
                            (i.e. those with w=0). [default: None]
            :min_sep:       If given, reject stars that have any other input object within
                            this separation (in arcsec). [default: None]
            :size_reject:   Whether to reject stars with a very different measured size than
                            the other stars in the input catalog.  (Used to reject objects with
                            neighbors or other junk in the postage stamp.) [default: False]
                            If this is a float value, it gives the number of inter-quartile-ranges
                            to use for rejection relative to the median. size_reject=True
                            is equivalent to size_reject=10.
            :max_pixel_cut: Reject stars with a maximum pixel value greater than this value.
                            Note: this cut is actually made using a flux cut such that the average
                            star with the threshold flux would have this peak pixel value.
                            This is in order to avoid a selection bias where smaller stars get
                            preferentially excluded, since smaller stars, at a given flux, have a
                            higher maximum pixel value. [default: None]
            :reject_where:  Reject stars based on an arbitrary eval string using variables that
                            are properties of each star (usually input using property_cols).
                            It should evaluate to a bool for a single star or an array of bool
                            if the variables are arrays of property values for all the stars.
                            [default: None]
            :nstars:        After the rejection cuts, keep at most this many stars total,
                            choosing the ones with the highest S/N across all images.
                            [default: None]
            :nstars_per_chip: After the rejection cuts, keep at most this many stars on each
                            chip, choosing the highest S/N stars independently per chip.
                            Cannot be combined with nstars. [default: None]
            :reserve_frac:  Reserve a fraction of the stars from the PSF calculations, so they
                            can serve as fair points for diagnostic testing.  These stars will
                            not be used to constrain the PSF model, but the output files will
                            contain the reserve stars, flagged as such.  Generally 0.2 is a
                            good choice if you are going to use this. [default: 0.]
            :seed:          A seed to use for numpy.random.default_rng, if desired. [default: None]

        .. note::

            The max_snr_weight parameter is not actually a "selection" parameter.  It doesn't
            change what stars are used.  Rather, it adjusts the relative weight that is given to
            the brightest stars (so that they don't dominate the fit).

        :param config:          The configuration dict.
        :param objects:         A list of Star instances, which are at this point all potential
                                objects to consider as possible stars.
        :param base:            The base configuration dict. [default: None]
        :param logger:          A logger object for logging debug info. [default: None]
        :param select_only:     Whether to stop after the primary selection step. [default: False]

        :returns: stars, the subset of objects which are to be considered stars
        """
        base = base if base is not None else {'select': config}
        # Get the class to use for handling the selection
        # Default type is 'Flag'
        select_type = config.get('type', 'Flag')
        if select_type not in Select.valid_select_types:
            raise ValueError("type %s is not a valid select type. "%select_type +
                             "Expecting one of %s"%list(Select.valid_select_types.keys()))

        select_class = Select.valid_select_types[select_type]

        # Build handler object
        select_handler = select_class(config, base, logger=logger)

        # Creat a list of Star objects
        stars = select_handler.selectStars(objects, logger)

        if len(stars) == 0:
            raise RuntimeError("No stars were selected.")

        if select_only:
            return stars

        # Reject bad stars
        stars = select_handler.rejectStars(stars, logger, objects=objects)

        if len(stars) == 0:
            raise RuntimeError("All stars were rejected.")

        # Mark the reserve stars
        select_handler.reserveStars(stars, logger)

        return stars

    def selectStars(self, objects, logger=None):
        """Select which of the input objects should be considered stars.

        :param objects:     A list of input objects to be considered as potential stars.
        :param logger:      A logger object for logging debug info. [default: None]

        :returns: a list of Star instances
        """
        raise NotImplementedError("Derived classes must define the selectStars function")

    def reserveStars(self, stars, logger=None):
        """Mark some of the stars as reserve stars.

        This operates on the star list in place, adding the property ``is_reserve``
        to each star (only if some stars are being reserved).

        :param stars:       A list of Star instances.
        :param logger:      A logger object for logging debug info. [default: None]
        """
        from .config import LoggerWrapper

        if self.reserve_frac == 0:
            return

        logger = LoggerWrapper(logger)

        # Apply the reserve separately on each ccd, so they each reserve 20% of their stars
        # (or whatever fraction).  We wouldn't want to accidentally reserve all the stars on
        # one of the ccds by accident, for instance.
        chipnums = np.unique(list(s['chipnum'] for s in stars))
        all_stars = [ [s for s in stars if s['chipnum'] == chipnum] for chipnum in chipnums]
        nreserve_all = 0
        for chip_stars in all_stars:
            # Mark a fraction of the stars as reserve stars
            nreserve = int(self.reserve_frac * len(chip_stars))  # round down
            nreserve_all += nreserve
            logger.verbose("Reserve %s of %s (reserve_frac=%s) input stars on chip %s",
                           nreserve, len(stars), self.reserve_frac, chip_stars[0]['chipnum'])
            reserve_list = self.rng.choice(len(chip_stars), nreserve, replace=False)
            for i, star in enumerate(chip_stars):
                star.data.properties['is_reserve'] = i in reserve_list
        logger.info("Reserved %s of %s total stars", nreserve_all, len(stars))

    def rejectStars(self, stars, logger=None, *, objects=None):
        """Reject some nominal stars that may not be good exemplars of the PSF.

        :param stars:       A list of Star instances.
        :param logger:      A logger object for logging debug info. [default: None]
        :param objects:     The full input object list for min_sep neighbor checks.
                            [default: None, which uses stars]

        :returns: The subset of the input list that passed the rejection cuts.
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)
        logger.verbose('start rejectStars: %s',len(stars))
        if objects is None:
            objects = stars

        if self.max_edge_frac is not None and len(stars) > 0:
            stamp_size = stars[0].image.array.shape[0]
            cen = (stamp_size-1.)/2.            # index at center of array.  May be half-integral.
            i,j = np.ogrid[0:stamp_size,0:stamp_size]
            edge_mask = (i-cen)**2 + (j-cen)**2 > self.stamp_center_size**2
        else:
            edge_mask = None

        good_stars = []
        for star in stars:
            # Here we remove stars that have been at least partially covered by a mask
            # and thus have weight exactly 0 in at least a certain number of pixels of their
            # postage stamp
            if self.max_mask_pixels is not None:
                n_masked = np.prod(star.weight.array.shape) - np.count_nonzero(star.weight.array)
                if n_masked >= self.max_mask_pixels:
                    logger.verbose("Star at position %f,%f has %i masked pixels, ",
                                   star.image_pos.x, star.image_pos.y, n_masked)
                    logger.verbose("Skipping this star.")
                    continue

            # Check the snr and limit it if appropriate
            raw_snr = calculateSNR(star.image, star.weight)
            logger.debug("SNR = %f", raw_snr)
            if self.min_snr is not None and raw_snr < self.min_snr:
                logger.verbose("Skipping star at position %f,%f with snr=%f.",
                               star.image_pos.x, star.image_pos.y, raw_snr)
                continue
            snr = raw_snr
            if self.max_snr_weight > 0 and snr > self.max_snr_weight:
                factor = (self.max_snr_weight / snr)**2
                logger.debug("Scaling noise by factor of %f to achieve snr=%f",
                             factor, self.max_snr_weight)
                star.data.weight *= factor
                snr = self.max_snr_weight
                logger.debug("SNR => %f",snr)
            star.data.properties['snr'] = snr
            star.data.properties['raw_snr'] = raw_snr

            # Reject stars with lots of flux near the edge of the stamp.
            if self.max_edge_frac is not None and self.max_edge_frac < 1:
                flux = np.sum(star.image.array)
                try:
                    flux_extra = np.sum(star.image.array[edge_mask])
                    flux_frac = flux_extra / flux
                except IndexError:
                    logger.verbose("Star at position %f,%f overlaps the edge of the image and "+
                                   "max_edge_frac cut is set.",
                                   star.image_pos.x, star.image_pos.y)
                    logger.verbose("Skipping this star.")
                    continue
                if flux_frac > self.max_edge_frac:
                    logger.verbose("Star at position %f,%f fraction of flux near edge of stamp "+
                                   "exceeds cut: %f > %f",
                                   star.image_pos.x, star.image_pos.y,
                                   flux_frac, self.max_edge_frac)
                    logger.verbose("Skipping this star.")
                    continue

            if self.reject_where is not None:
                # Use the eval_where function of PropertiesSelect
                reject = PropertiesSelect.eval_where([star], self.reject_where, logger=logger)
                if reject:
                    logger.verbose("Skipping star at position %f,%f due to reject_where",
                                   star.image_pos.x, star.image_pos.y)
                    logger.debug("reject_where string: %s",self.reject_where)
                    logger.debug("star properties = %s",star.data.properties)
                    continue

            # If a selection relies on shape measurements, reject stars whose measurement fails.
            if self.size_reject != 0 or self.max_pixel_cut is not None:
                flag = star.measure_size_shape()[6]
                if flag != 0:
                    logger.verbose("Skipping star at position %f,%f because shape measurement "
                                   "failed",
                                   star.image_pos.x, star.image_pos.y)
                    continue

            # Add Poisson noise now.  It's not a rejection step, but it's something we want
            # to do to all the stars at the start, so they have the right noise level.
            # We didn't do it earlier for efficiency reasons, in case the full set of objects
            # included lots of non-stars.
            star = star.addPoisson()

            good_stars.append(star)

        zero_snr_count = sum(s['raw_snr'] == 0 for s in good_stars)
        if zero_snr_count > 0 and self.min_snr is None:
            logger.warning("Found %d candidate stars with S/N <= 0. Consider setting "
                           "select.min_snr to remove noise-dominated objects.",
                           zero_snr_count)
            default_weight = any(getattr(s.data, '_piff_default_weight', False)
                                 for s in good_stars if s['raw_snr']== 0)
            if default_weight:
                logger.warning("Note -- no variance information (either noise value or weight map) "
                               "was provided, so these estimates are not likely to be accurate. "
                               "Consider setting input.noise or providing a weight image.")

        # Calculate the size for each star and throw out extreme outliers.
        if self.size_reject != 0:
            sigma = [star.measure_size_shape()[3] for star in good_stars]
            med_sigma = np.median(sigma)
            iqr_sigma = scipy.stats.iqr(sigma)
            logger.debug("Doing size rejection.")
            while np.max(np.abs(sigma - med_sigma)) > self.size_reject * iqr_sigma:
                logger.debug("median = %s, iqr = %s, max_diff = %s",
                                med_sigma, iqr_sigma, np.max(np.abs(sigma-med_sigma)))
                k = np.argmax(np.abs(sigma-med_sigma))
                logger.debug("remove k=%d: sigma = %s, pos = %s",k,sigma[k],good_stars[k].image_pos)
                del sigma[k]
                del good_stars[k]
                med_sigma = np.median(sigma)
                iqr_sigma = scipy.stats.iqr(sigma)

        # Reject based on a maximum pixel value, being careful to not induce a bias that smaller
        # stars of a given flux will have higher max pixel values.
        if self.max_pixel_cut is not None:
            # find median max_pixel/flux ratio, and use to set flux cut equivalent
            # on average to max_pixel_cut
            max_pixel = np.array([np.max(star.data.image.array) for star in good_stars])
            # If subtracted sky, need to add it back.
            max_pixel += np.array([star.data.properties.get('sky',0) for star in good_stars])
            flux = np.array([star.measure_size_shape()[0] for star in good_stars])
            # Low S/N stars have a max_pixel that is more due to noise than signal.
            # Exclude S/N < 40 and also use a median of the bright ones to be more robust
            # to noisy max pixel values.
            bright = np.where([(star.data.properties['snr'] > 40) for star in good_stars])[0]
            logger.debug("Num bright = %s",len(bright))
            if len(bright) > 0:
                ratio = np.median(max_pixel[bright] / flux[bright])
                flux_cut = self.max_pixel_cut / ratio
                logger.debug("max_pixel/flux ratio = %.4f, flux_cut is %.1f", ratio, flux_cut)
                logger.verbose("Rejected %d stars for having a flux > %.1f, "
                               "which implies max_pixel > ~%s",
                               np.sum(flux>=flux_cut), flux_cut, self.max_pixel_cut)
                good_stars = [s for f,s in zip(flux,good_stars) if f < flux_cut]

        if self.min_sep is not None and len(good_stars) > 0:
            # Reject all stars that have a near neighbor within min_sep.
            # Use (u,v), which are in arcsec, so min_sep is in natural angular units.
            object_uv = np.array([(obj['u'], obj['v']) for obj in objects])
            star_uv = np.array([(star['u'], star['v']) for star in good_stars])
            tree = scipy.spatial.cKDTree(object_uv)
            counts = tree.query_ball_point(star_uv, self.min_sep, return_length=True)
            remove = counts > 1  # The star itself counts as 1.
            nremove = int(np.sum(remove))
            if nremove > 0:
                logger.verbose("Rejected %d stars for having neighbors within min_sep=%s arcsec",
                               nremove, self.min_sep)
                good_stars = [s for s, r in zip(good_stars, remove) if not r]

        if self.nstars_per_chip is not None:
            chipnums = np.array([star['chipnum'] for star in good_stars])
            snrs = np.array([star['raw_snr'] for star in good_stars])
            keep = []
            for chipnum in np.unique(chipnums):
                idx = np.flatnonzero(chipnums == chipnum)
                if self.nstars_per_chip < len(idx):
                    logger.info('Limiting chip %s to %d stars with highest S/N out of %d '
                                'candidates', chipnum, self.nstars_per_chip, len(idx))
                    idx = idx[np.argsort(snrs[idx])[::-1][:self.nstars_per_chip]]
                keep.extend(idx)
            keep.sort()
            good_stars = [good_stars[k] for k in keep]

        if self.nstars is not None and self.nstars < len(good_stars):
            snrs = np.array([star['raw_snr'] for star in good_stars])
            keep = np.argsort(snrs)[::-1][:self.nstars]
            keep.sort()
            logger.info("Limiting to %d stars with highest S/N out of %d candidates",
                        self.nstars, len(good_stars))
            good_stars = [good_stars[k] for k in keep]

        logger.info("Rejected a total of %d stars out of %s total candidates",
                    len(stars) - len(good_stars), len(stars))
        return good_stars


class FlagSelect(Select):
    """An Select handler that picks stars according to a flag column in the input catalog.

    The Flag type uses the following parameters, all optional.

        :flag_name:     The name of the flag property (typically the column name in the
                        input file) to use for selecting stars. [default: None]
        :use_flag:      The flag indicating which items to use. [default: None]
                        Items with flag & use_flag != 0 will be used.
        :skip_flag:     The flag indicating which items not to use. [default: -1]
                        Items with flag & skip_flag != 0 will be skipped.

    The default behavior if flag_name is not given is to consier all input objects as stars.
    If flag_name is given, but the others are not, then it selects all objects with flag=0.
    Otherwise, it will select according to the prescriptions given above.

    :param config:      The configuration dict used to define the above parameters.
                        (Normally the 'select' field in the overall configuration dict).
    :param base:        The base configuration dict. [default: None]
    :param logger:      A logger object for logging debug info. [default: None]
    """
    _type_name = 'Flag'

    def __init__(self, config, base=None, logger=None):
        base = base if base is not None else {'select': config}
        super(FlagSelect, self).__init__(config, base, logger)

        opt = {
            'flag_name': str,
            'skip_flag': int,
            'use_flag': int,
        }
        params = galsim.config.GetAllParams(config, base, opt=opt, ignore=Select.base_keys)[0]
        self.flag_name = params.get('flag_name', None)
        self.skip_flag = params.get('skip_flag', -1)
        self.use_flag = params.get('use_flag', None)

    def selectStars(self, objects, logger=None):
        """Select which of the input objects should be considered stars.

        :param objects:     A list of input objects to be considered as potential stars.
        :param logger:      A logger object for logging debug info. [default: None]

        :returns: a list of Star instances
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)

        if self.flag_name is None:
            logger.verbose("Using all input objects as stars")
            return objects

        logger.verbose("Selecting stars according to flag %r", self.flag_name)
        try:
            flag_array = np.array([obj[self.flag_name] for obj in objects])
        except KeyError:
            raise ValueError("flag_name = {} is invalid.".format(self.flag_name))

        # Follow the same logic as we used in InputFiles for selecting on an overall flag.
        if self.use_flag is not None:
            select = InputFiles._flag_select(flag_array, self.use_flag) != 0
            if self.skip_flag != -1:
                select &= InputFiles._flag_select(flag_array, self.skip_flag) == 0
        else:
            select = InputFiles._flag_select(flag_array, self.skip_flag) == 0

        stars = [obj for use, obj in zip(select, objects) if use]
        logger.verbose("Seleced %d stars from %d total candidates.", len(stars), len(objects))
        return stars

class PropertiesSelect(Select):
    """A Select handler that picks stars according to any property or combination of properties
    in the input catalog.

    Parse the config dict (Normally the 'where' field in the overall configuration dict).

    The Properties type uses the following parameter, which is required.

        :where:     A string to be evaluated, which is allowed to use any properties of
                    the stars as variables.  It should evaluate to a bool for a single object
                    or an array of bool if the variables are arrays of property values for all
                    the objects.

    :param config:      The configuration dict used to define the above parameters.
    :param base:        The base configuration dict. [default: None]
    :param logger:      A logger object for logging debug info. [default: None]
    """
    _type_name = 'Properties'

    def __init__(self, config, base=None, logger=None):
        base = base if base is not None else {'select': config}
        super(PropertiesSelect, self).__init__(config, base, logger)

        req = { 'where': str }
        params = galsim.config.GetAllParams(config, base, req=req, ignore=Select.base_keys)[0]
        self.where = params['where']

    @classmethod
    def eval_where(cls, objects, where, logger=None):
        """Perform the evaluation of a "where" string using the properties of objects.

        Used by both PropertiesSelect and the reject_where option.
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)
        # Build appropriate locals and globals for the eval statement.
        gdict = globals().copy()
        # Import some likely packages in case needed.
        exec('import numpy', gdict)
        exec('import numpy as np', gdict)
        exec('import math', gdict)

        ldict = {}
        for prop_name in objects[0].data.properties.keys():
            ldict[prop_name] = np.array([obj[prop_name] for obj in objects])

        try:
            select = eval(where, gdict, ldict)
        except Exception as e:
            logger.verbose("Caught exception trying to evaluate where string")
            logger.verbose("%r",e)
            logger.verbose("Trying slower non-numpy array method")
            select = []
            for obj in objects:
                ldict = {}
                for prop_name in obj.data.properties.keys():
                    ldict[prop_name] = obj[prop_name]
                select.append(eval(where, gdict, ldict))
        return select

    def selectStars(self, objects, logger=None):
        """Select which of the input objects should be considered stars.

        :param objects:     A list of input objects to be considered as potential stars.
        :param logger:      A logger object for logging debug info. [default: None]

        :returns: a list of Star instances
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)
        logger.verbose("Selecting stars according to %r", self.where)

        select = self.eval_where(objects, self.where)
        logger.debug("select = %s",select)

        stars = [obj for use, obj in zip(select, objects) if use]
        logger.verbose("Seleced %d stars from %d total candidates.", len(stars), len(objects))
        return stars
