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
.. module:: outliers
"""

import math
import numpy as np
import galsim
from scipy.stats import chi2

class Outliers(object):
    """The base class for handling outliers.

    This is essentially an abstract base class intended to define the methods that should be
    implemented by any derived class.
    """
    # This class-level dict will store all the valid outlier types.
    # Each subclass should set a cls._type_name, which is the name that should
    # appear in a config dict.  These will be the keys of valid_outliers_types.
    # The values in this dict will be the Outliers sub-classes.
    valid_outliers_types = {}

    # Set to True in a subclass whose removeOutliers needs the current PSF model (psf=...).
    needs_psf = False

    @classmethod
    def process(cls, config, base=None, logger=None):
        """Parse the outliers field of the config dict.

        :param config:      The configuration dict for the outliers field.
        :param base:        The base configuration dict. [default: None]
        :param logger:      A logger object for logging debug info. [default: None]

        :returns: an Outliers instance
        """
        base = base if base is not None else {'outliers': config}

        if not isinstance(config, list):
            config = [config]

        all_outliers = []
        for spec in config:
            # Get the class to use for the outliers
            if 'type' not in spec:
                raise ValueError("config['outliers'] has no type field")

            outliers_type = spec['type']
            if outliers_type not in Outliers.valid_outliers_types:
                raise ValueError("type %s is not a valid model type. "%outliers_type +
                                "Expecting one of %s"%list(Outliers.valid_outliers_types.keys()))

            outliers_class = Outliers.valid_outliers_types[outliers_type]

            # Read any other kwargs in the outliers field
            kwargs = outliers_class.parseKwargs(spec, base, logger)

            # Build outliers object
            outliers = outliers_class(**kwargs)
            all_outliers.append(outliers)

        return all_outliers

    @classmethod
    def __init_subclass__(cls):
        if hasattr(cls, '_type_name') and cls._type_name is not None:
            if cls._type_name in Outliers.valid_outliers_types:
                raise ValueError('Outliers type %s already registered'%cls._type_name +
                                 'Maybe you subclassed and forgot to set _type_name?')
            Outliers.valid_outliers_types[cls._type_name] = cls

    @classmethod
    def parseKwargs(cls, config, base, logger=None):
        """Parse the outliers field of a configuration dict and return the kwargs to use for
        initializing an instance of the class.

        The base class implementation just returns the kwargs as they are, but derived classes
        might want to override this if they need to do something more sophisticated with them.

        :param config:      The outliers field of the configuration dict, config['outliers']
        :param base:        The base configuration dict.
        :param logger:      A logger object for logging debug info. [default: None]

        :returns: a kwargs dict to pass to the initializer
        """
        kwargs = {}
        for key in config:
            if key != 'type' and not key.startswith('_'):
                kwargs[key] = galsim.config.ParseValue(config, key, base, None)[0]
        kwargs['logger'] = logger
        return kwargs

    def write(self, writer, name):
        """Write an Outers via a writer object.

        :param writer:      A writer object that encapsulates the serialization format.
        :param name:        A name to associate with the Ootliers in the serialized output.
        """
        # First write the basic kwargs that works for all Outliers classes
        outliers_type = self._type_name
        writer.write_struct(name, dict(self.kwargs, type=outliers_type))

        # Now do any class-specific steps.
        with writer.nested(name) as w:
            self._finish_write(w)

    @classmethod
    def write_all(cls, writer, name, outliers):
        """Write a list of outlier handlers.

        :param writer:      A writer object that encapsulates the serialization format.
        :param name:        A name to associate with the outliers in the serialized output.
        :param outliers:    A list of Outliers instances.
        """
        if len(outliers) == 1:
            # Only 1 outlier.  Write it to this extension.
            outliers[0].write(writer, name)
        else:
            # Multiple outlier methods.  Write each to its own extension.
            writer.write_struct(name, {'n_outliers': len(outliers)})
            with writer.nested(name) as w:
                for i, outlier in enumerate(outliers):
                    outlier.write(w, f'outlier_{i}')

    def _finish_write(self, writer):
        """Finish the writing process with any class-specific steps.

        The base class implementation doesn't do anything, which is often appropriate, but
        this hook exists in case any Outliers classes need to write extra information to the
        fits file.

        :param writer:      A writer object that encapsulates the serialization format.
        :param name:        A name to associate with the outliers in the serialized output.
        """
        pass

    @classmethod
    def read(cls, reader, name):
        """Read a Outliers from a FITS file.

        :param reader:      A reader object that encapsulates the serialization format.
        :param name:        Name associated with the outliers in the serialized output.

        :returns: an Outliers handler, or None if there isn't one.
        """
        kwargs = reader.read_struct(name)
        if kwargs is None:
            return None
        assert 'type' in kwargs
        outliers_type = kwargs.pop('type')

        # Old output files had the full name.  Fix it if necessary.
        if (outliers_type.endswith('Outliers')
                and outliers_type not in Outliers.valid_outliers_types):
            outliers_type = outliers_type[:-len('Outliers')]

        # Check that outliers_type is a valid Outliers type.
        if outliers_type not in Outliers.valid_outliers_types:
            raise ValueError("outliers type %s is not a valid Piff Outliers"%outliers_type)
        outliers_cls = Outliers.valid_outliers_types[outliers_type]

        outliers = outliers_cls(**kwargs)
        with reader.nested(name) as r:
            outliers._finish_read(r)
        return outliers

    @classmethod
    def read_all(cls, reader, name):
        """Read one or more outlier handlers from a FITS file.

        This returns either a list of outlier handlers or None.
        """
        kwargs = reader.read_struct(name)
        if kwargs is None:
            return None

        if 'n_outliers' in kwargs:
            # Multiple outlier methods.  Read each from its own extension.
            n_outliers = int(kwargs['n_outliers'])
            outliers = []
            with reader.nested(name) as r:
                for i in range(n_outliers):
                    outlier = cls.read(r, f'outlier_{i}')
                    outliers.append(outlier)
            return outliers
        else:
            # When only 1 outlier method, it's the only thing in the extension.
            return [cls.read(reader, name)]

    def _finish_read(self, reader):
        """Finish the reading process with any class-specific steps.

        The base class implementation doesn't do anything, which is often appropriate, but
        this hook exists in case any Outliers classes need to read extra information from the
        fits file.

        :param reader:      A reader object that encapsulates the serialization format.
        """
        pass

class MADOutliers(Outliers):
    """An Outliers handler that rejects stars whose reduced chisq is an outlier with respect
    to the population of stars, using the median and the median absolute deviation (MAD).

    For each star the statistic is r = chisq / dof.  Over the stars being fit (not flagged,
    not reserve), the median m and the MAD are computed, and the MAD is scaled to the
    equivalent Gaussian sigma, sigma_mad = 1.4826 * MAD.  Stars with

        r > m + nsigma * sigma_mad

    are flagged as outliers (and, if ``upper_only`` is False, also those with
    r < m - nsigma * sigma_mad).

    Unlike :class:`ChisqOutliers`, this does not assume that each star's chisq follows a
    chisq distribution with its number of degrees of freedom; it only compares stars with
    each other.  It is therefore insensitive to a global misestimate of the pixel noise, and
    much less sensitive to a per-star rescaling of the weights (e.g. an SNR cap on bright
    stars).

    The user can specify the threshold in one of two ways.

        1. The user can specify nmad directly, the number of (scaled) MADs from the median.
        2. The user can specify nsigma, which is the same thing: the scaled MAD is the
           equivalent sigma for a Gaussian distribution, so nmad = nsigma.

    Exactly one of nmad or nsigma must be provided.

    .. note::

        Reserve stars do not count toward max_remove when flagging outliers.  Any reserve star
        that is flagged as an outlier still shows up in the output file, but has flag_psf=1.

    :param nmad:        The number of scaled MADs from the median at which a star is declared
                        an outlier.
    :param nsigma:      Equivalent to nmad (the scaled MAD is the Gaussian-equivalent sigma).
    :param max_remove:  The maximum number of outliers to remove on each iteration.  If this
                        is a float < 1.0, then this is interpreted as a maximum fraction of
                        stars to remove.  e.g. 0.01 will remove at most 1% of the stars.
                        [default: None]
    :param upper_only:  Whether to only reject stars with too large a reduced chisq.  A reduced
                        chisq that is lower than typical is normally not a sign of a bad star.
                        [default: True]
    :param logger:      A logger object for logging debug info. [default: None]
    """
    _type_name = 'MAD'

    def __init__(self, nmad=None, nsigma=None, max_remove=None, upper_only=True, logger=None):
        if nmad is None and nsigma is None:
            raise TypeError("Either nmad or nsigma is required")
        if nmad is not None and nsigma is not None:
            raise TypeError("Only one of nmad or nsigma may be given.")
        if nsigma is not None:
            nmad = nsigma
        if nmad <= 0:
            raise ValueError("nmad must be > 0")
        self.nmad = float(nmad)
        self.max_remove = max_remove
        self.upper_only = bool(upper_only)

        self.kwargs = {
            'nmad' : self.nmad,
            'max_remove' : max_remove,
            'upper_only' : self.upper_only,
        }

    # The ratio between the standard deviation and the MAD of a Gaussian distribution.
    _mad_to_sigma = 1.4826

    def removeOutliers(self, stars, logger=None):
        """Remove outliers from a list of stars based on their reduced chisq values.

        :param stars:       A list of Star instances
        :param logger:      A logger object for logging debug info. [default: None]

        :returns: stars, nremoved   A new list of stars with outliers flagged, and how many outliers
                                    were flagged.
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)

        is_flagged = np.array([s.is_flagged for s in stars], dtype=bool)
        is_reserve = np.array([s.is_reserve for s in stars], dtype=bool)
        use = ~is_flagged & ~is_reserve
        nstars = int(np.sum(use))
        logger.verbose("Checking %d stars for outliers", nstars)
        if nstars == 0:
            return stars, 0

        with np.errstate(divide='ignore', invalid='ignore'):
            rchisq = np.array([s.fit.chisq / s.fit.dof if s.fit.dof else np.nan for s in stars],
                              dtype=float)

        # The threshold is computed from the stars being fit, but applied to all of them.
        median = np.nanmedian(rchisq[use])
        sigma = self._mad_to_sigma * np.nanmedian(np.abs(rchisq[use] - median))
        upper = median + self.nmad * sigma
        lower = -np.inf if self.upper_only else median - self.nmad * sigma
        logger.verbose("median chisq/dof = %f, sigma_mad = %f, thresh = %f", median, sigma, upper)

        # Distance beyond the threshold; nan (e.g. dof = 0) counts as bad.
        excess = np.maximum(rchisq - upper, lower - rchisq)
        bad = ~(excess <= 0)
        candidates = use & bad
        nremoved = int(np.sum(candidates))

        if nremoved == 0:
            # Flag any reserve stars that need it.
            stars = [s.flag_if(b and r and not f) for s, b, r, f in zip(stars, bad, is_reserve, is_flagged)]
            logger.debug("No outliers found")
            return stars, 0

        logger.verbose("Found %d stars with chisq/dof outside [%f, %f]", nremoved, lower, upper)

        # Update max_remove if necessary
        max_remove = self.max_remove
        if max_remove is not None and 0 < max_remove < 1:
            max_remove = int(math.ceil(max_remove * nstars))

        if max_remove is not None and nremoved > max_remove:
            # Only remove the worst max_remove stars (among the stars being fit).
            # Reserve stars are flagged according to the same raised threshold.
            nremoved = max_remove
            cand_excess = np.where(candidates, excess, -np.inf)
            new_thresh = np.sort(cand_excess)[-nremoved]
            bad = ~(excess < new_thresh)

        new_flags = bad & ~is_flagged
        stars = [s.flag_if(f) for s, f in zip(stars, new_flags)]

        logger.debug("chisq/dof = %s", rchisq[new_flags])
        logger.debug("flux = %s", [s.flux for s, f in zip(stars, new_flags) if f])

        return stars, nremoved


class SizeMagOutliers(Outliers):
    """An Outliers handler that rejects stars whose size is an outlier with respect to the PSF
    model at the same magnitude.

    For each star the statistic is the size ratio

        R = T_star / T_psf,     T = 2 sigma_hsm^2,

    where sigma_hsm is the HSM adaptive-moment size of the star image (T_star, measured once and
    cached) and of the current PSF model drawn at the star's position, flux and centroid (T_psf).
    The magnitude is m = -2.5 log10(flux).

    The stars being fit (not flagged, not reserve) are sorted by magnitude and split into
    equal-count bins of at least ``min_per_bin`` stars.  In each bin, the median of R and the
    MAD scaled to a Gaussian sigma (1.4826 MAD) are computed and placed at the median magnitude
    of the bin; they are linearly interpolated (and kept constant beyond the first and last
    bins) to each star's magnitude.  Stars with

        |R - median(m)| > nsigma * sigma(m)

    are flagged (only R above the envelope if ``upper_only`` is True).  This is the
    size-magnitude envelope of Rubin technical note RTN-126, computed per fit.  It catches stars
    that are larger than the PSF (unresolved galaxies, binaries, blends), which the chisq of the
    fit barely distinguishes from single stars.

    The handler needs the current PSF model, so `PSF.remove_outliers` passes it as ``psf``.
    It flags reserve stars against the same envelope, like `MADOutliers`.

    :param nsigma:      The number of (MAD-scaled) sigmas defining the envelope. [default: 3]
    :param min_per_bin: The minimum number of stars per magnitude bin. [default: 30]
    :param max_remove:  The maximum number of outliers to remove on each iteration.  If this
                        is a float < 1.0, then this is interpreted as a maximum fraction of
                        stars to remove. [default: None]
    :param upper_only:  Whether to only reject stars that are larger than the PSF. [default: False]
    :param logger:      A logger object for logging debug info. [default: None]
    """
    _type_name = 'SizeMag'
    needs_psf = True

    # The ratio between the standard deviation and the MAD of a Gaussian distribution.
    _mad_to_sigma = 1.4826

    def __init__(self, nsigma=3., min_per_bin=30, max_remove=None, upper_only=False, logger=None):
        if nsigma <= 0:
            raise ValueError("nsigma must be > 0")
        if min_per_bin < 3:
            raise ValueError("min_per_bin must be >= 3")
        self.nsigma = float(nsigma)
        self.min_per_bin = int(min_per_bin)
        self.max_remove = max_remove
        self.upper_only = bool(upper_only)

        self.kwargs = {
            'nsigma' : self.nsigma,
            'min_per_bin' : self.min_per_bin,
            'max_remove' : max_remove,
            'upper_only' : self.upper_only,
        }

    @staticmethod
    def _hsm_T(sigma):
        return 2. * sigma**2

    @classmethod
    def _star_T(cls, star):
        # The data image does not change during the fit, but the Star objects are recreated
        # at each iteration, so cache T_star on the (shared) StarData.
        data = star.data
        T = getattr(data, '_sizemag_T', None)
        if T is None:
            flux, cenu, cenv, sigma, g1, g2, flag = star.hsm
            T = cls._hsm_T(sigma) if flag == 0 else np.nan
            data._sizemag_T = T
        return T

    @classmethod
    def _psf_T(cls, star, psf):
        try:
            model = psf.drawStar(star)
            flux, cenu, cenv, sigma, g1, g2, flag = model.run_hsm()
        except Exception:
            return np.nan
        return cls._hsm_T(sigma) if flag == 0 else np.nan

    def envelope(self, mag, ratio, use):
        """Return the median and sigma of the ratio interpolated at each magnitude.

        :param mag:     The magnitude of each star.
        :param ratio:   The size ratio R of each star.
        :param use:     Which stars define the envelope.

        :returns: med, sig      Arrays with the same length as mag.
        """
        ok = use & np.isfinite(mag) & np.isfinite(ratio)
        m = mag[ok]
        r = ratio[ok]
        order = np.argsort(m)
        m = m[order]
        r = r[order]
        nbins = max(1, len(m) // self.min_per_bin)
        mbin = []
        medbin = []
        sigbin = []
        for idx in np.array_split(np.arange(len(m)), nbins):
            med = np.median(r[idx])
            mbin.append(np.median(m[idx]))
            medbin.append(med)
            sigbin.append(self._mad_to_sigma * np.median(np.abs(r[idx] - med)))
        med = np.interp(mag, mbin, medbin)
        sig = np.interp(mag, mbin, sigbin)
        return med, sig

    def removeOutliers(self, stars, logger=None, psf=None):
        """Remove outliers from a list of stars based on their size relative to the PSF.

        :param stars:       A list of Star instances
        :param logger:      A logger object for logging debug info. [default: None]
        :param psf:         The current PSF model, used to draw the model of each star.

        :returns: stars, nremoved   A new list of stars with outliers flagged, and how many outliers
                                    were flagged.
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)
        if psf is None:
            raise TypeError("SizeMagOutliers needs the current psf model")

        is_flagged = np.array([s.is_flagged for s in stars], dtype=bool)
        is_reserve = np.array([s.is_reserve for s in stars], dtype=bool)
        use = ~is_flagged & ~is_reserve
        nstars = int(np.sum(use))
        logger.verbose("Checking %d stars for size-magnitude outliers", nstars)
        if nstars < self.min_per_bin:
            logger.verbose("Fewer than min_per_bin=%d stars. Skipping SizeMag outliers.",
                           self.min_per_bin)
            return stars, 0

        T_star = np.array([self._star_T(s) for s in stars], dtype=float)
        T_psf = np.array([self._psf_T(s, psf) if not f else np.nan
                          for s, f in zip(stars, is_flagged)], dtype=float)
        flux = np.array([s.flux for s in stars], dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = T_star / T_psf
            mag = np.where(flux > 0, -2.5 * np.log10(flux), np.nan)

        med, sig = self.envelope(mag, ratio, use)
        with np.errstate(invalid='ignore'):
            nsig = (ratio - med) / sig
        # Stars whose size or magnitude cannot be measured are left alone (nan is not bad).
        if self.upper_only:
            excess = nsig - self.nsigma
        else:
            excess = np.abs(nsig) - self.nsigma
        bad = excess > 0
        candidates = use & bad
        nremoved = int(np.sum(candidates))

        if nremoved == 0:
            stars = [s.flag_if(b and r and not f)
                     for s, b, r, f in zip(stars, bad, is_reserve, is_flagged)]
            logger.debug("No size-magnitude outliers found")
            return stars, 0

        logger.verbose("Found %d stars outside the %.1f sigma size-magnitude envelope",
                       nremoved, self.nsigma)

        max_remove = self.max_remove
        if max_remove is not None and 0 < max_remove < 1:
            max_remove = int(math.ceil(max_remove * nstars))

        if max_remove is not None and nremoved > max_remove:
            nremoved = max_remove
            cand_excess = np.where(candidates, excess, -np.inf)
            new_thresh = np.sort(cand_excess)[-nremoved]
            bad = excess >= new_thresh

        new_flags = bad & ~is_flagged
        stars = [s.flag_if(f) for s, f in zip(stars, new_flags)]

        logger.debug("T_star/T_psf = %s", ratio[new_flags])
        logger.debug("mag = %s", mag[new_flags])

        return stars, nremoved


class ChisqOutliers(Outliers):
    """An Outliers handler using the chisq of the residual of the interpolated star with the
    original.

    The user can specify the threshold in one of four ways:

        1. The user can specify thresh directly.
        2. The user can specify ndof to give a multiple of the number of degrees of freedom of
           the model, thresh = ndof * dof.
        3. The user can specify prob to reject according to the probability that the chisq
           distribution for the model's number of degrees of freedom would exceed chisq.
        4. The user can specify nsigma, in which case thresh is calculated according to the
           chisq distribution to give the equivalent rejection probability that corresponds
           to that many sigma.

    Exactly one of thresh, ndof, nsigma, prob must be provided.

    .. note::

        Reserve stars do not count toward max_remove when flagging outliers.  Any reserve star
        that is flagged as an outlier still shows up in the output file, but has flag_psf=1.
        You can decide whether or not you want to include it in any diagnostic tests you perform
        using the reserve stars.

    :param thresh:          The threshold in chisq above which an object is declared an outlier.
    :param ndof:            The threshold as a multiple of the model's dof.
    :param prob:            The probability limit that a chisq distribution with the model's dof
                            would exceed the given value.
    :param nsigma:          The number of sigma equivalent for the probability that a chisq
                            distribution would exceed the given value.
    :param max_remove:      The maximum number of outliers to remove on each iteration.  If this
                            is a float < 1.0, then this is interpreted as a maximum fraction of
                            stars to remove.  e.g. 0.01 will remove at most 1% of the stars.
                            [default: None]
    :param logger:          A logger object for logging debug info. [default: None]
    """
    _type_name = 'Chisq'

    def __init__(self, thresh=None, ndof=None, prob=None, nsigma=None, max_remove=None,
                 include_reserve=None, logger=None):
        from .config import LoggerWrapper

        if all( (thresh is None, ndof is None, prob is None, nsigma is None) ):
            raise TypeError("One of thresh, ndof, prob, or nsigma is required.")
        if thresh is not None and any( (ndof is not None, prob is not None, nsigma is not None) ):
            raise TypeError("Only one of thresh, ndof, prob, or nsigma may be given.")
        if ndof is not None and any( (prob is not None, nsigma is not None) ):
            raise TypeError("Only one of thresh, ndof, prob, or nsigma may be given.")
        if prob is not None and nsigma is not None:
            raise TypeError("Only one of thresh, ndof, prob, or nsigma may be given.")
        if include_reserve is not None:
            logger = LoggerWrapper(logger)
            logger.error("WARNING: include_reserve is no longer used.")

        # The only one of these we can convert now is nsigma, which we can convert into prob.
        # Going from either prob or ndof to thresh requires knowledge of dof.
        if nsigma is not None:
            prob = math.erfc(nsigma / 2**0.5)

        self.thresh = thresh
        self.ndof = ndof
        self.prob = prob
        self.max_remove = max_remove

        self.kwargs = {
            'thresh' : thresh,
            'ndof' : ndof,
            'prob' : prob,
            'max_remove' : max_remove,
        }

    def _get_thresh(self, dof):
        if self.thresh is not None:
            return self.thresh
        elif self.ndof is not None:
            return self.ndof * dof
        else:
            return chi2.isf(self.prob, dof)

    def removeOutliers(self, stars, logger=None):
        """Remove outliers from a list of stars based on their chisq values.

        :param stars:       A list of Star instances
        :param logger:      A logger object for logging debug info. [default: None]

        :returns: stars, nremoved   A new list of stars with outliers flagged, and how many outliers
                                    were flagged.
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)

        # First figure out the threshold we actually want to use given max_remove.

        # These are the only stars we want to use to figure out the threshold
        # But note that we apply the threshold to everything eventually.
        use_stars = [star for star in stars if not star.is_flagged and not star.is_reserve]
        nstars = len(use_stars)
        logger.verbose("Checking %d stars for outliers", nstars)

        chisq = np.array([s.fit.chisq for s in use_stars])
        dof = np.array([s.fit.dof for s in use_stars])

        # Scale up threshold by global chisq/dof.
        factor = np.sum(chisq) / np.sum(dof)
        if factor < 1: factor = 1

        thresh = np.array([self._get_thresh(d) for d in dof]) * factor

        if np.all(dof == dof[0]):
            logger.verbose("dof = %f, thresh = %f * %f = %f",
                         dof[0], self._get_thresh(dof[0]), factor, thresh[0])
        else:
            min_dof = np.min(dof)
            max_dof = np.max(dof)
            min_thresh = self._get_thresh(min_dof)
            max_thresh = self._get_thresh(max_dof)
            logger.verbose("Minimum dof = %d with thresh = %f * %f = %f",
                           min_dof, min_thresh, factor, min_thresh*factor)
            logger.verbose("Maximum dof = %d with thresh = %f * %f = %f",
                           max_dof, max_thresh, factor, max_thresh*factor)

        nremoved = np.sum(~(chisq <= thresh))  # Write it as not chisq <= thresh in case of nans.

        if nremoved == 0:
            # Flag any reserve stars that need it.
            stars = [s.flag_if(s.is_reserve
                               and not s.is_flagged
                               and not(s.fit.chisq <= self._get_thresh(s.fit.dof) * factor)
                              )
                     for s in stars]
            return stars, 0

        logger.verbose("Found %d stars with chisq > thresh", nremoved)

        # Update max_remove if necessary
        max_remove = self.max_remove
        if max_remove is not None and 0 < max_remove < 1:
            max_remove = int(math.ceil(max_remove * len(use_stars)))

        # Remake the chisq, etc. with all the stars now.
        all_chisq = np.array([0.0 if s.is_flagged else s.fit.chisq for s in stars])
        all_dof = np.array([s.fit.dof for s in stars])
        all_thresh = np.array([
            np.inf if s.is_flagged else self._get_thresh(s.fit.dof)
            for s in stars ]) * factor
        good = all_chisq <= all_thresh

        if max_remove is None or nremoved <= max_remove:
            stars = [s.flag_if(not g) for s,g in zip(stars, good)]
        else:
            # Since the thresholds are not necessarily all equal, this might be tricky to
            # figure out which ones should be removed.
            # e.g. if max_remove == 1 and we have items with
            #    chisq = 20, thresh = 15
            #    chisq = 40, thresh = 32
            # which one should we remove?
            # The first has larger chisq/thresh, and the second has larger chisq - thresh.
            # I semi-arbitrarily remove based on the difference.
            nremoved  = max_remove
            diff = chisq - thresh
            new_thresh_index = np.argpartition(diff, -nremoved)[-nremoved]
            new_thresh = diff[new_thresh_index]
            all_diff = all_chisq - all_thresh
            good = all_diff < new_thresh
            stars = [s.flag_if(not g) for s,g in zip(stars, good)]

        logger.debug("chisq = %s",all_chisq[~good])
        logger.debug("thresh = %s",all_thresh[~good])
        logger.debug("flux = %s",[s.flux for s,g in zip(stars,good) if not g])

        return stars, nremoved


class CentroidOutliers(Outliers):
    """An Outliers handler that rejects stars with large fitted centroid offsets.

    Stars with ``sqrt(cen_u^2 + cen_v^2) > max_offset`` are flagged as outliers.
    The centroid units are the same as ``star.fit.center`` (typically arcsec).

    Reserve stars can also be flagged, but they do not contribute to ``nremoved``,
    matching the behavior of :class:`ChisqOutliers`.

    :param max_offset:      Required centroid offset threshold.
    :param logger:          A logger object for logging debug info. [default: None]
    """
    _type_name = 'Centroid'

    def __init__(self, max_offset, logger=None):
        from .config import LoggerWrapper

        if max_offset <= 0:
            raise ValueError("max_offset must be > 0")

        self.max_offset = float(max_offset)
        self.kwargs = {
            'max_offset': self.max_offset,
        }

    def removeOutliers(self, stars, logger=None):
        """Remove outliers from a list of stars based on fit-center offset magnitude.

        :param stars:       A list of Star instances.
        :param logger:      A logger object for logging debug info. [default: None]

        :returns: stars, nremoved
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)

        all_offsets = np.array([np.hypot(*s.fit.center) for s in stars])
        is_flagged = np.array([s.is_flagged for s in stars], dtype=bool)
        is_reserve = np.array([s.is_reserve for s in stars], dtype=bool)
        use = ~is_flagged & ~is_reserve
        bad = all_offsets > self.max_offset
        logger.verbose("Checking %d stars for centroid outliers", int(np.sum(use)))

        nremoved = int(np.sum(use & bad))

        if nremoved == 0:
            # Flag any reserve stars that exceed max_offset.
            new_reserve_outliers = (~is_flagged) & is_reserve & bad
            stars = [s.flag_if(flag) for s, flag in zip(stars, new_reserve_outliers)]
            logger.verbose("No centroid outliers found")
            logger.debug("Flagged %d reserve stars with bad centroids",
                         int(np.sum(new_reserve_outliers)))
            return stars, 0
        else:
            # Flag only non-reserve stars that exceed max_offset.
            new_outliers = (~is_flagged) & (~is_reserve) & bad
            stars = [s.flag_if(flag) for s, flag in zip(stars, new_outliers)]
            logger.verbose("Found %d centroid outliers with |center| > %s",
                           nremoved, self.max_offset)
            logger.debug("centroid offsets = %s", all_offsets[new_outliers])
            logger.debug("flux = %s", [s.flux for s, flag in zip(stars, new_outliers) if flag])

        return stars, nremoved
