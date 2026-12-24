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
import copy
import galsim
import warnings

from .psf import PSF
from .util import make_dtype, adjust_value, run_multi

# Used by SingleChipPSF.fit
def single_chip_run(chipnum, psf_chip, stars_chip, convert_funcs, draw_method, logger):
    logger.info("Building solution for chip %s with %d stars", chipnum, len(stars_chip))
    try:
        psf_chip.fit(stars_chip, logger=logger, convert_funcs=convert_funcs,
                     draw_method=draw_method)
    finally:
        # Roman optical grids can retain gigabytes of FFT intermediates per chip.
        # Release these grids before fitting another chip or returning the result
        # through a multiprocessing pipe, including when a fit fails.
        psf_chip.clear_cache()
    return psf_chip

class SingleChipPSF(PSF):
    """A PSF class that uses a separate PSF solution for each chip

    Use type name "SingleChip" in a config field to use this psf type.

    The config dict can use parsed values that use ``image_num`` which runs from
    0 to n_chip-1 if any configuration parameters should change for different chips.

    :param psf_by_chip: A dictionary of PSF instances keyed by chipnum.
    :param nproc:       How many multiprocessing processes to use for running multiple
                        chips at once. [default: 1]
    """
    _type_name = 'SingleChip'

    def __init__(self, psf_by_chip=None, nproc=1, *, single_psf=None):
        # The old name was single_psf. Use that if the user provided it or got it from a read.
        # This makes sure older .piff files before the name change remain readable.
        if psf_by_chip is None:
            psf_by_chip = single_psf
            if psf_by_chip is None:
                raise TypeError("psf_by_chip is required for SingleChipPSF")
        self.single_psf = None
        if isinstance(psf_by_chip, dict):
            self.psf_by_chip = psf_by_chip.copy()
        else:
            # The other normal case is psf_by_chip=0, awaiting _finish_read.
            self.psf_by_chip = {}
            if psf_by_chip != 0:
                # But if not, then this is the old style where a single PSF was passed.
                # This construction pattern is now deprecated.
                warnings.warn('Passing a single PSF instance to SingleChipPSF is deprecated. '
                              'Pass a dictionary keyed by chipnum, e.g. {0: single_psf} '
                              'for chip 0.', DeprecationWarning, stacklevel=2)
                self.single_psf = psf_by_chip
        self.nproc = nproc

        self.kwargs = {
            'psf_by_chip': 0,  # This will be resolved by _finish_read
            'nproc' : nproc,
        }
        self.set_num(None)

    def set_context(self, wcs, pointing=None, bandpass=None):
        super().set_context(wcs, pointing, bandpass)
        if self.single_psf is not None:
            # Convert the deprecated single-PSF argument once the chip IDs are known.
            self.psf_by_chip = {chipnum: copy.deepcopy(self.single_psf) for chipnum in wcs}
            self.single_psf = None
        for chipnum, chip_wcs in wcs.items():
            psf = self.psf_by_chip.get(chipnum)
            if psf is not None:
                psf.set_context({chipnum: chip_wcs}, self.pointing, self.bandpass)

    @classmethod
    def parseKwargs(cls, config, base, logger, chipnums=None):
        """Parse the psf field of a configuration dict and return the kwargs to use for
        initializing an instance of the class.

        :param config:      The psf field of the configuration dict, config['psf']
        :param base:        The base configuration dict.
        :param logger:      A logger object for logging debug info.
        :param chipnums:    A list of chipnums to make PSFs for.

        :returns: a kwargs dict to pass to the initializer
        """
        config = config.copy()  # Don't alter the original dict.
        opt = {
            'nproc': int,
        }
        ignore = [key for key in config if key not in ('type', 'nproc')]
        kwargs = galsim.config.GetAllParams(config, base, opt=opt, ignore=ignore)[0]
        config.pop('_get')
        nproc = kwargs.get('nproc', 1)
        config.pop('nproc', None)

        # Build the PSF for each chip.
        # Normally, these are all identical, as the PSF config typically doesn't depend
        # on image_num. But it's allowed and may be important if there are parameters that
        # vary by chip, so just build each one independently.
        config['type'] = config.pop('single_type', 'Simple')
        psf_by_chip = {}
        if chipnums is None:
            warnings.warn("SingleChipPSF.parseKwargs now requires chipnums parameter. "
                          "Use `chipnums=[0]` if you only have a single chip.",
                          DeprecationWarning, stacklevel=2)
            # This will also give a deprecation warning about psf_by_chip being a single PSF,
            # but it will still work. set_context will convert it to the correct dict.
            psf_by_chip = PSF.process(config, base, logger)
        else:
            for image_num, chipnum in enumerate(chipnums):
                base['image_num'] = image_num
                base['index_key'] = 'image_num'
                psf_by_chip[chipnum] = PSF.process(config, base, logger)
        return dict(psf_by_chip=psf_by_chip, nproc=nproc)

    def fit(self, stars, wcs=None, pointing=None, logger=None, convert_funcs=None,
            draw_method=None):
        """Fit interpolated PSF model to star data using standard sequence of operations.

        :param stars:           A list of Star instances.
        :param wcs:             A dict of WCS solutions indexed by chipnum. [deprecated]
        :param pointing:        A galsim.CelestialCoord object giving the telescope pointing.
                                [deprecated]
        :param logger:          A logger object for logging debug info. [default: None]
        :param convert_funcs:   An optional list of function to apply to the profiles being fit
                                before drawing it onto the image.  This is used by composite PSFs
                                to isolate the effect of just this model component.  If provided,
                                it should be the same length as stars. [default: None]
        :param draw_method:     The method to use with the GalSim drawImage command. If not given,
                                use the default method for the PSF model being fit. [default: None]
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)
        if self.wcs is None:
            logger.error("WARNING: wcs should now be set with set_context before calling fit.")
            self.set_context(wcs, pointing)

        args = []
        chipnums = []
        for chipnum in self.wcs:
            psf_chip = self.psf_by_chip.get(chipnum)
            if psf_chip is None:
                # This can happen when a previous fit failed for this chip.
                continue
            psf_chip.set_num(self._num)
            stars_chip = [star for star in stars if star['chipnum'] == chipnum]
            args.append((chipnum, psf_chip, stars_chip))
            chipnums.append(chipnum)

        if not args:
            raise RuntimeError("No chip PSFs to fit")

        kwargs = dict(convert_funcs=convert_funcs, draw_method=draw_method)
        output = run_multi(single_chip_run, self.nproc, raise_except=False,
                           args=args, kwargs=kwargs, logger=logger)

        self.psf_by_chip = dict(zip(chipnums, output))

        # If any chips failed their solution, remove them.
        if any([self.psf_by_chip[c] is None for c in chipnums]):
            logger.warning("Solutions failed for chipnums: %s",
                           [c for c in chipnums if self.psf_by_chip[c] is None])
            logger.warning("Removing these chips from the output")
            chipnums = [c for c in chipnums if self.psf_by_chip[c] is not None]

        # update stars from psf outlier rejection
        self.stars = [ star for chipnum in chipnums for star in self.psf_by_chip[chipnum].stars ]

    @property
    def fit_center(self):
        return any(psf.fit_center for psf in self.psf_by_chip.values() if psf is not None)

    def reflux(self, star, logger=None):
        return self.psf_by_chip[star['chipnum']].reflux(star, logger=logger)

    def get_profile(self, x, y, chipnum=None, flux=1.0, logger=None, **kwargs):
        chipnum = self._check_chipnum(chipnum)
        return self.psf_by_chip[chipnum].get_profile(x, y, chipnum=chipnum, flux=flux,
                                                     logger=logger, **kwargs)

    def interpolateStar(self, star, inplace=False):
        """Update the star to have the current interpolated fit parameters according to the
        current PSF model.

        :param star:        Star instance to update.
        :param inplace:     Whether to update the parameters in place, in which case the
                            returned star is the same object as the input star. [default: False]

        :returns:           Star instance with its fit parameters updated.
        """
        if 'chipnum' not in star.data.properties:
            raise ValueError("SingleChip requires the star to have a chipnum property")
        chipnum = star['chipnum']
        return self.psf_by_chip[chipnum].interpolateStar(star, inplace=inplace)

    def clear_cache(self):
        for psf in self.psf_by_chip.values():
            if psf is not None:
                psf.clear_cache()

    def drawStarList(self, stars):
        """Draw stars one chip at a time and release rendering caches after each chip.

        Returns model stars in the input order, including when chip IDs are interleaved.
        """
        groups = {}
        for i, star in enumerate(stars):
            groups.setdefault(star['chipnum'], []).append((i, star))
        result = [None] * len(stars)
        for chipnum, group in groups.items():
            psf = self.psf_by_chip[chipnum]
            models = psf.drawStarList([star for _, star in group])
            for (i, _), model in zip(group, models):
                result[i] = model
            psf.clear_cache()
        return result

    def _drawStar(self, star):
        if 'chipnum' not in star.data.properties:
            raise ValueError("SingleChip requires the star to have a chipnum property")
        chipnum = star['chipnum']
        return self.psf_by_chip[chipnum]._drawStar(star)

    def _getRawProfile(self, star):
        return self.psf_by_chip[star['chipnum']]._getRawProfile(star)

    def _finish_write(self, writer, logger):
        """Finish the writing process with any class-specific steps.

        :param writer:      A writer object that encapsulates the serialization format.
        :param logger:      A logger object for logging debug info.
        """
        # Write the colnums to a table.
        chipnums = list(self.psf_by_chip.keys())
        chipnums = [c for c in chipnums if self.psf_by_chip[c] is not None]
        dt = make_dtype('chipnums', chipnums[0])
        chipnums = [ adjust_value(c,dt) for c in chipnums ]
        cols = [ chipnums ]
        dtypes = [ dt ]
        data = np.array(list(zip(*cols)), dtype=dtypes)
        writer.write_table('chipnums', data)

        # Append 1, 2, etc. to the name for the psf model of each chip.
        for chipnum in chipnums:
            self.psf_by_chip[chipnum]._write(writer, str(chipnum), logger)

    def _finish_read(self, reader, logger):
        """Finish the reading process with any class-specific steps.

        :param reader:      A reader object that encapsulates the serialization format.
        :param logger:      A logger object for logging debug info.
        """
        table = reader.read_table('chipnums')
        assert table is not None
        chipnums = table['chipnums']
        self.psf_by_chip = {}
        for chipnum in chipnums:
            self.psf_by_chip[chipnum] = PSF._read(reader, str(chipnum), logger)
