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
    psf_chip.fit(stars_chip, logger=logger, convert_funcs=convert_funcs, draw_method=draw_method)

    # Roman optical grids can retain gigabytes of FFT intermediates per chip.
    # Keep the fitted solution, but release these grids before fitting another chip
    # or returning the result through a multiprocessing pipe.
    psf_chip.clear_cache()
    return psf_chip

class SingleChipPSF(PSF):
    """A PSF class that uses a separate PSF solution for each chip

    Use type name "SingleChip" in a config field to use this psf type.

    The config dict can use parsed values that use ``image_num`` which runs from
    0 to n_chip-1 if any configuration parameters should change for different chips.

    :param nproc:       How many multiprocessing processes to use for running multiple
                        chips at once. [default: 1]
    :param config:      PSF configuration supplied by the config parser for per-chip
                        evaluation.
    :param base:        Full configuration used to resolve per-chip references. [default: None]
    """
    _type_name = 'SingleChip'

    def __init__(self, single_psf=None, nproc=1, config=None, base=None):
        if isinstance(single_psf, PSF):
            warnings.warn('Passing single_psf to SingleChipPSF is deprecated. '
                          'Use a PSF configuration with type SingleChip instead.',
                          DeprecationWarning, stacklevel=2)
        self.single_psf = single_psf
        self.nproc = nproc
        self.config = config
        self.base = base
        self.psf_by_chip = {}

        self.kwargs = {
            'single_psf': 0,
            'nproc' : nproc,
        }
        self.set_num(None)

    def set_context(self, wcs, pointing=None, bandpass=None):
        super().set_context(wcs, pointing, bandpass)
        for chipnum, chip_wcs in wcs.items():
            psf = self.psf_by_chip.get(chipnum)
            if psf is not None:
                psf.set_context({chipnum: chip_wcs}, self.pointing, self.bandpass)

    @classmethod
    def parseKwargs(cls, config, base, logger):
        """Parse the psf field of a configuration dict and return the kwargs to use for
        initializing an instance of the class.

        :param config:      The psf field of the configuration dict, config['psf']
        :param base:        The base configuration dict.
        :param logger:      A logger object for logging debug info. [default: None]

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

        # Preserve the chip configuration, including its type, for per-image evaluation.
        config['type'] = config.pop('single_type', 'Simple')
        return dict(nproc=nproc,
                    config=galsim.config.CleanConfig(config),
                    base=galsim.config.CleanConfig(base))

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

        # Build the PSF instance for each chip so any parameter values that vary by image_num
        # get correctly parsed.
        args = []
        chipnums = []
        for image_num, chipnum in enumerate(self.wcs):
            psf_chip = self.psf_by_chip.get(chipnum)
            if psf_chip is None:
                if self.config is not None:
                    base = galsim.config.CleanConfig(self.base)
                    base['image_num'] = image_num
                    base['index_key'] = 'image_num'
                    config = galsim.config.CleanConfig(self.config)
                    config['type'] = galsim.config.ParseValue(config, 'type', base, str)[0]
                    psf_chip = PSF.process(config, base, logger)
                elif isinstance(self.single_psf, PSF):
                    psf_chip = copy.deepcopy(self.single_psf)
                else:
                    # psf_chip is None.
                    # This can happen if a saved PSF model had failures for some of the
                    # individual chip fits, and then calls fit() again. The psf for these
                    # chips was set to None.
                    continue
            psf_chip.set_num(self._num)
            psf_chip.set_context({chipnum: self.wcs[chipnum]}, self.pointing, self.bandpass)
            stars_chip = [star for star in stars if star['chipnum'] == chipnum]
            args.append((chipnum, psf_chip, stars_chip, convert_funcs, draw_method))
            chipnums.append(chipnum)

        if not args:
            raise RuntimeError("No chip PSFs to fit")

        output = run_multi(single_chip_run, self.nproc, raise_except=False,
                           args=args, logger=logger)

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

    def drawStarList(self, stars, copy_image=True):
        """Draw stars one chip at a time and release rendering caches after each chip.

        Returns model stars in the input order, including when chip IDs are interleaved.
        """
        if copy_image is False:
            warnings.warn('The copy_image=False option has been removed from drawStarList',
                          DeprecationWarning)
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
