# Copyright (c) 2026 by Mike Jarvis and the other collaborators on GitHub at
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

"""Detection backends for constructing source catalogs from prepared images."""

import galsim
import numpy as np

from .config import LoggerWrapper

# This is the SEP default. But putting it here, make it easier to test.
DEFAULT_PIXSTACK = 300_000

class Detect:
    """Base class for source detection, configured through ``input.detect``.
    """
    valid_detect_types = {}

    def __init_subclass__(cls):
        if cls._type_name in Detect.valid_detect_types:
            raise ValueError('Detect type %s already registered' % cls._type_name)
        Detect.valid_detect_types[cls._type_name] = cls

    @classmethod
    def process(cls, config, image, weight, base=None, logger=None):
        """Build a configured detector and return its in-memory source catalog.

        :param config:  The configuration dict for the detect field.
        :param image:   The image to use for detection.
        :param weight:  The corresponding weight image.
        :param base:    The base configuration dict. [default: None]
        :param logger:  A logger object for logging debug info. [default: None]

        :returns:       The catalog of detected objects as a structured array.
        """
        detector_type = config['type']
        if detector_type not in cls.valid_detect_types:
            raise ValueError('Unknown detection type %s' % detector_type)
        detector_class = cls.valid_detect_types[detector_type]
        base = config if base is None else base
        kwargs = detector_class.parseKwargs(config, base)
        return detector_class(**kwargs).detect(image, weight, logger)

    @classmethod
    def parseKwargs(cls, config, base):
        """Parse detector constructor arguments, allowing normal GalSim value expressions.
        """
        return galsim.config.GetAllParams(config, base, opt=cls._opt_params)[0]

    def detect(self, image, weight, logger=None):
        """Run the detection algorithm.

        This method must be implemented by the subclass.

        :param image:   The image to use for detection.
        :param weight:  The corresponding weight image.
        :param logger:  A logger object for logging debug info. [default: None]

        :returns:       The catalog of detected objects as a structured array.
        """
        raise NotImplementedError('Derived classes must define the detect function')


class SEPDetect(Detect):
    """Use SEP to detect sources on the input image.

    This requires the optional ``sep`` Python package. Most configuration parameters are all
    passed along to ``sep.extract``. See that package's documentation for details about
    what these parameters do.

    For filter_type='conv', the threshold is relative to the input pixel noise.
    For filter_type='matched', it is relative to the noise of the matched-filter response.
    The default threshold is reasonable for the 'matched' mode. If you switch to 'conv',
    you should adjust the threshold appropriately.


    The ``fwhm_pixels`` parameter is not directly passed to SEP. This parameter sets the
    width of the Gaussian detection kernel, which we make and then pass the kernel to SEP.
    The value of ``fwhm_pixels`` should be roughly the expected size of the PSF in pixels.
    It doesn't have to be extremely accurate, but the closer this is to the actual PSF
    size, the better the detection algorithm will work.

    .. note::

        While SEP can handle background estimation and subtraction, in Piff this is a
        separate step. If you want to use SEP for sky subtraction you should set
        ``input.sky = 'sep'``. This class expects the sky to have already been subtracted.

    The output columns follow the names used by SEP. Positions use GalSim image coordinates.

    x, y:
        The centroid position of the detected object.
    xmin, xmax:
        The minimum and maximum x positions within the object's segmentation footprint.
    ymin, ymax:
        The minimum and maximum y positions within the object's segmentation footprint.
    xpeak, ypeak:
        The coordinates of the object's brightest pixel in the unfiltered image.
    xcpeak, ycpeak:
        The coordinates of the object's brightest pixel after convolution with the detection
        kernel.
    flux:
        The sum of the unfiltered pixel values within the object's segmentation footprint.
    npix:
        The number of pixels in the object's segmentation footprint.
    flag:
        A flag indicating whether the object might be unreliable.

    :param threshold:        Detection threshold in sigma. [default: 4]
    :param min_area:         Minimum number of connected pixels. [default: 4]
    :param fwhm_pixels:      FWHM in pixels of a circular Gaussian detection kernel. [default: 2]
    :param deblend_nthresh:  Number of deblending thresholds. [default: 32]
    :param deblend_cont:     Minimum deblending contrast. [default: 0.005]
    :param filter_type:      SEP filtering mode, 'conv' or 'matched'. [default: 'matched']
    """
    _type_name = 'sep'
    _opt_params = {'threshold': float, 'min_area': int, 'fwhm_pixels': float,
                   'deblend_nthresh': int, 'deblend_cont': float, 'filter_type': str}

    def __init__(self, threshold=4, min_area=4, fwhm_pixels=2,
                 deblend_nthresh=32, deblend_cont=0.005,
                 filter_type='matched'):
        # Note: sep doesn't check these, and bad things happen if either threshold or min_area
        # is either 0 or negative.
        if threshold <= 0:
            raise ValueError('threshold must be positive')
        if min_area <= 0:
            raise ValueError('min_area must be positive')
        if fwhm_pixels <= 0:
            raise ValueError('fwhm_pixels must be positive')

        self.threshold = threshold
        self.min_area = min_area
        self.fwhm_pixels = fwhm_pixels
        self.deblend_nthresh = deblend_nthresh
        self.deblend_cont = deblend_cont
        self.filter_type = filter_type

    def detect(self, image, weight, logger=None):
        import sep

        logger = LoggerWrapper(logger)
        data = image.copy().array
        error = weight.copy()
        mask = error.array <= 0
        data[mask] = 0
        error._invertSelf()
        np.sqrt(error.array, out=error.array)
        error.array[mask] = 1

        # Keep the kernel fairly compact. 3x3 minimum, expanding when the fwhm really needs it.
        radius = max(1, int(0.75 * self.fwhm_pixels))
        offsets = np.arange(-radius, radius + 1)
        sigma = self.fwhm_pixels / np.sqrt(8 * np.log(2))
        gaussian = np.exp(-0.5 * (offsets / sigma)**2)
        kernel = np.outer(gaussian, gaussian)

        # SEP allocates space for all the pixels it might need to include at the start
        # and cannot grow the stack if it fills up. This doesn't happen very often, but it's
        # possible on very dense fields, so we watch for that error and increase the
        # stack by factors of 2 if/when it happens.
        # It's a process-global value, so we also reset it back to the original at the end.
        original_stack = sep.get_extract_pixstack()

        # SEP needs two spare slots if every image pixel is above threshold.
        max_stack = data.size + 2
        stack_size = min(DEFAULT_PIXSTACK, max_stack)
        try:
            while True:
                sep.set_extract_pixstack(stack_size)
                try:
                    objects = sep.extract(
                        data, self.threshold, err=error.array, mask=mask, minarea=self.min_area,
                        deblend_nthresh=self.deblend_nthresh, deblend_cont=self.deblend_cont,
                        filter_type=self.filter_type, filter_kernel=kernel)
                    break
                except Exception as e:
                    # SEP raises a generic Exception when it runs out of buffer space.
                    if (stack_size == max_stack or
                            not str(e).startswith("internal pixel buffer full:")):
                        raise
                    stack_size = min(2 * stack_size, max_stack)
        finally:
            sep.set_extract_pixstack(original_stack)

        # Adjust the raw x,y values to account for the image origin.
        for name in ['x', 'xmin', 'xmax', 'xpeak', 'xcpeak']:
            objects[name] += image.xmin
        for name in ['y', 'ymin', 'ymax', 'ypeak', 'ycpeak']:
            objects[name] += image.ymin
        logger.info('SEP detected %d sources', len(objects))
        return objects
