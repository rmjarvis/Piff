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
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.

"""
.. module:: star_stats

"""

import numpy as np
import galsim

from .stats import Stats
from .star import Star

class StarStats(Stats):
    """This Stats class can take stars and make a set of plots of them as
    well as their models and residuals.

    By default this will draw 11 random stars, make psf stars, and plot the
    residual of the two. It also draws the average of all the stars, along with
    the model and residual.

    The default selection includes reserve stars, but not flagged stars. There are options
    to change either or both of these as well as to limit the selection to only reserve stars.

    Each star/model/residual triplet shares a color scale. The default is to use
    an asinh stretch. Users can specify symlog or linear instead if they prefer.
    The min/max of the color scale can also be adjusted with min_fraction/max_fraction, which
    set the min/max of the color scale as a fraction of the full dynamic range. The default
    is equivalent to 0 and 1 respectively.

    After a call to :func:`compute`, the following attributes are accessible:

        :stars:         List of stars used for plotting
        :models:        List of models of stars used for plotting
        :indices:       Indices of input stars that the plotting stars correspond to

    :param nplot:           Number of stars we wish to plot. If 0 or nplot > nstars in PSF,
                            then we plot all stars. Otherwise, we draw nplot stars at random
                            (without replacement). [default: 11]
    :param adjust_stars:    Boolean. If true, when computing, will also fit for best
                            starfit center and flux to match observed star. [default: False]
    :param include_reserve: Whether to inlude reserve stars. [default: True]
    :param only_reserve:    Whether to skip plotting non-reserve stars. [default: False]
    :param include_flagged: Whether to include plotting flagged stars. [default: False]
    :param include_ave:     Whether to inlude the average image. [default: True]
    :param stretch:         Color stretch: 'linear', 'asinh', or 'symlog'. [default: 'asinh']
    :param min_fraction:    Lower display limit as a fraction of the full pixel-value range.
                            This is a fraction of the intensity range, not a pixel percentile.
                            [default: 0]
    :param max_fraction:    Upper display limit, defined like min_fraction. [default: 1]
    :param file_name:       Name of the file to output to. [default: None]
    :param logger:          A logger object for logging debug info. [default: None]
    """
    _type_name = 'StarImages'

    @classmethod
    def parseKwargs(cls, config, base, logger=None):
        req = { 'file_name': str }
        opt = {
            'nplot': int,
            'adjust_stars': bool,
            'include_reserve': bool,
            'only_reserve': bool,
            'include_flagged': bool,
            'include_ave': bool,
            'stretch': str,
            'min_fraction': float,
            'max_fraction': float,
        }
        kwargs = galsim.config.GetAllParams(config, base, req=req, opt=opt)[0]
        kwargs['logger'] = logger
        return kwargs

    def __init__(self, nplot=11, adjust_stars=False,
                 include_reserve=True, only_reserve=False, include_flagged=False,
                 include_ave=True, file_name=None, logger=None,
                 stretch='asinh', min_fraction=0., max_fraction=1.):
        if stretch not in ('linear', 'asinh', 'symlog'):
            raise ValueError("stretch must be 'linear', 'asinh', or 'symlog'")
        if (not np.isfinite(min_fraction) or not np.isfinite(max_fraction) or
                min_fraction >= max_fraction):
            raise ValueError('min_fraction and max_fraction must be finite, with '
                             'min_fraction < max_fraction')
        self.nplot = nplot
        self.file_name = file_name
        self.adjust_stars = adjust_stars
        self.include_reserve = include_reserve
        self.only_reserve = only_reserve
        self.include_flagged = include_flagged
        self.include_ave = include_ave
        self.stretch = stretch
        self.min_fraction = min_fraction
        self.max_fraction = max_fraction

    def compute(self, psf, stars, logger=None):
        """
        :param psf:         A PSF Object
        :param stars:       A list of Star instances.
        :param logger:      A logger object for logging debug info. [default: None]
        """
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)
        # Determine which stars to plot
        possible_indices = []
        if self.include_reserve:
            possible_indices += [i for i,s in enumerate(stars)
                                 if s.is_reserve and (self.include_flagged or not s.is_flagged)]
        if not self.only_reserve:
            possible_indices += [i for i,s in enumerate(stars)
                                 if not s.is_reserve and (self.include_flagged or not s.is_flagged)]
        possible_indices = sorted(possible_indices)

        if self.nplot == 0 or self.nplot >= len(possible_indices):
            # select all viable stars
            self.indices = possible_indices
        else:
            self.indices = np.random.choice(possible_indices, self.nplot, replace=False)

        # If we need to compute the average image, then we need to reflux and  drawStar for all
        # possible_indices.  Otherwise, only do those steps for the stars we will plot.
        if self.include_ave:
            calculate_indices = possible_indices
        else:
            calculate_indices = self.indices

        logger.verbose("Making {0} model stars".format(len(calculate_indices)))
        calculated_stars = []
        calculated_noise = []
        for i, star in enumerate(stars):
            if i in calculate_indices:
                calculated_stars.append(star)
                weight = star.weight.array
                good_weight = weight[weight > 0]
                # For asinh and symlog, the linear part of the color bar is +/- noise.
                if len(good_weight):
                    noise = np.sqrt(np.median(1. / good_weight))
                else:
                    noise = 0.  # No measured noise for a fully masked stamp.
                calculated_noise.append(noise)
            else:
                calculated_stars.append(None)
                calculated_noise.append(None)

        calculated_models = [None] * len(stars)
        if self.adjust_stars:
            # Be careful about caches here. If big caches are used, we want to make sure
            # to finish one chip before moving on to the next. This recapitulates the pattern
            # in SingleChip.drawStarList, but adds in the reflux step.
            groups = {}
            for i, star in enumerate(calculated_stars):
                if star is not None:
                    groups.setdefault(star['chipnum'], []).append(i)
            for indices in groups.values():
                for i in indices:
                    # Do 2 passes, since we sometimes start far from the right values.
                    star = psf.reflux(calculated_stars[i], logger=logger)
                    calculated_stars[i] = psf.reflux(star, logger=logger)
                models = psf.drawStarList([calculated_stars[i] for i in indices])
                for i, model in zip(indices, models):
                    calculated_models[i] = model
        else:
            # Otherwise, drawStarList handles clearing the cache if necessary.
            indices = [i for i, star in enumerate(calculated_stars) if star is not None]
            models = psf.drawStarList([calculated_stars[i] for i in indices])
            for i, model in zip(indices, models):
                calculated_models[i] = model

        # if including the average image, put that first.
        logger.verbose("Making average star and model")
        if self.include_ave:
            ave_star_image = np.mean([s.image.array for s in calculated_stars if s is not None],
                                     axis=0)
            ave_model_image = np.mean([s.image.array for s in calculated_models if s is not None],
                                      axis=0)
            ave_star_image = galsim.Image(ave_star_image)
            ave_model_image = galsim.Image(ave_model_image)
            ave_star = Star(stars[0].data.withNew(image=ave_star_image), None)
            ave_model = Star(stars[0].data.withNew(image=ave_model_image), None)
            self.stars = [ave_star]
            self.models = [ave_model]
            self.stars.extend([calculated_stars[i] for i in self.indices])
            self.models.extend([calculated_models[i] for i in self.indices])
            noise = np.array([n for n in calculated_noise if n is not None])
            self._noise = [np.sqrt(np.sum(noise**2)) / len(noise)]
            self._noise.extend([calculated_noise[i] for i in self.indices])
            self.indices = [-1] + list(self.indices)
        else:
            self.stars = [calculated_stars[i] for i in self.indices]
            self.models = [calculated_models[i] for i in self.indices]
            self._noise = [calculated_noise[i] for i in self.indices]


    def plot(self, logger=None, **kwargs):
        r"""Make the plots.

        :param logger:      A logger object for logging debug info. [default: None]
        :params \*\*kwargs: Any additional kwargs go into matplotlib imshow(). Explicitly
                            setting norm or vmin/vmax overrides the automatic scaling from
                            stretch and the fractional display limits.

        :returns: fig, ax
        """
        from matplotlib.figure import Figure
        from matplotlib.colors import Normalize, AsinhNorm, SymLogNorm
        from matplotlib.ticker import AsinhLocator
        from .config import LoggerWrapper

        if not hasattr(self, 'indices'):
            raise RuntimeError("Must call compute before calling plot or write")

        logger = LoggerWrapper(logger)

        # 6 x nplot/2 images, with each image (3.5 x 3)
        nplot = len(self.indices)
        nrows = (nplot+1)//2
        fig = Figure(figsize = (21,3*nrows))
        axs = fig.subplots(ncols=6, nrows=nrows, squeeze=False)

        logger.verbose("Creating %d Star plots", self.nplot)

        for i in range(nplot):
            star = self.stars[i]
            model = self.models[i]

            ii = i // 2
            jj = (i % 2) * 3

            if self.include_ave and i == 0:
                axs[ii][jj+0].set_title('Average Star')
                axs[ii][jj+1].set_title('Average PSF')
            else:
                # get index, u, v coordinates to put in title
                index = self.indices[i]
                u = star.data.properties['u']
                v = star.data.properties['v']
                x = star.data.properties['x']
                y = star.data.properties['y']
                chipnum = star.data.properties['chipnum']

                title = f'Star {index}'
                if star.is_reserve:
                    title = 'Reserve ' + title
                if star.is_flagged:
                    title = 'Flagged ' + title
                title += f'\n({chipnum}, {x:.0f}, {y:.0f})'
                axs[ii][jj+0].set_title(title)
                axs[ii][jj+1].set_title(f'PSF at (u,v) = \n ({u:+.02e}, {v:+.02e})')
            axs[ii][jj+2].set_title('Star - PSF')

            star_image = star.image
            model_image = model.image
            residual = star_image.array - model_image.array
            image_kwargs = kwargs.copy()
            if 'norm' not in image_kwargs:
                minimum = float(np.min([star_image.array, model_image.array, residual]))
                maximum = float(np.max([star_image.array, model_image.array, residual]))
                vmin = image_kwargs.pop(
                    'vmin', (1 - self.min_fraction) * minimum + self.min_fraction * maximum)
                vmax = image_kwargs.pop(
                    'vmax', (1 - self.max_fraction) * minimum + self.max_fraction * maximum)
                if self.stretch == 'linear':
                    norm = Normalize(vmin=vmin, vmax=vmax)
                else:
                    # Fully masked stamps have no noise estimate; use a unit transition width.
                    linear_width = self._noise[i] if self._noise[i] > 0 else 1.
                    if self.stretch == 'asinh':
                        norm = AsinhNorm(linear_width=linear_width, vmin=vmin, vmax=vmax)
                    else:
                        norm = SymLogNorm(linthresh=linear_width, vmin=vmin, vmax=vmax)
                image_kwargs['norm'] = norm

            for j, array in enumerate([star_image.array, model_image.array, residual]):
                im = axs[ii][jj+j].imshow(array, **image_kwargs)
                if j > 0:
                    colorbar = fig.colorbar(im, ax=axs[ii][jj+j])
                    if isinstance(im.norm, AsinhNorm):
                        colorbar.locator = AsinhLocator(im.norm.linear_width, numticks=5)
                        colorbar.update_ticks()

        return fig, axs

class StarStatsDepr(StarStats):
    _type_name = 'Star'

    def __init__(self, *args, logger=None, **kwargs):
        from .config import LoggerWrapper
        logger = LoggerWrapper(logger)
        logger.error("WARNING: The name Star is deprecated. Use StarImages instead.")
        super().__init__(*args, logger=logger, **kwargs)
