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
.. module:: aipsf
"""

import os
import numpy as np
import galsim

from .model import Model
from .star import Star

# torch is imported lazily by AIPSF.__init__, so that `import piff` works without
# torch installed (it is an optional dependency).  Once an AIPSF instance exists,
# the hot methods (_encode, getProfile) use this module-level reference directly.
torch = None


class AIPSF(Model):
    """A PSF model that uses a pre-trained convolutional autoencoder.

    The PSF at each star is described by the latent vector of the autoencoder:
    the encoder maps the flux-normalized star stamp to ``star.fit.params``, and
    the decoder maps a latent vector back to a PSF stamp (normalized to unit
    flux).  Spatial interpolation of the PSF is done in the latent space by the
    regular Piff interpolators.

    Notes:

    * This model requires PyTorch, which is an optional dependency of Piff.
    * The trained network is read from a checkpoint file written by
      :func:`piff.aimodels.save_checkpoint`, which stores the network weights
      together with the architecture hyperparameters (grid_size, latent_dim,
      hidden_channels).  The checkpoint file is *not* embedded in Piff output
      files; reading a serialized PSF requires the checkpoint file to be
      available at the same path.
    * The input stamps must be exactly (grid_size, grid_size) pixels, where
      grid_size comes from the checkpoint (an odd integer, 25 for the
      production networks).
    * The model is *pixel-native*: the network encodes and decodes raw pixel
      stamps, so the decoded stamp is always rendered in the pixel frame of the
      star (with a pixel scale of ``scale``), whatever the WCS of the star image
      is.  The WCS only matters for the interpolation coordinates (u, v), which
      may therefore be e.g. focal-plane coordinates in a multi-chip fit.
      Consequently, when drawing a PSF image with `PSF.draw` through a WCS that
      is not a simple pixel scale, provide an ``image`` with a
      ``galsim.PixelScale`` WCS, otherwise GalSim would resample the decoded
      stamp through that WCS.
    * The decoded stamp is drawn centered at the position of the star, with the
      Quintic interpolant.  This is the right operation for a *centered* network
      (``Conv2dAutoEncoder(centered=True)``, the flag is read from the
      checkpoint), whose decoder returns the PSF centered on the central pixel
      and whose training applies the same shift
      (:func:`piff.aimodels.shift_stamps`).  A network trained with
      ``centered=False`` returns each stamp as it was cut, so its latent vector
      also carries the sub-pixel position of the star: the model of a star drawn
      from its own latent vector is then displaced by that position, and latent
      vectors interpolated between stars give a broadened PSF.
    * The latent parameters can be interpolated by any interpolator that works
      on ``star.fit.params`` directly (e.g. Polynomial, KNearestNeighbors,
      GaussianProcess, Mean).  Basis-type interpolators (e.g. BasisPolynomial)
      are not supported, since this is only for PixelGrid.
    * Optionally (``latent_errors='jacobian'``, the default), the uncertainty
      of each latent parameter is estimated by propagating the pixel noise of
      the stamp (from its weight map) through the encoder to first order, and
      stored in ``star.fit.params_var``.  Interpolators that use the parameter
      uncertainties (e.g. GaussianProcess) can then weight the stars properly.

    Use type name "AIPSF" in a config field to use this model.

    :param scale:       The pixel scale of the PSF stamps in arcsec.
    :param model_file:  The path to the trained checkpoint file (.pth), written by
                        :func:`piff.aimodels.save_checkpoint`.
    :param device:      The torch device to run the network on ('cpu' or 'cuda').
                        [default: 'cpu']
    :param background_fit_mode:
                        Mode of the per-star amplitude/background diagnostic fit
                        stored by `fit` (see there): 'free' fits a and b as two
                        free parameters; 'normalized' ties the amplitude to the
                        background through the stamp sum (a = sum(data) - N*b).
                        Should match the fit_background_mode used at training.
                        [default: 'free']
    :param latent_errors:
                        How to estimate the uncertainties of the latent parameters:
                        'jacobian' propagates the pixel noise of the stamp through
                        the encoder to first order (the diagonal of J Sigma J^T,
                        with J the encoder Jacobian), or 'none' to not estimate
                        them (``star.fit.params_var`` stays None).
                        [default: 'jacobian']
    :param logger:      A logger object for logging debug info. [default: None]
    """
    _type_name = 'AIPSF'
    _method = 'no_pixel'
    # The star position is trusted from the input star; the model does not fit a center.
    _centered = False

    def __init__(self, scale, model_file=None, device='cpu', background_fit_mode='free',
                 latent_errors='jacobian', logger=None):
        self.scale = scale
        self.model_file = model_file
        self.device = device
        self.background_fit_mode = background_fit_mode
        self.latent_errors = latent_errors
        self.kwargs = {
            'model_file': model_file,
            'scale': scale,
            'device': device,
            'background_fit_mode': background_fit_mode,
            'latent_errors': latent_errors,
        }

        if model_file is None:
            raise ValueError("model_file is required for the AIPSF model")
        if not os.path.exists(model_file):
            raise FileNotFoundError("Model file not found: %s" % model_file)
        if background_fit_mode not in ('free', 'normalized'):
            raise ValueError("background_fit_mode must be 'free' or 'normalized'; "
                             "got %r" % (background_fit_mode,))
        if latent_errors not in ('jacobian', 'none'):
            raise ValueError("latent_errors must be 'jacobian' or 'none'; "
                             "got %r" % (latent_errors,))

        if logger:
            logger.debug("Loading AIPSF model from %s", model_file)

        # These imports are delayed until here, so torch stays an optional dependency.
        # The aimodels import raises an informative ImportError if torch is not
        # available.  Note: torch is deliberately not stored on self (modules cannot
        # be pickled, and the fitted PSF gets pickled by the LSST middleware).
        from .aimodels import load_autoencoder
        global torch
        if torch is None:
            import torch
        self.net = load_autoencoder(model_file, device=device, logger=logger)
        # Inference only: no gradients with respect to the network weights are ever
        # needed (the latent error propagation differentiates with respect to the
        # input stamp only).
        self.net.requires_grad_(False)

        self.grid_size = self.net.grid_size
        self.latent_dim = self.net.latent_dim
        # Whether the decoder returns the PSF centered on the central pixel (see the
        # class notes).  Not to be confused with _centered, which tells Piff that
        # this model does not fit the centroid of the stars.
        self.decoder_centered = self.net.centered
        self.set_num(None)

    def __setstate__(self, state):
        # The fitted PSF gets pickled by the LSST middleware, and unpickling
        # bypasses __init__, so bind the module-level torch reference here too.
        # (By this point torch is importable: unpickling self.net required it.)
        global torch
        if torch is None:
            import torch
        self.__dict__.update(state)
        # Objects pickled before the latent_errors option existed.
        self.__dict__.setdefault('latent_errors', 'none')
        # Objects pickled before the centered flag existed.
        self.__dict__.setdefault('decoder_centered', False)

    def _check_stamp(self, star):
        """Check that the star stamp is usable by the network and return it with its flux.

        :param star:    A Star instance with the raw data.

        :returns: (stamp_data, flux) where stamp_data is the raw stamp (numpy array) and
                  flux is its sum.
        """
        stamp_data = star.data.image.array

        if stamp_data.shape != (self.grid_size, self.grid_size):
            raise ValueError("Input star shape %s does not match "
                             "model expected shape (%d, %d)" %
                             (stamp_data.shape, self.grid_size, self.grid_size))

        if np.any(~np.isfinite(stamp_data)):
            raise ValueError("Input star contains non-finite values.")

        flux = np.sum(stamp_data)
        if flux <= 0:
            raise ValueError("Input star has non-positive total flux (%s)." % flux)
        return stamp_data, flux

    def _encode(self, star):
        """Run the encoder on the star's stamp.

        :param star:    A Star instance with the raw data.

        :returns: (params, flux) where params is the latent vector as a numpy array
                  and flux is the sum of the input stamp.
        """
        stamp_data, flux = self._check_stamp(star)
        normalized_stamp = stamp_data / flux

        # The network expects (Batch, Channel, Height, Width) -> (1, 1, grid_size, grid_size)
        input_tensor = torch.from_numpy(normalized_stamp).float()
        input_tensor = input_tensor.unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            z = self.net.encoder(input_tensor)

        # z is (1, latent_dim)
        params = z.cpu().numpy().flatten()
        return params, flux

    def _latent_variance(self, star):
        """Estimate the variance of the latent parameters from the pixel noise of the stamp.

        The encoder (including the flux normalization of the stamp) is linearized around
        the star's stamp: with J = d(latent)/d(pixel) the Jacobian of the encoder, and
        Sigma the (diagonal) pixel covariance given by the inverse of the weight map, the
        latent covariance is J Sigma J^T, of which only the diagonal is returned.  Pixels
        with zero weight (masked) do not contribute.

        :param star:    A Star instance with the raw data.

        :returns: the variance of each latent parameter (numpy array of length latent_dim).
        """
        stamp_data, _ = self._check_stamp(star)
        weight = star.data.weight.array
        variance = np.zeros_like(stamp_data, dtype=float)
        good = weight > 0
        variance[good] = 1. / weight[good]

        data_tensor = torch.from_numpy(np.asarray(stamp_data, dtype=np.float32)).to(self.device)

        def encode(data):
            normalized = data / data.sum()
            return self.net.encoder(normalized.unsqueeze(0).unsqueeze(0)).squeeze(0)

        # Shape (latent_dim, grid_size, grid_size)
        try:
            jac = torch.autograd.functional.jacobian(encode, data_tensor, vectorize=True)
        except RuntimeError:  # pragma: no cover
            # Some layers may not support the vectorized (vmap) backward; fall back to
            # one backward pass per latent component.
            jac = torch.autograd.functional.jacobian(encode, data_tensor, vectorize=False)
        jac = jac.detach().cpu().numpy().astype(float)
        params_var = np.einsum('ijk,jk->i', jac**2, variance)
        return params_var

    def _store_measured_latents(self, star, params):
        """Store the measured (encoder) latent vector in the star's properties.

        The interpolation step of the PSF fit overwrites ``star.fit.params``
        with the interpolated latent vector, so the measured encoding is kept
        as scalar properties 'aipsf_zmeas_0' .. 'aipsf_zmeas_{latent_dim-1}'
        for downstream diagnostics (e.g. comparing the measured vs interpolated
        latent space).  Scalar properties survive into the Piff output file.

        :param star:    A Star instance (its property dict is updated in place).
        :param params:  The measured latent vector (numpy array).
        """
        for i in range(self.latent_dim):
            star.data.properties['aipsf_zmeas_%d' % i] = float(params[i])

    def initialize(self, star, logger=None, default_init=None):
        """Initialize a star to work with the current model.

        The encoder is run on the star's stamp to get the initial latent vector,
        and the flux is initialized to the sum of the stamp.  If ``latent_errors``
        is 'jacobian', the latent uncertainties are estimated as well (see
        `_latent_variance`) and stored in ``star.fit.params_var``.

        The measured latent vector is also stored in ``star.data.properties``
        as 'aipsf_zmeas_{i}' (one scalar per component).  Since initialize runs
        on all stars (including reserve stars, which never go through `fit`),
        every star carries its measured encoding even after the interpolation
        step has replaced ``star.fit.params`` with interpolated values.

        :param star:            A Star instance with the raw data.
        :param logger:          A logger object for logging debug info. [default: None]
        :param default_init:    The default initialization method if the user doesn't specify
                                one.  (Ignored by this model.) [default: None]

        :returns:       Star instance with the appropriate initial fit values
        """
        params, flux = self._encode(star)
        self._store_measured_latents(star, params)
        if self.latent_errors == 'jacobian':
            params_var = self._latent_variance(star)
        else:
            params_var = None
        fit = star.fit.newParams(params, params_var=params_var, num=self._num, flux=flux)
        return Star(star.data, fit)

    def _draw_pixel_frame(self, prof, star):
        """Draw a profile onto a copy of the star image, in the pixel frame of the star.

        The decoded stamp is a pixel stamp, so it is rendered with a plain pixel scale
        rather than through the WCS of the star image (which would rotate/rescale it
        when the WCS is e.g. a focal-plane transform).  The returned image carries the
        original WCS of the star image again.

        :param prof:    The GalSim profile to draw (already shifted and scaled).
        :param star:    The Star whose image serves as the template.

        :returns: a new galsim.Image with the drawn model.
        """
        image = star.image.copy()
        image.wcs = galsim.PixelScale(self.scale)
        prof.drawImage(image, method=self._method, center=star.image_pos)
        image.wcs = star.image.wcs
        return image

    def fit(self, star, logger=None, convert_func=None, draw_method=None):
        """Fit the model to the star's data.

        For this model, "fitting" is running the (deterministic) encoder on the
        star's stamp, so the resulting latent vector is the same as from
        `initialize`.  The flux and center are left unchanged; they are updated
        by the reflux step of the PSF fitting.  The chisq and dof of the fit are
        computed so outlier rejection and convergence bookkeeping work as usual.
        The latent uncertainties estimated by `initialize` are kept (and
        estimated here if missing).

        In addition, the per-star amplitude and local background of the model,
        i.e. (a, b) in data ~ a * psf + b with psf the unit-flux decoded model,
        are solved analytically (weighted least squares, same math as
        :func:`piff.aimodels.fit_amplitude_background`) and stored in
        ``star.data.properties`` as 'aipsf_a' and 'aipsf_b', in image counts,
        for downstream diagnostics.  The fit follows ``background_fit_mode``:
        'free' (a and b both free) or 'normalized' (one parameter, with the
        amplitude tied to the background by the stamp sum,
        a = sum(data) - N*b).  They are recomputed at each fit iteration
        (the final values persist); reserve stars never go through fit, so they
        do not get these properties.

        The measured latent vector is also stored in ``star.data.properties``
        as 'aipsf_zmeas_{i}' (one scalar per component; same values as set by
        `initialize`, since the encoder is deterministic).  This preserves the
        measured encoding after the interpolation step of the PSF fit replaces
        ``star.fit.params`` with the interpolated latent vector.

        :param star:            A Star instance
        :param logger:          A logger object for logging debug info. [default: None]
        :param convert_func:    An optional function to apply to the profile being fit.
                                (Ignored by this model.) [default: None]
        :param draw_method:     The method to use with drawImage.  (This model requires
                                'no_pixel'.) [default: None]

        :returns:      New Star instance with updated fit information
        """
        assert draw_method in (None, 'no_pixel')

        params, _ = self._encode(star)
        self._store_measured_latents(star, params)

        # Compute the chisq of this model prediction, scaled by the current flux estimate.
        prof = self.getProfile(params).shift(star.fit.center) * star.fit.flux
        image = self._draw_pixel_frame(prof, star)
        model = image.array.ravel()

        data, weight, u, v = star.data.getDataVector()
        chisq = np.sum(weight * (data - model)**2)
        dof = np.count_nonzero(weight) - self.latent_dim

        # Solve per star for the amplitude and local background in
        # data ~ a * psf + b, with psf the unit-flux drawn model, by weighted
        # least squares (same math as piff.aimodels.fit_amplitude_background).
        # Stored as star properties (in image counts) for downstream
        # diagnostics.
        psf_unit = model / star.fit.flux
        if self.background_fit_mode == 'normalized':
            # One-parameter constrained fit: the stamp sums tie the amplitude
            # to the background, a = sum(data) - N*b (the raw-stamp
            # generalization of the training-time constraint a = 1 - N*b for
            # sum-normalized stamps).
            n_pix = data.size
            S = np.sum(data)
            q = 1. - n_pix * psf_unit
            b = (np.sum(weight * (data - S * psf_unit) * q)
                 / max(np.sum(weight * q * q), 1.e-30))
            a = S - n_pix * b
        else:
            S_w = np.sum(weight)
            S_p = np.sum(weight * psf_unit)
            S_pp = np.sum(weight * psf_unit**2)
            S_y = np.sum(weight * data)
            S_py = np.sum(weight * psf_unit * data)
            det = max(S_pp * S_w - S_p * S_p, 1.e-30)
            a = (S_w * S_py - S_p * S_y) / det
            b = (S_pp * S_y - S_p * S_py) / det
        star.data.properties['aipsf_a'] = float(a)
        star.data.properties['aipsf_b'] = float(b)

        if self.latent_errors == 'jacobian' and star.fit.get_params_var(self._num) is None:
            params_var = self._latent_variance(star)
        else:
            params_var = None  # newParams keeps the current value
        fit = star.fit.newParams(params, params_var=params_var, num=self._num,
                                 chisq=chisq, dof=dof)
        return Star(star.data, fit)

    def draw(self, star, copy_image=True):
        """Draw the model on the given image.

        The decoded stamp is rendered in the pixel frame of the star (see the class
        notes), centered at the star position.

        :param star:        A Star instance with the fitted parameters to use for drawing and a
                            data field that acts as a template image for the drawn model.
        :param copy_image:  If False, will use the same image object.
                            If True, will copy the image and then overwrite it.
                            [default: True]

        :returns: a new Star instance with the data field having an image of the drawn model.
        """
        params = star.fit.get_params(self._num)
        prof = self.getProfile(params).shift(star.fit.center) * star.fit.flux
        image = self._draw_pixel_frame(prof, star)
        if not copy_image:
            star.image.array[:] = image.array
            image = star.image
        return Star(star.data.withNew(image=image), star.fit)

    def getProfile(self, params):
        """Get a version of the model as a GalSim GSObject.

        The decoder is run on the latent vector to produce a PSF stamp, which is
        returned as an InterpolatedImage with unit flux, on a grid with pixel
        scale ``scale``.

        :param params:  The latent vector (numpy array).

        :returns:       A galsim.GSObject instance
        """
        # Shape (1, latent_dim)
        z = torch.from_numpy(np.asarray(params)).float().unsqueeze(0).to(self.device)

        with torch.no_grad():
            output_tensor = self.net.decoder(z)

        # Output is (1, 1, H, W) -> (H, W)
        output_image = output_tensor.squeeze().cpu().numpy()

        gs_image = galsim.Image(output_image, scale=self.scale)

        # The output of the decoder is normalized (SpatialSoftmax, and ZeroFloor if
        # used), so it has flux=1.  The interpolant is the one of
        # piff.aimodels.shift_stamps, which the training of a centered network uses
        # to move the decoded stamp to the star position.
        prof = galsim.InterpolatedImage(gs_image, x_interpolant=galsim.Quintic(),
                                        normalization='flux', flux=1.0)
        return prof
