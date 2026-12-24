The trainify executable
=======================

The trainify executable trains the convolutional autoencoder used by the :class:`AIPSF`
model from a collection of PSF star stamps, using a YAML configuration file::

    trainify config_file

.. note::

    trainify (and everything else related to the AIPSF model) requires PyTorch, which
    is an optional dependency of Piff.  Install it with e.g. ``pip install torch``.

The configuration file has four fields:

    :input:     Where to read the training data.
    :model:     The autoencoder architecture hyperparameters.
    :training:  How to run the training.
    :output:    Where to write the trained checkpoint file.

For example::

    input:
        # Either a single merged pickle file, a directory of pickle files,
        # e.g. as written per (visit, detector, band) by the LSST meas_extensions_piff
        # training-sample collection, or a directory of array files written by
        # piff.aimodels.convert_training_data (see below).
        file_name: training/
        batch_size: 1024
        val_fraction: 0.05
        seed: 42
        num_workers: 4
    model:
        type: Conv2dAutoEncoder
        grid_size: 25
        latent_dim: 64
        hidden_channels: 16
        zero_floor: true
        latent_norm: true
        centered: true
    training:
        epochs: 40
        initial_lr: 1.e-3
        scheduler_on_plateau: true
        scheduler_factor: 0.1
        scheduler_patience: 5
        scheduler_threshold: 1.e-3
        scheduler_min_lr: 1.e-6
        use_weights: false
        fit_background: false
        fit_background_mode: free
        background_ridge: 0.
        device: cuda
    output:
        file_name: Conv2dAutoEncoder.pth
        history_file: training_history.pkl

The training data pickle files contain a dict of star records::

    { star_id: { 'star':     numpy array (N, N), the stamp normalized to sum to 1,
                 'weight':   numpy array (N, N), inverse variance of the normalized
                             stamp, zero for masked pixels,
                 'starPiff': numpy array (N, N), a reference PSF model prediction
                             at the star position (diagnostic baseline),
                 'xCCD', 'yCCD': floats, the position of the star in pixel coordinates
                             (integer values at pixel centers),
                 ... }, ... }

Any extra keys in the star records (visit, detector, band, etc.) are ignored by the
training.

With ``centered: true`` (the default), the decoder returns the PSF centered on the central
pixel of the stamp.  The stamps are cut on the pixel grid, so each star sits at some
sub-pixel position (dx, dy) from the center of its central pixel, with
``dx = xCCD - floor(xCCD + 0.5)``.  During the training, the decoded stamp is shifted by
(dx, dy) with :func:`piff.aimodels.shift_stamps` before it is compared with the data, and
the AIPSF model applies the same shift when it draws the PSF at the position of a star.
The latent vector then does not have to store the position of the star in its pixel.
With ``centered: false``, the network reproduces each stamp as it was cut: the sub-pixel
position goes through the latent vector, and latent vectors interpolated between stars
give a PSF broadened by the average over these positions.  The flag is stored in the
checkpoint; checkpoints written before it existed load as ``centered=False``.

By default the training loss is the pixel-level MSE between the autoencoder output
and its input (scaled by 1e6 for convenience).  With ``use_weights: true``, the loss
is instead the mean per-star reduced chi2, using the per-pixel inverse-variance maps:
``chi2_star = sum[w * (model - star)^2] / N_good``, where ``N_good`` is the number of
unmasked pixels.  A model that describes the data at the noise level then has a loss
around 1, and masked pixels are naturally excluded from the fit.  This requires the
training data to contain the weight maps (older training sets stored ``None``).

With ``latent_norm: true`` (the default), the encoder ends with an affine-free
BatchNorm over the latent components, so the latents are standardized over the
training population (~sigma units): interpretable components and well-conditioned
per-component focal-plane interpolation.  The flag is stored in the checkpoint;
checkpoints trained without it load as the older architecture.

With ``fit_background: true``, the per-star model becomes ``a * psf + b``, where the
amplitude ``a`` and constant background ``b`` are nuisance parameters solved
analytically per star (re-evaluated at every step at the current network weights,
detached from the gradient; see :func:`piff.aimodels.fit_amplitude_background`).
``fit_background_mode`` selects between ``free`` (a and b both free) and
``normalized`` (one parameter: for sum-normalized stamps the stamp sums tie the
amplitude to the background, ``a = 1 - Npix*b``, which is the exact model for a
constant background under the normalization).  This absorbs local background
over/under-subtraction in the stamps, which the strictly positive SpatialSoftmax
output could not represent otherwise.  The nuisance fit is applied to the
autoencoder only, not to the 'starPiff' diagnostic baseline: the PixelGrid model is
fit per CCD and absorbs local background into its pixel grid by construction, so
refitting (a, b) on top of it would double-count the correction.  With
``zero_floor: true`` (the default), the decoded stamp has a zero floor by
construction (the decoder ends with a ``ZeroFloor`` projection), which breaks the
otherwise-exact degeneracy between a constant pedestal in the decoded PSF and the
(a, b) nuisance parameters.  The flag is stored in the checkpoint, so
:func:`piff.aimodels.load_autoencoder` (and hence the AIPSF model) rebuilds the
trained variant; checkpoints written before the flag existed load as
``zero_floor=False``, reproducing their training-time behavior.

The zero floor has a cost: the decoded PSF loses the level that its wings still have in
the corners of the stamp, and comes out narrower than the stars when the PSF is broad
compared with the stamp.  The alternative is ``zero_floor: false`` with ``background_ridge`` > 0,
which adds ``background_ridge * mean[(Npix*b)^2]`` to the weighted loss.  Among the
degenerate solutions, the network then prefers the one with the smallest fitted
backgrounds: the part of the pedestal that is predictable from the PSF stays in the PSF,
and ``b`` keeps the star-to-star background errors.

The ``scheduler_*`` options control the ReduceLROnPlateau scheduler used when
``scheduler_on_plateau`` is true.  Note that the plateau detection uses a *relative*
improvement threshold: with the default ``scheduler_threshold: 1e-4``, epochs that
improve the validation loss by more than 0.01% still reset the patience counter, so
on slowly-improving runs the learning rate may never drop; increase the threshold
(e.g. ``1e-3``) and/or lower the patience to make it fire.

The pickle files are loaded in memory as one dict of star records, which for millions of
stars takes several times the size of the stamps.  A large training set can be converted
once with :func:`piff.aimodels.convert_training_data` into a directory of numpy array
files, and that directory given as ``file_name``.  The stamps are then read from disk
through memory maps, one batch at a time, with the same split between training and
validation stars, so the training runs on a machine with less memory than the training
set.  The file ``star_piff.npy`` of the directory only serves the baseline loss of the
training history and can be left out of a copy.

``device`` may be ``cuda``, ``cpu``, or ``mps`` (the GPU of Apple silicon).

The output checkpoint file stores the network weights along with the architecture
hyperparameters, so it can be used directly as the ``model_file`` of an :class:`AIPSF`
model without repeating the architecture configuration.  It also stores the configuration
of the training, available as the ``training_config`` attribute of the network returned
by :func:`piff.aimodels.load_autoencoder`.

The functionality of the trainify executable is also available from python via
:func:`piff.aimodels.train` and related functions.

.. autofunction:: piff.aimodels.train

.. autofunction:: piff.aimodels.train_autoencoder

.. autofunction:: piff.aimodels.create_dataloaders

.. autofunction:: piff.aimodels.load_training_data

.. autofunction:: piff.aimodels.convert_training_data

.. autofunction:: piff.aimodels.fit_amplitude_background

.. autofunction:: piff.aimodels.shift_stamps

.. autofunction:: piff.aimodels.save_checkpoint

.. autofunction:: piff.aimodels.load_autoencoder
