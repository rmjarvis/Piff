Changes from version 1.6 to 1.7
===============================

Output file changes
--------------------


API Changes
-----------



Performance improvements
------------------------



New features
------------

- Added AIPSF, a PSF model based on a convolutional autoencoder: the encoder maps each star
  to a latent vector, which is interpolated across the field by the regular Piff interpolators,
  and the decoder renders the PSF.  Includes training tools in ``piff.aimodels`` and a new
  ``trainify`` executable to train the network from collections of PSF stamps.  PyTorch is
  required to use this model, but remains an optional dependency of Piff.
- The AIPSF model estimates the uncertainties of the latent parameters by propagating the
  pixel noise through the encoder (``latent_errors='jacobian'``), and always renders the
  decoded stamp in the pixel frame of the star, so the interpolation coordinates may be
  e.g. focal-plane coordinates in a multi-chip fit.
- The AIPSF autoencoder is now *centered* by default (``centered: true``): the decoder
  returns the PSF centered on the central pixel, and the training shifts it to the
  sub-pixel position of each star (``piff.aimodels.shift_stamps``, the same Quintic
  interpolation as the one used to draw the model), so the latent vector no longer stores
  that position.  The flag and the training configuration are recorded in the checkpoint.
- Added the ``background_ridge`` training option, an alternative to the zero floor of the
  decoder to break the degeneracy between a pedestal of the PSF and the fitted background.
- Added ``piff.aimodels.convert_training_data``, which writes the AIPSF training data as a
  directory of numpy array files.  ``trainify`` reads such a directory through memory maps,
  one batch at a time, so the memory needed by a training no longer grows with the training
  set.  The training also runs on the GPU of Apple silicon (``device: mps``).
- Added the ``empirical-2pcf`` optimizer to the GP interpolator (TURBO-GP): the measured
  2D 2-point correlation function is used directly as the kernel, with a fast FFT-based
  solver.  Requires treegp >= 1.5.  New GP options: ``pixel_size``, ``power_threshold``,
  ``apodize``, ``apod_window``, ``apod_radius``, ``apod_anisotropy``, ``apod_g_scale``,
  ``solve_method``, ``cg_rtol``, ``cg_maxiter``.
- Added ``GridInterp`` (type name ``Grid``), a bilinear interpolation on a regular grid of
  nodes.  It can be fit to stars, or used to "freeze" another interpolator by evaluating it
  at the nodes (``set_node_values``), e.g. to distribute a full-focal-plane Gaussian process
  fit as small per-chip PSF objects.
- The GP interpolator accepts stars without parameter uncertainties (``params_var`` None);
  the ``white_noise`` term is then the only noise in the Gaussian process.


Bug fixes
---------

- The GP interpolator now stores all its constructor options in the output file, so a
  serialized GP is rebuilt with the same settings (previously ``normalize``, ``white_noise``,
  ``max_sep``, ``average_fits``, etc. fell back to their defaults when reading).
- Fixed the GP interpolator not applying the fitted hyperparameters when reading a
  serialized GP back from a file (the result of ``clone_with_theta`` was discarded).
- Fixed the GP ``white_noise`` being added in quadrature twice (once by Piff and once by
  treegp).
