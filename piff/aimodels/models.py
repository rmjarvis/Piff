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
.. module:: models

Neural network architectures used by the AIPSF model.

This module requires PyTorch.  It is only imported when the AIPSF model or the
training tools are actually used, so torch is an optional dependency of Piff.
"""

import torch
import torch.nn as nn

from .._version import __version__


class ResidualBlockConv(nn.Module):
    """A residual block with two convolutional layers.

    Maintains the spatial dimensions (padding=1 for kernel_size=3).

    :param channels:    The number of input (and output) channels.
    """
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        return self.relu(out)


class SpatialSoftmax(nn.Module):
    """Apply a softmax over the spatial dimensions of the input.

    Assumes input is (Batch, Channels, Height, Width).  Flattens the spatial
    dimensions, applies a softmax, and reshapes back, so each output stamp is
    positive and sums to 1.  This enforces the PSF normalization.
    """
    def forward(self, x):
        b, c, h, w = x.shape
        # If channels > 1, this softmaxes over all channels*pixels.
        # Since the output is 1 channel, it is just pixels.
        x = x.view(b, -1)
        x = nn.functional.softmax(x, dim=1)
        x = x.view(b, c, h, w)
        return x


class ZeroFloor(nn.Module):
    """Subtract the per-sample minimum and renormalize to unit sum.

    Applied after the SpatialSoftmax, this pins the constant floor of the
    decoded stamp to zero by construction.  Without it, a uniform pedestal in
    the decoded PSF is exactly degenerate with the per-star amplitude and
    background nuisance parameters of the training loss (a decoded stamp
    p = (1-eps)*q + eps/Npix fits the data identically for any eps, with a and
    b compensating), so nothing pushes the network toward a clean PSF, and the
    pedestal would survive into inference where no background term exists.

    The convention adopted is: the PSF model has zero floor at the stamp
    minimum (in practice a corner), and any constant offset belongs to the
    background.  This subtracts the (small) true corner surface brightness of
    the PSF wings along with the pedestal — a far smaller bias than the
    pedestal it removes.
    """
    def forward(self, x):
        b, c, h, w = x.shape
        x = x.view(b, -1)
        x = x - x.min(dim=1, keepdim=True).values
        x = x / x.sum(dim=1, keepdim=True).clamp(min=1e-12)
        return x.view(b, c, h, w)


def _quintic(x):
    """The Quintic interpolation kernel of GalSim (Bernstein & Gruen 2014), a
    piecewise fifth-order polynomial with support abs(x) < 3.

    :param x:   A tensor of offsets in pixels.

    :returns: a tensor of kernel values, with the same shape as x.
    """
    x = x.abs()
    k1 = 1. + x*x*x * (-95. + 138.*x - 55.*x*x) / 12.
    k2 = (x - 1.) * (x - 2.) * (-138. + 348.*x - 249.*x*x + 55.*x*x*x) / 24.
    k3 = (x - 2.) * (x - 3.) * (x - 3.) * (-54. + 50.*x - 11.*x*x) / 24.
    zero = torch.zeros_like(x)
    return torch.where(x <= 1., k1, torch.where(x <= 2., k2, torch.where(x <= 3., k3, zero)))


def shift_stamps(stamps, dx, dy):
    """Shift a batch of stamps by a sub-pixel offset, one offset per stamp.

    The stamps are resampled with the Quintic interpolant, with zeros assumed
    outside the stamp::

        shifted[y, x] = sum_{y', x'} K(y - y' - dy) K(x - x' - dx) stamp[y', x']

    so a profile centered on the central pixel of the input ends up centered at
    (dx, dy) from the central pixel of the output.  This is the same operation
    as drawing a ``galsim.InterpolatedImage`` of the stamp (with its default
    ``x_interpolant``, Quintic) at that offset with ``method='no_pixel'``, which
    is how the AIPSF model renders a decoded stamp at the position of a star.
    The training of a centered autoencoder uses this function to move the
    decoded stamp to the position of each star before comparing with the data,
    so training and inference apply the same operator.

    The operation is differentiable with respect to the stamps.

    :param stamps:  Tensor of shape (B, C, N, N).
    :param dx:      Tensor of shape (B,), the shifts along the last axis
                    (image x, columns) in pixels.
    :param dy:      Tensor of shape (B,), the shifts along the second to last
                    axis (image y, rows) in pixels.

    :returns: the shifted stamps, a tensor of shape (B, C, N, N).
    """
    ny, nx = stamps.shape[-2:]
    ix = torch.arange(nx, dtype=stamps.dtype, device=stamps.device)
    iy = torch.arange(ny, dtype=stamps.dtype, device=stamps.device)
    # Interpolation matrices, shape (B, N_out, N_in): W[b, i, j] = K(i - j - d_b)
    wx = _quintic(ix.view(1, -1, 1) - ix.view(1, 1, -1) - dx.to(stamps).view(-1, 1, 1))
    wy = _quintic(iy.view(1, -1, 1) - iy.view(1, 1, -1) - dy.to(stamps).view(-1, 1, 1))
    return torch.einsum('bij,bcjk,blk->bcil', wy, stamps, wx)


class Conv2dAutoEncoder(nn.Module):
    """A convolutional autoencoder for PSF stamps.

    The encoder maps a flux-normalized PSF stamp of shape (grid_size, grid_size)
    to a latent vector of dimension latent_dim.  The decoder maps a latent
    vector back to a stamp that is non-negative and sums to 1 (a final
    SpatialSoftmax), with the constant floor additionally pinned to zero by a
    ZeroFloor projection when zero_floor is True (recommended; see ZeroFloor).

    The two stride-2 stages of the encoder downsample the stamp as
    grid_size -> (grid_size-1)/2 -> ceil((grid_size-1)/4) (e.g. 25 -> 12 -> 6),
    and the decoder inverts this exactly, with the output_padding of the first
    transposed convolution chosen to compensate for the pixel lost to the
    floor division in the encoder.  This requires grid_size to be odd.

    :param grid_size:       The stamp size, i.e. the input and output images are
                            (grid_size, grid_size).  Must be an odd integer >= 5.
                            [default: 25]
    :param latent_dim:      The dimension of the latent space. [default: 3]
    :param hidden_channels: The number of channels after the first convolution.
                            Subsequent encoder stages use 2x and 4x this number.
                            [default: 32]
    :param zero_floor:      Whether to end the decoder with the ZeroFloor
                            projection.  [default: True]
    :param latent_norm:     Whether to end the encoder with an affine-free
                            BatchNorm1d over the latent components.  The latents
                            are then standardized over the training population
                            (~sigma units; running statistics at eval time),
                            which makes them interpretable and keeps the
                            per-component focal-plane interpolation
                            well-conditioned.  The decoder's first Linear can
                            absorb any affine transform, so this costs no
                            capacity.  [default: True]
    :param centered:        The convention for the position of the PSF in the
                            decoded stamp.  This adds no layer; it is a flag
                            that the training follows and that is recorded in
                            the checkpoint.  If True, the decoded stamp is the
                            PSF centered on the central pixel: the training
                            shifts it by the known sub-pixel position of each
                            star (see `shift_stamps`) before comparing with the
                            data, so the latent vector does not have to store
                            that position.  If False, the network reproduces
                            each stamp as it was cut, and the sub-pixel
                            position of the star goes through the latent
                            vector; interpolating such latents between stars
                            averages over positions and broadens the PSF.
                            [default: True]
    """
    def __init__(self, grid_size=25, latent_dim=3, hidden_channels=32,
                 zero_floor=True, latent_norm=True, centered=True):
        super().__init__()

        if grid_size % 2 != 1 or grid_size < 5:
            raise ValueError("Conv2dAutoEncoder requires an odd grid_size >= 5; "
                             "got grid_size=%s" % grid_size)

        self.grid_size = grid_size
        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.zero_floor = zero_floor
        self.latent_norm = latent_norm
        self.centered = centered
        # A record of how the network was trained, set by load_autoencoder if
        # the checkpoint holds one.
        self.training_config = None

        # Spatial sizes after the two stride-2 downsampling stages:
        #   down1: Conv2d(k=3, s=2, p=0):  n -> (n-1)/2      (n odd)
        #   down2: Conv2d(k=3, s=2, p=1):  n -> ceil(n/2)
        # e.g. grid_size=25: 25 -> 12 -> 6.
        down1_size = (grid_size - 1) // 2
        down2_size = (down1_size + 1) // 2

        # The decoder transposed convolutions must land exactly back on
        # (down1_size, grid_size):
        #   up1: ConvTranspose2d(k=3, s=2, p=1, output_padding=op):  n -> 2n - 1 + op
        #   up2: ConvTranspose2d(k=3, s=2, p=0, output_padding=0):   n -> 2n + 1
        # so up1 needs output_padding = down1_size - 2*down2_size + 1, which is
        # 1 when down1_size is even and 0 when it is odd, and up2 recovers any
        # odd grid_size with no correction.
        up1_output_padding = down1_size - 2 * down2_size + 1
        assert up1_output_padding in (0, 1)
        assert 2 * down1_size + 1 == grid_size

        # --- Encoder ---
        # 1. Conv -> Hidden (grid_size x grid_size)
        # 2. Downsample -> Hidden*2 (down1_size x down1_size)
        # 3. Downsample -> Hidden*4 (down2_size x down2_size)
        # 4. Flatten -> Linear -> Latent

        # Flatten size calculation:
        # down2_size x down2_size spatial * (hidden_channels*4) channels
        flatten_dim = (hidden_channels * 4) * down2_size * down2_size

        self.encoder = nn.Sequential(
            # Input: (B, 1, grid_size, grid_size)
            nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            ResidualBlockConv(hidden_channels),

            # Downsample 1: grid_size -> down1_size (25 -> 12)
            nn.Conv2d(hidden_channels, hidden_channels*2, kernel_size=3, stride=2, padding=0,
                      bias=False),
            nn.BatchNorm2d(hidden_channels*2),
            nn.ReLU(inplace=True),
            ResidualBlockConv(hidden_channels*2),

            # Downsample 2: down1_size -> down2_size (12 -> 6)
            nn.Conv2d(hidden_channels*2, hidden_channels*4, kernel_size=3, stride=2, padding=1,
                      bias=False),
            nn.BatchNorm2d(hidden_channels*4),
            nn.ReLU(inplace=True),
            ResidualBlockConv(hidden_channels*4),

            # Flatten and Linear
            nn.Flatten(),
            nn.Linear(flatten_dim, latent_dim),
            # Standardize the latent components (affine-free, so the latents
            # stay in ~sigma units; the decoder's first Linear absorbs any
            # affine).  Note: unlike ZeroFloor, BatchNorm has buffers, so the
            # state dicts of the two variants are NOT interchangeable.
            nn.BatchNorm1d(latent_dim, affine=False) if latent_norm else nn.Identity()
        )

        # --- Decoder ---
        # 1. Linear -> Flattened size
        # 2. Unflatten -> (Hidden*4, down2_size, down2_size)
        # 3. Upsample -> Hidden*2 (down1_size x down1_size)
        # 4. Upsample -> Hidden (grid_size x grid_size)
        # 5. Output Conv -> 1 Channel
        # 6. Spatial Softmax

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, flatten_dim),
            nn.Unflatten(1, (hidden_channels*4, down2_size, down2_size)),

            # Upsample 1: down2_size -> down1_size (6 -> 12)
            nn.ConvTranspose2d(hidden_channels*4, hidden_channels*2, kernel_size=3, stride=2,
                               padding=1, output_padding=up1_output_padding, bias=False),
            nn.BatchNorm2d(hidden_channels*2),
            nn.ReLU(inplace=True),
            ResidualBlockConv(hidden_channels*2),

            # Upsample 2: down1_size -> grid_size (12 -> 25)
            nn.ConvTranspose2d(hidden_channels*2, hidden_channels, kernel_size=3, stride=2,
                               padding=0, output_padding=0, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            ResidualBlockConv(hidden_channels),

            # Final reconstruction
            nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
            SpatialSoftmax(),
            # Pin the constant floor of the stamp to zero (see ZeroFloor):
            # breaks the degeneracy between a decoded pedestal and the
            # fit_background nuisance parameters.  (Both options are
            # parameterless, so the state dict is the same either way.)
            ZeroFloor() if zero_floor else nn.Identity()
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


def save_checkpoint(model, file_name, training_config=None):
    """Save a trained autoencoder to a checkpoint file.

    The checkpoint stores the network weights along with the hyperparameters
    needed to reconstruct the architecture, so `load_autoencoder` (and hence
    the AIPSF model) can rebuild the network without any external information.

    :param model:           A Conv2dAutoEncoder instance.
    :param file_name:       The file name to write the checkpoint to (conventionally .pth).
    :param training_config: An optional dict describing how the network was trained
                            (e.g. the config dict given to `piff.aimodels.train`),
                            stored in the checkpoint as a record.  It should only
                            contain plain Python types (dict, list, str, numbers,
                            bool, None).  [default: None]
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'grid_size': model.grid_size,
        'latent_dim': model.latent_dim,
        'hidden_channels': model.hidden_channels,
        'zero_floor': model.zero_floor,
        'latent_norm': model.latent_norm,
        'centered': getattr(model, 'centered', False),
        'model_type': 'Conv2dAutoEncoder',
        'piff_version': __version__,
    }
    if training_config is not None:
        checkpoint['training_config'] = training_config
    torch.save(checkpoint, file_name)


def load_autoencoder(file_name, device='cpu', logger=None):
    """Load a trained autoencoder from a checkpoint file written by `save_checkpoint`.

    The architecture hyperparameters (grid_size, latent_dim, hidden_channels) are
    read from the checkpoint, so no architecture information needs to be supplied.
    If the checkpoint holds a record of the training configuration, it is
    available as the ``training_config`` attribute of the returned network
    (None otherwise).

    :param file_name:   The checkpoint file name (.pth).
    :param device:      The torch device to put the network on ('cpu' or 'cuda').
                        [default: 'cpu']
    :param logger:      A logger object for logging debug info. [default: None]

    :returns: a Conv2dAutoEncoder instance in eval mode on the requested device.
    """
    # map_location ensures we can load a model trained on cuda onto a cpu.
    checkpoint = torch.load(file_name, map_location=torch.device(device))

    if not isinstance(checkpoint, dict) or 'model_state_dict' not in checkpoint:
        raise ValueError(
            "Checkpoint file %s is not a valid AIPSF checkpoint. " % file_name +
            "Expecting a dict with a 'model_state_dict' key, as written by "
            "piff.aimodels.save_checkpoint.")

    missing = [key for key in ('grid_size', 'latent_dim', 'hidden_channels')
               if key not in checkpoint]
    if missing:
        raise ValueError(
            "Checkpoint file %s is missing the architecture keys %s. " % (file_name, missing) +
            "Re-save it with piff.aimodels.save_checkpoint.")

    model_type = checkpoint.get('model_type', 'Conv2dAutoEncoder')
    if model_type != 'Conv2dAutoEncoder':
        raise ValueError("Checkpoint file %s has unknown model_type %r." % (file_name, model_type))

    # Checkpoints written before the ZeroFloor projection / latent BatchNorm
    # existed have no 'zero_floor' / 'latent_norm' keys; they were trained
    # without them, so default to False to reproduce their training-time
    # architecture exactly.
    zero_floor = checkpoint.get('zero_floor', False)
    latent_norm = checkpoint.get('latent_norm', False)
    # Likewise, checkpoints without the 'centered' key were trained to
    # reproduce the stamps as cut (sub-pixel star position in the latents).
    centered = checkpoint.get('centered', False)

    net = Conv2dAutoEncoder(grid_size=checkpoint['grid_size'],
                            latent_dim=checkpoint['latent_dim'],
                            hidden_channels=checkpoint['hidden_channels'],
                            zero_floor=zero_floor,
                            latent_norm=latent_norm,
                            centered=centered)
    net.load_state_dict(checkpoint['model_state_dict'])
    net.training_config = checkpoint.get('training_config', None)
    net.to(device)
    net.eval()

    if logger:
        logger.debug("Loaded Conv2dAutoEncoder from %s: grid_size=%d, latent_dim=%d, "
                     "hidden_channels=%d, zero_floor=%s, latent_norm=%s, centered=%s",
                     file_name, net.grid_size, net.latent_dim, net.hidden_channels,
                     net.zero_floor, net.latent_norm, net.centered)
    return net
