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
.. module:: training

Training tools for the AIPSF autoencoder.

Note: this module is named ``training`` (not ``train``) so that the
config-driven entry point can be exposed as ``piff.aimodels.train`` without
the imported submodule shadowing the function.

The training data are pickle files containing a dict of star records:

    { star_id: { 'star':     numpy array (N, N), the stamp normalized to sum to 1,
                 'weight':   numpy array (N, N), inverse variance of the normalized
                             stamp, zero for masked pixels (None in older
                             training sets),
                 'starPiff': numpy array (N, N), a reference PSF model prediction
                             at the star position (used as a diagnostic baseline),
                 'xCCD', 'yCCD': floats, the position of the star in pixel
                             coordinates (integer values at pixel centers; needed
                             to train a centered autoencoder),
                 ... }, ... }

Such files are produced per (visit, detector, band) by the training-sample
collection in the LSST meas_extensions_piff package.  `load_training_data`
accepts either a single merged pickle file or a directory of such files.

A training set that is too large to hold in memory as such a dict can be
converted once, with `convert_training_data`, into a directory of numpy array
files (star.npy, weight.npy, star_piff.npy, offset.npy).  The training then
reads the arrays through memory maps, one batch at a time, so its memory use
does not depend on the size of the training set.

This module requires PyTorch, which is an optional dependency of Piff.
"""

import os
import glob
import math
import pickle

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, default_collate, random_split

from .models import Conv2dAutoEncoder, save_checkpoint, shift_stamps
from ..config import LoggerWrapper


class PSFDataset(Dataset):
    """A torch Dataset of PSF star stamps.

    Each item is a dict with keys 'star' and 'star_piff', both tensors of shape
    (1, N, N), plus 'weight' (same shape) if use_weights is True, and 'offset'
    (shape (2,)) if use_offsets is True.

    The offset is the position (dx, dy) of the star relative to the center of
    the central pixel of its stamp, in pixels.  The stamps are cut on the pixel
    grid around the pixel nearest to the star, and pixel centers have integer
    coordinates, so dx = xCCD - floor(xCCD + 0.5), and likewise for dy; both
    are in [-0.5, 0.5).

    The records are copied once into contiguous tensors, and the dataset keeps
    no reference to data_dict.  A batch is then one indexing operation (the
    DataLoader calls `__getitems__` with the indices of the batch), instead of
    one Python call and several small allocations per star, and worker
    processes share the tensors.  For a training set of millions of stars this
    is what sets the duration of an epoch.

    A dataset can also be built with `PSFDataset.from_directory` from a
    directory of array files written by `convert_training_data`.  The arrays
    then stay on disk and each batch is read through memory maps.

    :param data_dict:   A dict mapping star_id -> star record (see module docstring).
    :param use_weights: Whether to include the per-pixel weight maps (inverse
                        variance of the normalized stamps) in the samples.
                        [default: False]
    :param use_offsets: Whether to include the sub-pixel offsets of the stars
                        in the samples (required to train a centered
                        autoencoder).  If None, they are included when the
                        records have the star positions.  [default: None]
    :param transform:   An optional callable to apply to each sample. [default: None]
    """
    def __init__(self, data_dict, use_weights=False, use_offsets=None, transform=None):
        self.ids = list(data_dict.keys())
        self.use_weights = use_weights
        self.transform = transform
        first = data_dict[self.ids[0]] if self.ids else {}
        has_positions = bool(self.ids) and all(key in first for key in ('xCCD', 'yCCD'))
        if use_offsets is None:
            use_offsets = has_positions
        self.use_offsets = use_offsets
        if use_offsets and self.ids:
            if not has_positions:
                raise ValueError(
                    "use_offsets=True, but the training data has no star positions "
                    "('xCCD', 'yCCD').  They are required to train a centered "
                    "autoencoder; use centered=False to train without them.")
        if use_weights and self.ids:
            if first.get('weight') is None:
                raise ValueError(
                    "use_weights=True, but the training data has no weight maps. "
                    "(Older training sets stored weight=None; re-generate them "
                    "with a current meas_extensions_piff.)")

        n = len(self.ids)
        shape = tuple(first['star'].shape) if self.ids else (0, 0)
        self.star = torch.empty((n, 1) + shape, dtype=torch.float32)
        self.star_piff = torch.empty((n, 1) + shape, dtype=torch.float32)
        self.weight = torch.empty((n, 1) + shape, dtype=torch.float32) if use_weights else None
        self.offset = torch.empty((n, 2), dtype=torch.float32) if use_offsets else None
        for i, star_id in enumerate(self.ids):
            entry = data_dict[star_id]
            self.star[i, 0] = torch.from_numpy(entry['star'])
            self.star_piff[i, 0] = torch.from_numpy(entry['starPiff'])
            if use_weights:
                self.weight[i, 0] = torch.from_numpy(entry['weight'])
            if use_offsets:
                x, y = float(entry['xCCD']), float(entry['yCCD'])
                self.offset[i, 0] = x - math.floor(x + 0.5)
                self.offset[i, 1] = y - math.floor(y + 0.5)
        self.directory = None
        self._n = n

    @classmethod
    def from_directory(cls, directory, use_weights=False, use_offsets=None,
                       use_star_piff=None, transform=None):
        """Build a dataset that reads the stamps from a directory of array files
        written by `convert_training_data`, through memory maps.

        The items and batches are the same as those of a dataset built from the
        dict of records, but only the stars of the current batch are in memory.
        The star ids are not loaded (the `ids` attribute is None); they are the
        lines of the file ids.txt of the directory, in the order of the arrays.

        :param directory:       The directory with the array files.
        :param use_weights:     Whether to include the per-pixel weight maps in
                                the samples. [default: False]
        :param use_offsets:     Whether to include the sub-pixel offsets of the
                                stars in the samples.  If None, they are included
                                when the directory has them. [default: None]
        :param use_star_piff:   Whether to include the reference PSF model stamps
                                ('star_piff') in the samples.  If None, they are
                                included when the directory has them.  They only
                                serve the diagnostic baseline loss, so the file
                                may be left out of a copy of the directory.
                                [default: None]
        :param transform:       An optional callable to apply to each sample.
                                [default: None]

        :returns: a PSFDataset.
        """
        if not is_array_directory(directory):
            raise ValueError("%s is not a directory of training arrays (no %s file)" % (
                             directory, _ARRAY_FILES['star']))

        def has(key):
            return os.path.isfile(os.path.join(directory, _ARRAY_FILES[key]))

        if use_offsets is None:
            use_offsets = has('offset')
        if use_star_piff is None:
            use_star_piff = has('star_piff')
        if use_weights and not has('weight'):
            raise ValueError(
                "use_weights=True, but the training data in %s has no weight maps." % directory)
        if use_offsets and not has('offset'):
            raise ValueError(
                "use_offsets=True, but the training data in %s has no star offsets.  "
                "They are required to train a centered autoencoder; use centered=False "
                "to train without them." % directory)
        if use_star_piff and not has('star_piff'):
            raise ValueError(
                "use_star_piff=True, but the training data in %s has no reference PSF "
                "model stamps." % directory)

        self = cls.__new__(cls)
        self.ids = None
        self.use_weights = use_weights
        self.use_offsets = use_offsets
        self.transform = transform
        self.directory = directory
        self._keys = ['star']
        if use_star_piff:
            self._keys.append('star_piff')
        if use_weights:
            self._keys.append('weight')
        if use_offsets:
            self._keys.append('offset')
        self._arrays = None
        n = None
        for key, array in self._open().items():
            if n is None:
                n = len(array)
            elif len(array) != n:
                raise ValueError("The arrays of %s do not have the same length (%s: %d, "
                                 "star: %d)" % (directory, key, len(array), n))
        self._n = n
        return self

    def _open(self):
        # The memory maps are opened in each process that uses the dataset
        # (they are dropped when the dataset is pickled for a worker process).
        if self._arrays is None:
            self._arrays = {
                key: np.load(os.path.join(self.directory, _ARRAY_FILES[key]), mmap_mode='r')
                for key in self._keys
            }
        return self._arrays

    def __getstate__(self):
        state = self.__dict__.copy()
        if state.get('directory') is not None:
            state['_arrays'] = None
        return state

    def __len__(self):
        return self._n

    def _get(self, idx):
        if self.directory is not None:
            return self._get_from_files(idx)
        sample = {'star': self.star[idx], 'star_piff': self.star_piff[idx]}
        if self.use_weights:
            sample['weight'] = self.weight[idx]
        if self.use_offsets:
            sample['offset'] = self.offset[idx]
        return sample

    def _get_from_files(self, idx):
        arrays = self._open()
        idx = torch.as_tensor(idx).numpy()
        if idx.ndim == 0:
            rows = {key: np.array(array[int(idx)]) for key, array in arrays.items()}
        else:
            # Read the rows in the order of the file, and give them back in the
            # order of the request.
            order = np.argsort(idx, kind='stable')
            sorted_idx = idx[order]
            rows = {}
            for key, array in arrays.items():
                values = np.empty((len(idx),) + array.shape[1:], dtype=array.dtype)
                values[order] = array[sorted_idx]
                rows[key] = values
        sample = {}
        for key, values in rows.items():
            tensor = torch.from_numpy(values)
            if key != 'offset':
                # Add the channel dimension: (N, N) -> (1, N, N), or (B, 1, N, N).
                tensor = tensor.unsqueeze(-3)
            sample[key] = tensor
        return sample

    def __getitem__(self, idx):
        sample = self._get(idx)
        if self.transform:
            sample = self.transform(sample)
        return sample

    def __getitems__(self, indices):
        """Return the samples of a batch.

        Without a transform, this is the batch itself: a dict of tensors with a
        leading batch dimension (see `_collate`).  With a transform, it is the
        list of the transformed samples.
        """
        if self.transform:
            return [self[idx] for idx in indices]
        return self._get(torch.as_tensor(indices, dtype=torch.long))


def _collate(batch):
    """Collate function for DataLoaders of a `PSFDataset`: a batch that the
    dataset already assembled (a dict) is passed through, a list of samples is
    collated as usual.
    """
    if isinstance(batch, dict):
        return batch
    return default_collate(batch)


_ARRAY_FILES = {
    'star': 'star.npy',
    'star_piff': 'star_piff.npy',
    'weight': 'weight.npy',
    'offset': 'offset.npy',
}
_IDS_FILE = 'ids.txt'


def is_array_directory(path):
    """Return whether path is a directory of training arrays, as written by
    `convert_training_data`.
    """
    return os.path.isfile(os.path.join(str(path), _ARRAY_FILES['star']))


def convert_training_data(data, directory, logger=None):
    """Write PSF training data as a directory of numpy array files.

    The directory gets, with one row per star, in the order of the input:

    - star.npy       float32 (n, N, N), the stamps normalized to sum to 1
    - star_piff.npy  float32 (n, N, N), the reference PSF model stamps
    - weight.npy     float32 (n, N, N), the weight maps (if the records have them)
    - offset.npy     float32 (n, 2), the offsets (dx, dy) of the stars from the
                     center of the central pixel of their stamp (if the records
                     have the star positions; see `PSFDataset`)
    - ids.txt        the star ids, one per line

    Such a directory can be given in place of the pickle files to
    `create_dataloaders` and to the `trainify` executable.  The stamps are then
    read through memory maps, so a training needs the memory of a batch, not of
    the training set.  The split between training and validation stars is the
    same as with the original data for the same seed.

    The conversion itself holds the dict of records in memory.

    :param data:        A training data dict, a pickle file name, or a directory of
                        pickle files (see `load_training_data`).
    :param directory:   The directory to write.  It is created if needed.
    :param logger:      A logger object for logging progress. [default: None]

    :returns: the number of stars written.
    """
    logger = LoggerWrapper(logger)
    if not isinstance(data, dict):
        data = load_training_data(data, logger=logger)
    ids = list(data.keys())
    if len(ids) == 0:
        raise ValueError("The training data is empty")
    first = data[ids[0]]
    n = len(ids)
    shape = tuple(first['star'].shape)
    has_weights = first.get('weight') is not None
    has_positions = all(key in first for key in ('xCCD', 'yCCD'))

    os.makedirs(directory, exist_ok=True)

    def create(key, row_shape):
        return np.lib.format.open_memmap(
            os.path.join(directory, _ARRAY_FILES[key]), mode='w+', dtype=np.float32,
            shape=(n,) + row_shape)

    star = create('star', shape)
    star_piff = create('star_piff', shape)
    weight = create('weight', shape) if has_weights else None
    offset = create('offset', (2,)) if has_positions else None
    for i, star_id in enumerate(ids):
        entry = data[star_id]
        star[i] = entry['star']
        star_piff[i] = entry['starPiff']
        if has_weights:
            weight[i] = entry['weight']
        if has_positions:
            x, y = float(entry['xCCD']), float(entry['yCCD'])
            offset[i, 0] = x - math.floor(x + 0.5)
            offset[i, 1] = y - math.floor(y + 0.5)
    for array in (star, star_piff, weight, offset):
        if array is not None:
            array.flush()
    del star, star_piff, weight, offset
    # Remove files left by an earlier conversion of data with more columns.
    for key, present in (('weight', has_weights), ('offset', has_positions)):
        file_name = os.path.join(directory, _ARRAY_FILES[key])
        if not present and os.path.isfile(file_name):
            os.remove(file_name)
    with open(os.path.join(directory, _IDS_FILE), 'w') as f:
        for star_id in ids:
            f.write('%s\n' % (star_id,))
    logger.warning("Wrote %d stars (weights: %s, offsets: %s) to %s",
                   n, has_weights, has_positions, directory)
    return n


def load_training_data(path, logger=None):
    """Load a training data dict from a pickle file or a directory of pickle files.

    If path is a directory, all `*.pkl` files in it are loaded and merged into a
    single dict.  The star ids are expected to be unique across files (they
    normally encode visit, detector, and band); duplicates are logged as
    warnings and the last value wins.

    :param path:    A pickle file name, or a directory containing pickle files.
    :param logger:  A logger object for logging progress. [default: None]

    :returns: a dict mapping star_id -> star record.
    """
    logger = LoggerWrapper(logger)

    if os.path.isdir(path):
        file_names = sorted(glob.glob(os.path.join(path, '*.pkl')))
        if len(file_names) == 0:
            raise ValueError("No .pkl files found in directory %s" % path)
        data_dict = {}
        for file_name in file_names:
            with open(file_name, 'rb') as f:
                d = pickle.load(f)
            duplicates = set(d.keys()) & set(data_dict.keys())
            if duplicates:
                logger.warning("Found %d duplicate star ids in %s; keeping the last value.",
                               len(duplicates), file_name)
            data_dict.update(d)
            logger.info("Loaded %d stars from %s", len(d), file_name)
        logger.warning("Loaded %d stars total from %d files in %s",
                       len(data_dict), len(file_names), path)
        return data_dict
    elif os.path.isfile(path):
        with open(path, 'rb') as f:
            data_dict = pickle.load(f)
        logger.warning("Loaded %d stars from %s", len(data_dict), path)
        return data_dict
    else:
        raise FileNotFoundError("Training data path not found: %s" % path)


def create_dataloaders(data, batch_size=8192, val_fraction=0.1, shuffle=True, seed=None,
                       num_workers=4, use_weights=False, use_offsets=None, logger=None):
    """Build training and validation DataLoaders from PSF training data.

    :param data:            A training data dict, a pickle file name, a directory of
                            pickle files (see `load_training_data`), or a directory
                            of array files written by `convert_training_data`.  In
                            the last case the stamps stay on disk and are read one
                            batch at a time.
    :param batch_size:      The batch size. [default: 8192]
    :param val_fraction:    The fraction of the data reserved for validation. [default: 0.1]
    :param shuffle:         Whether to shuffle the training data. [default: True]
    :param seed:            An optional seed for the train/validation split. [default: None]
    :param num_workers:     The number of DataLoader worker processes. [default: 4]
    :param use_weights:     Whether to include the per-pixel weight maps in the batches
                            (required for the weighted chi2 loss). [default: False]
    :param use_offsets:     Whether to include the sub-pixel offsets of the stars in the
                            batches (required to train a centered autoencoder; see
                            `PSFDataset`).  If None, they are included when the
                            training data have the star positions. [default: None]
    :param logger:          A logger object for logging progress. [default: None]

    :returns: (train_loader, val_loader)
    """
    logger = LoggerWrapper(logger)

    if isinstance(data, str) and is_array_directory(data):
        full_ds = PSFDataset.from_directory(data, use_weights=use_weights,
                                            use_offsets=use_offsets)
        logger.warning("Reading the training data from the array files of %s", data)
    else:
        if isinstance(data, str):
            data = load_training_data(data, logger=logger)
        full_ds = PSFDataset(data, use_weights=use_weights, use_offsets=use_offsets)
    # The dataset holds its own copy of the stamps; release the dict of records
    # (a no-op for the memory if the caller still holds it).
    del data
    total = len(full_ds)
    n_val = int(total * val_fraction)
    n_train = total - n_val
    logger.warning("Training: %d | Validation: %d", n_train, n_val)

    gen = None
    if seed is not None:
        gen = torch.Generator()
        gen.manual_seed(seed)

    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=gen)

    persistent = num_workers > 0
    # Page-locked batches only help the transfer to a CUDA device.
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle,
                              num_workers=num_workers, pin_memory=pin_memory,
                              persistent_workers=persistent, collate_fn=_collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory,
                            persistent_workers=persistent, collate_fn=_collate)
    return train_loader, val_loader


def fit_amplitude_background(profile, star, weight, mode='free', detach=True,
                             solve_device=None):
    """Solve, per star, for the amplitude and constant background in
    star ~ a * profile + b, by weighted least squares.

    Two modes:

    - 'free': a and b are both free parameters; the normal equations for
      chi2 = sum_pixels w * (star - a*profile - b)^2 are::

          [S_pp  S_p] [a]   [S_py]
          [S_p   S_w] [b] = [S_y ]

      with S_w = sum(w), S_p = sum(w*p), S_pp = sum(w*p^2), S_y = sum(w*y),
      S_py = sum(w*p*y).

    - 'normalized': one free parameter.  If the data stamp is the model stamp
      plus a constant background, the stamp sums tie the amplitude to the
      background: sum(star) = a*sum(profile) + N*b with sum(profile) = 1, so
      a = S - N*b with S = sum(star) and N the number of pixels per stamp
      (for the sum-normalized training stamps, S = 1 exactly).  Substituting
      leaves star - S*profile = b*(1 - N*profile), solved by weighted least
      squares on the basis q = 1 - N*profile::

          b = sum(w*(star - S*profile)*q) / sum(w*q^2),   a = S - N*b

    By default the profile is detached, so (a, b) are constants for a backward
    pass (envelope theorem: exact at the (a, b) optimum).  With detach=False,
    (a, b) keep their dependence on the profile, which is needed when a term of
    the loss depends on them explicitly (the background_ridge option of
    `train_autoencoder`).

    :param profile:     Tensor of shape (B, 1, N, N), the model stamps
                        (summing to 1).
    :param star:        Tensor of shape (B, 1, N, N), the data stamps.
    :param weight:      Tensor of shape (B, 1, N, N), the per-pixel weights
                        (inverse variance; zero for masked pixels).
    :param mode:        'free' or 'normalized'. [default: 'free']
    :param detach:      Whether to detach the profile from the graph before the
                        solve. [default: True]
    :param solve_device: The torch device on which to do the solve.  [default: None,
                        which means the device of profile, or the CPU if that
                        device has no double precision (Apple's 'mps')]

    :returns: (a, b), tensors of shape (B,), on the device of profile.
    """
    # The solve is done in double precision.  In single precision, the rounding
    # error on (a, b) is small compared with (a, b), but with weights as large as
    # those of bright stars it gives the loss a spurious gradient along the
    # direction of a constant pedestal of the profile, along which the true
    # gradient is zero.
    dtype = profile.dtype
    device = profile.device
    if solve_device is None:
        solve_device = torch.device('cpu') if device.type == 'mps' else device
    p = (profile.detach() if detach else profile).to(solve_device).double()
    star = star.to(solve_device).double()
    weight = weight.to(solve_device).double()
    dims = (1, 2, 3)
    if mode == 'free':
        S_w = weight.sum(dim=dims)
        S_p = (weight * p).sum(dim=dims)
        S_pp = (weight * p * p).sum(dim=dims)
        S_y = (weight * star).sum(dim=dims)
        S_py = (weight * p * star).sum(dim=dims)
        det = (S_pp * S_w - S_p * S_p).clamp(min=1e-30)
        a = (S_w * S_py - S_p * S_y) / det
        b = (S_pp * S_y - S_p * S_py) / det
    elif mode == 'normalized':
        n_pix = p[0].numel()
        S = star.sum(dim=dims)
        q = 1. - n_pix * p
        resid = star - S.view(-1, 1, 1, 1) * p
        b = ((weight * resid * q).sum(dim=dims)
             / (weight * q * q).sum(dim=dims).clamp(min=1e-30))
        a = S - n_pix * b
    else:
        raise ValueError("mode must be 'free' or 'normalized'; got %r" % (mode,))
    return a.to(dtype).to(device), b.to(dtype).to(device)


def train_autoencoder(model, train_loader, val_loader, epochs=10, initial_lr=1e-3,
                      device=None, scheduler_on_plateau=False, use_weights=False,
                      fit_background=False, fit_background_mode='free',
                      background_ridge=0.,
                      scheduler_factor=0.1, scheduler_patience=10,
                      scheduler_threshold=1e-4, scheduler_min_lr=1e-6,
                      checkpoint_file='autoencoder.pth', training_config=None,
                      logger=None):
    """Train an autoencoder on PSF stamps and save the result as a checkpoint file.

    By default the loss is the pixel-level MSE between the autoencoder output and
    its input, scaled by 1e6 for numerical convenience.

    With use_weights=True, the loss is instead the mean per-star reduced chi2,
    using the per-pixel inverse-variance maps from the training data::

        chi2_star = sum_pixels[ w * (model - star)^2 ] / N_good

    where N_good is the number of unmasked (w > 0) pixels of the star.  A model
    that describes the data at the noise level gives a loss around 1, and masked
    pixels are naturally excluded.  (The batches must contain weight maps, i.e.
    the DataLoaders must be built with use_weights=True as well.)

    With fit_background=True, the per-star model is a * psf + b, where psf is
    the decoded stamp and the amplitude a and constant background b are nuisance
    parameters solved analytically per star (a 2x2 weighted linear system) at
    the current network weights, re-evaluated at every step.  In the model
    a * psf + b, (a, b) are detached from the graph: at the (a, b) optimum the
    gradient with respect to the network equals the fixed-(a, b) gradient
    (envelope theorem).  This
    absorbs local background over/under-subtraction, which the strictly
    positive SpatialSoftmax output cannot represent (an over-subtracted
    background gives negative wing pixels).

    The nuisance fit leaves a degeneracy: a constant pedestal can be moved
    between the decoded stamp and b at no cost.  Two options break it.  The
    ZeroFloor projection of the network (zero_floor=True) forces the minimum
    of the decoded stamp to zero, so the PSF loses the level that its wings
    still have in the corners of the stamp, and comes out narrower than the
    stars when the PSF is broad compared with the stamp.  Alternatively, with
    zero_floor=False and background_ridge > 0,
    the term background_ridge * mean[(Npix * b)^2] is added to the loss
    (Npix * b is the fraction of the stamp flux in the fitted background): among
    the degenerate solutions, the network then prefers the one with the smallest
    backgrounds, i.e. the part of the pedestal that is predictable from the PSF
    goes to the PSF, and b keeps the star-to-star background errors.  This term
    requires use_weights=True; inside it, b keeps its dependence on the decoded
    stamp (it stays detached in a * psf + b).

    If the model is centered (``model.centered`` is True), the decoded stamp is
    the PSF centered on the central pixel, and it is shifted to the sub-pixel
    position of each star with :func:`piff.aimodels.shift_stamps` before the
    nuisance fit and the loss.  The batches must then contain the offsets, i.e.
    the DataLoaders must be built with use_offsets=True.

    In all cases, the same loss evaluated for the reference PSF model prediction
    ('starPiff') is also tracked as a diagnostic baseline, but does not enter
    the training.  The nuisance fit is NOT applied to the baseline: the
    PixelGrid model is fit per CCD and absorbs local background into its
    pixel grid by construction, so refitting (a, b) on top of it would
    double-count the correction.

    The checkpoint is written with :func:`piff.aimodels.save_checkpoint`, so it can
    be used directly by the AIPSF model.  It is rewritten after every epoch (the
    record of the training then holds 'epochs_completed'), so an interrupted
    training leaves the network of its last completed epoch.

    :param model:                   A Conv2dAutoEncoder instance to train.
    :param train_loader:            The training DataLoader.
    :param val_loader:              The validation DataLoader.
    :param epochs:                  The number of training epochs. [default: 10]
    :param initial_lr:              The initial learning rate for Adam. [default: 1e-3]
    :param device:                  The torch device to train on, e.g. 'cuda', 'cpu', or
                                    'mps' (the GPU of Apple silicon).  [default: None,
                                    which means use 'cuda' if available, else 'cpu']
    :param scheduler_on_plateau:    Whether to use a ReduceLROnPlateau scheduler on the
                                    validation loss. [default: False]
    :param use_weights:             Whether to use the weighted (reduced chi2) loss
                                    instead of the scaled MSE. [default: False]
    :param fit_background:          Whether to fit a per-star amplitude and constant
                                    background (model = a * psf + b) as nuisance
                                    parameters in the loss. [default: False]
    :param fit_background_mode:     'free' (a and b both free) or 'normalized'
                                    (one parameter, a = 1 - Npix*b via the stamp-sum
                                    constraint; see `fit_amplitude_background`).
                                    [default: 'free']
    :param background_ridge:        Coefficient of the penalty on the fitted
                                    backgrounds, background_ridge * mean[(Npix*b)^2],
                                    added to the weighted loss.  Requires
                                    fit_background and use_weights. [default: 0.]
    :param scheduler_factor:        ReduceLROnPlateau lr reduction factor. [default: 0.1]
    :param scheduler_patience:      ReduceLROnPlateau patience, in epochs without
                                    sufficient improvement. [default: 10]
    :param scheduler_threshold:     ReduceLROnPlateau relative improvement threshold;
                                    an epoch only counts as an improvement if the
                                    validation loss drops by more than this fraction.
                                    [default: 1e-4]
    :param scheduler_min_lr:        ReduceLROnPlateau lower bound on the lr.
                                    [default: 1e-6]
    :param checkpoint_file:         The output checkpoint file name. [default: 'autoencoder.pth']
    :param training_config:         An optional dict recording how the network is
                                    trained, stored in the checkpoint (see
                                    `save_checkpoint`). [default: None]
    :param logger:                  A logger object for logging progress. [default: None]

    :returns: a dict with the per-step loss histories, with keys 'loss_ae_train',
              'loss_ae_val', 'loss_piff_train', 'loss_piff_val'.  The 'loss_ae'
              histories do not include the background_ridge penalty, so they are
              comparable between trainings.  The 'loss_piff' histories are empty
              if the training data have no reference PSF model stamps.
    """
    logger = LoggerWrapper(logger)

    centered = getattr(model, 'centered', False)
    if background_ridge < 0:
        raise ValueError("background_ridge must be >= 0; got %r" % (background_ridge,))
    if background_ridge > 0 and not (fit_background and use_weights):
        raise ValueError("background_ridge > 0 requires fit_background=True and "
                         "use_weights=True")

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.warning("Training on device %s for %d epochs (use_weights=%s, "
                   "fit_background=%s, fit_background_mode=%s, background_ridge=%s, "
                   "centered=%s)",
                   device, epochs, use_weights, fit_background, fit_background_mode,
                   background_ridge, centered)

    # Scale the MSE loss for numerical convenience: normalized 25x25 stamps have
    # typical pixel values of order 1e-3, so the raw MSE values are tiny.
    # (Not used for the weighted loss, which is naturally of order 1.)
    k = 1.e6

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=initial_lr)
    criterion = nn.MSELoss()

    def decode_at_star(inputs, batch):
        """Return the autoencoder output for the batch, moved to the sub-pixel
        position of each star if the model is centered.
        """
        outputs = model(inputs)
        if centered:
            if 'offset' not in batch:
                raise ValueError(
                    "The model is centered, but the batches have no 'offset': the "
                    "training data need the star positions ('xCCD', 'yCCD').  Use "
                    "centered=False to train without them.")
            offset = batch['offset'].to(device)
            outputs = shift_stamps(outputs, offset[:, 0], offset[:, 1])
        return outputs

    def with_nuisance(profile, star, w):
        """Return the per-star model a * profile + b, with (a, b) from
        `fit_amplitude_background` at the current network weights, and the
        background_ridge penalty (zero if not used).
        """
        if not fit_background:
            return profile, 0.
        a, b = fit_amplitude_background(profile, star, w, mode=fit_background_mode,
                                        detach=(background_ridge == 0))
        model_ae = a.detach().view(-1, 1, 1, 1) * profile + b.detach().view(-1, 1, 1, 1)
        if background_ridge > 0:
            n_pix = profile[0].numel()
            penalty = background_ridge * ((n_pix * b)**2).mean()
        else:
            penalty = 0.
        return model_ae, penalty

    def compute_losses(inputs, outputs, target_piff, batch):
        # Note: the nuisance fit is applied to the autoencoder output only.
        # The 'starPiff' baseline is compared as-is (PixelGrid absorbs local
        # background into its model by construction).
        # Returns (loss_ae, penalty, loss_piff); the optimized loss is
        # loss_ae + penalty.  loss_piff is None if the training data have no
        # 'star_piff' stamps.
        loss_piff = None
        if use_weights:
            w = batch['weight'].to(device)
            n_good = (w > 0).sum(dim=(1, 2, 3)).clamp(min=1)
            model_ae, penalty = with_nuisance(outputs, inputs, w)
            loss_ae = ((w * (model_ae - inputs)**2).sum(dim=(1, 2, 3)) / n_good).mean()
            if target_piff is not None:
                loss_piff = ((w * (target_piff - inputs)**2).sum(dim=(1, 2, 3))
                             / n_good).mean()
        else:
            ones = torch.ones_like(inputs)
            model_ae, penalty = with_nuisance(outputs, inputs, ones)
            loss_ae = criterion(model_ae, inputs) * k
            if target_piff is not None:
                loss_piff = criterion(target_piff, inputs) * k
        return loss_ae, penalty, loss_piff

    def piff_stamps(batch):
        # The reference PSF model stamps of the batch, or None if the training
        # data have none (they only serve the baseline loss of the history).
        return batch['star_piff'].to(device) if 'star_piff' in batch else None

    if scheduler_on_plateau:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=scheduler_factor,
            patience=scheduler_patience, threshold=scheduler_threshold,
            min_lr=scheduler_min_lr)

    history = {
        'loss_ae_train': [],
        'loss_ae_val': [],
        'loss_piff_train': [],
        'loss_piff_val': [],
    }

    for epoch in range(1, epochs + 1):
        # ---- Training ----
        model.train()
        epoch_loss = 0.
        n_train = 0
        for batch in train_loader:
            inputs = batch['star'].to(device)
            target_piff = piff_stamps(batch)

            optimizer.zero_grad()
            outputs = decode_at_star(inputs, batch)
            loss_ae, penalty, loss_piff = compute_losses(inputs, outputs, target_piff, batch)
            (loss_ae + penalty).backward()
            optimizer.step()

            history['loss_ae_train'].append(loss_ae.item())
            if loss_piff is not None:
                history['loss_piff_train'].append(loss_piff.item())
            epoch_loss += loss_ae.item() * inputs.size(0)
            n_train += inputs.size(0)

        # ---- Validation ----
        model.eval()
        val_loss_ae = 0.
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch['star'].to(device)
                target_piff = piff_stamps(batch)

                outputs = decode_at_star(inputs, batch)
                loss_ae, _, loss_piff = compute_losses(inputs, outputs, target_piff, batch)

                val_loss_ae += loss_ae.item() * inputs.size(0)
                history['loss_ae_val'].append(loss_ae.item())
                if loss_piff is not None:
                    history['loss_piff_val'].append(loss_piff.item())

        val_loss_ae /= len(val_loader.dataset)
        if scheduler_on_plateau:
            scheduler.step(val_loss_ae)

        logger.warning("Epoch %d/%d: train loss = %.6f, val loss = %.6f, lr = %.2e",
                       epoch, epochs, epoch_loss / max(n_train, 1), val_loss_ae,
                       optimizer.param_groups[0]['lr'])

        # The checkpoint is rewritten after every epoch, so an interrupted
        # training leaves the network of its last completed epoch.
        if training_config is not None:
            training_config = dict(training_config, epochs_completed=epoch)
        save_checkpoint(model, checkpoint_file, training_config=training_config)

    model.eval()
    logger.warning("Wrote checkpoint file %s", checkpoint_file)

    return history


def _plain_config(obj):
    """Return a copy of a (nested) config value made of plain Python types only.

    The copy is stored in the checkpoint file as a record of the training, and
    the checkpoint must stay loadable by `torch.load` in its default safe mode,
    which accepts dict, list, str, numbers, bool and None.  Numpy scalars are
    converted to Python numbers; anything else is replaced by a string naming
    its type.
    """
    if isinstance(obj, dict):
        return {str(key): _plain_config(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain_config(value) for value in obj]
    if obj is None or isinstance(obj, bool):
        return obj
    # (numpy.float64 and numpy.str_ are subclasses of float and str.)
    for plain_type in (int, float, str):
        if isinstance(obj, plain_type):
            return plain_type(obj)
    if getattr(obj, 'ndim', None) == 0 and hasattr(obj, 'item'):
        return _plain_config(obj.item())
    return '<%s>' % type(obj).__name__


def train(config, logger=None):
    """Train an AIPSF autoencoder as specified by a configuration dict.

    This is the function called by the `trainify` executable.  The config dict
    has the following structure::

        input:
            file_name: training/        # a merged .pkl file OR a directory of .pkl files
            batch_size: 1024            # [default: 8192]
            val_fraction: 0.05          # [default: 0.1]
            seed: 42                    # [default: None]
            num_workers: 4              # [default: 4]
        model:
            type: Conv2dAutoEncoder     # [default and currently only option]
            grid_size: 25               # [default: 25]
            latent_dim: 64              # [default: 64]
            hidden_channels: 16         # [default: 16]
            zero_floor: true            # end the decoder with the ZeroFloor
                                        # projection [default: True]
            latent_norm: true           # end the encoder with an affine-free
                                        # BatchNorm over the latents [default: True]
            centered: true              # the decoded stamp is the PSF centered on
                                        # the central pixel; the training shifts it
                                        # to the sub-pixel position of each star
                                        # (needs 'xCCD', 'yCCD' in the training
                                        # data) [default: True]
        training:
            epochs: 40                  # [default: 10]
            initial_lr: 1.e-3           # [default: 1e-3]
            scheduler_on_plateau: true  # [default: False]
            scheduler_factor: 0.1       # lr reduction factor [default: 0.1]
            scheduler_patience: 5       # epochs without improvement before
                                        # reducing the lr [default: 10]
            scheduler_threshold: 1.e-3  # relative improvement threshold for the
                                        # plateau detection [default: 1e-4]
            scheduler_min_lr: 1.e-6     # [default: 1e-6]
            use_weights: false          # weighted (reduced chi2) loss; needs weight
                                        # maps in the training data [default: False]
            fit_background: false       # per-star amplitude + constant background
                                        # nuisance (model = a*psf + b), solved
                                        # analytically per star [default: False]
            fit_background_mode: free   # 'free' (a, b both free) or 'normalized'
                                        # (one parameter, a = 1 - Npix*b)
                                        # [default: free]
            background_ridge: 0.        # penalty on the fitted backgrounds, an
                                        # alternative to zero_floor to break the
                                        # pedestal degeneracy [default: 0.]
            device: cuda                # [default: cuda if available, else cpu]
        output:
            file_name: Conv2dAutoEncoder.pth
            history_file: history.pkl   # optional; the loss history is saved here

    The config dict is stored in the checkpoint file as a record of the training.

    :param config:      The configuration dict that defines how to train the model.
    :param logger:      A logger object for logging progress. [default: None]

    :returns: the loss history dict from `train_autoencoder`.
    """
    from ..config import setup_logger

    if logger is None:
        verbose = config.get('verbose', 1)
        logger = setup_logger(verbose=verbose)

    for key in ['input', 'output']:
        if key not in config:
            raise ValueError("%s field is required in config dict" % key)
    for key in ['file_name']:
        if key not in config['input']:
            raise ValueError("%s field is required in config dict input" % key)
        if key not in config['output']:
            raise ValueError("%s field is required in config dict output" % key)

    input_config = config['input']
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    output_config = config['output']

    model_type = model_config.get('type', 'Conv2dAutoEncoder')
    if model_type != 'Conv2dAutoEncoder':
        raise ValueError("model type %s is not a valid AIPSF model type. "
                         "Only Conv2dAutoEncoder is currently supported." % model_type)

    use_weights = training_config.get('use_weights', False)
    centered = model_config.get('centered', True)

    train_loader, val_loader = create_dataloaders(
        input_config['file_name'],
        batch_size=input_config.get('batch_size', 8192),
        val_fraction=input_config.get('val_fraction', 0.1),
        shuffle=input_config.get('shuffle', True),
        seed=input_config.get('seed', None),
        num_workers=input_config.get('num_workers', 4),
        use_weights=use_weights,
        use_offsets=centered,
        logger=logger)

    model = Conv2dAutoEncoder(
        grid_size=model_config.get('grid_size', 25),
        latent_dim=model_config.get('latent_dim', 64),
        hidden_channels=model_config.get('hidden_channels', 16),
        zero_floor=model_config.get('zero_floor', True),
        latent_norm=model_config.get('latent_norm', True),
        centered=centered)
    n_params = sum(p.numel() for p in model.parameters())
    logger.warning("Built Conv2dAutoEncoder with grid_size=%d, latent_dim=%d, "
                   "hidden_channels=%d, zero_floor=%s, latent_norm=%s, centered=%s "
                   "(%d parameters)",
                   model.grid_size, model.latent_dim, model.hidden_channels,
                   model.zero_floor, model.latent_norm, model.centered, n_params)

    train_kwargs = dict(
        epochs=training_config.get('epochs', 10),
        initial_lr=float(training_config.get('initial_lr', 1e-3)),
        device=training_config.get('device', None),
        scheduler_on_plateau=training_config.get('scheduler_on_plateau', False),
        use_weights=use_weights,
        fit_background=training_config.get('fit_background', False),
        fit_background_mode=training_config.get('fit_background_mode', 'free'),
        background_ridge=float(training_config.get('background_ridge', 0.)),
        scheduler_factor=float(training_config.get('scheduler_factor', 0.1)),
        scheduler_patience=training_config.get('scheduler_patience', 10),
        scheduler_threshold=float(training_config.get('scheduler_threshold', 1e-4)),
        scheduler_min_lr=float(training_config.get('scheduler_min_lr', 1e-6)))

    # The record of the training kept in the checkpoint: the config as given,
    # completed with the values actually used where a default applied.  (The
    # training data may be given as an in-memory dict instead of a file name; it
    # is not recorded.)
    record = {key: dict(config[key]) for key in ('input', 'model', 'training', 'output')
              if key in config}
    if not isinstance(record['input']['file_name'], str):
        record['input']['file_name'] = '<in-memory data>'
    record.setdefault('model', {}).update(
        type=model_type, grid_size=model.grid_size, latent_dim=model.latent_dim,
        hidden_channels=model.hidden_channels, zero_floor=model.zero_floor,
        latent_norm=model.latent_norm, centered=model.centered)
    record.setdefault('training', {}).update(train_kwargs)
    record = _plain_config(record)

    history = train_autoencoder(
        model, train_loader, val_loader,
        checkpoint_file=output_config['file_name'],
        training_config=record,
        logger=logger,
        **train_kwargs)

    if 'history_file' in output_config:
        with open(output_config['history_file'], 'wb') as f:
            pickle.dump(history, f)
        logger.warning("Wrote loss history to %s", output_config['history_file'])

    return history
