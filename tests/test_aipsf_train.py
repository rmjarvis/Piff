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

import numpy as np
import galsim
import piff
import os
import shutil
import pickle
import pytest

from piff_test_helper import timer

# torch is an optional dependency of Piff.  All these tests need it.
try:
    import torch
except ImportError:
    torch = None

requires_torch = pytest.mark.skipif(torch is None, reason="torch is not installed")

GRID_SIZE = 25


def make_training_dict(nstars=100, noise=0.03, seed=1234, with_weights=True,
                       pedestal=0., max_offset=0., sigma=None, with_positions=True):
    """Make a synthetic training data dict of noisy Gaussian stamps.

    Follows the schema of the training pickles: each record has a 'star' stamp
    normalized to sum to 1, a 'starPiff' reference stamp (here the noiseless
    truth), and a 'weight' map (the true inverse variance of the added noise,
    or None if with_weights is False).

    If pedestal is nonzero, a constant offset of `pedestal * noise_sigma` per
    pixel is added to the stamps and they are deliberately NOT renormalized:
    this emulates a local background mis-subtraction (the failure mode the
    fit_background training option absorbs).

    The stars are drawn at (dx, dy) from the center of the central pixel, with
    dx, dy uniform in [-max_offset, max_offset] pixels, and the records hold the
    corresponding positions 'xCCD', 'yCCD' (unless with_positions is False).
    If sigma is given, all the stars have this size (in arcsec) instead of
    random sizes.
    """
    np_rng = np.random.RandomState(seed)
    data = {}
    for i in range(nstars):
        star_sigma = 1.0 + 0.5*np_rng.rand() if sigma is None else sigma
        dx, dy = max_offset*(2.*np_rng.rand(2) - 1.) if max_offset > 0. else (0., 0.)
        image = galsim.Image(GRID_SIZE, GRID_SIZE, scale=0.26)
        galsim.Gaussian(sigma=star_sigma, flux=1.).drawImage(image, method='no_pixel',
                                                             offset=(dx, dy))
        clean = image.array.copy()
        clean /= np.sum(clean)
        noise_sigma = noise*np.std(clean)
        noisy = clean + noise_sigma*np_rng.randn(GRID_SIZE, GRID_SIZE)
        if pedestal != 0.:
            noisy = noisy + pedestal*noise_sigma
        else:
            noisy /= np.sum(noisy)
        if with_weights:
            weight = np.full((GRID_SIZE, GRID_SIZE), 1./noise_sigma**2, dtype=np.float32)
        else:
            weight = None
        data['12345_%d_r_%d' % (i % 3, i)] = {
            'star': noisy.astype(np.float32),
            'weight': weight,
            'starPiff': clean.astype(np.float32),
        }
        if with_positions:
            # Pixel centers have integer coordinates.
            data['12345_%d_r_%d' % (i % 3, i)]['xCCD'] = 1000 + 7*i + dx
            data['12345_%d_r_%d' % (i % 3, i)]['yCCD'] = 2000 + 3*i + dy
    return data


def write_training_files(data, dir_name):
    """Write a training dict both as one merged pickle and split across 3 pickles
    in a directory (as the per-detector collection would).

    :returns: (merged_file_name, split_dir_name)
    """
    os.makedirs(dir_name, exist_ok=True)
    merged_file = os.path.join(dir_name, 'merged.pkl')
    with open(merged_file, 'wb') as f:
        pickle.dump(data, f)

    split_dir = os.path.join(dir_name, 'split')
    if os.path.exists(split_dir):
        shutil.rmtree(split_dir)
    os.makedirs(split_dir)
    keys = list(data.keys())
    for det in range(3):
        subset = {k: data[k] for i, k in enumerate(keys) if i % 3 == det}
        with open(os.path.join(split_dir, '12345_%d_r.pkl' % det), 'wb') as f:
            pickle.dump(subset, f)
    return merged_file, split_dir


@requires_torch
@timer
def test_load_training_data():
    """Test that loading a merged file and a directory of split files are equivalent.
    """
    os.makedirs('output', exist_ok=True)
    data = make_training_dict()
    merged_file, split_dir = write_training_files(data, os.path.join('output', 'aipsf_train'))

    data1 = piff.aimodels.load_training_data(merged_file)
    data2 = piff.aimodels.load_training_data(split_dir)

    assert set(data1.keys()) == set(data.keys())
    assert set(data2.keys()) == set(data.keys())
    for k in data:
        np.testing.assert_array_equal(data1[k]['star'], data2[k]['star'])
        np.testing.assert_array_equal(data1[k]['starPiff'], data2[k]['starPiff'])
        np.testing.assert_array_equal(data1[k]['weight'], data2[k]['weight'])

    # Errors for bad paths.
    with np.testing.assert_raises(FileNotFoundError):
        piff.aimodels.load_training_data('no_such_path')
    empty_dir = os.path.join('output', 'aipsf_train', 'empty')
    os.makedirs(empty_dir, exist_ok=True)
    with np.testing.assert_raises(ValueError):
        piff.aimodels.load_training_data(empty_dir)


@requires_torch
@timer
def test_train_api():
    """Test the python training API: dataloaders + train_autoencoder + AIPSF loading.
    """
    os.makedirs('output', exist_ok=True)
    data = make_training_dict()
    checkpoint_file = os.path.join('output', 'test_aipsf_trained.pth')

    torch.manual_seed(1234)
    train_loader, val_loader = piff.aimodels.create_dataloaders(
        data, batch_size=32, val_fraction=0.2, seed=42, num_workers=0)
    assert len(train_loader.dataset) == 80
    assert len(val_loader.dataset) == 20

    model = piff.aimodels.Conv2dAutoEncoder(grid_size=GRID_SIZE, latent_dim=4,
                                            hidden_channels=2)
    history = piff.aimodels.train_autoencoder(
        model, train_loader, val_loader, epochs=5, initial_lr=1e-3, device='cpu',
        checkpoint_file=checkpoint_file)

    for key in ['loss_ae_train', 'loss_ae_val', 'loss_piff_train', 'loss_piff_val']:
        assert len(history[key]) > 0
        assert np.all(np.isfinite(history[key]))

    # The training loss should decrease from the first to the last epoch.
    steps_per_epoch = len(history['loss_ae_train']) // 5
    first_epoch = np.mean(history['loss_ae_train'][:steps_per_epoch])
    last_epoch = np.mean(history['loss_ae_train'][-steps_per_epoch:])
    print('first epoch loss = ', first_epoch, ', last epoch loss = ', last_epoch)
    assert last_epoch < first_epoch

    # The checkpoint is loadable by the low-level loader and by AIPSF.
    net = piff.aimodels.load_autoencoder(checkpoint_file)
    assert net.grid_size == GRID_SIZE
    assert net.latent_dim == 4
    assert net.hidden_channels == 2

    mod = piff.AIPSF(scale=0.26, model_file=checkpoint_file)
    assert mod.latent_dim == 4

    # Regression check: after the training submodule has been imported (by the
    # attribute accesses above), piff.aimodels.train must still resolve to the
    # config-driven function, not to a submodule shadowing it.
    assert callable(piff.aimodels.train)


@requires_torch
@timer
def test_train_weighted():
    """Test the weighted (reduced chi2) loss.

    The synthetic 'starPiff' is the noiseless truth and the weight maps are the
    true inverse variance of the added noise, so the weighted Piff-baseline loss
    must come out at ~1 by construction.
    """
    os.makedirs('output', exist_ok=True)
    data = make_training_dict()
    checkpoint_file = os.path.join('output', 'test_aipsf_weighted.pth')

    torch.manual_seed(1234)
    train_loader, val_loader = piff.aimodels.create_dataloaders(
        data, batch_size=32, val_fraction=0.2, seed=42, num_workers=0, use_weights=True)

    model = piff.aimodels.Conv2dAutoEncoder(grid_size=GRID_SIZE, latent_dim=4,
                                            hidden_channels=2)
    history = piff.aimodels.train_autoencoder(
        model, train_loader, val_loader, epochs=2, initial_lr=1e-3, device='cpu',
        use_weights=True, checkpoint_file=checkpoint_file)

    for key in ['loss_ae_train', 'loss_ae_val', 'loss_piff_train', 'loss_piff_val']:
        assert len(history[key]) > 0
        assert np.all(np.isfinite(history[key]))

    # Physics anchor: the reference model is the truth, so its mean reduced chi2
    # is ~1.  (The unweighted MSE x 1e6 diagnostic would be ~0.02 here, so this
    # also proves the weighted code path was used.)
    mean_loss_piff = np.mean(history['loss_piff_train'])
    print('mean weighted loss_piff = ', mean_loss_piff)
    assert 0.7 < mean_loss_piff < 1.3

    # The untrained AE is far from the data at the noise level.
    assert np.mean(history['loss_ae_train'][:3]) > 10.

    # The checkpoint is loadable as usual.
    net = piff.aimodels.load_autoencoder(checkpoint_file)
    assert net.latent_dim == 4

    # use_weights=True requires weight maps in the training data.
    data_noweights = make_training_dict(nstars=10, with_weights=False)
    with np.testing.assert_raises(ValueError):
        piff.aimodels.create_dataloaders(data_noweights, batch_size=8, num_workers=0,
                                         use_weights=True)

    # And the config-driven path passes use_weights through.
    # (An in-memory data dict is accepted anywhere a path is.)
    config = {
        'input': {'file_name': data, 'batch_size': 32, 'val_fraction': 0.2,
                  'seed': 42, 'num_workers': 0},
        'model': {'grid_size': GRID_SIZE, 'latent_dim': 4, 'hidden_channels': 2},
        'training': {'epochs': 1, 'device': 'cpu', 'use_weights': True},
        'output': {'file_name': checkpoint_file},
        'verbose': 0,
    }
    history2 = piff.aimodels.train(config)
    assert 0.7 < np.mean(history2['loss_piff_train']) < 1.3


@requires_torch
@timer
def test_fit_background():
    """Test the per-star amplitude + background nuisance fit.

    First a direct test of the analytic (a, b) solve, including masked pixels,
    then an end-to-end training run on stamps with an injected background
    pedestal, checking that the 'starPiff' baseline is deliberately NOT
    nuisance-fitted (PixelGrid absorbs background by construction, so the
    baseline is compared as-is).
    """
    # --- Direct test of the analytic solve. ---
    torch.manual_seed(1234)
    nstars = 8
    profile = torch.rand(nstars, 1, GRID_SIZE, GRID_SIZE)
    profile = profile / profile.sum(dim=(1, 2, 3), keepdim=True)
    a_true = 0.5 + 2.*torch.rand(nstars)
    b_true = 1.e-4*torch.randn(nstars)
    star = a_true.view(-1, 1, 1, 1)*profile + b_true.view(-1, 1, 1, 1)
    weight = torch.full_like(star, 1.e8)

    a, b = piff.aimodels.fit_amplitude_background(profile, star, weight)
    np.testing.assert_allclose(a.numpy(), a_true.numpy(), rtol=1.e-5)
    # b is tiny relative to the stamp scale and the float32 sums lose ~1e-7
    # relative precision, so the recovery tolerance is loose in relative terms
    # (the absolute error is ~1e-9 counts).
    np.testing.assert_allclose(b.numpy(), b_true.numpy(), rtol=1.e-3, atol=1.e-9)

    # Masked (zero-weight) pixels are ignored by the solve: corrupt them.
    weight[:, :, :3, :] = 0.
    star_corrupt = star.clone()
    star_corrupt[:, :, :3, :] = 1.e3
    a, b = piff.aimodels.fit_amplitude_background(profile, star_corrupt, weight)
    np.testing.assert_allclose(a.numpy(), a_true.numpy(), rtol=1.e-5)
    # b is tiny relative to the stamp scale and the float32 sums lose ~1e-7
    # relative precision, so the recovery tolerance is loose in relative terms
    # (the absolute error is ~1e-9 counts).
    np.testing.assert_allclose(b.numpy(), b_true.numpy(), rtol=1.e-3, atol=1.e-9)

    # 'normalized' mode: one parameter, the amplitude tied by the stamp sums
    # (a = S - N*b, with S = sum(star); S = 1 for normalized training stamps).
    n_pix = GRID_SIZE*GRID_SIZE
    b_true_c = 1.e-5*torch.randn(nstars)
    star_c = ((1. - n_pix*b_true_c).view(-1, 1, 1, 1)*profile
              + b_true_c.view(-1, 1, 1, 1))
    weight_c = torch.full_like(star_c, 1.e8)
    a, b = piff.aimodels.fit_amplitude_background(profile, star_c, weight_c,
                                                  mode='normalized')
    np.testing.assert_allclose(b.numpy(), b_true_c.numpy(), rtol=1.e-3, atol=1.e-9)
    S = star_c.sum(dim=(1, 2, 3))
    np.testing.assert_allclose((a + n_pix*b).numpy(), S.numpy(), rtol=1.e-5)

    with np.testing.assert_raises(ValueError):
        piff.aimodels.fit_amplitude_background(profile, star_c, weight_c,
                                               mode='banana')

    # --- End-to-end training on stamps with a 2-sigma background pedestal. ---
    os.makedirs('output', exist_ok=True)
    data = make_training_dict(pedestal=2.)
    checkpoint_file = os.path.join('output', 'test_aipsf_bg.pth')

    # The config-driven path passes fit_background and the scheduler settings
    # through.
    torch.manual_seed(1234)
    config = {
        'input': {'file_name': data, 'batch_size': 32, 'val_fraction': 0.2,
                  'seed': 42, 'num_workers': 0},
        'model': {'grid_size': GRID_SIZE, 'latent_dim': 4, 'hidden_channels': 2},
        'training': {'epochs': 1, 'device': 'cpu', 'use_weights': True,
                     'fit_background': True, 'fit_background_mode': 'normalized',
                     'scheduler_on_plateau': True,
                     'scheduler_patience': 2, 'scheduler_factor': 0.5,
                     'scheduler_threshold': 1.e-3},
        'output': {'file_name': checkpoint_file},
        'verbose': 0,
    }
    history = piff.aimodels.train(config)
    assert np.all(np.isfinite(history['loss_ae_train']))

    # The baseline is compared raw: against the clean truth, the pedestal
    # inflates its reduced chi2 to ~ 1 + 2^2 = 5, even with fit_background on.
    loss_piff = np.mean(history['loss_piff_train'])
    print('raw piff-baseline loss on pedestal data: ', loss_piff)
    assert loss_piff > 3.

    # --- The background_ridge penalty. ---
    # With detach=False, (a, b) keep their dependence on the profile.
    profile_g = profile.clone().requires_grad_(True)
    a, b = piff.aimodels.fit_amplitude_background(profile_g, star_c, weight_c,
                                                  mode='normalized', detach=False)
    assert b.requires_grad
    a, b = piff.aimodels.fit_amplitude_background(profile_g, star_c, weight_c,
                                                  mode='normalized')
    assert not b.requires_grad

    # A model that returns the true profile plus a pedestal c fits the data
    # whatever the pedestal (the nuisance fit compensates with b = -c), so the
    # chi2 loss is blind to it.  The penalty is not: mean[(Npix*b)^2] = (Npix*c)^2,
    # of gradient 2*Npix^2*c with respect to the pedestal.
    data_c = make_training_dict(nstars=16, noise=1.e-2, sigma=0.5)
    train_loader, val_loader = piff.aimodels.create_dataloaders(
        data_c, batch_size=16, val_fraction=0.25, seed=42, num_workers=0, use_weights=True)
    truth = torch.from_numpy(data_c['12345_0_r_0']['starPiff']).float()

    pedestal = 1.e-4
    model = FixedProfileModel(truth, centered=True, pedestal=pedestal)
    batch = next(iter(train_loader))
    a, b = piff.aimodels.fit_amplitude_background(model(batch['star']), batch['star'],
                                                  batch['weight'], detach=False)
    ((n_pix*b)**2).mean().backward()
    print('gradient of the penalty: ', model.pedestal.grad.item(),
          ', expected ', 2.*n_pix**2*pedestal)
    np.testing.assert_allclose(model.pedestal.grad.item(), 2.*n_pix**2*pedestal, rtol=0.05)

    # So one training step with the penalty lowers the pedestal.
    def train_one_epoch(ridge):
        model = FixedProfileModel(truth, centered=True, pedestal=pedestal)
        pedestal_init = model.pedestal.item()
        history = piff.aimodels.train_autoencoder(
            model, train_loader, val_loader, epochs=1, initial_lr=1.e-6, device='cpu',
            use_weights=True, fit_background=True, fit_background_mode='free',
            background_ridge=ridge,
            checkpoint_file=os.path.join('output', 'test_aipsf_ridge.pth'))
        return model.pedestal.item() - pedestal_init, history

    _, history0 = train_one_epoch(0.)
    step, history1 = train_one_epoch(100.)
    print('change of the pedestal after one step with the penalty: ', step)
    assert step < 0.
    # The recorded loss is the chi2 only, without the penalty.
    np.testing.assert_allclose(history1['loss_ae_train'][0], history0['loss_ae_train'][0],
                               rtol=1.e-3)

    # The penalty needs the weighted loss and the nuisance fit.
    model = FixedProfileModel(truth, centered=True)
    with np.testing.assert_raises(ValueError):
        piff.aimodels.train_autoencoder(model, train_loader, val_loader, epochs=1,
                                        device='cpu', use_weights=True, background_ridge=1.)
    with np.testing.assert_raises(ValueError):
        piff.aimodels.train_autoencoder(model, train_loader, val_loader, epochs=1,
                                        device='cpu', use_weights=True, fit_background=True,
                                        background_ridge=-1.)


if torch is not None:
    class FixedProfileModel(torch.nn.Module):
        """A stand-in for the autoencoder that returns the same stamp for every
        input: a fixed profile, plus a constant pedestal, renormalized to the
        sum of the profile.  The pedestal is its only parameter.  It has the
        attributes that the training and save_checkpoint read.
        """
        def __init__(self, profile, centered, pedestal=0.):
            super().__init__()
            self.register_buffer('profile', profile.clone())
            self.pedestal = torch.nn.Parameter(torch.tensor(float(pedestal)))
            self.grid_size = profile.shape[-1]
            self.latent_dim = 1
            self.hidden_channels = 1
            self.zero_floor = False
            self.latent_norm = False
            self.centered = centered

        def forward(self, x):
            n_pix = self.profile.numel()
            stamp = (self.profile + self.pedestal) / (1. + n_pix * self.pedestal)
            stamp = stamp * self.profile.sum()
            return stamp.expand(x.shape[0], 1, *self.profile.shape)


@requires_torch
@timer
def test_shift_stamps():
    """Test the sub-pixel shift used to train a centered autoencoder.

    It must be the operation GalSim applies when the AIPSF model draws a decoded
    stamp at the position of a star: an InterpolatedImage with the Quintic
    interpolant, drawn with method='no_pixel'.
    """
    # The kernel is the Quintic interpolant of GalSim.
    from piff.aimodels.models import _quintic
    x = np.linspace(-3.5, 3.5, 701)
    np.testing.assert_allclose(_quintic(torch.from_numpy(x)).numpy(),
                               galsim.Quintic().xval(x), rtol=0, atol=1.e-12)

    # Two blobs, so that neither the two axes nor the two signs can be mixed up.
    n = GRID_SIZE
    yy, xx = np.mgrid[:n, :n] - n//2
    stamps = np.array([np.exp(-0.5*((xx - x0)**2 + (yy - y0)**2)/s**2)
                       + 0.3*np.exp(-0.5*((xx + 3.)**2 + (yy - 2.)**2)/1.5**2)
                       for x0, y0, s in [(0., 0., 1.9), (0.3, -0.2, 2.5), (-0.4, 0.1, 3.2)]])
    dx = np.array([0.31, -0.5, 0.123])
    dy = np.array([-0.47, 0.2, 0.499])

    shifted = piff.aimodels.shift_stamps(torch.from_numpy(stamps).unsqueeze(1),
                                         torch.from_numpy(dx), torch.from_numpy(dy))
    assert shifted.shape == (3, 1, n, n)
    shifted = shifted.squeeze(1).numpy()

    for i in range(3):
        prof = galsim.InterpolatedImage(galsim.Image(stamps[i].copy(), scale=1.),
                                        x_interpolant=galsim.Quintic(),
                                        normalization='flux', flux=stamps[i].sum())
        image = galsim.Image(n, n, scale=1.)
        prof.drawImage(image, method='no_pixel', offset=(dx[i], dy[i]))
        print('shift ', i, ': max abs difference with GalSim = ',
              np.max(np.abs(shifted[i] - image.array)))
        np.testing.assert_allclose(shifted[i], image.array, rtol=0, atol=1.e-6)
        # And the centroid moves by (dx, dy): x is the last axis, y the first.
        for arr, d in [(xx, dx[i]), (yy, dy[i])]:
            before = np.sum(arr*stamps[i])/np.sum(stamps[i])
            after = np.sum(arr*shifted[i])/np.sum(shifted[i])
            np.testing.assert_allclose(after - before, d, atol=2.e-3)

    # A zero shift is the identity, in float32 as well.
    stamps32 = torch.from_numpy(stamps).float().unsqueeze(1)
    same = piff.aimodels.shift_stamps(stamps32, torch.zeros(3), torch.zeros(3))
    np.testing.assert_array_equal(same.numpy(), stamps32.numpy())

    # The shift is differentiable with respect to the stamps.
    stamps32.requires_grad_(True)
    out = piff.aimodels.shift_stamps(stamps32, torch.from_numpy(dx), torch.from_numpy(dy))
    out.sum().backward()
    assert stamps32.grad is not None
    assert torch.all(torch.isfinite(stamps32.grad))


@requires_torch
@timer
def test_train_centered():
    """Test the training of a centered autoencoder: the decoded stamp is shifted
    to the sub-pixel position of each star before the comparison with the data.
    """
    os.makedirs('output', exist_ok=True)
    checkpoint_file = os.path.join('output', 'test_aipsf_centered.pth')

    # Noise-free stars of one size, at random sub-pixel positions.
    sigma = 0.5  # arcsec, i.e. 1.9 pixels: negligible flux at the stamp edge.
    data = make_training_dict(nstars=64, noise=0., sigma=sigma, max_offset=0.5,
                              with_weights=False)
    offsets = np.array([[rec['xCCD'] - np.floor(rec['xCCD'] + 0.5),
                         rec['yCCD'] - np.floor(rec['yCCD'] + 0.5)] for rec in data.values()])
    assert np.std(offsets[:, 0]) > 0.2 and np.std(offsets[:, 1]) > 0.2

    # The dataset returns these offsets.
    dataset = piff.aimodels.PSFDataset(data)
    assert dataset.use_offsets
    np.testing.assert_allclose(dataset[5]['offset'].numpy(), offsets[5], atol=1.e-6)
    assert 'offset' not in piff.aimodels.PSFDataset(data, use_offsets=False)[5]

    # A batch assembled by the dataset equals the samples taken one by one, and
    # the batches of a DataLoader go through this path.
    keys = list(data.keys())
    batch = dataset.__getitems__([3, 10, 7])
    assert batch['star'].shape == (3, 1, GRID_SIZE, GRID_SIZE)
    assert batch['offset'].shape == (3, 2)
    for j, i in enumerate([3, 10, 7]):
        np.testing.assert_array_equal(batch['star'][j, 0].numpy(), data[keys[i]]['star'])
        np.testing.assert_array_equal(batch['star_piff'][j, 0].numpy(), data[keys[i]]['starPiff'])
        np.testing.assert_array_equal(batch['star'][j].numpy(), dataset[i]['star'].numpy())
        np.testing.assert_allclose(batch['offset'][j].numpy(), offsets[i], atol=1.e-6)
    loader, _ = piff.aimodels.create_dataloaders(data, batch_size=16, val_fraction=0.25,
                                                 seed=42, shuffle=False, num_workers=0)
    first = next(iter(loader))
    subset = loader.dataset
    assert first['star'].shape == (16, 1, GRID_SIZE, GRID_SIZE)
    for j in range(16):
        np.testing.assert_array_equal(first['star'][j].numpy(), subset[j]['star'].numpy())
        np.testing.assert_array_equal(first['offset'][j].numpy(), subset[j]['offset'].numpy())
    # With a transform, the samples are transformed one by one and then collated.
    def double(sample):
        return dict(sample, star=2.*sample['star'])
    dataset_t = piff.aimodels.PSFDataset(data, transform=double)
    loader_t = torch.utils.data.DataLoader(dataset_t, batch_size=4, shuffle=False,
                                           collate_fn=piff.aimodels.training._collate)
    np.testing.assert_array_equal(next(iter(loader_t))['star'].numpy(),
                                  2.*dataset.__getitems__([0, 1, 2, 3])['star'].numpy())

    train_loader, val_loader = piff.aimodels.create_dataloaders(
        data, batch_size=16, val_fraction=0.25, seed=42, num_workers=0)

    # A "network" that returns the centered truth for every star.  If the
    # training applies the right shift (sign, axis, star by star), the loss is
    # the interpolation error only; without the shift it is the misplacement.
    image = galsim.Image(GRID_SIZE, GRID_SIZE, scale=0.26)
    galsim.Gaussian(sigma=sigma, flux=1.).drawImage(image, method='no_pixel')
    truth = torch.from_numpy(image.array / image.array.sum()).float()

    losses = {}
    for centered in [True, False]:
        model = FixedProfileModel(truth, centered=centered)
        history = piff.aimodels.train_autoencoder(
            model, train_loader, val_loader, epochs=1, initial_lr=1.e-12, device='cpu',
            checkpoint_file=checkpoint_file,
            training_config={'note': 'centered=%s' % centered})
        losses[centered] = np.mean(history['loss_ae_train'] + history['loss_ae_val'])
        net_flags = torch.load(checkpoint_file, map_location='cpu')
        assert net_flags['centered'] is centered
        assert net_flags['training_config'] == {'note': 'centered=%s' % centered,
                                                'epochs_completed': 1}
    print('loss with the shift: ', losses[True], ', without: ', losses[False])
    assert losses[True] < 1.e-3 * losses[False]

    # A real (tiny) centered network trains on these data.
    torch.manual_seed(1234)
    model = piff.aimodels.Conv2dAutoEncoder(grid_size=GRID_SIZE, latent_dim=4,
                                            hidden_channels=2)
    assert model.centered is True
    history = piff.aimodels.train_autoencoder(
        model, train_loader, val_loader, epochs=2, initial_lr=1e-3, device='cpu',
        checkpoint_file=checkpoint_file)
    assert np.all(np.isfinite(history['loss_ae_train']))
    assert piff.aimodels.load_autoencoder(checkpoint_file).centered is True
    assert piff.AIPSF(scale=0.26, model_file=checkpoint_file).decoder_centered is True

    # A centered network cannot be trained on data without star positions ...
    data_nopos = make_training_dict(nstars=20, with_positions=False)
    assert not piff.aimodels.PSFDataset(data_nopos).use_offsets
    with np.testing.assert_raises(ValueError):
        piff.aimodels.PSFDataset(data_nopos, use_offsets=True)
    loaders = piff.aimodels.create_dataloaders(data_nopos, batch_size=8, val_fraction=0.2,
                                               seed=42, num_workers=0)
    with np.testing.assert_raises(ValueError):
        piff.aimodels.train_autoencoder(model, *loaders, epochs=1, device='cpu',
                                        checkpoint_file=checkpoint_file)
    config = {
        'input': {'file_name': data_nopos, 'batch_size': 8, 'val_fraction': 0.2,
                  'seed': 42, 'num_workers': 0},
        'model': {'grid_size': GRID_SIZE, 'latent_dim': 4, 'hidden_channels': 2},
        'training': {'epochs': 1, 'device': 'cpu'},
        'output': {'file_name': checkpoint_file},
        'verbose': 0,
    }
    with np.testing.assert_raises(ValueError):
        piff.aimodels.train(config)
    # ... but a network that reproduces the stamps as cut can.
    config['model']['centered'] = False
    piff.aimodels.train(config)
    net = piff.aimodels.load_autoencoder(checkpoint_file)
    assert net.centered is False
    # The in-memory training data are not copied into the record of the training.
    assert net.training_config['input']['file_name'] == '<in-memory data>'
    assert net.training_config['model']['centered'] is False
    assert piff.AIPSF(scale=0.26, model_file=checkpoint_file).decoder_centered is False


@requires_torch
@timer
def test_train_config():
    """Test the config-driven train() entry point (what trainify runs), then use the
    resulting checkpoint in a full AIPSF fit.
    """
    os.makedirs('output', exist_ok=True)
    data = make_training_dict()
    merged_file, split_dir = write_training_files(data, os.path.join('output', 'aipsf_train'))
    checkpoint_file = os.path.join('output', 'test_aipsf_config.pth')
    history_file = os.path.join('output', 'test_aipsf_history.pkl')

    torch.manual_seed(1234)
    config = {
        'input': {
            'file_name': split_dir,
            'batch_size': 32,
            'val_fraction': 0.2,
            'seed': 42,
            'num_workers': 0,
        },
        'model': {
            'type': 'Conv2dAutoEncoder',
            'grid_size': GRID_SIZE,
            'latent_dim': 4,
            'hidden_channels': 2,
        },
        'training': {
            'epochs': 2,
            'initial_lr': 1.e-3,
            'device': 'cpu',
        },
        'output': {
            'file_name': checkpoint_file,
            'history_file': history_file,
        },
        'verbose': 0,
    }
    history = piff.aimodels.train(config)
    assert os.path.exists(checkpoint_file)
    assert os.path.exists(history_file)
    with open(history_file, 'rb') as f:
        history2 = pickle.load(f)
    np.testing.assert_array_equal(history['loss_ae_train'], history2['loss_ae_train'])

    # The network is centered by default, and the checkpoint keeps a record of
    # the training configuration.
    net = piff.aimodels.load_autoencoder(checkpoint_file)
    assert net.centered is True
    assert net.training_config['model']['latent_dim'] == 4
    assert net.training_config['training']['epochs'] == 2
    assert net.training_config['epochs_completed'] == 2
    assert net.training_config['input']['file_name'] == split_dir
    # Defaults that applied are recorded with the value used.
    assert net.training_config['model']['centered'] is True
    assert net.training_config['training']['use_weights'] is False
    assert net.training_config['training']['background_ridge'] == 0.

    # A record with numpy scalars is stored as plain numbers, so the checkpoint
    # still loads.
    config['training']['initial_lr'] = np.float64(1.e-3)
    config['training']['epochs'] = np.int64(1)
    piff.aimodels.train(config)
    net = piff.aimodels.load_autoencoder(checkpoint_file)
    assert type(net.training_config['training']['initial_lr']) is float
    assert type(net.training_config['training']['epochs']) is int
    config['training']['epochs'] = 2

    # Config validation errors.
    with np.testing.assert_raises(ValueError):
        piff.aimodels.train({'input': {'file_name': split_dir}, 'verbose': 0})
    with np.testing.assert_raises(ValueError):
        piff.aimodels.train({'input': {'file_name': split_dir},
                             'output': {'file_name': checkpoint_file},
                             'model': {'type': 'SomeOtherNet'}, 'verbose': 0})

    # Use the trained checkpoint in a full AIPSF + Polynomial fit.
    psf_config = {
        'type': 'Simple',
        'model': {'type': 'AIPSF', 'scale': 0.26, 'model_file': checkpoint_file},
        'interp': {'type': 'Polynomial', 'order': 1},
        'max_iter': 3,
    }
    psf = piff.PSF.process(psf_config)

    rng = galsim.BaseDeviate(1234)
    stars = []
    for fpu in np.linspace(-1., 1., 3):
        for fpv in np.linspace(-1., 1., 3):
            g = galsim.Gaussian(sigma=1.2, flux=100.)
            weight = galsim.Image(GRID_SIZE, GRID_SIZE, dtype=float, init_value=100., scale=0.26)
            star = piff.Star.makeTarget(x=GRID_SIZE/2, y=GRID_SIZE/2, u=fpu, v=fpv, scale=0.26,
                                        stamp_size=GRID_SIZE, weight=weight)
            g.drawImage(star.image, method='no_pixel', use_true_center=False)
            stars.append(star)

    psf.set_context(wcs={0: galsim.PixelScale(0.26)})
    psf.fit(stars, logger=None)

    target = piff.Star.makeTarget(x=GRID_SIZE/2, y=GRID_SIZE/2, u=0.1, v=0.2, scale=0.26,
                                  stamp_size=GRID_SIZE)
    test_star = psf.drawStar(target)
    assert np.all(np.isfinite(test_star.image.array))
    # The drawn PSF has the decoder normalization, so it should sum close to the fit flux.
    assert test_star.image.array.sum() > 0.


@requires_torch
@timer
def test_array_directory():
    """Test the training data written as a directory of array files and read
    through memory maps.
    """
    import pickle as pickle_module
    from piff.aimodels.training import PSFDataset

    out_dir = os.path.join('output', 'aipsf_train_arrays')
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    data = make_training_dict(nstars=40, max_offset=0.4)
    keys = list(data.keys())

    # The conversion accepts a dict, a pickle file or a directory of pickles.
    n = piff.aimodels.convert_training_data(data, out_dir)
    assert n == 40
    assert piff.aimodels.is_array_directory(out_dir)
    assert not piff.aimodels.is_array_directory('output')
    star = np.load(os.path.join(out_dir, 'star.npy'))
    star_piff = np.load(os.path.join(out_dir, 'star_piff.npy'))
    weight = np.load(os.path.join(out_dir, 'weight.npy'))
    offset = np.load(os.path.join(out_dir, 'offset.npy'))
    assert star.shape == star_piff.shape == weight.shape == (40, GRID_SIZE, GRID_SIZE)
    assert star.dtype == weight.dtype == offset.dtype == np.float32
    assert offset.shape == (40, 2)
    for i, key in enumerate(keys):
        np.testing.assert_array_equal(star[i], data[key]['star'])
        np.testing.assert_array_equal(star_piff[i], data[key]['starPiff'])
        np.testing.assert_array_equal(weight[i], data[key]['weight'])
    with open(os.path.join(out_dir, 'ids.txt')) as f:
        assert f.read().split() == keys

    merged_file, split_dir = write_training_files(data, os.path.join('output', 'aipsf_train'))
    out_dir2 = os.path.join('output', 'aipsf_train_arrays2')
    piff.aimodels.convert_training_data(merged_file, out_dir2)
    np.testing.assert_array_equal(np.load(os.path.join(out_dir2, 'star.npy')), star)
    np.testing.assert_array_equal(np.load(os.path.join(out_dir2, 'offset.npy')), offset)

    # The dataset read from the files gives the same samples and batches as the
    # dataset built from the records, in the order of the request.
    ds_mem = PSFDataset(data, use_weights=True, use_offsets=True)
    ds_dir = PSFDataset.from_directory(out_dir, use_weights=True)
    assert len(ds_dir) == len(ds_mem) == 40
    assert ds_dir.use_offsets
    indices = [17, 3, 39, 0, 3, 21]
    batch_mem = ds_mem.__getitems__(indices)
    batch_dir = ds_dir.__getitems__(indices)
    assert set(batch_dir.keys()) == set(batch_mem.keys()) == {'star', 'star_piff', 'weight',
                                                                'offset'}
    for key in batch_mem:
        assert batch_dir[key].shape == batch_mem[key].shape
        assert batch_dir[key].dtype == batch_mem[key].dtype
        np.testing.assert_array_equal(batch_dir[key].numpy(), batch_mem[key].numpy())
    for key in batch_mem:
        assert ds_dir[5][key].shape == ds_mem[5][key].shape
        np.testing.assert_array_equal(ds_dir[5][key].numpy(), ds_mem[5][key].numpy())

    # A pickled dataset (as sent to worker processes) holds the file names, not
    # the stamps, and reads the same batches.
    pickled = pickle_module.dumps(ds_dir)
    assert len(pickled) < star.nbytes // 10
    ds_copy = pickle_module.loads(pickled)
    np.testing.assert_array_equal(ds_copy.__getitems__(indices)['star'].numpy(),
                                  batch_mem['star'].numpy())

    # The dataloaders split and serve the stars in the same way from both.
    for num_workers in [0, 2]:
        loaders_mem = piff.aimodels.create_dataloaders(
            data, batch_size=8, val_fraction=0.25, shuffle=False, seed=7, num_workers=0,
            use_weights=True)
        loaders_dir = piff.aimodels.create_dataloaders(
            out_dir, batch_size=8, val_fraction=0.25, shuffle=False, seed=7,
            num_workers=num_workers, use_weights=True)
        for loader_mem, loader_dir in zip(loaders_mem, loaders_dir):
            assert len(loader_dir.dataset) == len(loader_mem.dataset)
            nbatch = 0
            for b_mem, b_dir in zip(loader_mem, loader_dir):
                for key in b_mem:
                    np.testing.assert_array_equal(b_dir[key].numpy(), b_mem[key].numpy())
                nbatch += 1
            assert nbatch == len(loader_mem)

    # Options that the directory cannot serve are errors.
    with np.testing.assert_raises(ValueError):
        PSFDataset.from_directory('output')
    out_dir3 = os.path.join('output', 'aipsf_train_arrays3')
    if os.path.exists(out_dir3):
        shutil.rmtree(out_dir3)
    piff.aimodels.convert_training_data(
        make_training_dict(nstars=10, with_weights=False, with_positions=False), out_dir3)
    assert not os.path.exists(os.path.join(out_dir3, 'weight.npy'))
    assert not os.path.exists(os.path.join(out_dir3, 'offset.npy'))
    ds3 = PSFDataset.from_directory(out_dir3)
    assert not ds3.use_offsets
    assert set(ds3[0].keys()) == {'star', 'star_piff'}
    with np.testing.assert_raises(ValueError):
        PSFDataset.from_directory(out_dir3, use_weights=True)
    with np.testing.assert_raises(ValueError):
        PSFDataset.from_directory(out_dir3, use_offsets=True)
    with np.testing.assert_raises(ValueError):
        piff.aimodels.convert_training_data({}, out_dir3)

    # The reference PSF model stamps are optional: without them the training
    # runs and the baseline loss histories are empty.
    os.remove(os.path.join(out_dir, 'star_piff.npy'))
    with np.testing.assert_raises(ValueError):
        PSFDataset.from_directory(out_dir, use_star_piff=True)
    assert set(PSFDataset.from_directory(out_dir, use_weights=True)[0].keys()) == {
        'star', 'weight', 'offset'}
    checkpoint_file = os.path.join('output', 'test_aipsf_trained_arrays.pth')
    config = {
        'input': {'file_name': out_dir, 'batch_size': 8, 'val_fraction': 0.25, 'seed': 7,
                  'num_workers': 0},
        'model': {'grid_size': GRID_SIZE, 'latent_dim': 4, 'hidden_channels': 2,
                  'zero_floor': False, 'centered': True},
        'training': {'epochs': 2, 'use_weights': True, 'fit_background': True,
                     'fit_background_mode': 'normalized', 'background_ridge': 1.,
                     'device': 'cpu'},
        'output': {'file_name': checkpoint_file},
    }
    torch.manual_seed(1234)
    history = piff.aimodels.train(config)
    assert len(history['loss_ae_train']) == 2 * 4
    assert len(history['loss_ae_val']) == 2 * 2
    assert np.all(np.isfinite(history['loss_ae_train']))
    assert history['loss_piff_train'] == []
    assert history['loss_piff_val'] == []
    net = piff.aimodels.load_autoencoder(checkpoint_file)
    assert net.centered
    assert net.training_config['input']['file_name'] == out_dir

    # The same training from the records gives the same losses.
    config2 = dict(config, input=dict(config['input'], file_name=merged_file))
    torch.manual_seed(1234)
    history2 = piff.aimodels.train(config2)
    np.testing.assert_allclose(history2['loss_ae_train'], history['loss_ae_train'], rtol=1.e-6)
    np.testing.assert_allclose(history2['loss_ae_val'], history['loss_ae_val'], rtol=1.e-6)
    assert len(history2['loss_piff_train']) == 2 * 4


@requires_torch
@timer
def test_solve_device():
    """Test that the nuisance fit done on another device than the one of the
    stamps (the route taken on devices without double precision) gives the same
    values and the same gradients.
    """
    from piff.aimodels.training import fit_amplitude_background

    torch.manual_seed(5)
    data = make_training_dict(nstars=12, pedestal=2.)
    ds = piff.aimodels.PSFDataset(data, use_weights=True)
    batch = ds.__getitems__(list(range(12)))
    star, weight = batch['star'], batch['weight']
    for mode in ['free', 'normalized']:
        for detach in [True, False]:
            results = []
            for solve_device in [None, 'cpu', torch.device('cpu')]:
                profile = batch['star_piff'].clone().requires_grad_(True)
                a, b = fit_amplitude_background(profile, star, weight, mode=mode,
                                                detach=detach, solve_device=solve_device)
                assert a.dtype == b.dtype == profile.dtype
                assert a.device == b.device == profile.device
                if detach:
                    assert not a.requires_grad
                    grad = None
                else:
                    (b**2).sum().backward()
                    grad = profile.grad.numpy().copy()
                results.append((a.detach().numpy(), b.detach().numpy(), grad))
            for a, b, grad in results[1:]:
                np.testing.assert_array_equal(a, results[0][0])
                np.testing.assert_array_equal(b, results[0][1])
                if grad is not None:
                    np.testing.assert_array_equal(grad, results[0][2])

    # On the GPU of Apple silicon, which has no double precision, the fit is done
    # on the CPU and agrees with the fit of the same stamps held on the CPU.
    if torch.backends.mps.is_available():
        profile = batch['star_piff']
        for mode in ['free', 'normalized']:
            a_cpu, b_cpu = fit_amplitude_background(profile, star, weight, mode=mode)
            a_mps, b_mps = fit_amplitude_background(profile.to('mps'), star.to('mps'),
                                                    weight.to('mps'), mode=mode)
            assert a_mps.device.type == 'mps'
            np.testing.assert_array_equal(a_mps.cpu().numpy(), a_cpu.numpy())
            np.testing.assert_array_equal(b_mps.cpu().numpy(), b_cpu.numpy())


if __name__ == '__main__':
    if torch is None:
        print('torch is not installed.  Skipping all aipsf training tests.')
    else:
        test_load_training_data()
        test_train_api()
        test_train_weighted()
        test_fit_background()
        test_shift_stamps()
        test_train_centered()
        test_train_config()
        test_array_directory()
        test_solve_device()
