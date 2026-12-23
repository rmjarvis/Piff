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
import pytest

from piff_test_helper import timer

# torch is an optional dependency of Piff.  All these tests need it.
try:
    import torch
except ImportError:
    torch = None

requires_torch = pytest.mark.skipif(torch is None, reason="torch is not installed")

GRID_SIZE = 25


def make_checkpoint(file_name, latent_dim=4, hidden_channels=2, seed=1234):
    """Make a small random-weight autoencoder and save it as a checkpoint file.
    """
    torch.manual_seed(seed)
    net = piff.aimodels.Conv2dAutoEncoder(grid_size=GRID_SIZE, latent_dim=latent_dim,
                                          hidden_channels=hidden_channels)
    net.eval()
    piff.aimodels.save_checkpoint(net, file_name)
    return net


def make_gaussian_star(sigma=1.2, flux=100., du=0.26, fpu=0., fpv=0., nside=GRID_SIZE,
                       noise=0., rng=None):
    """Make a Star instance filled with a Gaussian profile.
    """
    g = galsim.Gaussian(sigma=sigma, flux=flux)
    if noise == 0.:
        var = 1.e-6
    else:
        var = noise**2
    weight = galsim.Image(nside, nside, dtype=float, init_value=1./var, scale=du)
    star = piff.Star.makeTarget(x=nside/2, y=nside/2, u=fpu, v=fpv, scale=du,
                                stamp_size=nside, weight=weight)
    g.drawImage(star.image, method='no_pixel', use_true_center=False)
    if noise != 0.:
        gn = galsim.GaussianNoise(sigma=noise, rng=rng)
        star.image.addNoise(gn)
    return star


@requires_torch
@timer
def test_checkpoint_roundtrip():
    """Test that save_checkpoint/load_autoencoder preserve the network exactly.
    """
    os.makedirs('output', exist_ok=True)
    file_name = os.path.join('output', 'test_aipsf_ckpt.pth')

    latent_dim = 4
    hidden_channels = 2
    net = make_checkpoint(file_name, latent_dim=latent_dim, hidden_channels=hidden_channels)

    net2 = piff.aimodels.load_autoencoder(file_name)
    assert net2.grid_size == GRID_SIZE
    assert net2.latent_dim == latent_dim
    assert net2.hidden_channels == hidden_channels

    # The decoder outputs should be identical for the same latent vector.
    torch.manual_seed(42)
    z = torch.randn(1, latent_dim)
    with torch.no_grad():
        image1 = net.decoder(z).numpy()
        image2 = net2.decoder(z).numpy()
    np.testing.assert_array_equal(image1, image2)

    # And the encoder outputs should be identical for the same stamp.
    stamp = torch.rand(1, 1, GRID_SIZE, GRID_SIZE)
    stamp /= stamp.sum()
    with torch.no_grad():
        z1 = net.encoder(stamp).numpy()
        z2 = net2.encoder(stamp).numpy()
    np.testing.assert_array_equal(z1, z2)

    # The decoder output is normalized (SpatialSoftmax + ZeroFloor), so it
    # sums to 1 and has an exactly zero floor.
    np.testing.assert_allclose(np.sum(image1), 1., rtol=1.e-6)
    np.testing.assert_allclose(np.min(image1), 0., atol=1.e-12)
    assert net2.zero_floor is True
    assert net2.latent_norm is True
    # The network is centered by default, and no training record was given.
    assert net2.centered is True
    assert net2.training_config is None

    # The zero_floor=False / latent_norm=False variant (the pre-flag
    # architecture): strictly positive floor (softmax only).
    file_name2 = os.path.join('output', 'test_aipsf_ckpt_nofloor.pth')
    torch.manual_seed(1234)
    net3 = piff.aimodels.Conv2dAutoEncoder(grid_size=GRID_SIZE, latent_dim=latent_dim,
                                           hidden_channels=hidden_channels,
                                           zero_floor=False, latent_norm=False)
    net3.eval()
    piff.aimodels.save_checkpoint(net3, file_name2)
    net4 = piff.aimodels.load_autoencoder(file_name2)
    assert net4.zero_floor is False
    assert net4.latent_norm is False
    assert net4.centered is True
    with torch.no_grad():
        image3 = net4.decoder(z).numpy()
    assert np.min(image3) > 0.
    np.testing.assert_allclose(np.sum(image3), 1., rtol=1.e-6)

    # A checkpoint without the 'zero_floor'/'latent_norm' keys (written before
    # the flags existed) loads as the pre-flag architecture.
    legacy = torch.load(file_name2, map_location='cpu')
    del legacy['zero_floor']
    del legacy['latent_norm']
    del legacy['centered']
    file_name3 = os.path.join('output', 'test_aipsf_ckpt_legacy.pth')
    torch.save(legacy, file_name3)
    net5 = piff.aimodels.load_autoencoder(file_name3)
    assert net5.zero_floor is False
    assert net5.latent_norm is False
    # Likewise, a checkpoint without the 'centered' key was trained to
    # reproduce the stamps as cut.
    assert net5.centered is False

    # The centered flag and a record of the training configuration round trip.
    file_name4 = os.path.join('output', 'test_aipsf_ckpt_uncentered.pth')
    net6 = piff.aimodels.Conv2dAutoEncoder(grid_size=GRID_SIZE, latent_dim=latent_dim,
                                           hidden_channels=hidden_channels, centered=False)
    training_config = {'training': {'epochs': 3, 'use_weights': True, 'device': None},
                       'input': {'file_name': 'stars.pkl'}}
    piff.aimodels.save_checkpoint(net6, file_name4, training_config=training_config)
    net7 = piff.aimodels.load_autoencoder(file_name4)
    assert net7.centered is False
    assert net7.training_config == training_config


@requires_torch
@timer
def test_grid_sizes():
    """Test that the autoencoder geometry works for any odd grid_size.

    The two stride-2 encoder stages and the matching transposed convolutions
    of the decoder must map grid_size -> (grid_size-1)/2 -> ceil((grid_size-1)/4)
    and exactly back, for both parities of the intermediate size.
    """
    os.makedirs('output', exist_ok=True)

    for grid_size in [5, 7, 15, 17, 19, 21, 25, 31]:
        torch.manual_seed(1234)
        net = piff.aimodels.Conv2dAutoEncoder(grid_size=grid_size, latent_dim=4,
                                              hidden_channels=2)
        net.eval()

        # Forward pass roundtrips the stamp shape through the bottleneck.
        stamp = torch.rand(1, 1, grid_size, grid_size)
        stamp /= stamp.sum()
        with torch.no_grad():
            z = net.encoder(stamp)
            recon = net.decoder(z)
        assert z.shape == (1, 4)
        assert recon.shape == (1, 1, grid_size, grid_size)
        np.testing.assert_allclose(recon.numpy().sum(), 1., rtol=1.e-6)
        # Non-negative with an exactly zero floor (ZeroFloor projection).
        assert recon.min().item() >= 0.
        np.testing.assert_allclose(recon.numpy().min(), 0., atol=1.e-12)

    # And the full AIPSF path works with a non-default grid size.
    grid_size = 19
    file_name = os.path.join('output', 'test_aipsf_grid19.pth')
    torch.manual_seed(1234)
    net = piff.aimodels.Conv2dAutoEncoder(grid_size=grid_size, latent_dim=4,
                                          hidden_channels=2)
    net.eval()
    piff.aimodels.save_checkpoint(net, file_name)

    mod = piff.AIPSF(scale=0.26, model_file=file_name)
    assert mod.grid_size == grid_size
    star = make_gaussian_star(nside=grid_size)
    star = mod.initialize(star)
    star = mod.fit(star, draw_method='no_pixel')
    assert star.fit.params.shape == (4,)
    assert np.isfinite(star.fit.chisq)
    prof = mod.getProfile(star.fit.params)
    np.testing.assert_allclose(prof.flux, 1., rtol=1.e-6)


@requires_torch
@timer
def test_aipsf_model():
    """Test the basic AIPSF Model API: initialize, fit, getProfile, draw.
    """
    os.makedirs('output', exist_ok=True)
    file_name = os.path.join('output', 'test_aipsf_model.pth')

    latent_dim = 4
    make_checkpoint(file_name, latent_dim=latent_dim)

    du = 0.26
    mod = piff.AIPSF(scale=du, model_file=file_name, device='cpu')
    assert mod.grid_size == GRID_SIZE
    assert mod.latent_dim == latent_dim

    star = make_gaussian_star(du=du)
    input_flux = np.sum(star.image.array)

    star = mod.initialize(star)
    assert star.fit.params.shape == (latent_dim,)
    assert np.all(np.isfinite(star.fit.params))
    np.testing.assert_allclose(star.fit.flux, input_flux, rtol=1.e-8)

    # initialize stores the measured latents as scalar star properties, equal
    # to the initial fit params.  (This covers reserve stars, which only go
    # through initialize, never fit.)
    zmeas = np.array([star.data.properties['aipsf_zmeas_%d' % i] for i in range(latent_dim)])
    np.testing.assert_array_equal(zmeas, star.fit.params)

    star = mod.fit(star, draw_method='no_pixel')
    assert star.fit.params.shape == (latent_dim,)
    assert np.isfinite(star.fit.chisq)
    assert star.fit.chisq >= 0.
    assert star.fit.dof == GRID_SIZE**2 - latent_dim

    # fit() stores the per-star amplitude/background nuisance parameters.
    a = star.data.properties['aipsf_a']
    b = star.data.properties['aipsf_b']
    assert np.isfinite(a)
    assert np.isfinite(b)
    # They solve the weighted normal equations: the residual of a*psf + b is
    # orthogonal to the psf and to a constant.
    drawn = mod.draw(star)
    psf_unit = drawn.image.array.ravel() / star.fit.flux
    data, weight, _, _ = star.data.getDataVector()
    resid = data - a*psf_unit - b
    scale = np.sqrt(np.sum(weight * data**2) * np.sum(weight * psf_unit**2))
    assert abs(np.sum(weight * resid * psf_unit)) < 1.e-8 * scale
    assert abs(np.sum(weight * resid)) < 1.e-8 * np.sqrt(np.sum(weight * data**2) * np.sum(weight))

    # The encoder is deterministic, so fit after initialize gives the same params.
    star2 = mod.initialize(star)
    np.testing.assert_array_equal(star.fit.params, star2.fit.params)

    # getProfile returns a unit-flux GSObject.
    prof = mod.getProfile(star.fit.params)
    assert isinstance(prof, galsim.GSObject)
    np.testing.assert_allclose(prof.flux, 1., rtol=1.e-6)

    # draw uses the same profile, scaled by the fit flux.
    star3 = mod.draw(star)
    image = star.image.copy()
    prof.shift(star.fit.center).withFlux(star.fit.flux).drawImage(
        image, method='no_pixel', center=star.image_pos)
    np.testing.assert_allclose(star3.image.array, image.array, rtol=1.e-6)

    # background_fit_mode='normalized': one-parameter constrained fit, with
    # the amplitude tied to the background by the stamp sum.
    mod2 = piff.AIPSF(scale=du, model_file=file_name, background_fit_mode='normalized')
    star_n = mod2.initialize(make_gaussian_star(du=du))
    star_n = mod2.fit(star_n, draw_method='no_pixel')
    a2 = star_n.data.properties['aipsf_a']
    b2 = star_n.data.properties['aipsf_b']
    data_n, weight_n, _, _ = star_n.data.getDataVector()
    np.testing.assert_allclose(a2 + data_n.size*b2, np.sum(data_n), rtol=1.e-6)
    # The constrained residual is orthogonal to the basis q = 1 - N*psf.
    drawn_n = mod2.draw(star_n)
    psf_unit_n = drawn_n.image.array.ravel() / star_n.fit.flux
    q = 1. - data_n.size*psf_unit_n
    resid_n = data_n - a2*psf_unit_n - b2
    scale_q = np.sqrt(np.sum(weight_n*data_n**2) * np.sum(weight_n*q**2))
    assert abs(np.sum(weight_n*resid_n*q)) < 1.e-8 * scale_q


@requires_torch
@timer
def test_single_image():
    """Test a full fit through the config-driven path: AIPSF model + Polynomial interp,
    followed by a write/read round trip.
    """
    os.makedirs('output', exist_ok=True)
    file_name = os.path.join('output', 'test_aipsf_single.pth')
    psf_file = os.path.join('output', 'test_aipsf_psf.fits')

    latent_dim = 4
    make_checkpoint(file_name, latent_dim=latent_dim)

    du = 0.26
    rng = galsim.BaseDeviate(1234)
    np_rng = np.random.RandomState(1234)

    # A grid of stars with slowly varying sigma across the field.
    stars = []
    for fpu in np.linspace(-1., 1., 3):
        for fpv in np.linspace(-1., 1., 3):
            sigma = 1.2 + 0.1*fpu - 0.05*fpv
            flux = 100. + 100*np_rng.rand()
            stars.append(make_gaussian_star(sigma=sigma, flux=flux, du=du, fpu=fpu, fpv=fpv,
                                            noise=0.1, rng=rng))

    config = {
        'type': 'Simple',
        'model': {
            'type': 'AIPSF',
            'scale': du,
            'model_file': file_name,
        },
        'interp': {
            'type': 'Polynomial',
            'order': 1,
        },
        'max_iter': 3,
    }
    psf = piff.PSF.process(config)
    assert type(psf.model) is piff.AIPSF
    assert type(psf.interp) is piff.Polynomial

    psf.set_context(wcs={0: galsim.PixelScale(du)})
    psf.fit(stars, logger=None)

    # After the fit, star.fit.params holds the *interpolated* latents (the
    # interpolation step replaces the measured values), while the measured
    # (encoder) latents are preserved as the 'aipsf_zmeas_{i}' properties.
    for s in psf.stars:
        zmeas = np.array([s.data.properties['aipsf_zmeas_%d' % i] for i in range(latent_dim)])
        zenc, _ = psf.model._encode(s)
        np.testing.assert_array_equal(zmeas, zenc)
        # With noisy stars and a field-varying PSF, the order-1 polynomial
        # cannot pass exactly through the measured latents of every star.
        assert not np.array_equal(zmeas, s.fit.params)

    # Draw the PSF at a new location.
    target = piff.Star.makeTarget(x=GRID_SIZE/2, y=GRID_SIZE/2, u=0.3, v=-0.2, scale=du,
                                  stamp_size=GRID_SIZE)
    test_star = psf.drawStar(target)
    assert np.all(np.isfinite(test_star.image.array))
    assert test_star.fit.params.shape == (latent_dim,)

    # Round trip through a file.
    # Note: the checkpoint file is not embedded in the output file, so reading the
    # PSF back requires the checkpoint file to still exist at the same path.
    psf.write(psf_file)
    psf2 = piff.read(psf_file)
    assert type(psf2.model) is piff.AIPSF
    assert type(psf2.interp) is piff.Polynomial
    assert psf2.model.grid_size == GRID_SIZE
    assert psf2.model.latent_dim == latent_dim

    test_star2 = psf2.drawStar(target)
    np.testing.assert_allclose(test_star2.fit.params, test_star.fit.params, rtol=1.e-6)
    np.testing.assert_allclose(test_star2.image.array, test_star.image.array, rtol=1.e-6)
    # The background_fit_mode kwarg survives the write/read roundtrip.
    assert psf2.model.background_fit_mode == 'free'


@requires_torch
@timer
def test_latent_errors():
    """Test the propagation of the pixel noise to the latent parameters.
    """
    os.makedirs('output', exist_ok=True)
    file_name = os.path.join('output', 'test_aipsf_errors.pth')
    latent_dim = 4
    make_checkpoint(file_name, latent_dim=latent_dim)

    du = 0.26
    noise = 0.5
    rng = galsim.BaseDeviate(4321)
    mod = piff.AIPSF(scale=du, model_file=file_name)
    assert mod.latent_errors == 'jacobian'

    star = make_gaussian_star(du=du, noise=noise, rng=rng)
    star = mod.initialize(star)
    var = star.fit.params_var
    assert var is not None
    assert var.shape == (latent_dim,)
    assert np.all(np.isfinite(var))
    assert np.all(var > 0.)

    # The variance scales as the pixel variance: doubling the weight halves it.
    weight2 = galsim.Image(star.data.weight.array * 2., wcs=star.data.weight.wcs,
                           bounds=star.data.weight.bounds, copy=True)
    star2 = piff.Star(star.data.withNew(weight=weight2), piff.StarFit(None, flux=1.))
    star2 = mod.initialize(star2)
    np.testing.assert_allclose(star2.fit.params_var, var / 2., rtol=1.e-6)

    # Masked pixels (zero weight) do not contribute.
    weight3 = star.data.weight.copy()
    weight3.array[:5, :] = 0.
    star3 = piff.Star(star.data.withNew(weight=weight3), piff.StarFit(None, flux=1.))
    star3 = mod.initialize(star3)
    assert np.all(star3.fit.params_var <= var)

    # fit keeps the variance estimated by initialize.
    star_fit = mod.fit(star, draw_method='no_pixel')
    np.testing.assert_array_equal(star_fit.fit.params_var, var)
    # And estimates it if missing.
    star_fit2 = mod.fit(piff.Star(star.data, piff.StarFit(None, flux=1.)), draw_method='no_pixel')
    np.testing.assert_allclose(star_fit2.fit.params_var, var, rtol=1.e-6)

    # Compare with a Monte-Carlo estimate: encode many noise realizations of the same
    # (noiseless) star and take the sample variance of the latents.  The propagation is
    # to first order, so the comparison uses a noise small compared with the star
    # (1% of its peak value); at the noise level used above (about 70% of the peak)
    # the encoder is not linear over the noise and the two estimates differ.
    noise = 0.01
    clean = make_gaussian_star(du=du, noise=0.)
    weight_mc = galsim.Image(np.full(clean.image.array.shape, 1./noise**2),
                             wcs=clean.data.weight.wcs, bounds=clean.image.bounds, copy=True)
    clean = piff.Star(clean.data.withNew(weight=weight_mc), clean.fit)
    clean_arr = clean.image.array.copy()
    nreal = 400
    zs = []
    for i in range(nreal):
        s = make_gaussian_star(du=du, noise=0.)
        s.image.array[:] = clean_arr
        s.image.addNoise(galsim.GaussianNoise(sigma=noise, rng=rng))
        z, _ = mod._encode(s)
        zs.append(z)
    mc_var = np.var(np.array(zs), axis=0)
    jac_var = mod.initialize(clean).fit.params_var
    print('MC variance = ', mc_var)
    print('Jacobian variance = ', jac_var)
    # The MC has 400 realizations (7% on a variance), so only ask for rough agreement.
    np.testing.assert_allclose(jac_var, mc_var, rtol=0.3)

    # latent_errors='none' leaves params_var unset, and the option round trips.
    mod_none = piff.AIPSF(scale=du, model_file=file_name, latent_errors='none')
    star_none = mod_none.initialize(make_gaussian_star(du=du, noise=0.5, rng=rng))
    assert star_none.fit.params_var is None
    star_none = mod_none.fit(star_none, draw_method='no_pixel')
    assert star_none.fit.params_var is None
    assert mod_none.kwargs['latent_errors'] == 'none'
    with np.testing.assert_raises(ValueError):
        piff.AIPSF(scale=du, model_file=file_name, latent_errors='banana')


@requires_torch
@timer
def test_pixel_frame():
    """Test that the model is rendered in the pixel frame whatever the star WCS is.
    """
    os.makedirs('output', exist_ok=True)
    file_name = os.path.join('output', 'test_aipsf_frame.pth')
    make_checkpoint(file_name)

    du = 0.26
    rng = galsim.BaseDeviate(2468)
    mod = piff.AIPSF(scale=du, model_file=file_name)

    # Reference star with a plain pixel scale.
    star = make_gaussian_star(du=du, noise=0.3, rng=rng)
    star = mod.fit(mod.initialize(star), draw_method='no_pixel')
    drawn = mod.draw(star).image.array

    # The same stamp with a rotated and slightly stretched WCS (e.g. a focal-plane
    # transform of a rotated chip).
    wcs = galsim.JacobianWCS(0., 1.05*du, -du, 0.)
    image = galsim.Image(star.image.array.copy(), wcs=wcs, bounds=star.image.bounds)
    weight = galsim.Image(star.data.weight.array.copy(), wcs=wcs, bounds=star.image.bounds)
    data = piff.StarData(image, star.image_pos, weight=weight, field_pos=galsim.PositionD(3., 4.))
    star_rot = piff.Star(data, piff.StarFit(None, flux=1.))
    star_rot = mod.fit(mod.initialize(star_rot), draw_method='no_pixel')

    # Same latents, same chisq, same rendered stamp, and the drawn star keeps its WCS.
    np.testing.assert_array_equal(star_rot.fit.params, star.fit.params)
    np.testing.assert_allclose(star_rot.fit.chisq, star.fit.chisq, rtol=1.e-8)
    drawn_rot = mod.draw(star_rot)
    np.testing.assert_allclose(drawn_rot.image.array, drawn, rtol=1.e-8)
    assert drawn_rot.image.wcs == wcs
    # The interpolation coordinates come from the WCS, not from the pixel frame.
    assert star_rot.data['u'] == 3. and star_rot.data['v'] == 4.

    # copy_image=False draws into the star image itself.
    star_rot2 = mod.draw(star_rot, copy_image=False)
    np.testing.assert_allclose(star_rot.image.array, drawn, rtol=1.e-8)
    np.testing.assert_allclose(star_rot2.image.array, drawn, rtol=1.e-8)


@requires_torch
@timer
def test_gp_interp():
    """Test a fit with the GP interpolator, which uses the latent uncertainties.
    """
    os.makedirs('output', exist_ok=True)
    file_name = os.path.join('output', 'test_aipsf_gp.pth')
    latent_dim = 4
    make_checkpoint(file_name, latent_dim=latent_dim)

    du = 0.26
    rng = galsim.BaseDeviate(1357)
    np_rng = np.random.RandomState(1357)
    stars = []
    for fpu in np.linspace(-1., 1., 4):
        for fpv in np.linspace(-1., 1., 4):
            sigma = 1.2 + 0.1*fpu - 0.05*fpv
            flux = 100. + 100*np_rng.rand()
            stars.append(make_gaussian_star(sigma=sigma, flux=flux, du=du, fpu=fpu, fpv=fpv,
                                            noise=0.1, rng=rng))

    config = {
        'type': 'Simple',
        'model': {'type': 'AIPSF', 'scale': du, 'model_file': file_name},
        'interp': {'type': 'GP', 'optimizer': 'none', 'kernel': 'RBF(1.)',
                   'white_noise': 0.01},
        'max_iter': 3,
    }
    psf = piff.PSF.process(config)
    assert type(psf.interp) is piff.GPInterp
    psf.set_context(wcs={0: galsim.PixelScale(du)})
    psf.fit(stars, logger=None)

    # The latent uncertainties were used as the GP errors (in quadrature with the
    # white noise).
    assert psf.interp._y_err.shape[1] == latent_dim
    assert np.all(psf.interp._y_err > 0.01)
    for s in psf.stars:
        assert s.fit.params_var is not None
        assert np.all(np.isfinite(s.fit.params))

    target = piff.Star.makeTarget(x=GRID_SIZE/2, y=GRID_SIZE/2, u=0.3, v=-0.2, scale=du,
                                  stamp_size=GRID_SIZE)
    test_star = psf.drawStar(target)
    assert np.all(np.isfinite(test_star.image.array))

    # Without latent errors, the white noise is the only noise term; still works.
    config['model']['latent_errors'] = 'none'
    psf2 = piff.PSF.process(config)
    psf2.set_context(wcs={0: galsim.PixelScale(du)})
    psf2.fit(stars, logger=None)
    assert np.all(psf2.interp._y_err == 0.01)
    test_star2 = psf2.drawStar(target)
    assert np.all(np.isfinite(test_star2.image.array))


@requires_torch
@timer
def test_errors():
    """Test that invalid inputs raise appropriate errors.
    """
    os.makedirs('output', exist_ok=True)
    file_name = os.path.join('output', 'test_aipsf_err.pth')
    make_checkpoint(file_name)

    # model_file is required.
    with np.testing.assert_raises(ValueError):
        piff.AIPSF(scale=0.26, model_file=None)

    # Missing file.
    with np.testing.assert_raises(FileNotFoundError):
        piff.AIPSF(scale=0.26, model_file='no_such_file.pth')

    # A checkpoint without the architecture metadata is invalid.
    torch.manual_seed(1234)
    net = piff.aimodels.Conv2dAutoEncoder(grid_size=GRID_SIZE, latent_dim=4, hidden_channels=2)
    bad_file = os.path.join('output', 'test_aipsf_bad1.pth')
    torch.save({'model_state_dict': net.state_dict()}, bad_file)
    with np.testing.assert_raises(ValueError):
        piff.AIPSF(scale=0.26, model_file=bad_file)

    # A raw state_dict is also invalid.
    bad_file2 = os.path.join('output', 'test_aipsf_bad2.pth')
    torch.save(net.state_dict(), bad_file2)
    with np.testing.assert_raises(ValueError):
        piff.AIPSF(scale=0.26, model_file=bad_file2)

    # Only odd grid sizes >= 5 are supported.
    with np.testing.assert_raises(ValueError):
        piff.aimodels.Conv2dAutoEncoder(grid_size=24, latent_dim=4, hidden_channels=2)
    with np.testing.assert_raises(ValueError):
        piff.aimodels.Conv2dAutoEncoder(grid_size=3, latent_dim=4, hidden_channels=2)

    # Invalid background_fit_mode.
    with np.testing.assert_raises(ValueError):
        piff.AIPSF(scale=0.26, model_file=file_name, background_fit_mode='banana')

    mod = piff.AIPSF(scale=0.26, model_file=file_name)

    # Wrong stamp size.
    star = make_gaussian_star(nside=21)
    with np.testing.assert_raises(ValueError):
        mod.initialize(star)

    # Non-finite pixel values.
    star = make_gaussian_star()
    star.image.array[12, 12] = np.nan
    with np.testing.assert_raises(ValueError):
        mod.initialize(star)

    # Non-positive total flux.
    star = make_gaussian_star()
    star.image.array[:, :] = 0.
    with np.testing.assert_raises(ValueError):
        mod.initialize(star)


if __name__ == '__main__':
    if torch is None:
        print('torch is not installed.  Skipping all aipsf tests.')
    else:
        test_checkpoint_roundtrip()
        test_grid_sizes()
        test_aipsf_model()
        test_single_image()
        test_latent_errors()
        test_pixel_frame()
        test_gp_interp()
        test_errors()
