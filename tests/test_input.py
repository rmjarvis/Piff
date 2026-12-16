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

from __future__ import print_function
import os
import shutil
from unittest import mock
import galsim
import galsim.roman
import numpy as np
import fitsio
import piff
import pytest
import pyarrow
import pyarrow.parquet

from piff.util import make_flat
from piff_test_helper import get_script_name, timer, CaptureLog

@pytest.fixture(scope="module", autouse=True)
def setup():
    """Make sure the images and catalogs that we'll use throughout this module are done first.
    """
    dir = os.path.dirname(os.path.realpath(__file__))
    config_file_name = os.path.join(dir, 'input', 'make_input.yaml')
    gs_config = galsim.config.ReadConfig(config_file_name)[0]
    gs_config['output']['dir'] = os.path.join(dir, 'input')
    galsim.config.BuildFiles(2, galsim.config.CopyConfig(gs_config))

    # For the third file, add in a real wcs and ra, dec to the output catalog.
    gs_config['image']['wcs'] = {
        'type': 'Tan',
        'dudx': 0.27,
        'dudy': 0.01,
        'dvdx': -0.02,
        'dvdy': 0.26,
        'ra': '6 hours',
        'dec': '-30 degrees',
    }
    gs_config['output']['truth']['columns']['ra'] = '$wcs.toWorld(image_pos).ra / galsim.hours'
    gs_config['output']['truth']['columns']['dec'] = '$wcs.toWorld(image_pos).dec / galsim.degrees'
    galsim.config.BuildFiles(1, galsim.config.CopyConfig(gs_config), file_num=2)

    cat_file_name = os.path.join(dir, 'input', 'test_input_cat_00.fits')
    data = fitsio.read(cat_file_name)
    sky = np.mean(data['sky'])
    gain = np.mean(data['gain'])
    print('sky, gain = ',sky,gain)
    satur = 1890  # Exactly 1 star has a pixel > 1890, so pretend this is the saturation level.

    # Make a copy of the input catalog with a different suffix.
    shutil.copy(cat_file_name, cat_file_name.replace('.fits', '.fit'))

    # Also make a version in parquet. (Both with standard and altername suffix.)
    pqname = cat_file_name.replace('.fits', '.parquet')
    tab = pyarrow.table({key:data[key].astype(float) for key in data.dtype.names})
    pyarrow.parquet.write_table(tab, pqname)
    shutil.copy(pqname, pqname.replace('.parquet', '.pq'))

    # Write a sky image file
    sky_im = galsim.Image(1024,1024, init_value=sky)
    sky_im.write(os.path.join(dir, 'input', 'test_input_sky_00.fits.fz'))

    # Add two color columns to first catalog file
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(234)
    gr_color = rng1.uniform(0.,1.,100)
    rz_color = rng2.uniform(0.,1.,100)
    sed_names = np.array([
        b'xsl_spectrum_X0529_merged.fits',      # F
        b'xsl_spectrum_X0203_merged.fits',      # G
        b'xsl_spectrum_X0066_merged_scl.fits',  # K
        b'xsl_spectrum_X0527_merged.fits',      # M
    ])
    sed_file = np.resize(sed_names, 100)
    sed_labels = np.array(['F', 'G', 'K', 'M'])
    sed_label = np.resize(sed_labels, 100)
    print('gr_color, rz_color = ', gr_color[:10], rz_color[:10])
    with fitsio.FITS(cat_file_name, 'rw') as f:
        f[1].insert_column('gr_color', gr_color)
        f[1].insert_column('rz_color', rz_color)
        f[1].insert_column('sed_file', sed_file)
        f[1].insert_column('sed_label', sed_label)

    sed_map_file = os.path.join(dir, 'input', 'test_sed_map.yaml')
    with open(sed_map_file, 'w') as f:
        f.write("F: xsl_spectrum_X0529_merged.fits\n")
        f.write("G: xsl_spectrum_X0203_merged.fits\n")
        f.write("K: xsl_spectrum_X0066_merged_scl.fits\n")
        f.write("M: xsl_spectrum_X0527_merged.fits\n")
    sed_bad_map_file = os.path.join(dir, 'input', 'test_sed_bad_map.yaml')
    with open(sed_bad_map_file, 'w') as f:
        f.write("- xsl_spectrum_X0529_merged.fits\n")
        f.write("- xsl_spectrum_X0203_merged.fits\n")

    # Add some header values to the first one.
    # Also add some alternate weight and badpix maps to enable some edge-case tests
    image_file = os.path.join(dir, 'input', 'test_input_image_00.fits')
    with fitsio.FITS(image_file, 'rw') as f:
        f[0].write_key('SKYLEVEL', sky, 'sky level')
        f[0].write_key('GAIN_A', gain, 'gain')
        f[0].write_key('SATURAT', satur, 'saturation level')
        f[0].write_key('NOISE', 34, 'noise level')
        f[0].write_key('RA', '06:00:00', 'telescope ra')
        f[0].write_key('DEC', '-30:00:00', 'telescope dec')
        wt = f[1].read().copy()
        wt[:,:] = 0
        f.write(wt) # hdu = 3
        wt[:,:] = -1.
        f.write(wt) # hdu = 4
        bp = f[2].read().copy()
        bp = bp.astype(np.int32)
        bp[:,:] = 32768
        f.write(bp) # hdu = 5
        bp[:,:] = -32768
        f.write(bp) # hdu = 6
        bp[:,:] = 16
        f.write(bp) # hdu = 7
        wt[:,:] = 1.
        wt[::2,:] = 0   # Even cols
        f.write(wt) # hdu = 8
        bp[:,:] = 0
        bp[1::2,:] = 16 # Odd cols
        f.write(bp) # hdu = 9
        wtx = f[1].read().copy()
        var = 1/wtx + (f[0].read() - sky) / gain
        f.write(var) # hdu = 10
        imz = f[0].read().copy()
        imz[bp != 0] = 0
        f.write(imz) # hdu = 11

    weight_file = os.path.join(dir, 'input', 'test_input_weight_00.fits')
    with fitsio.FITS(weight_file, 'rw', clobber=True) as f:
        # hdu 0 here is equivalent to hdu 10 above.
        f.write(var)
        # hdu 1 here is equivalent to hdu 8 above.
        f.write(wt)

    badpix_file = os.path.join(dir, 'input', 'test_input_badpix_00.fits')
    with fitsio.FITS(badpix_file, 'rw', clobber=True) as f:
        # hdu 0 here is equivalent to hdu 9 above.
        f.write(bp)

@timer
def test_basic():
    """Test the (usual) basic kind of input field without too many bells and whistles.
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    dir = 'input'
    image_file = 'test_input_image_00.fits'
    cat_file = 'test_input_cat_00.fits'

    # Simple with one image, cat
    config = {
                'dir' : dir,
                'image_file_name' : image_file,
                'cat_file_name': cat_file
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    # Raw image results support both tuple unpacking and access by field name.
    raw_data = input.getRawImageData(0)
    assert isinstance(raw_data, piff.RawImageData)
    image, weight, image_pos, extra_props, gain_image = raw_data
    assert raw_data.image is image
    assert raw_data.weight is weight
    assert raw_data.image_pos is image_pos
    assert raw_data.extra_props is extra_props
    assert raw_data.gain_image is gain_image is None
    assert len(image_pos) == 100

    # Check alternate file suffix for catalog.
    config['cat_file_name'] = 'test_input_cat_00.fit'
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image_pos2 = input.getRawImageData(0).image_pos
    np.testing.assert_array_equal(image_pos, image_pos2)

    # Check parquet files
    config['cat_file_name'] = 'test_input_cat_00.parquet'
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image_pos2 = input.getRawImageData(0).image_pos
    np.testing.assert_array_equal(image_pos, image_pos2)

    config['cat_file_name'] = 'test_input_cat_00.pq'
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image_pos2 = input.getRawImageData(0).image_pos
    np.testing.assert_array_equal(image_pos, image_pos2)

    config['cat_file_name'] = 'test_input_cat_00.invalid'
    with np.testing.assert_raises(ValueError):
        input = piff.InputFiles(config, logger=logger)

    # Can omit the dir and just include it in the file names
    config = {
                'image_file_name' : os.path.join(dir,image_file),
                'cat_file_name': os.path.join(dir,cat_file)
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image_pos = input.getRawImageData(0).image_pos
    assert len(image_pos) == 100

    # 3 images in a list
    image_files = [ 'test_input_image_%02d.fits'%k for k in range(3) ]
    cat_files = [ 'test_input_cat_%02d.fits'%k for k in range(3) ]
    config = {
                'dir' : dir,
                'image_file_name' : image_files,
                'cat_file_name': cat_files
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 3
    for i in range(3):
        image_pos = input.getRawImageData(i).image_pos
        assert len(image_pos) == 100

    # Again without dir.
    image_files = [ 'input/test_input_image_%02d.fits'%k for k in range(3) ]
    cat_files = [ 'input/test_input_cat_%02d.fits'%k for k in range(3) ]
    config = {
                'image_file_name' : image_files,
                'cat_file_name': cat_files
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 3
    for i in range(3):
        image_pos = input.getRawImageData(i).image_pos
        assert len(image_pos) == 100

    # 3 images using glob
    image_files = 'test_input_image_*.fits'
    cat_files = 'test_input_cat_*.fits'
    config = {
                'dir' : dir,
                'image_file_name' : image_files,
                'cat_file_name': cat_files
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 3
    for i in range(3):
        image_pos = input.getRawImageData(i).image_pos
        assert len(image_pos) == 100

    # Filename shorthand must follow the same per-image parsing as explicit dicts.
    file_keys = ['image_file_name', 'cat_file_name', 'weight_file_name',
                 'badpix_file_name', 'sky_file_name']
    base = {
        'image': {'type': 'List_str', 'items': ['input/test_input_image_%02d.fits' % i
                                          for i in range(2)]},
        'cat': {'type': 'List_str', 'items': ['input/test_input_cat_%02d.fits' % i
                                        for i in range(2)]},
        'sky': 'input/test_input_sky_00.fits.fz',
        'pixel_scale': {'type': 'List_float', 'items': [0.2, 0.3]},
    }
    targets = ['image', 'cat', 'image', 'image', 'sky']
    reference_config = {'nimages': 2, 'weight_ext': 1, 'badpix_ext': 2}
    reference_config['wcs'] = {'type': 'PixelScale', 'scale': '$@pixel_scale'}
    for key, target in zip(file_keys, targets):
        reference_config[key] = {'type': 'Current', 'key': target}
    reference = piff.InputFiles(reference_config, base=base, logger=logger)
    assert reference.getWCS(logger) == {0: galsim.PixelScale(0.2), 1: galsim.PixelScale(0.3)}
    for prefix in ['@', '$@']:
        print('prefix = ',prefix)
        shorthand_config = reference_config.copy()
        for key, target in zip(file_keys, targets):
            shorthand_config[key] = prefix + target
        print('shorthand_config = ',shorthand_config)
        shorthand = piff.InputFiles(shorthand_config, base=base, logger=logger)
        assert shorthand.getWCS(logger) == reference.getWCS(logger)
        print('shorthand = ',shorthand)
        print('image_file_name = ',shorthand.image_file_name, reference.image_file_name)
        assert shorthand.image_file_name == reference.image_file_name
        assert shorthand.cat_file_name == reference.cat_file_name
        assert shorthand.image_file_name[0] != shorthand.image_file_name[1]
        for image_num in range(2):
            image, weight, positions, _, _ = shorthand.getRawImageData(image_num)
            ref_image, ref_weight, ref_positions, _, _ = reference.getRawImageData(image_num)
            np.testing.assert_array_equal(image.array, ref_image.array)
            np.testing.assert_array_equal(weight.array, ref_weight.array)
            assert positions == ref_positions

    # Can limit the number of stars
    # *** The next bit is now deprecated.
    #     input.nstars still works with the old per-catalog behavior, but is deprecated
    #     in favor of the new select.nstars with (IMO) better semantics.
    config['nstars'] = 37
    with CaptureLog() as cl:
        input = piff.InputFiles(config, logger=cl.logger)
    assert "input.nstars is deprecated" in cl.output
    assert input.nimages == 3
    for i in range(3):
        image_pos = input.getRawImageData(i).image_pos
        assert len(image_pos) == 37

    # input.nstars can still vary by image with the old per-catalog behavior.
    config['nstars'] = '$0 if @image_num == 1 else 20 if @image_num == 2 else 40'
    input = piff.InputFiles(config)
    assert input.nimages == 3
    for i in range(3):
        image_pos = input.getRawImageData(i).image_pos
        if i == 0:
            assert len(image_pos) == 40
        elif i == 1:
            assert len(image_pos) == 0
        else:
            assert len(image_pos) == 20

    # Legacy behavior: input.nstars acts before later selection/reserve logic.
    select_config = {'reserve_frac': 0.2}
    config['use_partial'] = True
    config['ra'] = 6.0
    config['dec'] = -30.0
    input = piff.InputFiles(config)
    assert input.nimages == 3
    stars = input.makeStars(logger=logger)
    select = piff.FlagSelect(select_config, logger=logger)
    select.reserveStars(stars, logger=logger)
    assert len(stars) == 60
    assert len([s for s in stars if s.chipnum == 0]) == 40
    assert len([s for s in stars if s.chipnum == 1]) == 0
    assert len([s for s in stars if s.chipnum == 2]) == 20
    reserve_stars = [s for s in stars if s.is_reserve]
    assert len(reserve_stars) == 12
    assert len([s for s in reserve_stars if s['chipnum'] == 0]) == 8
    assert len([s for s in reserve_stars if s['chipnum'] == 1]) == 0
    assert len([s for s in reserve_stars if s['chipnum'] == 2]) == 4

    config.pop('nstars')
    config['ra'] = 6.0
    config['dec'] = -30.0
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 3
    objects = input.makeStars(logger=logger)
    assert len(objects) > 100

    # Now the new select.nstars tests.
    # select.nstars applies globally after the selection cuts, which is more intuitive than
    # setting a number for each input file when there are multiple catalogs.
    # It also selects the N highest-S/N stars after doing all other selection/rejections steps.
    # These are going to be the best subset to use for PSF estimation.
    select_config = {'nstars': 37, 'max_snr_weight': 1.e9}
    stars = piff.Select.process(select_config, objects, logger=logger)
    assert len(stars) == 37
    snr_list = np.array([piff.util.calculateSNR(obj.image, obj.weight) for obj in objects])
    selected_snr = np.array([piff.util.calculateSNR(star.image, star.weight) for star in stars])
    cutoff = np.min(selected_snr)
    assert np.count_nonzero(snr_list > cutoff) < len(stars)
    assert np.count_nonzero(snr_list >= cutoff) >= len(stars)

    # The nstars limit is applied after other selection cuts.
    select_config = {'min_snr': 35, 'max_snr_weight': 1.e9, 'nstars': 12}
    stars = piff.Select.process(select_config, objects, logger=logger)
    assert len(stars) == 12
    allowed = [obj for obj in objects if piff.util.calculateSNR(obj.image, obj.weight) >= 35]
    snr_list = np.array([piff.util.calculateSNR(obj.image, obj.weight) for obj in allowed])
    selected_snr = np.array([piff.util.calculateSNR(star.image, star.weight) for star in stars])
    cutoff = np.min(selected_snr)
    assert np.count_nonzero(snr_list > cutoff) < len(stars)
    assert np.count_nonzero(snr_list >= cutoff) >= len(stars)

    # nstars ranking should use unclipped S/N even when max_snr_weight clips the fit weighting.
    objects2 = input.makeStars(logger=logger)
    snr_list2 = np.array([piff.util.calculateSNR(obj.image, obj.weight) for obj in objects2])
    select_config = {'nstars': 12, 'max_snr_weight': 20}
    stars = piff.Select.process(select_config, objects2, logger=logger)
    assert len(stars) == 12
    expected = np.sort(np.sort(snr_list2)[::-1][:12])
    selected_raw = np.sort(np.array([star['raw_snr'] for star in stars]))
    np.testing.assert_allclose(selected_raw, expected)
    assert np.allclose([star['snr'] for star in stars], 20)

    # Negative nstars is invalid (checked when the nstars logic is used).
    with np.testing.assert_raises(ValueError):
        piff.Select.process({'nstars': -1}, objects, logger=logger)

    # If no stars, raise error
    # (normally because all stars have errors, but easier to just limit to 0 to test this.)
    with np.testing.assert_raises(RuntimeError):
        piff.Select.process({'nstars': 0}, objects, logger=logger)

    # The base Select parameters can also use ParseValue/Current semantics with the full base.
    config = {
        'min_snr_cut': 35,
        'half_nkeep': 6,
        'select': {
            'type': 'Flag',
            'min_snr': '@min_snr_cut',
            'max_snr_weight': '$10 ** 9',
            'nstars': '$@half_nkeep * 2',
        },
    }
    stars = piff.Select.process(config['select'], objects, base=config, logger=logger)
    assert len(stars) == 12
    snr_list = np.array([piff.util.calculateSNR(obj.image, obj.weight) for obj in allowed])
    selected_snr = np.array([piff.util.calculateSNR(star.image, star.weight) for star in stars])
    cutoff = np.min(selected_snr)
    assert np.count_nonzero(snr_list > cutoff) < len(stars)
    assert np.count_nonzero(snr_list >= cutoff) >= len(stars)


@timer
def test_extensions():
    """Test various aspects of accessing FITS extensions, including accessing them  by name.
    """
    # Write named extensions with known values to test extension selection, sky subtraction,
    # and bad-pixel masking.
    from astropy.io import fits
    file_name = os.path.join('output', 'input_extensions.fits')
    science = np.arange(64 * 64, dtype=float).reshape(64, 64)
    sky = np.full_like(science, 2.0)
    mask = np.zeros(science.shape, dtype=np.int16)
    mask[15, 15] = 1
    catalog = np.array([(16.0, 16.0), (32.0, 32.0)], dtype=[('x', float), ('y', float)])
    with fitsio.FITS(file_name, 'rw', clobber=True) as f:
        f.write(science, extname='SCI', header={'GS_WCS': 'PixelScale', 'GS_SCALE': 0.4})
        f.write(science + 10, extname='SCI2',
                header={'GS_WCS': 'PixelScale', 'GS_SCALE': 0.7})
        f.write(np.full_like(science, 5.0), extname='WEIGHT')
        f.write(mask, extname='MASK')
        f.write(sky, extname='SKY')
        f.write(catalog, extname='CAT')
    config = {
        'image_file_name': file_name,
        'cat_file_name': file_name,
        'sky_file_name': file_name,
        'image_ext': 0,
        'weight_ext': 2,
        'badpix_ext': 3,
        'sky_ext': 4,
        'cat_ext': 5,
    }

    # Extensions can be selected by either number or name.
    names = ['SCI', 'WEIGHT', 'MASK', 'SKY', 'CAT']
    keys = ['image_ext', 'weight_ext', 'badpix_ext', 'sky_ext', 'cat_ext']
    for named in [False, True]:
        current = dict(config)
        if named:
            current.update(zip(keys, names))
        handler = piff.InputFiles(current)
        image, weight, positions, _, _ = handler.getRawImageData(0)
        np.testing.assert_array_equal(image.array, science - sky)
        np.testing.assert_array_equal(weight.array, np.where(mask, 0, 5))
        assert positions == [galsim.PositionD(16, 16), galsim.PositionD(32, 32)]
        assert handler.getWCS()[0] == galsim.PixelScale(0.4)

    # A sky extension without a filename selects the sky plane in the science file.
    current = dict(config)
    current.pop('sky_file_name')
    handler = piff.InputFiles(current)
    raw_data = handler.getRawImageData(0)
    image = raw_data.image
    weight = raw_data.weight
    np.testing.assert_array_equal(image.array, science - sky)
    np.testing.assert_array_equal(weight.array, np.where(mask, 0, 5))

    # The old names for *_ext was *_hdu. These are still allowed, but deprecated.
    for key in keys:
        current = dict(config)
        old = key.replace('_ext', '_hdu')
        current[old] = current.pop(key)
        with CaptureLog(1) as cl:
            handler = piff.InputFiles(current, logger=cl.logger)
        assert '%s is deprecated as of version 1.8. Use %s instead.' % (old, key) in cl.output
        assert old in current and key not in current
        image, weight, positions, _, _ = handler.getRawImageData(0)
        np.testing.assert_array_equal(image.array, science - sky)
        np.testing.assert_array_equal(weight.array, np.where(mask, 0, 5))
        assert positions == [galsim.PositionD(16, 16), galsim.PositionD(32, 32)]

    # References to the deprecated names in Current or Eval types still work.
    current = dict(config)
    current['image_hdu'] = current.pop('image_ext')
    current['weight_hdu'] = '$@input.image_hdu + 2'
    current.pop('weight_ext')
    handler = piff.InputFiles(current, base={'input': current})
    raw_data = handler.getRawImageData(0)
    image = raw_data.image
    weight = raw_data.weight
    np.testing.assert_array_equal(image.array, science - sky)
    np.testing.assert_array_equal(weight.array, np.where(mask, 0, 5))

    # Extensions can be a list, which can mix numeric and named forms.
    for image_ext in [[0, 1], ['SCI', 'SCI2'], [0, 'SCI2']]:
        current = dict(config, image_ext=image_ext)
        current['weight_ext'] = [2, 'WEIGHT']
        current['badpix_ext'] = ['MASK', 3]
        current['sky_ext'] = [4, 'SKY']
        current['cat_ext'] = ['CAT', 5]
        handler = piff.InputFiles(current)
        assert handler.nimages == 2
        for i in range(2):
            image, weight, positions, _, _ = handler.getRawImageData(i)
            np.testing.assert_array_equal(image.array, science + 10 * i - sky)
            np.testing.assert_array_equal(weight.array, np.where(mask, 0, 5))
            assert positions == [galsim.PositionD(16, 16), galsim.PositionD(32, 32)]
            assert handler.getWCS()[i] == galsim.PixelScale([0.4, 0.7][i])

    # Extensions can be a GalSim-parsed type that runs over imgae_num.
    # If the number of images is not apparent from the image_file_name, then input.nimages
    # needs to be given in the config.
    current = dict(config, nimages=2)
    current['image_ext'] = {'type': 'Sequence', 'first': 0}
    current['weight_ext'] = {'type': 'List_str', 'items': ['WEIGHT', 'WEIGHT']}
    handler = piff.InputFiles(current)
    for i in range(2):
        raw_data = handler.getRawImageData(i)
        image = raw_data.image
        weight = raw_data.weight
        np.testing.assert_array_equal(image.array, science + 10 * i - sky)
        np.testing.assert_array_equal(weight.array, np.where(mask, 0, 5))

    # Check named extensions in compressed FITS files.
    compressed_file = os.path.join('output', 'input_extensions.fits.fz')
    with fits.open(file_name) as hdus:
        compressed = fits.HDUList([fits.PrimaryHDU()])
        for hdu in hdus[:-1]:
            compressed.append(fits.CompImageHDU(data=hdu.data, header=hdu.header, name=hdu.name))
        compressed.append(hdus[-1].copy())
        compressed.writeto(compressed_file, overwrite=True)
    current = dict(config)
    current.update(zip(keys, names))
    for key in ['image_file_name', 'cat_file_name', 'sky_file_name']:
        current[key] = compressed_file
    handler = piff.InputFiles(current)
    image, weight, positions, _, _ = handler.getRawImageData(0)
    np.testing.assert_array_equal(image.array, science - sky)
    np.testing.assert_array_equal(weight.array, np.where(mask, 0, 5))
    assert positions == [galsim.PositionD(16, 16), galsim.PositionD(32, 32)]
    assert handler.getWCS()[0] == galsim.PixelScale(0.4)

@timer
def test_invalid():
    """Test invalid configuration elements
    """

    image_file = 'test_input_image_00.fits'
    cat_file = 'test_input_cat_00.fits'

    # The science image is required.
    config = { 'cat_file_name': os.path.join('input',cat_file) }
    np.testing.assert_raises(galsim.GalSimConfigError, piff.InputFiles, config)

    # Exactly one catalog source is required.
    config = {'image_file_name': os.path.join('input', image_file)}
    np.testing.assert_raises(galsim.GalSimConfigError, piff.InputFiles, config)
    config = {
        'image_file_name': os.path.join('input', image_file),
        'cat_file_name': os.path.join('input', cat_file),
        'detect': { 'type': 'sep' },
    }
    np.testing.assert_raises(galsim.GalSimConfigError, piff.InputFiles, config)

    # Invalid values for image or cat name
    config = { 'image_file_name' : os.path.join('input',image_file), 'cat_file_name' : 17 }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config = { 'cat_file_name': os.path.join('input',cat_file), 'image_file_name' : 17 }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)

    # Cannot give the old *_hdu alongside *_ext, even when their values agree.
    for prefix in ['image', 'weight', 'badpix', 'sky', 'cat']:
        config = {
            'image_file_name': os.path.join('input', image_file),
            'cat_file_name': os.path.join('input', cat_file),
            prefix + '_hdu': 0,
            prefix + '_ext': 0,
        }
        with np.testing.assert_raises(ValueError) as e:
            piff.InputFiles(config)
        assert 'Cannot provide both %s_hdu and %s_ext' % (prefix, prefix) in str(e.exception)

    # Extension lists may not include empty lists or have inconsistent counts.
    for selectors, nimages in [([], 1), ([0, 1], 3)]:
        config = {
            'image_file_name': os.path.join('input', image_file),
            'cat_file_name': os.path.join('input', cat_file),
            'image_ext': selectors,
            'nimages': nimages,
        }
        np.testing.assert_raises(ValueError, piff.InputFiles, config)

    # Using the wrong name (either as a glob or not) should raise an appropriate exception
    config = { 'dir' : 'input', 'image_file_name' : 'x'+image_file, 'cat_file_name' : cat_file }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config = { 'dir' : 'input', 'image_file_name' : 'x*'+image_file, 'cat_file_name' : cat_file }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config = { 'dir' : 'input', 'image_file_name' : image_file, 'cat_file_name' : 'x'+cat_file }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config = { 'dir' : 'input', 'image_file_name' : image_file, 'cat_file_name' : 'x*'+cat_file }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)

    # nimages given but wrong
    image_files = 'input/test_input_image_*.fits'
    cat_files = 'input/test_input_cat_*.fits'
    image_files_1 = { 'type': 'Eval', 'str': '"input/test_input_image_01.fits"' }
    cat_files_1 = { 'type': 'Eval', 'str': '"input/test_input_cat_01.fits"' }
    config = { 'nimages' : 2, 'image_file_name' : image_files, 'cat_file_name': cat_files }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config = { 'nimages' : 2, 'image_file_name' : image_files, 'cat_file_name': cat_files_1 }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config = { 'nimages' : 2, 'image_file_name' : image_files_1, 'cat_file_name': cat_files }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config = { 'nimages' : 0, 'image_file_name' : image_files, 'cat_file_name': cat_files }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)

    config = { 'nimages' : -1, 'image_file_name' : image_files, 'cat_file_name': cat_files }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)

    # image_ext can define nimages, but invalid values should raise.
    config = {
        'image_file_name' : os.path.join('input', image_file),
        'image_ext' : [],
        'cat_file_name' : os.path.join('input', cat_file),
    }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config = {
        'nimages' : 3,
        'image_file_name' : os.path.join('input', image_file),
        'image_ext' : [0, 1],
        'cat_file_name' : os.path.join('input', cat_file),
    }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config = {
        'image_file_name' : 'input/test_input_image_*.fits',
        'image_ext' : [0, 1],
        'cat_file_name' : os.path.join('input', cat_file),
    }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)

    # No images in list
    config = { 'dir' : 'input', 'image_file_name' : [], 'cat_file_name' : cat_file }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config = { 'dir' : 'input', 'image_file_name' : image_file, 'cat_file_name' : [] }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)

    # Missing nimages (required when using dict)
    config = { 'image_file_name' : image_files_1, 'cat_file_name': cat_files }
    np.testing.assert_raises(TypeError, piff.InputFiles, config)

    # Auxiliary file inputs should validate types and list lengths too.
    config = {
        'image_file_name' : os.path.join('input', image_file),
        'image_ext' : [0, 1],
        'cat_file_name' : os.path.join('input', cat_file),
        'sky_file_name' : 'input/test_input_*_00.fits',
    }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config['sky_file_name'] = 17
    np.testing.assert_raises(ValueError, piff.InputFiles, config)

    config = {
        'image_file_name' : os.path.join('input', image_file),
        'image_ext' : [0, 1],
        'cat_file_name' : os.path.join('input', cat_file),
        'weight_file_name' : 'input/test_input_*_00.fits',
    }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config['weight_file_name'] = 'input/x_test_input_weight_00.fits'
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config['weight_file_name'] = 17
    np.testing.assert_raises(ValueError, piff.InputFiles, config)

    config = {
        'image_file_name' : os.path.join('input', image_file),
        'image_ext' : [0, 1],
        'cat_file_name' : os.path.join('input', cat_file),
        'badpix_file_name' : 'input/test_input_*_00.fits',
    }
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config['badpix_file_name'] = 'input/x_test_input_badpix_00.fits'
    np.testing.assert_raises(ValueError, piff.InputFiles, config)
    config['badpix_file_name'] = 17
    np.testing.assert_raises(ValueError, piff.InputFiles, config)

    # Invalid input type
    config = { 'type': 'invalid' }
    with np.testing.assert_raises(ValueError):
        piff.Input.process(config)

    # Also check errors when registering other type names
    class NoInput1(piff.Input):
        pass
    assert NoInput1 not in piff.Input.valid_input_types.values()
    class NoInput2(piff.Input):
        _type_name = None
    assert NoInput2 not in piff.Input.valid_input_types.values()
    class ValidInput1(piff.Input):
        _type_name = 'valid'
    assert ValidInput1 in piff.Input.valid_input_types.values()
    assert ValidInput1 == piff.Input.valid_input_types['valid']
    with np.testing.assert_raises(ValueError):
        class ValidInput2(piff.Input):
            _type_name = 'valid'
    with np.testing.assert_raises(ValueError):
        class ValidInput3(ValidInput1):
            pass

@timer
def test_cols():
    """Test the various allowed column specifications
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    # Specifiable columns are: x, y, flag, use, sky, gain.  (We'll do flag, use below.)
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_02.fits',
                'cat_file_name' : 'test_input_cat_02.fits',
                'x_col' : 'x',
                'y_col' : 'y',
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image_pos = input.getRawImageData(0).image_pos
    assert len(image_pos) == 100

    # Can do ra, dec instead of x, y
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_02.fits',
                'cat_file_name' : 'test_input_cat_02.fits',
                'ra_col' : 'ra',
                'dec_col' : 'dec',
                'ra_units' : 'hours',
                'dec_units' : 'degrees',
             }
    input2 = piff.InputFiles(config, logger=logger)
    assert input2.nimages == 1
    image_pos2 = input2.getRawImageData(0).image_pos
    print('input.image_pos = ',image_pos)
    print('input2.image_pos = ',image_pos2)
    assert len(image_pos2) == 100
    x1 = [pos.x for pos in image_pos]
    x2 = [pos.x for pos in image_pos2]
    y1 = [pos.y for pos in image_pos]
    y2 = [pos.y for pos in image_pos2]
    np.testing.assert_allclose(x2, x1)
    np.testing.assert_allclose(y2, y1)

    # Back to first file, where we also have header values for things.
    cat_file_name = os.path.join('input', 'test_input_cat_00.fits')
    data = fitsio.read(cat_file_name)
    sky = np.float32(np.mean(data['sky']))
    gain = np.mean(data['gain'])
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'x_col' : 'x',
                'y_col' : 'y',
                'sky_col' : 'sky',
                'gain_col' : 'gain',
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    raw_image, _, image_pos, props, _ = input.getRawImageData(0)
    sky_list = props['sky']
    gain_list = props['gain']
    assert len(image_pos) == 100
    assert len(sky_list) == 100
    assert len(gain_list) == 100
    # sky and gain are constant (although they don't have to be of course)
    np.testing.assert_array_equal(sky_list, sky)
    np.testing.assert_array_equal(gain_list, gain)

    # sky and gain can also be given as float values for the whole catalog
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'sky' : sky,
                'gain' : gain,
             }
    input = piff.InputFiles(config, logger=logger)
    image, _, image_pos, props, _ = input.getRawImageData(0)
    assert 'sky' not in props
    gain_list = props['gain']
    assert len(image_pos) == 100
    assert len(gain_list) == 100
    # These aren't precisely equal because we go through a str value, which truncates it.
    # We could hack this to keep it exact, but it's probably not worth it and it's easier to
    # enable both str and float by reading it as str and then trying the float conversion to see
    # it if works.  Anyway, that's why this is only decimal=9.
    np.testing.assert_allclose(image.array, raw_image.array - sky)
    np.testing.assert_almost_equal(gain_list, gain, decimal=9)

    # sky and gain can be taken from the fits header using the ImageHeaderValue type.
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'sky' : { 'type': 'ImageHeaderValue', 'key': 'SKYLEVEL' },
                'gain' : { 'type': 'ImageHeaderValue', 'key': 'GAIN_A' },
             }
    input = piff.InputFiles(config, logger=logger)
    image, _, image_pos, props, _ = input.getRawImageData(0)
    assert 'sky' not in props
    gain_list = props['gain']
    assert len(image_pos) == 100
    assert len(gain_list) == 100
    np.testing.assert_allclose(image.array, raw_image.array - sky)
    np.testing.assert_almost_equal(gain_list, gain)

    # The old way to do this was to treat strings as header keys.  This still works,
    # but it's deprecated.
    # sky and gain can also be given as str values, which mean look in the FITS header.
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'sky' : 'SKYLEVEL',
                'gain' : 'GAIN_A',
             }
    input = piff.InputFiles(config)
    with CaptureLog() as cl:
        image, _, image_pos, props, _ = input.getRawImageData(0, logger=cl.logger)
    assert "Using a bare FITS header key for sky is deprecated" in cl.output
    assert "Using a bare FITS header key for gain is deprecated" in cl.output
    assert 'sky' not in props
    gain_list = props['gain']
    assert len(image_pos) == 100
    assert len(gain_list) == 100
    np.testing.assert_allclose(image.array, raw_image.array - sky)
    np.testing.assert_almost_equal(gain_list, gain)

    # These can also use other parseable config values.
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'sky' : '$100 + 57.03184716403484',
                'gain' : '$2 + 0.764326381497085',
                'trust_pos' : {'type': 'Eval', 'str': 'True'},
             }
    input = piff.InputFiles(config, logger=logger)
    image, _, image_pos, props, _ = input.getRawImageData(0)
    assert 'sky' not in props
    gain_list = props['gain']
    trust_pos = props['trust_pos']
    assert len(image_pos) == 100
    np.testing.assert_allclose(image.array, raw_image.array - sky)
    np.testing.assert_almost_equal(gain_list, gain)
    np.testing.assert_array_equal(trust_pos, [True] * 100)

    # Noise should also be parsed through the config machinery.
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'noise' : '$2 + 3',
             }
    input = piff.InputFiles(config, logger=logger)
    image, weight, image_pos, _, _ = input.getRawImageData(0)
    assert len(image_pos) == 100
    np.testing.assert_allclose(weight.array[weight.array != 0], [1./5.] * np.count_nonzero(weight.array))

    # Test values that change with image_num to make sure those get parsed correctly.
    multi_config = {
        'dir': 'input',
        'image_file_name': ['test_input_image_00.fits'] * 2,
        'cat_file_name': 'test_input_cat_00.fits',
    }
    for key in ['sky', 'gain', 'noise', 'satur']:
        multi_config[key] = {'type': 'Sequence', 'first': '@first_value', 'step': 10.}
    base = {'input': multi_config, 'first_value': 10.}
    multi_input = piff.InputFiles(multi_config, base=base, logger=logger)
    for image_num, expected in enumerate([10., 20.]):
        image, weight, image_pos, props, _ = multi_input.getRawImageData(image_num)
        assert len(image_pos) == 100
        np.testing.assert_allclose(weight.array, 1. / expected)
        np.testing.assert_allclose(image.array, raw_image.array - expected)
        assert 'sky' not in props
        for key in ['gain', 'satur']:
            np.testing.assert_allclose(props[key], expected)

    # Eval references must also refresh their targets when moving to another image.
    base['image_value'] = {'type': 'List_float', 'items': [10., 20.]}
    for key in ['sky', 'gain', 'noise', 'satur']:
        multi_config[key] = '$@image_value'
    multi_input = piff.InputFiles(multi_config, base=base, logger=logger)
    for image_num, expected in enumerate([10., 20.]):
        image, weight, _, props, _ = multi_input.getRawImageData(image_num)
        np.testing.assert_allclose(weight.array, 1. / expected)
        np.testing.assert_allclose(image.array, raw_image.array - expected)
        assert 'sky' not in props
        for key in ['gain', 'satur']:
            np.testing.assert_allclose(props[key], expected)

    # gain can also be given explicitly as an ImageHeaderValue.
    config['gain'] = { 'type': 'ImageHeaderValue', 'key': 'GAIN_A' }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image_pos = raw_data.image_pos
    props = raw_data.extra_props
    gain_list = props['gain']
    assert len(image_pos) == 100
    assert len(gain_list) == 100
    np.testing.assert_almost_equal(gain_list, gain)

    # Including satur will skip stars that are over the given saturation value.
    # (It won't skip them here, just when building the stars list.)
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'sky' : { 'type': 'ImageHeaderValue', 'key': 'SKYLEVEL' },
                'gain' : { 'type': 'ImageHeaderValue', 'key': 'GAIN_A' },
                'satur' : 1890,
             }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image_pos = raw_data.image_pos
    props = raw_data.extra_props
    satur = props['satur'][0]
    assert satur == 1890
    assert len(image_pos) == 100

    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'sky' : '$100 + 57.03184716403484',
                'gain' : '$2 + 0.764326381497085',
                'satur' : '$1800 + 90',
             }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image_pos = raw_data.image_pos
    props = raw_data.extra_props
    satur = props['satur'][0]
    assert satur == 1890
    assert len(image_pos) == 100

    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'sky' : { 'type': 'ImageHeaderValue', 'key': 'SKYLEVEL' },
                'gain' : { 'type': 'ImageHeaderValue', 'key': 'GAIN_A' },
                'satur' : { 'type': 'ImageHeaderValue', 'key': 'SATURAT' },
             }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image_pos = raw_data.image_pos
    props = raw_data.extra_props
    satur = props['satur'][0]
    assert satur == 1890
    assert len(image_pos) == 100

    # saturat also allows the old deprecated form
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'sky' : { 'type': 'ImageHeaderValue', 'key': 'SKYLEVEL' },
                'gain' : { 'type': 'ImageHeaderValue', 'key': 'GAIN_A' },
                'satur' : 'SATURAT',
             }
    input = piff.InputFiles(config)
    with CaptureLog() as cl:
        raw_data = input.getRawImageData(0, logger=cl.logger)
        image_pos = raw_data.image_pos
        props = raw_data.extra_props
    assert "Using a bare FITS header key for satur is deprecated" in cl.output
    satur = props['satur'][0]
    assert satur == 1890
    assert len(image_pos) == 100

    # Using flag will skip flagged columns.  Here every 5th item is flagged.
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'flag_col' : 'flag',
                'skip_flag' : 4
             }
    input = piff.InputFiles(config, logger=logger)
    image_pos = input.getRawImageData(0).image_pos
    assert input.nimages == 1
    print('len = ',len(image_pos))
    assert len(image_pos) == 80

    # Similarly the use columns will skip anything with use == 0 (every 7th item here)
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'flag_col' : 'flag',
                'use_flag' : 1
             }
    input = piff.InputFiles(config, logger=logger)
    image_pos = input.getRawImageData(0).image_pos
    print('len = ',len(image_pos))
    assert len(image_pos) == 85

    # Can do both
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'flag_col' : 'flag',
                'skip_flag' : '$2**2',
                'use_flag' : '$2**0',
             }
    input = piff.InputFiles(config, logger=logger)
    image_pos = input.getRawImageData(0).image_pos
    print('len = ',len(image_pos))
    assert len(image_pos) == 68

    # If no skip_flag is specified, it skips all != 0.
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'flag_col' : 'flag',
             }
    input = piff.InputFiles(config, logger=logger)
    image_pos = input.getRawImageData(0).image_pos
    print('len = ',len(image_pos))
    assert len(image_pos) == 12

    # If no valid stars according to flags, Input.process raises an error.
    # (Here we set the use_flag = 128, which no stars have set.)
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'flag_col' : 'flag',
                'use_flag' : 128
             }
    input = piff.InputFiles(config, logger=logger)
    image_pos = input.getRawImageData(0).image_pos
    print('len = ',len(image_pos))
    assert len(image_pos) == 0
    with np.testing.assert_raises(RuntimeError):
        piff.Input.process(config, logger=logger)

    # Check property_cols gets set for stars' props_dict correctly
    cat_file_name = os.path.join('input', 'test_input_cat_00.fits')
    data = fitsio.read(cat_file_name)
    gr_color = data['gr_color']
    rz_color = data['rz_color']
    base_config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
             }
    input = piff.InputFiles(dict(property_cols=['gr_color'], **base_config), logger=logger)
    props_dict = input.getRawImageData(0).extra_props
    assert len(props_dict['gr_color']) == 100
    np.testing.assert_array_equal(props_dict['gr_color'], gr_color)
    input = piff.InputFiles(dict(property_cols=['gr_color', 'rz_color'], **base_config),
                            logger=logger)
    props_dict = input.getRawImageData(0).extra_props
    print(props_dict)
    assert len(props_dict['gr_color']) == 100
    assert len(props_dict['rz_color']) == 100
    np.testing.assert_array_equal(props_dict['gr_color'], gr_color)
    np.testing.assert_array_equal(props_dict['rz_color'], rz_color)

    # Check generic constant properties, including values that depend on image_num.
    config = {
                'dir' : 'input',
                'image_file_name' : [
                    'test_input_image_00.fits',
                    'test_input_image_01.fits',
                ],
                'cat_file_name' : [
                    'test_input_cat_00.fits',
                    'test_input_cat_00.fits',
                ],
                'properties' : {
                    'const_prop' : 1.5,
                    'image_id' : '$@image_num + 10',
                    'gr_plus_one' : '$gr_color + 1',
                },
                'property_cols' : ['gr_color'],
             }
    input = piff.InputFiles(config, logger=logger)
    props_dict = input.getRawImageData(0).extra_props
    np.testing.assert_array_equal(props_dict['const_prop'], [1.5] * 100)
    np.testing.assert_array_equal(props_dict['image_id'], [10] * 100)
    np.testing.assert_allclose(props_dict['gr_plus_one'], gr_color + 1)
    props_dict = input.getRawImageData(1).extra_props
    np.testing.assert_array_equal(props_dict['const_prop'], [1.5] * 100)
    np.testing.assert_array_equal(props_dict['image_id'], [11] * 100)

    # Other late-parsed fields should also respect image_num for multi-image inputs.
    config = {
                'dir' : 'input',
                'image_file_name' : [
                    'test_input_image_00.fits',
                    'test_input_image_01.fits',
                ],
                'cat_file_name' : [
                    'test_input_cat_00.fits',
                    'test_input_cat_00.fits',
                ],
                'noise' : '$@image_num + 1',
                'sky' : '$100 + @image_num',
                'trust_pos' : '$@image_num == 1',
             }
    input = piff.InputFiles(config, logger=logger)
    image0, weight0, image_pos0, props0, _ = input.getRawImageData(0)
    image1, weight1, image_pos1, props1, _ = input.getRawImageData(1)
    assert len(image_pos0) == 100
    assert len(image_pos1) == 100
    np.testing.assert_allclose(weight0.array[weight0.array != 0], [1.] * np.count_nonzero(weight0.array))
    np.testing.assert_allclose(weight1.array[weight1.array != 0], [0.5] * np.count_nonzero(weight1.array))
    np.testing.assert_allclose(image0.array, fitsio.read('input/test_input_image_00.fits') - 100)
    np.testing.assert_allclose(image1.array, fitsio.read('input/test_input_image_01.fits') - 101)
    np.testing.assert_array_equal(props0['trust_pos'], [False] * 100)
    np.testing.assert_array_equal(props1['trust_pos'], [True] * 100)

    # Check invalid column names
    base_config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits', }
    input = piff.InputFiles(dict(x_col='xx', **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)
    input = piff.InputFiles(dict(x_col='xx', y_col='y', **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)
    input = piff.InputFiles(dict(x_col='x', y_col='xx', **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)
    input = piff.InputFiles(dict(ra_col='xx', **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)
    input = piff.InputFiles(dict(ra_col='xx', dec_col='y', **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)
    input = piff.InputFiles(dict(ra_col='x', dec_col='xx', **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)
    input = piff.InputFiles(dict(sky_col='xx', **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)
    input = piff.InputFiles(dict(gain_col='xx', **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)
    input = piff.InputFiles(dict(flag_col='xx', **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)
    with np.testing.assert_raises(ValueError):
        input = piff.InputFiles(dict(property_cols='invalid_string', **base_config))
        input.getRawImageData(0)
    with np.testing.assert_raises(galsim.GalSimConfigError):
        input = piff.InputFiles(dict(properties='invalid_string', **base_config))
        input.getRawImageData(0)
    input = piff.InputFiles(
        dict(properties={'foo': {'type': 'invalid', 'value': 1}}, **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)
    input = piff.InputFiles(dict(properties={'foo': []}, **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)
    input = piff.InputFiles(dict(property_cols=['gr_color','invalid_col'], **base_config))
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)

    # skip_flag, use_flag need to be integers
    for key in ['skip_flag', 'use_flag']:
        input = piff.InputFiles(dict(base_config, flag_col='flag', **{key: 'xx'}))
        np.testing.assert_raises(ValueError, input.getRawImageData, 0)

    # Sky comes from one source; a sky filename and extension together specify one source.
    sky_options = {
        'sky': 3,
        'sky_col': 'sky',
        'sky_file_name': 'input/test_input_sky_00.fits.fz',
        'sky_ext': 1,
    }
    for first, second in [('sky', 'sky_col'), ('sky', 'sky_file_name'),
                          ('sky_col', 'sky_file_name'), ('sky', 'sky_ext'),
                          ('sky_col', 'sky_ext')]:
        config = dict(base_config)
        config[first] = sky_options[first]
        config[second] = sky_options[second]
        np.testing.assert_raises(ValueError, piff.InputFiles, config)

    # Gain can likewise come from either a configured value or a catalog column.
    np.testing.assert_raises(ValueError, piff.InputFiles, dict(gain_col='gain', gain=3, **base_config))

    # Invalid header keys
    config = dict(sky={'type': 'ImageHeaderValue', 'key': 'sky'}, **base_config)
    reader = piff.InputFiles(config)
    np.testing.assert_raises(KeyError, reader.getRawImageData, 0)
    config = dict(gain={'type': 'ImageHeaderValue', 'key': 'gain'}, **base_config)
    reader = piff.InputFiles(config)
    np.testing.assert_raises(KeyError, reader.getRawImageData, 0)
    config = dict(satur={'type': 'ImageHeaderValue', 'key': 'satur'}, **base_config)
    reader = piff.InputFiles(config)
    np.testing.assert_raises(KeyError, reader.getRawImageData, 0)

    # Same with the deprecated versions:
    config = dict(sky='sky', **base_config)
    reader = piff.InputFiles(config)
    np.testing.assert_raises(KeyError, reader.getRawImageData, 0)
    config = dict(gain='gain', **base_config)
    reader = piff.InputFiles(config)
    np.testing.assert_raises(KeyError, reader.getRawImageData, 0)
    config = dict(satur='satur', **base_config)
    reader = piff.InputFiles(config)
    np.testing.assert_raises(KeyError, reader.getRawImageData, 0)


@timer
def test_eval_properties():
    """Test the helper that evaluates dynamic input properties."""
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = piff.config.setup_logger()

    # The helper requires a dict when properties are provided.
    with np.testing.assert_raises(ValueError):
        piff.InputFiles._evaluate_properties('invalid', {}, 3, {'image_num': 0}, logger)

    # Properties can depend on catalog values and on previous computed properties.
    extra_props = {
        'gr_color': np.array([0.1, 0.2, 0.3]),
    }
    props = piff.InputFiles._evaluate_properties(
        {
            'gr_plus_one': '$gr_color + 1',
            'gr_plus_two': '$gr_plus_one + 1',
            'image_id': '$@image_num + 10',
        },
        extra_props, 3, {'image_num': 2}, logger)
    np.testing.assert_allclose(props['gr_plus_one'], [1.1, 1.2, 1.3])
    np.testing.assert_allclose(props['gr_plus_two'], [2.1, 2.2, 2.3])
    np.testing.assert_array_equal(props['image_id'], [12, 12, 12])

    # If a scalar-only function rejects arrays, we fall back to per-row evaluation.
    props = piff.InputFiles._evaluate_properties(
        {'gr_bin': '$int(gr_color * 10)'},
        extra_props, 3, {'image_num': 0}, logger)
    np.testing.assert_array_equal(props['gr_bin'], [1, 2, 3])

    # Invalid property values should raise.
    with np.testing.assert_raises(ValueError):
        piff.InputFiles._evaluate_properties({'bad': []}, {}, 1, {'image_num': 0}, logger)


@timer
def test_flag_select():
    """Test the simple flag selection type
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    # This repeats some of the tests in test_cols for using flags, but in that context
    # the flags were technically selecting which objects to consider, and then the select
    # field would select all of them as stars.  We didn't actually run the select above,
    # so do that here, just to confirm that step in the process.
    # Using flag will skip flagged columns.  Here every 5th item is flagged.
    config = {
        'input': {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'use_partial': True,
                'flag_col' : 'flag',
                'skip_flag' : 4
        },
        'select': {}
    }
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.selectStars(stars, logger=logger)
    assert len(stars) == 80

    # However, we could do this by having input return all rows as objects, and then have
    # the select field pick out the subset with flag!=4.
    config['input']['skip_flag'] = 0
    config['select'] = {
            'flag_name' : 'flag',
            'skip_flag' : 4
    }
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.selectStars(stars, logger=logger)
    assert len(stars) == 80

    # We could also read the flag column in as an extra property, rather than tell input that it
    # is a flag.  Then we don't have to set skip_flag in the input field.
    config['input'] = {
            'dir' : 'input',
            'image_file_name': 'test_input_image_00.fits',
            'cat_file_name': 'test_input_cat_00.fits',
            'use_partial': True,
            'property_cols': ['flag']
    }
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.selectStars(stars, logger=logger)
    assert len(stars) == 80

    # Similarly the use columns will skip anything with use == 0 (every 7th item here)
    config['select'] = {
            'flag_name' : 'flag',
            'use_flag' : 1
    }
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.selectStars(stars, logger=logger)
    assert len(stars) == 85

    # Can do both
    config['select'] = {
            'flag_name' : 'flag',
            'skip_flag' : 4,
            'use_flag' : 1,
    }
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.selectStars(stars, logger=logger)
    assert len(stars) == 68

    # Can also have the input do some flag selection and then the select field do more.
    config = {
        'input': {
                'type': 'Files',  # This is not required, but it is allowed.
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'use_partial': True,
                'flag_col' : 'flag',
                'skip_flag' : 4
        },
        'select': {
                'type': 'Flag',  # This is not required, but it is allowed.
                'flag_name' : 'flag',
                'use_flag' : 1,
        }
    }
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.selectStars(stars, logger=logger)
    assert len(stars) == 68

    # If no stars are selected, then the process function will raise an error.
    config['select']['use_flag'] = 4  # same as skip_flag, so none will be selected.
    input = piff.InputFiles(config['input'])
    select = piff.FlagSelect(config['select'])
    stars1 = input.makeStars()
    stars = select.selectStars(stars)
    assert len(stars) == 0
    with np.testing.assert_raises(RuntimeError):
        piff.Select.process(config['select'], stars1)

    # Raises at different place if all stars are rejected.
    config['select']['use_flag'] = 1
    config['select']['reject_where'] = 'True'
    config = galsim.config.CleanConfig(config)
    with np.testing.assert_raises(RuntimeError):
        piff.Select.process(config['select'], stars1)
    del config['select']['reject_where']

    # Base class selectStars function is not implemented.
    select = piff.Select(config['select'])
    with np.testing.assert_raises(NotImplementedError):
        select.selectStars(stars1)

    # Error if flag_name is not in the property list
    config['select']['flag_name'] = 'invalid'
    config = galsim.config.CleanConfig(config)
    select = piff.FlagSelect(config['select'])
    with np.testing.assert_raises(ValueError):
        select.selectStars(stars1, logger=logger)

    # Even if flag_name is valid, if the input didn't save it, it's won't work.
    del config['input']['flag_col']
    del config['input']['skip_flag']
    config['select']['flag_name'] = 'flag'
    config = galsim.config.CleanConfig(config)
    input = piff.InputFiles(config['input'])
    select = piff.FlagSelect(config['select'])
    stars1 = input.makeStars()
    with np.testing.assert_raises(ValueError):
        select.selectStars(stars1, logger=logger)

    # Invalid input type
    config = { 'type': 'invalid' }
    config = galsim.config.CleanConfig(config)
    with np.testing.assert_raises(ValueError):
        piff.Select.process(config, stars1)

    # Also check errors when registering other type names
    class NoSelect1(piff.Select):
        pass
    assert NoSelect1 not in piff.Select.valid_select_types.values()
    class NoSelect2(piff.Select):
        _type_name = None
    assert NoSelect2 not in piff.Select.valid_select_types.values()
    class ValidSelect1(piff.Select):
        _type_name = 'valid'
    assert ValidSelect1 in piff.Select.valid_select_types.values()
    assert ValidSelect1 == piff.Select.valid_select_types['valid']
    with np.testing.assert_raises(ValueError):
        class ValidSelect2(piff.Select):
            _type_name = 'valid'
    with np.testing.assert_raises(ValueError):
        class ValidSelect3(ValidSelect1):
            pass

@timer
def test_properties_select():
    """Test the Properties selection type
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    # The Properties select type is more general than flag.  You can pretty much do any
    # calculation you want with any number of properties.  But here we keep things pretty
    # simple, doing basically the same thing as we did above for the flag selection.

    # This is equivalent to skip_flag = 4
    config = {
        'input': {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_cat_00.fits',
                'use_partial': True,
                'flag_col' : 'flag',
                'skip_flag' : 0  # This instructs it not to skip anything yet.
        },
        'select': {
                'type': 'Properties',
                'where': 'flag & 4 == 0'
        }
    }
    config = galsim.config.CleanConfig(config)
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.PropertiesSelect(config['select'], logger=logger)
    objects = input.makeStars(logger=logger)
    stars = select.selectStars(objects, logger=logger)
    assert len(stars) == 80

    # We could also read the flag column in as an extra property, rather than tell input that it
    # is a flag.  Then we don't have to set skip_flag in the input field.
    config['input'] = {
            'dir' : 'input',
            'image_file_name': 'test_input_image_00.fits',
            'cat_file_name': 'test_input_cat_00.fits',
            'use_partial': True,
            'property_cols': ['flag']
    }
    config = galsim.config.CleanConfig(config)
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.PropertiesSelect(config['select'], logger=logger)
    objects = input.makeStars(logger=logger)
    stars = select.selectStars(objects, logger=logger)
    assert len(stars) == 80

    # This is equivalent to use_flag = 1
    config['select']['where'] = 'flag & 1 != 0'
    config = galsim.config.CleanConfig(config)
    select = piff.PropertiesSelect(config['select'], logger=logger)
    stars = select.selectStars(objects, logger=logger)
    assert len(stars) == 85

    # This is equivalent to use_flag = 1, skip_flag = 4
    config['select']['where'] = '(flag & 4 == 0) & (flag & 1 != 0)'
    config = galsim.config.CleanConfig(config)
    select = piff.PropertiesSelect(config['select'], logger=logger)
    stars = select.selectStars(objects, logger=logger)
    assert len(stars) == 68

    # If eval string doesn't work with numpy arrays, then it does the slower method.
    config['select']['where'] = '(flag & 4 == 0) and (flag & 1 != 0)'
    config = galsim.config.CleanConfig(config)
    select = piff.PropertiesSelect(config['select'], logger=logger)
    stars = select.selectStars(objects, logger=logger)
    assert len(stars) == 68

    # This is gratuitous here, but can use np, numpy, math modules if desired.
    config['select']['where'] = 'np.array(flag) & int(math.sqrt(16)) == numpy.zeros_like(flag)'
    config = galsim.config.CleanConfig(config)
    select = piff.PropertiesSelect(config['select'], logger=logger)
    stars = select.selectStars(objects, logger=logger)
    assert len(stars) == 80

    # Error if where isn't given
    del config['select']['where']
    config = galsim.config.CleanConfig(config)
    with np.testing.assert_raises(ValueError):
       piff.PropertiesSelect(config['select'], logger=logger)

    # Also if it uses invalid properties (Note: capitalization is respected.)
    config['select']['where'] = 'FLAG & 4 == 0'
    config = galsim.config.CleanConfig(config)
    select = piff.PropertiesSelect(config['select'], logger=logger)
    with np.testing.assert_raises(NameError):
        stars = select.selectStars(objects, logger=logger)

    # Finally, the reject option reject_where is basically the converse of this,
    # which may be easier in some use cases.
    config['select'] = {
        'type': 'Properties',
        'where': 'flag & 1 != 0',
        'reject_where': 'flag & 4 != 0'
    }
    select = piff.PropertiesSelect(config['select'], logger=logger)
    stars = select.selectStars(objects, logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 68

    # Can use reject_where for other types besides Properties
    config['select'] = {
        'type': 'Flag',
        'reject_where': '(flag & 4 != 0) | (flag & 1 == 0)'
    }
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = select.selectStars(objects, logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 68

    # reject_where can also use the full base config context.
    config = {
        'reject_expr': '(flag & 4 != 0) | (flag & 1 == 0)',
        'select': {
            'type': 'Flag',
            'reject_where': '@reject_expr',
        },
    }
    select = piff.FlagSelect(config['select'], base=config, logger=logger)
    stars = select.selectStars(objects, logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 68


@timer
def test_boolarray():
    """Test the ability to use a flag_col that is really a boolean array rather than ints.
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    cat_file_name = os.path.join('input', 'test_input_cat_00.fits')
    data = fitsio.read(cat_file_name)
    print('flag = ',data['flag'])
    new_flag = np.empty((len(data), 50), dtype=bool)
    for bit in np.arange(50, dtype=np.int64):
        new_flag[:,bit] = data['flag'] & 2**bit != 0
    print('new_flag = ',new_flag)
    # Write out the catalog to a file
    print('dtype = ',new_flag.dtype)
    dtype = [ ('x','f8'), ('y','f8'), ('flag', bool, 50) ]
    new_data = np.empty(len(data), dtype=dtype)
    new_data['x'] = data['x']
    new_data['y'] = data['y']
    new_data['flag'] = new_flag
    new_cat_file_name = os.path.join('input','test_input_boolarray.fits')
    fitsio.write(new_cat_file_name, new_data, clobber=True)

    # Specifiable columns are: x, y, flag, use, sky, gain.  (We'll do flag, use below.)
    config = {
                'dir' : 'input',
                'image_file_name' : 'test_input_image_00.fits',
                'cat_file_name' : 'test_input_boolarray.fits',
                'x_col' : 'x',
                'y_col' : 'y',
                'flag_col' : 'flag',
                'skip_flag' : '$2**1 + 2**2 + 2**39'
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image_pos = input.getRawImageData(0).image_pos
    print('len = ',len(image_pos))
    assert len(image_pos) == 80


@timer
def test_chipnum():
    """Test the ability to renumber the chipnums
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    # First, the default is to just use the index in the image list
    dir = 'input'
    image_files = 'test_input_image_*.fits'
    cat_files = 'test_input_cat_*.fits'
    config = {
                'dir' : dir,
                'image_file_name' : image_files,
                'cat_file_name': cat_files
             }
    input = piff.InputFiles(config, logger=logger)
    input.readMetadata(logger)
    assert input.chipnums == list(range(3))

    # Now make the chipnums something else
    config = {
                'dir' : dir,
                'image_file_name' : image_files,
                'cat_file_name': cat_files,
                'chipnum' : [ 5, 6, 7 ]
             }
    input = piff.InputFiles(config, logger=logger)
    input.readMetadata(logger)
    assert input.chipnums == [ i+5 for i in range(3) ]

    # Use the GalSim Eval capability to get the index + 1
    config = {
                'dir' : dir,
                'image_file_name' : image_files,
                'cat_file_name': cat_files,
                'chipnum' : '$image_num + 1'
             }
    input = piff.InputFiles(config, logger=logger)
    input.readMetadata(logger)
    assert input.chipnums == [ i+1 for i in range(3) ]

    # Or parse it from the image_file_name
    config = {
                'dir' : dir,
                'image_file_name' : image_files,
                'cat_file_name': cat_files,
                'chipnum' : {
                    'type' : 'Eval',
                    'str' : "image_file_name.split('_')[-1].split('.')[0]",
                    'simage_file_name' : '@input.image_file_name'
                }
             }
    input = piff.InputFiles(config, logger=logger)
    input.readMetadata(logger)
    assert input.chipnums == list(range(3))


@timer
def test_weight():
    """Test the weight map and bad pixel masks
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    # If no weight or badpix is specified, the weights are all equal.
    config = {
                'image_file_name' : 'input/test_input_image_00.fits',
                'cat_file_name' : 'input/test_input_cat_00.fits',
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image, weight, image_pos, _, _ = input.getRawImageData(0)
    assert len(image_pos) == 100
    assert image.array.shape == (1024, 1024)
    assert weight.array.shape == (1024, 1024)
    np.testing.assert_array_equal(weight.array, 1.0)

    # The default weight and badpix masks that GalSim makes don't do any masking, so this
    # is the almost the same as above, but the weight value is 1/sky.
    config = {
                'image_file_name' : 'input/test_input_image_00.fits',
                'cat_file_name' : 'input/test_input_cat_00.fits',
                'weight_ext' : 1,
                'badpix_ext' : 2,
                'sky_col' : 'sky',  # Used to determine what the value of weight should be
                'gain_col' : 'gain',
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image, weight, image_pos, extra_props, _ = input.getRawImageData(0)
    assert len(image_pos) == 100
    assert image.array.shape == (1024, 1024)
    assert weight.array.shape == (1024, 1024)
    sky = extra_props['sky'][0]
    gain = extra_props['gain'][0]
    read_noise = 10
    expected_noise = sky / gain + read_noise**2 / gain**2
    np.testing.assert_almost_equal(weight.array, expected_noise**-1)

    # Can set the noise by hand
    config = {
                'image_file_name' : 'input/test_input_image_00.fits',
                'cat_file_name' : 'input/test_input_cat_00.fits',
                'noise' : 32,
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    weight = input.getRawImageData(0).weight
    assert weight.array.shape == (1024, 1024)
    np.testing.assert_almost_equal(weight.array, 32.**-1)

    # Noise can be a fits header value
    config = {
                'image_file_name' : 'input/test_input_image_00.fits',
                'cat_file_name' : 'input/test_input_cat_00.fits',
                'noise' : { 'type': 'ImageHeaderValue', 'key': 'NOISE' }
                # NOISE is set as 34 in the fits file.
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    weight = input.getRawImageData(0).weight
    assert weight.array.shape == (1024, 1024)
    np.testing.assert_almost_equal(weight.array, 34.**-1)

    # Also using the old deprecated syntax:
    config['noise'] = 'NOISE'
    input = piff.InputFiles(config)
    assert input.nimages == 1
    with CaptureLog() as cl:
        weight = input.getRawImageData(0, logger=cl.logger).weight
    assert "Using a bare FITS header key for noise is deprecated" in cl.output
    assert weight.array.shape == (1024, 1024)
    np.testing.assert_almost_equal(weight.array, 34.**-1)

    # Error if specified noise is not found in header.
    config['noise'] = { 'type': 'ImageHeaderValue', 'key': 'invalid' }
    np.testing.assert_raises(KeyError, piff.InputFiles(config).getRawImageData, 0)
    config['noise'] = 'invalid'
    np.testing.assert_raises(KeyError, piff.InputFiles(config).getRawImageData, 0)

    # Some old versions of fitsio had a bug where the badpix mask could be offset by 32768.
    # This can be fixed using fix_ushort_badpix = True.
    config = {
                'image_file_name' : 'input/test_input_image_00.fits',
                'cat_file_name' : 'input/test_input_cat_00.fits',
                'weight_ext' : 1,
                'badpix_ext' : 5,
                'fix_ushort_badpix' : True,
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    weight = input.getRawImageData(0).weight
    assert weight.array.shape == (1024, 1024)
    np.testing.assert_almost_equal(weight.array, expected_noise**-1)

    # The correction also handles an offset of -32768.
    config['badpix_ext'] = 6
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    weight = input.getRawImageData(0).weight
    assert weight.array.shape == (1024, 1024)
    np.testing.assert_almost_equal(weight.array, expected_noise**-1)

    # Various ways to get all weight values == 0 (which will emit a logger message, but isn't
    # an error).
    del config['fix_ushort_badpix']
    config['weight_ext'] = 1
    config['badpix_ext'] = 7  # badpix > 0
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    weight = input.getRawImageData(0).weight
    assert weight.array.shape == (1024, 1024)
    np.testing.assert_almost_equal(weight.array, 0.)

    config['weight_ext'] = 3  # wt = 0
    config['badpix_ext'] = 2
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    weight = input.getRawImageData(0).weight
    assert weight.array.shape == (1024, 1024)
    np.testing.assert_almost_equal(weight.array, 0.)

    config['weight_ext'] = 8  # Even cols are = 0
    config['badpix_ext'] = 9  # Odd cols are > 0
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    weight = input.getRawImageData(0).weight
    assert weight.array.shape == (1024, 1024)
    np.testing.assert_almost_equal(weight.array, 0.)

    # Use a different file for badpix and weight.  These are hdu 2,1 in this file.
    config['weight_file_name'] = 'input/test_input_weight_00.fits'
    config['weight_ext'] = 1
    config['badpix_file_name'] = 'input/test_input_badpix_00.fits'
    config['badpix_ext'] = 0
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    weight = input.getRawImageData(0).weight
    assert weight.array.shape == (1024, 1024)
    np.testing.assert_almost_equal(weight.array, 0.)

    # Negative valued weights are invalid
    del config['weight_file_name']
    del config['badpix_file_name']
    config['weight_ext'] = 4
    input = piff.InputFiles(config)
    with CaptureLog() as cl:
        weight = input.getRawImageData(0, logger=cl.logger).weight
    assert 'Warning: weight map has invalid negative-valued pixels.' in cl.output

    # If some input values are zero, they can be treated as bad pixels with badpix_zeros
    del config['weight_ext']
    config['badpix_ext'] = 9
    input = piff.InputFiles(config, logger=logger)
    weight = input.getRawImageData(0).weight
    del config['badpix_ext']
    config['image_ext'] = 11
    config['badpix_zeros'] = True
    input = piff.InputFiles(config, logger=logger)
    weight2 = input.getRawImageData(0).weight
    np.testing.assert_array_equal(weight.array, weight2.array)

    # One image file with multiple HDUs should be treated as multiple images.
    config = {
                'image_file_name' : 'input/test_input_image_00.fits',
                'image_ext' : [0, 10],
                'cat_file_name' : 'input/test_input_cat_00.fits',
                'sky_file_name' : 'input/test_input_sky_00.fits.fz',
                'weight_file_name' : 'input/test_input_weight_00.fits',
                'weight_ext' : [0, 1],
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 2
    image, weight, image_pos, _, _ = input.getRawImageData(0)
    assert input.image_file_name == ['input/test_input_image_00.fits'] * 2
    assert input.cat_file_name == ['input/test_input_cat_00.fits'] * 2
    assert len(image_pos) == 100
    np.testing.assert_allclose(image.array,
                               fitsio.read('input/test_input_image_00.fits', ext=0) - sky)
    np.testing.assert_allclose(weight.array,
                               fitsio.read('input/test_input_weight_00.fits', ext=0))
    image, weight, image_pos, _, _ = input.getRawImageData(1)
    assert len(image_pos) == 100
    np.testing.assert_allclose(image.array,
                               fitsio.read('input/test_input_image_00.fits', ext=10) - sky)
    np.testing.assert_allclose(weight.array,
                               fitsio.read('input/test_input_weight_00.fits', ext=1))

    # Also exercise the matching nimages branch and dir-based resolution for weight/badpix
    # files, including broadcasting a single badpix file across multiple images.
    config = {
                'dir' : 'input',
                'nimages' : 2,
                'image_file_name' : 'test_input_image_00.fits',
                'image_ext' : [0, 10],
                'cat_file_name' : 'test_input_cat_00.fits',
                'weight_file_name' : 'test_input_weight_00.fits',
                'weight_ext' : [0, 1],
                'badpix_file_name' : 'test_input_badpix_00.fits',
                'badpix_ext' : 0,
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 2
    expected_weight0 = fitsio.read('input/test_input_weight_00.fits', ext=0)
    expected_weight0[1::2, :] = 0
    raw_data = input.getRawImageData(0)
    assert input.image_file_name == ['input/test_input_image_00.fits'] * 2
    assert input.cat_file_name == ['input/test_input_cat_00.fits'] * 2
    weight = raw_data.weight
    image_pos = raw_data.image_pos
    assert len(image_pos) == 100
    np.testing.assert_allclose(weight.array, expected_weight0)
    expected_weight1 = fitsio.read('input/test_input_weight_00.fits', ext=1)
    expected_weight1[1::2, :] = 0
    raw_data = input.getRawImageData(1)
    weight = raw_data.weight
    image_pos = raw_data.image_pos
    assert len(image_pos) == 100
    np.testing.assert_allclose(weight.array, expected_weight1)

    # Both weight_file_name and badpix_file_name can be a dict using the GalSim parser
    config['weight_file_name'] = { 'type': 'List', 'items': ['input/test_input_weight_00.fits'], }
    config['badpix_file_name'] = { 'type': 'List', 'items': ['input/test_input_badpix_00.fits'], }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 2
    raw_data = input.getRawImageData(0)
    assert input.image_file_name == ['input/test_input_image_00.fits'] * 2
    assert input.cat_file_name == ['input/test_input_cat_00.fits'] * 2
    weight = raw_data.weight
    image_pos = raw_data.image_pos
    assert len(image_pos) == 100
    np.testing.assert_allclose(weight.array, expected_weight0)
    raw_data = input.getRawImageData(1)
    weight = raw_data.weight
    image_pos = raw_data.image_pos
    assert len(image_pos) == 100
    np.testing.assert_allclose(weight.array, expected_weight1)

    # Nonfinite science pixels are masked and cleared.
    # Nonfinite and negative weights are masked.
    science = galsim.fits.read('input/test_input_image_00.fits').array.astype(float)
    science[30, 30:33] = [np.nan, np.inf, -np.inf]
    badpix = np.zeros(science.shape, dtype=np.int16)
    badpix[30, 30] = 1
    badpix[40, 40] = 1
    weight = np.ones(science.shape)
    weight[31, 30:34] = [np.nan, np.inf, -np.inf, -1.0]
    file_name = os.path.join('output', 'nonfinite_science.fits')
    with fitsio.FITS(file_name, 'rw', clobber=True) as f:
        f.write(science)
        f.write(weight)
        f.write(badpix)
    config = {
        'image_file_name': file_name,
        'cat_file_name': 'input/test_input_cat_00.fits',
        'weight_ext': 1,
        'badpix_ext': 2,
        'sky': 3.0,
    }
    with CaptureLog() as cl:
        reader = piff.InputFiles(config)
        raw_data = reader.getRawImageData(0, logger=cl.logger)
    assert 'weight map has non-finite pixels' in cl.output
    assert 'image has non-finite pixels' in cl.output
    expected_image = science - 3.0
    expected_image[30, 30:33] = 0 - 3.0  # The sky subtraction happens after they are set to 0.
    expected_weight = weight.copy()
    expected_weight[30, 30:33] = 0
    expected_weight[31, 30:34] = 0
    expected_weight[40, 40] = 0
    np.testing.assert_array_equal(raw_data.image.array, expected_image)
    np.testing.assert_array_equal(raw_data.weight.array, expected_weight)

@timer
def test_lsst_weight():
    """Test the way LSSTDM stores the weight (as a variance including signal)
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    # First with a sky level.  This isn't actually how LSST calexps are made (they are sky
    # subtracted), but it is how the input images are made.
    config = {
                'image_file_name' : 'input/test_input_image_00.fits',
                'cat_file_name' : 'input/test_input_cat_00.fits',
                'weight_ext' : 10,
                'sky' : { 'type': 'ImageHeaderValue', 'key': 'SKYLEVEL' },
                'gain' : { 'type': 'ImageHeaderValue', 'key': 'GAIN_A' },
                'invert_weight' : True,
                'remove_signal_from_weight' : True,
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image, weight, image_pos, props, _ = input.getRawImageData(0)
    assert len(image_pos) == 100
    assert image.array.shape == (1024, 1024)
    assert weight.array.shape == (1024, 1024)
    gain = props['gain'][0]
    sky = fitsio.read_header('input/test_input_image_00.fits')['SKYLEVEL']
    read_noise = 10
    expected_noise = sky / gain + read_noise**2 / gain**2
    print('expected noise = ',expected_noise)
    print('var = ',1./weight.array)
    np.testing.assert_allclose(weight.array, expected_noise**-1, rtol=1.e-6)

    # If the gain is not given, it can determine it automatically.
    config = {
                'image_file_name' : 'input/test_input_image_00.fits',
                'cat_file_name' : 'input/test_input_cat_00.fits',
                'weight_ext' : 10,
                'sky' : { 'type': 'ImageHeaderValue', 'key': 'SKYLEVEL' },
                'invert_weight' : True,
                'remove_signal_from_weight' : True,
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image, weight, image_pos, props, _ = input.getRawImageData(0)
    np.testing.assert_allclose(props['gain'], gain, rtol=1.e-6)
    np.testing.assert_allclose(weight.array, expected_noise**-1, rtol=1.e-6)

    # Now pretend that the sky is part of the signal, so the input can match how we would
    # do this when running on calexps.
    config = {
                'image_file_name' : 'input/test_input_image_00.fits',
                'cat_file_name' : 'input/test_input_cat_00.fits',
                'weight_ext' : 10,
                'gain' : { 'type': 'ImageHeaderValue', 'key': 'GAIN_A' },
                'invert_weight' : True,
                'remove_signal_from_weight' : True,
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image, weight, image_pos, props, _ = input.getRawImageData(0)
    assert len(image_pos) == 100
    assert image.array.shape == (1024, 1024)
    assert weight.array.shape == (1024, 1024)
    gain = props['gain'][0]
    read_noise = 10
    expected_noise = read_noise**2 / gain**2
    print('expected noise = ',expected_noise)
    print('var = ',1./weight.array)
    np.testing.assert_allclose(weight.array, expected_noise**-1, rtol=1.e-5)

    # Finally, check using a different file for the weight image.
    config = {
                'image_file_name' : 'input/test_input_image_00.fits',
                'cat_file_name' : 'input/test_input_cat_00.fits',
                'weight_file_name' : 'input/test_input_weight_00.fits',
                'gain' : { 'type': 'ImageHeaderValue', 'key': 'GAIN_A' },
                'invert_weight' : True,
                'remove_signal_from_weight' : True,
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.nimages == 1
    image, weight1, image_pos, props, _ = input.getRawImageData(0)
    assert len(image_pos) == 100
    assert image.array.shape == (1024, 1024)
    assert weight.array.shape == (1024, 1024)
    np.testing.assert_array_equal(weight1, weight)  # From previous test using hdu 10
    read_noise = 10
    expected_noise = read_noise**2 / gain**2
    print('expected noise = ',expected_noise)
    print('var = ',1./weight.array)
    np.testing.assert_allclose(weight.array, expected_noise**-1, rtol=1.e-5)


@timer
def test_gain_image():
    """Test passing an image for the gain, which different values at each pixel.
    """
    from piff.writers import FitsWriter
    from piff.readers import FitsReader

    # Draw several stars with GalSim and form the known per-pixel Poisson variance.
    signal = galsim.ImageD(128, 128, scale=0.2)
    positions = [(5.2, 6.3), (40.1, 48.6), (91.7, 99.4)]
    psf = galsim.Moffat(beta=3.5, fwhm=0.7)
    for pos, flux in zip(positions, [2000, 5000, 8000]):
        psf.withFlux(flux).drawImage(image=signal, center=galsim.PositionD(*pos),
                                    add_to_image=True)
    y, x = np.mgrid[:128, :128]
    gain = 2.0 + 0.01 * x + 0.005 * y
    sky = 15.0
    background_variance = 4.0 + sky / gain
    background_weight = 1.0 / background_variance
    background_weight[0, 0] = 0
    observed_weight = 1.0 / (background_variance + signal.array / gain)
    observed_weight[0, 0] = 0
    gain[0, 0] = 0  # Masked pixels need not have a usable gain.
    image_name = os.path.join('output', 'gain_science.fits')
    gain_name = os.path.join('output', 'gain_map.fits')
    cat_name = os.path.join('output', 'gain_cat.fits')
    with fitsio.FITS(image_name, 'rw', clobber=True) as f:
        f.write(signal.array + sky)
        f.write(observed_weight)
        f.write(gain, extname='GAIN')
        f.write(background_weight, extname='BACKGROUND_WEIGHT')
    fitsio.write(gain_name, gain, extname='GAIN', clobber=True)
    catalog = np.array([(x, y, sky) for x, y in positions],
                       dtype=[('x', float), ('y', float), ('sky', float)])
    fitsio.write(cat_name, catalog, clobber=True)
    config = {
        'image_file_name': image_name,
        'cat_file_name': cat_name,
        'weight_ext': 1,
        'sky': sky,
        'remove_signal_from_weight': True,
        'stamp_size': 24,
        'use_partial': True,
    }

    # Catalog sky levels preserve the known background variance during source-noise removal.
    catalog_config = dict(config, gain_ext='GAIN', sky_col='sky')
    catalog_config.pop('sky')
    catalog_data = piff.InputFiles(catalog_config).getRawImageData(0)
    np.testing.assert_allclose(catalog_data.weight.array, background_weight)

    # Numeric/named extensions and separate files give the same gain cutouts and weights.
    for options in [{'gain_ext': 2}, {'gain_ext': 'GAIN'}, {'gain_file_name': gain_name},
                    {'gain_file_name': image_name, 'gain_ext': 'GAIN'}]:
        reader = piff.InputFiles(dict(config, **options))
        raw_data = reader.getRawImageData(0)
        props = raw_data.extra_props
        gain_image = raw_data.gain_image
        np.testing.assert_array_equal(gain_image.array, gain)
        assert 'gain' not in props
        stars = reader.makeStars()
        assert len(stars) == len(positions)
        assert stars[0].image.array.size < 24**2
        for star in stars:
            bounds = star.image.bounds
            expected_gain = galsim.Image(gain)[bounds]
            np.testing.assert_array_equal(star.data.gain_image.array, expected_gain.array)
            assert 'gain' not in star.data.properties
            expected_variance = galsim.Image(background_variance)[bounds].array
            expected_weight = 1.0 / expected_variance
            expected_observed = galsim.Image(observed_weight)[bounds].array
            expected_weight[expected_observed == 0] = 0
            np.testing.assert_allclose(star.weight.array, expected_weight)
            np.testing.assert_allclose(star.addPoisson().weight.array, expected_observed)

    # Background-only weights use the map directly without first removing source variance.
    background_config = {
        **config,
        'gain_ext': 'GAIN',
        'weight_ext': 'BACKGROUND_WEIGHT',
        'remove_signal_from_weight': False,
    }
    background_stars = piff.InputFiles(background_config).makeStars()
    for original, loaded in zip(stars, background_stars):
        np.testing.assert_allclose(loaded.weight.array, original.weight.array)
        np.testing.assert_allclose(loaded.addPoisson().weight.array,
                                   original.addPoisson().weight.array)

    # Model Poisson updates replace, rather than accumulate, the source contribution.
    for star in stars:
        model = piff.Star(star.data.withNew(image=2 * star.image), star.fit)
        updated = star.addPoisson(model)
        use = star.weight.array != 0
        expected_variance = 1.0 / star.weight.array[use]
        expected_variance += 2 * star.image.array[use] / star.data.gain_image.array[use]
        np.testing.assert_allclose(1.0 / updated.weight.array[use], expected_variance)
        np.testing.assert_array_equal(updated.weight.array[~use], 0)
        np.testing.assert_array_equal(updated.addPoisson(model).weight.array, updated.weight.array)

    # Star.write omits gain images; InputFiles.load_images restores them from the source files.
    saved_name = os.path.join('output', 'gain_stars.fits')
    with FitsWriter.open(saved_name) as writer:
        piff.Star.write(stars, writer, 'stars')
    with FitsReader.open(saved_name) as fits_reader:
        restored = piff.Star.read(fits_reader, 'stars')
    assert all(star.data.gain_image is None for star in restored)
    restored = reader.load_images(restored)
    for original, loaded in zip(stars, restored):
        assert loaded.data.gain_image == original.data.gain_image
        np.testing.assert_array_equal(loaded.data.orig_weight.array,
                                      original.data.orig_weight.array)
        np.testing.assert_allclose(loaded.addPoisson().weight.array,
                                   original.addPoisson().weight.array)

    # Gain filenames support dir, globs, and config references.
    filename_config = dict(config)
    filename_config['dir'] = 'output'
    filename_config['image_file_name'] = 'gain_science.fits'
    filename_config['cat_file_name'] = 'gain_cat.fits'
    base = {'input': filename_config, 'gain_path': gain_name}
    for filename in ['gain_ma*.fits', {'type': 'List', 'items': [gain_name]}, '@gain_path']:
        filename_config['gain_file_name'] = filename
        loaded_stars = piff.InputFiles(filename_config, base=base).makeStars()
        assert len(loaded_stars) == len(stars)
        for original, loaded in zip(stars, loaded_stars):
            assert loaded.data.gain_image == original.data.gain_image

    # A single gain file can be reused across multiple science images.
    multi_config = dict(config)
    multi_config['image_file_name'] = [image_name] * 2
    multi_config['gain_file_name'] = gain_name
    multi_stars = piff.InputFiles(multi_config).makeStars()
    assert len(multi_stars) == 2 * len(stars)
    for original, loaded in zip(stars * 2, multi_stars):
        assert loaded.data.gain_image == original.data.gain_image

    # Gain extensions can vary by image using either an extension index or name.
    multi_config.pop('gain_file_name')
    multi_config['gain_ext'] = [2, 'GAIN']
    multi_stars = piff.InputFiles(multi_config).makeStars()
    for original, loaded in zip(stars * 2, multi_stars):
        assert loaded.data.gain_image == original.data.gain_image

    # Cannot combine gain image with scalar gain or gain_col.
    for map_option in [{'gain_ext': 2}, {'gain_file_name': gain_name}]:
        for value_option in [{'gain': 3.0}, {'gain_col': 'gain'}]:
            np.testing.assert_raises(ValueError, piff.InputFiles,
                                     dict(config, **map_option, **value_option))

    # Gain files must exist, have a valid filename config, and match the image count.
    for filename in ['output/missing_gain.fits', 17, 'input/test_input_image_*.fits']:
        np.testing.assert_raises(ValueError, piff.InputFiles, dict(config, gain_file_name=filename))

    # Invalid gains are masked.
    reader = piff.InputFiles(dict(config, gain_ext='GAIN'))
    for bad_value in [0, -1, np.nan, np.inf]:
        bad_gain = gain.copy()
        bad_gain[50, 50] = bad_value
        with fitsio.FITS(image_name, 'rw') as f:
            f[2].write(bad_gain)
        with CaptureLog() as cl:
            raw_data = reader.getRawImageData(0, logger=cl.logger)
        if np.isfinite(bad_value):
            assert 'gain image has non-positive pixels' in cl.output
        else:
            assert 'gain image has non-finite pixels' in cl.output
        expected_weight = background_weight.copy()
        expected_weight[50, 50] = 0
        np.testing.assert_allclose(raw_data.weight.array, expected_weight)
        masked_stars = reader.makeStars()
        assert len(masked_stars) == len(stars)
        assert masked_stars[1].weight(51, 51) == 0
        for star in masked_stars:
            np.testing.assert_allclose(star.weight.array,
                                       galsim.Image(expected_weight)[star.image.bounds].array)
            assert np.all(np.isfinite(star.addPoisson().weight.array))

    # An inconsistent gain that implies negative remaining variance masks the affected pixel.
    bad_gain = gain.copy()
    bad_gain[48, 39] = 0.001
    with fitsio.FITS(image_name, 'rw') as f:
        f[2].write(bad_gain)
    with CaptureLog() as cl:
        bad_stars = reader.makeStars(logger=cl.logger)
    assert bad_stars[1].weight(40, 49) == 0
    assert 'Masked 1 pixels with invalid variance' in cl.output

    # The gain image must be the same shape as the data image.
    with fitsio.FITS(image_name, 'rw') as f:
        f[2].reshape((64, 256))
    with np.testing.assert_raises(ValueError) as e:
        reader.makeStars()
    assert 'bounds' in str(e.exception)

@timer
def test_stars():
    """Test the input.makeStars function
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    dir = 'input'
    image_file = 'test_input_image_00.fits'
    cat_file = 'test_input_cat_00.fits'

    # Turn off two defaults for now (max_snr_weight=100 and use_partial=False)
    config = {
        'input' : {
                'dir' : dir,
                'image_file_name' : image_file,
                'cat_file_name' : cat_file,
                'weight_ext' : 1,
                'sky_col' : 'sky',
                'gain_col' : 'gain',
                'use_partial' : True,
             },
        'select': {
                'max_snr_weight' : 0,
        }
    }
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 100
    chipnum_list = [ star['chipnum'] for star in stars ]
    gain_list = [ star['gain'] for star in stars ]
    snr_list = [ star['snr'] for star in stars ]
    snr_list2 = [ piff.util.calculateSNR(star.data.image, star.data.orig_weight) for star in stars ]
    print('snr = ', np.min(snr_list), np.max(snr_list))
    np.testing.assert_array_equal(chipnum_list, 0)
    np.testing.assert_array_equal(gain_list, gain_list[0])
    np.testing.assert_almost_equal(snr_list, snr_list2, decimal=5)
    print('min_snr = ',np.min(snr_list))
    print('max_snr_weight = ',np.max(snr_list))
    assert np.min(snr_list) < 30.
    assert np.max(snr_list) > 600.

    # max_snr_weight increases the noise to achieve a maximum snr
    config['select']['max_snr_weight'] = 120
    config = galsim.config.CleanConfig(config)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 100
    snr_list = [ star['snr'] for star in stars ]
    print('snr = ', np.min(snr_list), np.max(snr_list))
    assert np.min(snr_list) < 30.
    assert np.max(snr_list) == 120.
    snr_list2 = [ piff.util.calculateSNR(star.data.image, star.data.orig_weight) for star in stars ]
    snr_list = np.array(snr_list)
    snr_list2 = np.array(snr_list2)
    lo = np.where(snr_list < 120)
    hi = np.where(snr_list == 120)
    # Uncorrected stars still have the same snr
    np.testing.assert_almost_equal(snr_list[lo], snr_list2[lo], decimal=5)
    # Corrected ones come out a little lower than the target.
    assert np.all(snr_list2[hi] <= 120.)
    assert np.all(snr_list2[hi] > 110.)

    # max_snr is equivalent but deprecated.
    del config['select']['max_snr_weight']
    config['select']['max_snr'] = 120
    config = galsim.config.CleanConfig(config)
    with CaptureLog() as cl:
        select = piff.FlagSelect(config['select'], logger=cl.logger)
    assert 'max_snr is deprecated as of version 1.7. Use max_snr_weight instead.' in cl.output
    assert 'max_snr' not in config['select']
    assert config['select']['max_snr_weight'] == 120
    stars2 = input.makeStars(logger=logger)
    stars2 = select.rejectStars(stars2, logger=logger)
    assert len(stars) == 100
    snr_list2 = [ star['snr'] for star in stars ]
    np.testing.assert_array_equal(snr_list2, snr_list)

    # The default is max_snr_weight == 100
    del config['select']['max_snr_weight']
    config = galsim.config.CleanConfig(config)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 100
    snr_list = np.array([ star['snr'] for star in stars ])
    print('snr = ', np.min(snr_list), np.max(snr_list))
    assert np.min(snr_list) < 30.
    assert np.max(snr_list) == 100.
    snr_list2 = [ piff.util.calculateSNR(star.data.image, star.data.orig_weight) for star in stars ]
    snr_list = np.array(snr_list)
    snr_list2 = np.array(snr_list2)
    lo = np.where(snr_list < 100)
    hi = np.where(snr_list == 100)
    np.testing.assert_almost_equal(snr_list[lo], snr_list2[lo], decimal=5)
    assert np.all(snr_list2[hi] <= 100.)

    # min_snr removes stars with a snr < min_snr
    config['select']['min_snr'] = 50
    config = galsim.config.CleanConfig(config)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    print('len should be ',len(snr_list[snr_list >= 50]))
    print('actual len is ',len(stars))
    assert len(stars) == len(snr_list[snr_list >= 50])
    assert len(stars) == 94  # hard-coded for this case, just to make sure
    snr_list = np.array([ star['snr'] for star in stars ])
    print('snr = ', np.min(snr_list), np.max(snr_list))
    assert np.min(snr_list) >= 50.
    assert np.max(snr_list) == 100.
    snr_list2 = [ piff.util.calculateSNR(star.data.image, star.data.orig_weight) for star in stars ]
    snr_list = np.array(snr_list)
    snr_list2 = np.array(snr_list2)
    lo = np.where(snr_list < 100)
    hi = np.where(snr_list == 100)
    np.testing.assert_almost_equal(snr_list[lo], snr_list2[lo], decimal=5)
    assert np.all(snr_list2[hi] <= 100.)

    # use_partial=False will skip any stars that are partially off the edge of the image
    for use_partial in [False, '$False']:
        config['input']['use_partial'] = use_partial
        input = piff.InputFiles(config['input'], logger=logger)
        stars = input.makeStars(logger=logger)
        stars = select.rejectStars(stars, logger=logger)
        print('new len is ',len(stars))
        assert len(stars) == 90  # skipped 4 additional stars

    # use_partial=False is the default
    del config['input']['use_partial']
    input = piff.InputFiles(config['input'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 90

    # Setting satur will skip any stars with a pixel above that value.
    # Here there is 1 star with a pixel > 1890
    config['input']['satur'] = { 'type': 'ImageHeaderValue', 'key': 'SATURAT' }
    input = piff.InputFiles(config['input'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 89
    # 3 more stars have pixels > 1850
    config['input']['satur'] = 1850
    input = piff.InputFiles(config['input'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    # Note: GalSim 2.5 changed the implementation of Moffat, which affects this test.
    # For this and some other tests below, we have different reference values depending on
    # whether the GalSim version is before or after the 2.5.0.
    assert len(stars) == 86 if galsim.__version_info__ < (2,5) else 88
    del config['input']['satur']

    # maxpixel_cut is almost the same thing, but figures out an equivalent flux cut and uses
    # that to avoid imparting a size selection bias.
    # For this set, it pulls in a few more to reject.
    config['select']['max_pixel_cut'] = 1850
    config = galsim.config.CleanConfig(config)
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 79 if galsim.__version_info__ < (2,5) else 80

    # Gratuitous coverage test.  If all objects have snr < 40, then max_pixel_cut doesn't
    # remove anything, since it only considers stars with snr > 40.
    config['select']['max_snr_weight'] = 30
    config = galsim.config.CleanConfig(config)
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 89
    del config['select']['max_snr_weight']
    del config['select']['max_pixel_cut']

    # size_reject=True rejects a few of these, mostly objects with neighbors.
    config['select']['size_reject'] = True
    config = galsim.config.CleanConfig(config)
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 87

    # The deprecated key warns and takes precedence over the new key, as in other migrations.
    config['select']['hsm_size_reject'] = 100.
    config = galsim.config.CleanConfig(config)
    with CaptureLog() as cl:
        select = piff.FlagSelect(config['select'], logger=cl.logger)
    assert 'hsm_size_reject is deprecated as of version 1.8. Use size_reject instead.' in cl.output
    assert select.size_reject == 100.
    assert config['select']['size_reject'] == 100.
    del config['select']['size_reject']

    # Reading and writing the old Python attribute also warns and aliases the new attribute.
    legacy_select = piff.FlagSelect({'size_reject': 3.})
    with np.testing.assert_warns(DeprecationWarning):
        assert legacy_select.hsm_size_reject == 3.
    with np.testing.assert_warns(DeprecationWarning):
        legacy_select.hsm_size_reject = 10.
    assert legacy_select.size_reject == 10.

    # size_reject can also be a float. (True is equivalent to 10.)
    config['select']['size_reject'] = 100.
    config = galsim.config.CleanConfig(config)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 89
    config['select']['size_reject'] = 3.
    config = galsim.config.CleanConfig(config)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 85 if galsim.__version_info__ < (2,5) else 87
    config['select']['size_reject'] = 10.
    config = galsim.config.CleanConfig(config)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    assert len(stars) == 87
    del config['select']['size_reject']

    # alt_x and alt_y also include some object completely off the image, which are always skipped.
    # (Don't do the min_snr anymore, since most of these stamps don't actually have any signal.)
    config['input']['x_col'] = 'alt_x'
    config['input']['y_col'] = 'alt_y'
    del config['select']['min_snr']
    config = galsim.config.CleanConfig(config)
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    print('new len is ',len(stars))
    assert len(stars) == 36

    # Also skip objects which are all weight=0
    config['input']['weight_ext'] = 3
    input = piff.InputFiles(config['input'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    print('new len is ',len(stars))
    assert len(stars) == 0

    # But not ones that are only partially weight=0
    config['input']['weight_ext'] = 8
    input = piff.InputFiles(config['input'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    print('new len is ',len(stars))
    assert len(stars) == 36

    # Check the masked pixel cut
    # This is a bit artificial, b/c 512 / 1024 of the pixels are masked in the test case
    del config['input']['x_col']
    del config['input']['y_col']
    config['input']['weight_ext'] = 8
    config['select']['max_mask_pixels'] = 513
    config = galsim.config.CleanConfig(config)
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    print('new len is ',len(stars))
    assert len(stars) == 95

    config['select']['max_mask_pixels'] = 500
    config = galsim.config.CleanConfig(config)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    print('new len is ',len(stars))
    assert len(stars) == 0

    # Check the edge fraction cut
    # with use_partial=True to make sure it catches edge case
    del config['select']['max_mask_pixels']
    config['select']['max_edge_frac'] = 0.25
    config['input']['use_partial'] = True
    config = galsim.config.CleanConfig(config)
    input = piff.InputFiles(config['input'], logger=logger)
    select = piff.FlagSelect(config['select'], logger=logger)
    stars = input.makeStars(logger=logger)
    stars = select.rejectStars(stars, logger=logger)
    print('new len is ',len(stars))
    assert len(stars) == 91

    # Check that negative snr flux yields 0, not an error (from sqrt(neg))
    # Negative flux is actually ok, since it gets squared, but if an image has negative weights
    # (which would be weird of course), then it could get to negative flux = wI^2.
    star0 = stars[0]
    star0.data.orig_weight *= -1.
    snr0 = piff.util.calculateSNR(star0.data.image, star0.data.orig_weight)
    assert snr0 == 0.

    # raw_snr=0 stars are allowed by default, but warn that they are noise-dominated.
    image0 = galsim.Image(8, 8, init_value=0., scale=1.)
    image1 = galsim.Image(8, 8, init_value=10., scale=1.)
    weight0 = galsim.Image(8, 8, init_value=1., scale=1.)
    weight1 = galsim.Image(8, 8, init_value=1., scale=1.)
    zero_snr_star = piff.Star(piff.StarData(image0, image0.true_center, weight0), None)
    positive_snr_star = piff.Star(piff.StarData(image1, image1.true_center, weight1), None)
    select = piff.FlagSelect({}, logger=logger)
    with CaptureLog(1) as cl:
        stars = select.rejectStars([zero_snr_star, positive_snr_star], logger=cl.logger)
    assert len(stars) == 2
    assert stars[0]['raw_snr'] == 0.
    assert "Found 1 candidate stars with S/N <= 0" in cl.output
    assert "no variance information" not in cl.output

    zero_snr_star.data._piff_default_weight = True
    with CaptureLog(1) as cl:
        select.rejectStars([zero_snr_star, positive_snr_star], logger=cl.logger)
    assert "no variance information" in cl.output


@timer
def test_select_min_sep():
    """Test select.min_sep culling of close neighbors in arcsec."""
    logger = None

    stars = [
        # Close pair on same chip: 3 pixels at 0.1 arcsec/pixel => 0.3 arcsec separation.
        piff.Star.makeTarget(x=10, y=10, scale=0.1, properties={'chipnum': 0}).withFlux(
            1.0, (0.0, 0.0)
        ),
        piff.Star.makeTarget(x=13, y=10, scale=0.1, properties={'chipnum': 0}).withFlux(
            1.0, (0.0, 0.0)
        ),
        # Farther star on same chip.
        piff.Star.makeTarget(x=30, y=10, scale=0.1, properties={'chipnum': 0}).withFlux(
            1.0, (0.0, 0.0)
        ),
        # Another chip, but only 0.1 arcsec from the second star; still a neighbor.
        piff.Star.makeTarget(x=14, y=10, scale=0.1, properties={'chipnum': 1}).withFlux(
            1.0, (0.0, 0.0)
        ),
    ]

    # Disable SNR clipping so this test only exercises min_sep neighbor rejection behavior.
    select = piff.FlagSelect({'max_snr_weight': 0, 'min_sep': 0.5}, logger=logger)
    kept = select.rejectStars(stars, logger=logger)
    assert [(s['chipnum'], s.x, s.y) for s in kept] == [(0, 30., 10.)]

    # A smaller threshold removes only the closest pair, which straddles two chips.
    select = piff.FlagSelect({'max_snr_weight': 0, 'min_sep': 0.2}, logger=logger)
    kept = select.rejectStars(stars, logger=logger)
    assert [(s['chipnum'], s.x, s.y) for s in kept] == [(0, 10., 10.), (0, 30., 10.)]

    # A threshold smaller than any separation should keep all stars.
    select = piff.FlagSelect({'max_snr_weight': 0, 'min_sep': 0.05}, logger=logger)
    kept = select.rejectStars(stars, logger=logger)
    assert len(kept) == 4

    # min_sep can also be parsed through the shared base config.
    config = {
        'min_sep_value': 0.5,
        'select': {
            'max_snr_weight': 0,
            'min_sep': '@min_sep_value',
        },
    }
    select = piff.FlagSelect(config['select'], base=config, logger=logger)
    kept = select.rejectStars(stars, logger=logger)
    assert len(kept) == 1

    # A nonstellar neighbor must still veto a candidate. Primary selection removes
    # the second object, but its position remains relevant to isolation.
    objects = [s.withProperties(candidate=(i != 1)) for i, s in enumerate(stars)]
    config = {'type': 'Properties', 'where': 'candidate',
              'max_snr_weight': 0, 'min_sep': 0.5}
    kept = piff.Select.process(config, objects)
    assert [(s['chipnum'], s.x, s.y) for s in kept] == [(0, 30., 10.)]

    # The same applies to neighbors dropped by a later rejection cut.
    kept = piff.Select.process({'max_snr_weight': 0, 'min_sep': 0.5,
                                'reject_where': 'x == 13'}, stars)
    assert [(s['chipnum'], s.x, s.y) for s in kept] == [(0, 30., 10.)]

    # A lone candidate is not necessarily isolated: its sole neighbor can be a galaxy.
    with np.testing.assert_raises(RuntimeError) as e:
        piff.Select.process(galsim.config.CleanConfig(config), objects[:2])
    assert 'All stars were rejected' in str(e.exception)
    kept = piff.Select.process(galsim.config.CleanConfig(config), objects[2:3])
    assert len(kept) == 1

    # Coincident catalog entries are distinct neighbors, rather than both being self.
    duplicate = objects[0].withProperties(candidate=False)
    with np.testing.assert_raises(RuntimeError) as e:
        piff.Select.process(galsim.config.CleanConfig(config), [objects[0], duplicate])
    assert 'All stars were rejected' in str(e.exception)

    # Invalid negative min_sep should raise when min_sep logic is used.
    with np.testing.assert_raises(ValueError):
        select = piff.FlagSelect({'max_snr_weight': 0, 'min_sep': -0.1}, logger=logger)
        select.rejectStars(stars, logger=logger)


@timer
def test_pointing():
    """Test how the pointing gets set in input.
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    dir = 'input'
    image_file = 'test_input_image_00.fits'
    cat_file = 'test_input_cat_00.fits'

    # First, with no ra, dec, pointing is None
    config = {
                'dir' : dir,
                'image_file_name' : image_file,
                'cat_file_name' : cat_file,
             }
    input = piff.InputFiles(config, logger=logger)
    assert input.getPointing(logger) is None

    # Explicit ra, dec as floats
    config['ra'] = 6.0
    config['dec'] = -30.0
    input = piff.InputFiles(config, logger=logger)
    input.readMetadata(logger=logger)
    np.testing.assert_almost_equal(input.pointing.ra.rad, np.pi/2.)
    np.testing.assert_almost_equal(input.pointing.dec.rad, -np.pi/6.)

    # Also ok as ints in this case
    config['ra'] = 6
    config['dec'] = -30
    input = piff.InputFiles(config, logger=logger)
    input.readMetadata(logger=logger)
    np.testing.assert_almost_equal(input.pointing.ra.rad, np.pi/2.)
    np.testing.assert_almost_equal(input.pointing.dec.rad, -np.pi/6.)

    # Strings as hh:mm:ss or dd:mm:ss
    config['ra'] = '06:00:00'
    config['dec'] = '-30:00:00'
    input = piff.InputFiles(config, logger=logger)
    input.readMetadata(logger=logger)
    np.testing.assert_almost_equal(input.pointing.ra.rad, np.pi/2.)
    np.testing.assert_almost_equal(input.pointing.dec.rad, -np.pi/6.)

    # Config expressions should also work.
    for ra, dec in [(6., '$-@input.ra*5'),
                    ('$5.0 + math.exp(0)', -30.),
                    ('$5.0 + math.exp(0)', '$-@input.ra*5')]:
        config['ra'] = ra
        config['dec'] = dec
        input = piff.InputFiles(config, logger=logger)
        input.readMetadata(logger=logger)
        np.testing.assert_almost_equal(input.pointing.ra.rad, np.pi/2.)
        np.testing.assert_almost_equal(input.pointing.dec.rad, -np.pi/6.)

    # Ra, dec can be values in the fits header.
    config['ra'] = { 'type': 'ImageHeaderValue', 'key': 'RA' }
    config['dec'] = { 'type': 'ImageHeaderValue', 'key': 'DEC' }
    input = piff.InputFiles(config)
    input.readMetadata()
    np.testing.assert_almost_equal(input.pointing.ra.rad, np.pi/2.)
    np.testing.assert_almost_equal(input.pointing.dec.rad, -np.pi/6.)

    # If multiple files, use the first one.
    config['image_file_name'] = 'test_input_image_*.fits'
    config['cat_file_name'] = 'test_input_cat_*.fits'
    input = piff.InputFiles(config, logger=logger)
    input.readMetadata(logger=logger)
    np.testing.assert_almost_equal(input.pointing.ra.rad, np.pi/2.)
    np.testing.assert_almost_equal(input.pointing.dec.rad, -np.pi/6.)

    # This used to be done with bare strings. This is still allowed, but deprecated.
    config['ra'] = 'RA'
    config['dec'] = 'DEC'
    with CaptureLog(1) as cl:
        input = piff.InputFiles(config, logger=cl.logger)
        input.readMetadata(logger=cl.logger)
    assert 'Using a bare FITS header key for ra is deprecated' in cl.output
    assert 'Using a bare FITS header key for dec is deprecated' in cl.output
    assert 'ImageHeaderValue' in cl.output
    np.testing.assert_almost_equal(input.pointing.ra.rad, np.pi/2.)
    np.testing.assert_almost_equal(input.pointing.dec.rad, -np.pi/6.)

    # Check invalid ra,dec values
    base_config = { 'dir' : dir, 'image_file_name' : image_file, 'cat_file_name' : cat_file }
    for error, coords in [
        (ValueError, {'ra': 0, 'dec': '00:00:00'}),
        (ValueError, {'ra': '00:00:00', 'dec': 0}),
        (ValueError, {'ra': 0*galsim.degrees, 'dec': 0*galsim.radians}),
        (KeyError, {'ra': 'bad_ra', 'dec': 'DEC'}),
        (KeyError, {'ra': 'RA', 'dec': 'bad_dec'}),
        (ValueError, {'ra': 'GS_WCS', 'dec': 'GS_WCS'}),
        (ValueError, {'ra': 0}),
        (ValueError, {'dec': 0}),
    ]:
        input = piff.InputFiles(dict(base_config, **coords))
        np.testing.assert_raises(error, input.readMetadata)

    # If image has celestial wcs, and no ra, dec specified then it will compute it for you
    config = {
                'dir' : dir,
                'image_file_name' : 'DECam_00241238_01.fits.fz',
                'cat_file_name' : 'DECam_00241238_01_cat.fits',
                'cat_ext' : 2,
                'x_col' : 'XWIN_IMAGE',
                'y_col' : 'YWIN_IMAGE',
             }
    input = piff.InputFiles(config, logger=logger)
    input.readMetadata(logger=logger)
    np.testing.assert_almost_equal(input.pointing.ra / galsim.hours, 4.063, decimal=3)
    np.testing.assert_almost_equal(input.pointing.dec / galsim.degrees, -51.471, decimal=3)

    # Similar, but not quite equal to teh TELRA, TELDEC, which is at center of exposure.
    config['ra'] = 'TELRA'
    config['dec'] = 'TELDEC'
    input = piff.InputFiles(config, logger=logger)
    input.readMetadata(logger=logger)
    np.testing.assert_almost_equal(input.pointing.ra / galsim.hours, 4.097, decimal=3)
    np.testing.assert_almost_equal(input.pointing.dec / galsim.degrees, -52.375, decimal=3)

    # We only have the one celestial wcs image in the repo, but with multiple ones, it will
    # average over all images.
    config = {
                'dir' : dir,
                'image_file_name' : ['DECam_00241238_01.fits.fz', 'DECam_00241238_01.fits.fz'],
                'cat_file_name' : ['DECam_00241238_01_cat.fits', 'DECam_00241238_01_cat.fits'],
                'cat_ext' : 2,
                'x_col' : 'XWIN_IMAGE',
                'y_col' : 'YWIN_IMAGE',
             }
    input = piff.InputFiles(config, logger=logger)
    input.readMetadata(logger=logger)
    np.testing.assert_almost_equal(input.pointing.ra / galsim.hours, 4.063, decimal=3)
    np.testing.assert_almost_equal(input.pointing.dec / galsim.degrees, -51.471, decimal=3)

@timer
def test_sky():
    """Test the different ways to specify a sky to subtract.
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    # First get the image without any sky subtraction.
    image_file = 'input/test_input_image_00.fits'
    cat_file = 'input/test_input_cat_00.fits'
    sky_file = 'input/test_input_sky_00.fits.fz'
    config = {
                'image_file_name' : image_file,
                'cat_file_name' : cat_file,
                'use_partial' : True,
             }
    input = piff.InputFiles(config, logger=logger)
    raw_image = input.getRawImageData(0).image
    raw_stars = input.makeStars(logger=logger)
    assert raw_image.array.shape == (1024, 1024)
    assert len(raw_stars) == 100

    # With a sky_col, it will subtract that value from each star's image
    config = {
                'image_file_name' : image_file,
                'cat_file_name' : cat_file,
                'use_partial' : True,
                'sky_col' : 'sky',
             }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image = raw_data.image
    extra_props = raw_data.extra_props
    stars = input.makeStars(logger=logger)
    np.testing.assert_allclose(image.array, raw_image.array)
    assert len(extra_props['sky']) == 100
    for i in range(len(stars)):
        assert stars[i]['sky'] == extra_props['sky'][i]
        np.testing.assert_allclose(stars[i].image.array, raw_stars[i].image.array - stars[i]['sky'])

    # If sky is given as a constant value, then that number is used.
    config = {
                'image_file_name' : image_file,
                'cat_file_name' : cat_file,
                'use_partial' : True,
                'sky' : 7,
             }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image = raw_data.image
    extra_props = raw_data.extra_props
    stars = input.makeStars(logger=logger)
    np.testing.assert_allclose(image.array, raw_image.array - 7)
    assert raw_data.sky == 7
    assert 'sky' not in extra_props
    for i in range(len(stars)):
        assert 'sky' not in stars[i].data.properties
        np.testing.assert_allclose(stars[i].image.array, raw_stars[i].image.array - 7)

    # Make sure reloading images doesn't subtract the background a second time.
    loaded = input.load_images(stars)
    for original, restored in zip(stars, loaded):
        np.testing.assert_array_equal(restored.image.array, original.image.array)

    # If sky is given as a string, it is a header key word.
    config = {
                'image_file_name' : image_file,
                'cat_file_name' : cat_file,
                'use_partial' : True,
                'sky' : { 'type': 'ImageHeaderValue', 'key': 'SKYLEVEL' },
             }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image = raw_data.image
    extra_props = raw_data.extra_props
    stars = input.makeStars(logger=logger)
    with fitsio.FITS(image_file, 'r') as f:
        sky = np.float32(f[0].read_header()['SKYLEVEL'])
    np.testing.assert_allclose(image.array, raw_image.array - sky)
    for i in range(len(stars)):
        np.testing.assert_allclose(stars[i].image.array, raw_stars[i].image.array - sky)

    # If sky_file_name is given then it is an image file to subtract
    # In this case, we made it so this image is a constant with values equal to SKYLEVEL from
    # the previous test, so keep the same value for sky.
    # Just need to round it to np.float32, since that's the dtype of the fits file.
    sky32 = np.float32(sky)
    config = {
                'image_file_name' : image_file,
                'cat_file_name' : cat_file,
                'use_partial' : True,
                'sky_file_name' : sky_file,
             }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image = raw_data.image
    extra_props = raw_data.extra_props
    stars = input.makeStars(logger=logger)
    np.testing.assert_allclose(image.array, raw_image.array - sky32)
    assert 'sky' not in extra_props  # No sky property in this case.
    for i in range(len(stars)):
        np.testing.assert_allclose(stars[i].image.array, raw_stars[i].image.array - sky32)

    # Can provide an explicit extension, although the default works fine in this case.
    config['sky_ext'] = 1
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image = raw_data.image
    extra_props = raw_data.extra_props
    stars = input.makeStars(logger=logger)
    np.testing.assert_allclose(image.array, raw_image.array - sky32)
    assert 'sky' not in extra_props
    for i in range(len(stars)):
        np.testing.assert_allclose(stars[i].image.array, raw_stars[i].image.array - sky32)

    # It can also use a provided dir
    config = {
                'dir' : 'input',
                'image_file_name' : image_file[6:],
                'cat_file_name' : cat_file[6:],
                'use_partial' : True,
                'sky_file_name' : sky_file[6:],
             }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image = raw_data.image
    extra_props = raw_data.extra_props
    stars = input.makeStars(logger=logger)
    np.testing.assert_allclose(image.array, raw_image.array - sky32)
    assert 'sky' not in extra_props
    for i in range(len(stars)):
        np.testing.assert_allclose(stars[i].image.array, raw_stars[i].image.array - sky32)

    # As with the other file names, sky_file_name can be parsed as a dict.
    config = {
                'image_file_name' : image_file,
                'cat_file_name' : cat_file,
                'use_partial' : True,
                'sky_file_name' : { 'type': 'List', 'items': [sky_file], },
             }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image = raw_data.image
    extra_props = raw_data.extra_props
    stars = input.makeStars(logger=logger)
    np.testing.assert_allclose(image.array, raw_image.array - sky32)
    assert 'sky' not in extra_props
    for i in range(len(stars)):
        np.testing.assert_allclose(stars[i].image.array, raw_stars[i].image.array - sky32)

    # Finally, a quick and dirty way to handle the sky is to use the median value in the image.
    # This is done by setting sky = 'median'
    config = {
                'image_file_name' : image_file,
                'cat_file_name' : cat_file,
                'use_partial' : True,
                'sky' : 'median',
             }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image = raw_data.image
    extra_props = raw_data.extra_props
    stars = input.makeStars(logger=logger)
    sky_med = np.median(raw_image.array)
    np.testing.assert_allclose(image.array, raw_image.array - sky_med)
    assert 'sky' not in extra_props
    for i in range(len(stars)):
        np.testing.assert_allclose(stars[i].image.array, raw_stars[i].image.array - sky_med)

    # Make sure a sky property can't sneak in via the property_cols or properties avenue.
    # These should still be invalid in conjunction with other sky specifications.
    for properties in [{'property_cols': ['sky']}, {'properties': {'sky': 7}}]:
        for sky_source in [{'sky': 0}, {'sky_file_name': sky_file}]:
            conflicting_config = {
                'image_file_name': image_file,
                'cat_file_name': cat_file,
                **properties,
                **sky_source,
            }
            reader = piff.InputFiles(conflicting_config)
            with np.testing.assert_raises(ValueError) as e:
                reader.getRawImageData(0)
            assert 'sky property' in str(e.exception)

    # Error if sky_file doesn't exist
    config['sky_file_name'] = sky_file[-2]
    with np.testing.assert_raises(ValueError):
        piff.InputFiles(config, logger=logger)

    # Also if not either a string or dict.
    config['sky_file_name'] = 77
    with np.testing.assert_raises(ValueError):
        piff.InputFiles(config, logger=logger)


@timer
def test_sep_sky():
    """Test sky=sep option to let SExtractor determine the background image.
    """
    # Use a sloping background with several stars and galaxies and detector noise.
    sep = pytest.importorskip('sep')
    rng = galsim.BaseDeviate(1234)
    y, x = np.mgrid[:384, :384]
    background = 100 + 0.05 * x + 0.03 * y
    science_image = galsim.ImageD(384, 384, scale=0.2)
    science_image.array[:] = background
    psf = galsim.Moffat(beta=3.5, fwhm=0.7).shear(g1=0.03, g2=-0.02)
    positions = [(71.3, 71.8), (155.4, 101.2), (289.1, 82.6),
                 (101.8, 260.2), (245.6, 291.3), (312.2, 225.6)]
    profiles = [psf.withFlux(flux) for flux in [2000, 5000, 8000, 3000]]
    for flux, radius in [(12000, 0.5), (4000, 0.3)]:
        galaxy = galsim.Exponential(half_light_radius=radius, flux=flux).shear(g1=0.2, g2=0.1)
        profiles.append(galsim.Convolve(psf, galaxy))
    for profile, (px, py) in zip(profiles, positions):
        bounds = galsim.BoundsI(int(px) - 24, int(px) + 24, int(py) - 24, int(py) + 24)
        profile.drawImage(image=science_image[bounds], center=galsim.PositionD(px, py),
                          add_to_image=True)
    gain = 4.0
    read_variance = 25.0
    science_image.addNoise(galsim.CCDNoise(rng, gain=gain,
                                           read_noise=gain * np.sqrt(read_variance)))
    science = science_image.array
    variance = read_variance + science / gain
    mask = np.zeros_like(science, dtype=np.int16)
    mask[80:96, 80:96] = 1
    science[mask != 0] = 0
    science[12, 12] = 0
    masked = (mask != 0) | (science == 0)
    file_name = os.path.join('output', 'sep_sky.fits')
    cat_name = os.path.join('output', 'sep_sky_cat.fits')
    sky_name = os.path.join('output', 'sep_sky_background.fits')
    with fitsio.FITS(file_name, 'rw', clobber=True) as f:
        f.write(science)
        f.write(1.0 / variance)
        f.write(mask)
    fitsio.write(cat_name, np.array(positions, dtype=[('x', float), ('y', float)]),
                 clobber=True)
    config = {
        'image_file_name': file_name,
        'cat_file_name': cat_name,
        'weight_ext': 1,
        'badpix_ext': 2,
        'badpix_zeros': True,
        'sky': 'sep',
        'gain': gain,
        'remove_signal_from_weight': True,
        'stamp_size': 24,
    }

    # SEP recovers the background to 1% despite sources and noise; Piff subtracts its full image.
    estimated = sep.Background(science, mask=masked).back()
    np.testing.assert_allclose(estimated[64:-64, 64:-64], background[64:-64, 64:-64], rtol=0.01)
    handler = piff.InputFiles(config)
    image, weight, _, props, _ = handler.getRawImageData(0)
    np.testing.assert_allclose(image.array, science - estimated)
    assert 'sky' not in props
    assert np.ptp(estimated) > 10

    # Removing source variance retains the spatial background variance and all masked weights.
    expected_weight = 1.0 / (read_variance + estimated / gain)
    expected_weight[masked] = 0
    np.testing.assert_allclose(weight.array, expected_weight)

    # A supplied sky image produces the same image and weights as the SEP-derived image.
    fitsio.write(sky_name, estimated, clobber=True)
    file_config = dict(config)
    file_config.pop('sky')
    file_config['sky_file_name'] = sky_name
    file_handler = piff.InputFiles(file_config)
    raw_data = file_handler.getRawImageData(0)
    file_image = raw_data.image
    file_weight = raw_data.weight
    np.testing.assert_allclose(file_image.array, image.array)
    np.testing.assert_allclose(file_weight.array, weight.array)

    # Stamp creation and reloading subtract the same background exactly once.
    stars = handler.makeStars()
    assert len(stars) == len(positions)
    loaded = handler.load_images(stars)
    for star, restored in zip(stars, loaded):
        np.testing.assert_allclose(star.image.array, image[star.image.bounds].array)
        np.testing.assert_allclose(star.weight.array, weight[star.weight.bounds].array)
        np.testing.assert_array_equal(restored.image.array, star.image.array)
        np.testing.assert_array_equal(restored.weight.array, star.weight.array)

@timer
def test_sep_detection():
    """Test using sep for detection.
    """
    sep = pytest.importorskip('sep')

    # Make a small image with ten sources.
    sky = 100.0
    gain = 4.0
    read_variance = 9.0
    fwhm = 0.9
    image = galsim.ImageD(256, 256, xmin=101, ymin=201, scale=0.2, init_value=sky)
    # Note: the test is moderately dependent on the rng seed. A bad seed can put sources
    # on top of each other. This one is confirmed to have 10 isolated objects.
    rng = np.random.default_rng(123)
    ftrue = np.linspace(700, 2500, 10)
    xtrue = rng.uniform(30.,226.,10) + image.xmin
    ytrue = rng.uniform(30.,226.,10) + image.ymin
    print('xtrue = ',xtrue)
    print('ytrue = ',ytrue)
    for flux, x, y in zip(ftrue, xtrue, ytrue):
        profile = galsim.Gaussian(fwhm=fwhm, flux=flux)
        profile.drawImage(image=image, center=galsim.PositionD(x, y), add_to_image=True)
    noise = galsim.CCDNoise(galsim.BaseDeviate(5678), gain=gain,
                            read_noise=gain * np.sqrt(read_variance))
    image.addNoise(noise)
    weight = galsim.Image(1/(read_variance + image.array / gain),
                          bounds=image.bounds, scale=0.3)

    # A badpix mask fully masks one of the sources.
    badpix = galsim.ImageS(image.bounds, wcs=image.wcs)
    badpix[galsim.BoundsI(int(xtrue[3])-10, int(xtrue[3])+11,
                          int(ytrue[3])-10, int(ytrue[3])+11)].fill(1)

    # Write all the images to a fits file.
    source_file = os.path.join('output', 'sep_sources.fits')
    galsim.fits.writeMulti([image, weight, badpix], source_file, clobber=True)

    # Let sep detect the objects, rather than use an input catalog.
    config = {
        'image_file_name': source_file,
        'weight_ext': 1,
        'sky': 'sep',
        'gain': gain,
        'remove_signal_from_weight': True,
        'property_cols': ['flux', 'npix'],
        'properties': {
            'mean_signal': '$flux / npix',
        },
        'detect': {
            'type': 'sep',
        },
    }
    stars, _, _, _ = piff.Input.process(config)
    assert len(stars) == 10
    xdet = [star.x for star in stars]
    ydet = [star.y for star in stars]
    fdet = [star['flux'] for star in stars]
    print('x = ',sorted(xdet))
    print('y = ',sorted(ydet))
    print('f = ',sorted(fdet))
    print('xtrue = ',sorted(xtrue))
    print('ytrue = ',sorted(ytrue))
    print('ftrue = ',sorted(ftrue))
    # Some of these are too faint for a good centroid, but all within 1 pixel.
    np.testing.assert_allclose(sorted(xdet), sorted(xtrue), atol=1.0)
    np.testing.assert_allclose(sorted(ydet), sorted(ytrue), atol=1.0)

    # Detection runs after sky subtraction and remove_signal_from_weight.
    # It includes setting gain and mean_signal properties on each star.
    expected_weight = 1 / (read_variance + sky / gain)
    for star in stars:
        assert star['gain'] == gain
        assert np.isclose(star['mean_signal'], star['flux'] / star['npix'])
        np.testing.assert_allclose(star.weight.array, expected_weight, rtol=0.01)

    # If SEP runs out of space in its pixel buffer, Piff gives it more space.
    # We test this by lowering the DEFAULT_PIXSTACK to a value that will definitely fail
    # and need to be increased a few times.
    original_stack = sep.get_extract_pixstack()
    with mock.patch.object(piff.detect, 'DEFAULT_PIXSTACK', 8):
        starsx, _, _, _ = piff.Input.process(config)
    assert len(starsx) == 10
    assert sep.get_extract_pixstack() == original_stack

    # A higher threshold will only find some of the sources.
    few_stars, _, _, _ = piff.Input.process(dict(config, detect={
        'type': 'sep',
        'threshold': 20,
    }))
    assert len(few_stars) == 6

    # A perfectly matched kernel detects more marginal objects
    matched, _, _, _ = piff.Input.process(dict(config, detect={
        'type': 'sep',
        'threshold': 20,
        'fwhm_pixels': 4.5,  # = fwhm / image.scale,
    }))
    assert len(matched) == 8

    # If the kernel is too large, it will miss some of the fainter stars.
    broad, _, _, _ = piff.Input.process(dict(config, detect={
        'type': 'sep',
        'threshold': 20,
        'fwhm_pixels': 15,
    }))
    assert len(broad) == 6

    # A kernel that is much too small has even more trouble than the default.
    narrow, _, _, _ = piff.Input.process(dict(config, detect={
        'type': 'sep',
        'threshold': 20,
        'fwhm_pixels': 1.2,
    }))
    assert len(narrow) == 3

    # A threshold above all sources' peak matched-filter S/N yields no detections.
    no_stars = piff.InputFiles(dict(config, detect={
        'type': 'sep',
        'threshold': 200,
    })).makeStars()
    assert len(no_stars) == 0

    # Similarly, min_area can be too large to find anything.
    no_stars_area = piff.InputFiles(dict(config, detect={
        'type': 'sep',
        'min_area': 70
    })).makeStars()
    assert len(no_stars_area) == 0

    # The derived property can be used downstream for selection.
    select_config = {
        'type': 'Properties',
        'where': 'mean_signal > 30',
        'max_snr_weight': 0,
    }
    selected = piff.Select.process(select_config, stars)
    assert len(selected) == 4
    for star in selected:
        assert star['mean_signal'] > 30

    # A bad-pixel mask excludes one of the sources.
    masked, _, _, _ = piff.Input.process(dict(config, badpix_ext=2))
    assert len(masked) == 9

    # With no configured gain, Piff will calculate it automatically and attach it to each star.
    inferred, _, _, _ = piff.Input.process(dict(config, sky=100, gain=None))
    assert len(inferred) == 10
    for star in inferred:
        np.testing.assert_allclose(star['gain'], gain)
        np.testing.assert_allclose(star.weight.array, expected_weight)

    # For uniform noise, the default kernel reduces the noise by a factor of 3/8.
    # Thus a conv threshold of 1.5 is equivalent to a matched threshold of 4.
    conv, _, _, _ = piff.Input.process(dict(config, sky=100, gain=None, detect={
        'type': 'sep',
        'filter_type': 'conv',
        'threshold': 1.5,
    }))
    np.testing.assert_allclose([s.x for s in conv], [s.x for s in inferred])
    np.testing.assert_allclose([s.y for s in conv], [s.y for s in inferred])

    # Check invalid inputs.
    np.testing.assert_raises(ValueError, piff.SEPDetect, threshold=0)
    np.testing.assert_raises(ValueError, piff.SEPDetect, threshold=-1)
    np.testing.assert_raises(ValueError, piff.SEPDetect, min_area=0)
    np.testing.assert_raises(ValueError, piff.SEPDetect, min_area=-1)
    np.testing.assert_raises(ValueError, piff.SEPDetect, fwhm_pixels=0)
    np.testing.assert_raises(ValueError, piff.SEPDetect, fwhm_pixels=-1)

    # SEP checks the filter_type.
    with np.testing.assert_raises(ValueError):
        piff.SEPDetect(filter_type='invalid').detect(image, weight)

    # Trying to use a column that SEP doesn't return gives an error.
    with np.testing.assert_raises(ValueError) as e:
        piff.Input.process(dict(config, flag_col='missing'))
    assert str(e.exception) == (
        "flag_col = missing is not a column in the detection catalog")

    # Detection happens too late to supply sky or gain columns for calibration.
    del config['sky']
    del config['gain']
    np.testing.assert_raises(ValueError, piff.InputFiles, dict(config, sky_col='sky'))
    np.testing.assert_raises(ValueError, piff.InputFiles, dict(config, gain_col='gain'))

    # Detection types must be registered and have unique names.
    with np.testing.assert_raises(ValueError):
        class DuplicateDetect(piff.Detect):
            _type_name = 'sep'
    np.testing.assert_raises(ValueError, piff.Detect.process, {'type': 'invalid'}, image, weight)

    # The base class doesn't implement detection.
    np.testing.assert_raises(NotImplementedError, piff.Detect().detect, image, weight)


@timer
def test_sed_col():
    """Test per-star SED loading from a catalog filename column (input.sed_col).
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    # Main success path: each star selects its SED from the sed_file column.
    config = {
        'dir': 'input',
        'image_file_name': 'test_input_image_00.fits',
        'cat_file_name': 'test_input_cat_00.fits',
        'x_col': 'x',
        'y_col': 'y',
        'sed_col': 'sed_file',
        'sed_wave_type': 'nm',
        'sed_flux_type': 'erg cm**(-2) s**(-1) angstrom**(-1)',
        'bandpass': {'type': 'RomanBandpass', 'name': 'H158'},
    }
    piff.StarData._sed_cache = {}
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image_pos = raw_data.image_pos
    extra_props = raw_data.extra_props
    assert not piff.StarData._sed_cache
    stars = input.makeStars(logger=logger)
    assert not piff.StarData._sed_cache
    seds = [star.data.sed_eff for star in stars]
    bandpass = galsim.roman.getBandpasses()['H158']
    flat_bandpass = make_flat(bandpass)
    assert len(image_pos) == 100
    assert len(seds) == 95  # Five catalog positions do not produce usable image stamps.
    assert 'sed_eff' not in extra_props

    assert len(stars) > 0
    for star in stars[:8]:
        assert isinstance(star.data.sed_eff, galsim.SED)
        assert 'sed_eff' not in star.data.property_types
        with np.testing.assert_raises(KeyError):
            star['sed_eff']
        np.testing.assert_allclose(
            star.data.sed_eff.calculateFlux(flat_bandpass), 1.0, rtol=1.0e-12, atol=0.0
        )
        assert star['sed_tol'] == 0.0

    # Repeated file names should reuse the same cached SED object.
    assert seds[0] is seds[4]
    assert seds[1] is seds[5]
    assert seds[0] is not seds[1]

    # Distinct template spectra should have different flux at a representative wavelength.
    sed_vals = [float(seds[i](1500.0)) for i in range(4)]
    assert len(np.unique(np.round(sed_vals, 12))) > 1

    # Invalid sed_col should raise.
    config2 = dict(config, sed_col='not_a_column')
    input = piff.InputFiles(config2, logger=logger)
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)

    # With a sed_file_name dict, sed_col entries act as labels into the mapping.
    config3 = dict(config, sed_col='sed_label', sed_file_name='test_sed_map.yaml')
    input = piff.InputFiles(config3, logger=logger)
    extra_props2 = input.getRawImageData(0).extra_props
    seds2 = [star.data.sed_eff for star in input.makeStars(logger=logger)]
    assert 'sed_eff' not in extra_props2
    assert seds2[0] is seds2[4]
    assert seds2[1] is seds2[5]
    assert seds2[0] is not seds2[1]
    np.testing.assert_allclose(
        float(seds2[0](1500.0)),
        float(seds[0](1500.0)),
        rtol=1.0e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        float(seds2[1](1500.0)),
        float(seds[1](1500.0)),
        rtol=1.0e-12,
        atol=0.0,
    )

    # Missing label in sed_file_name mapping should raise.
    bad_map = {
        'F': 'xsl_spectrum_X0529_merged.fits',
        'G': 'xsl_spectrum_X0203_merged.fits',
        'K': 'xsl_spectrum_X0066_merged_scl.fits',
    }
    input = piff.InputFiles(dict(config3, sed_file_name=bad_map), logger=logger)
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)

    # sed_file_name YAML must parse to a dict for mapping mode.
    input = piff.InputFiles(
        dict(config3, sed_file_name='test_sed_bad_map.yaml'),
        logger=logger
    )
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)


@timer
def test_single_sed():
    """Test single-file SED mode (sed_file_name)
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    config = {
        'dir': 'input',
        'image_file_name': 'test_input_image_00.fits',
        'cat_file_name': 'test_input_cat_00.fits',
        'x_col': 'x',
        'y_col': 'y',
        'sed_file_name': 'vega.txt',
        'sed_wave_type': 'Angstrom',
        'sed_flux_type': 'flambda',
        'bandpass': {
            'type': 'Eval',
            'str': "galsim.Bandpass(lambda wave: 1.0, 'Angstrom', "
                   "blue_limit=1000.0, red_limit=2000.0)",
        },
    }
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image_pos = raw_data.image_pos
    extra_props = raw_data.extra_props
    seds = [star.data.sed_eff for star in input.makeStars(logger=logger)]
    assert len(image_pos) == 100
    assert len(seds) == 95

    bandpass = galsim.Bandpass(lambda wave: 1.0, 'Angstrom', blue_limit=1000, red_limit=2000)
    ref_sed = galsim.SED('vega.txt', wave_type='Angstrom', flux_type='flambda')
    ref_sed = ref_sed.withFlux(1.0, bandpass)
    np.testing.assert_allclose(
        float(seds[0](100.0)),
        float(ref_sed(100.0)),
        rtol=1.0e-12,
        atol=0.0,
    )

    # An analytic SED expression combined with an analytic bandpass can still have no wave_list
    # after forming sed * bandpass, which should take the len(wave) == 0 branch in _read_sed_file.
    config['sed_file_name'] = '1./wave'
    input = piff.InputFiles(config, logger=logger)
    raw_data = input.getRawImageData(0)
    image_pos = raw_data.image_pos
    extra_props = raw_data.extra_props
    seds = [star.data.sed_eff for star in input.makeStars(logger=logger)]
    assert len(image_pos) == 100
    assert len(seds) == 95
    assert seds[0] is seds[1]
    assert len(seds[0].wave_list) == 0

    # A single XSL SED file can be applied to all stars.
    config = {
        'dir': 'input',
        'image_file_name': 'test_input_image_00.fits',
        'cat_file_name': 'test_input_cat_00.fits',
        'x_col': 'x',
        'y_col': 'y',
        'sed_file_name': 'xsl_spectrum_X0203_merged.fits',
        'sed_wave_type': 'nm',
        'sed_flux_type': 'erg cm**(-2) s**(-1) angstrom**(-1)',
        'bandpass': {'type': 'RomanBandpass', 'name': 'H158'},
    }
    piff.StarData._sed_cache = {}
    input = piff.InputFiles(config, logger=logger)
    props = input.getRawImageData(0).extra_props
    seds = [star.data.sed_eff for star in input.makeStars(logger=logger)]
    assert len(seds) == 95
    assert seds[0] is seds[1]
    assert props['sed_tol'][0] == 0.0
    np.testing.assert_allclose(
        float(seds[0](1500.0)),
        float(seds[37](1500.0)),
        rtol=0.0,
        atol=0.0,
    )

    # If both sed_col and sed_file_name are present, sed_file_name is treated as a mapping
    # source for sed_col values, not as a fallback single SED file.
    config2 = dict(config, sed_col='sed_file')
    input = piff.InputFiles(config2, logger=logger)
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)

    # Blank and missing sed_file_name should raise.
    config3 = dict(config, sed_file_name='   ')
    input = piff.InputFiles(config3, logger=logger)
    np.testing.assert_raises(ValueError, input.getRawImageData, 0)

    config4 = dict(config, sed_file_name='missing_sed_file_for_test.fits')
    input = piff.InputFiles(config4, logger=logger)
    piff.StarData._sed_cache = {}
    missing_stars = input.makeStars(logger=logger)
    assert not piff.StarData._sed_cache
    with np.testing.assert_raises(ValueError):
        missing_stars[0].data.sed_eff

    # Invalid wave-type strings should raise when SED parsing is used.
    config5 = dict(config, sed_wave_type='nm/s')
    input = piff.InputFiles(config5, logger=logger)
    with np.testing.assert_raises(ValueError):
        input.makeStars(logger=logger)[0].data.sed_eff

    # Absolute path for sed_file_name also works.
    test_dir = os.path.dirname(os.path.realpath(__file__))
    abs_sed = os.path.join(test_dir, 'input', 'xsl_spectrum_X0203_merged.fits')
    input = piff.InputFiles(dict(config, sed_file_name=abs_sed), logger=logger)
    assert isinstance(input.makeStars(logger=logger)[0].data.sed_eff, galsim.SED)

    # Missing/invalid unit specifications raise clear errors.
    input = piff.InputFiles(dict(config, sed_wave_type=None), logger=logger)
    with np.testing.assert_raises(ValueError) as e:
        input.makeStars(logger=logger)[0].data.sed_eff
    assert "wave_type is required" in str(e.exception)

    input = piff.InputFiles(dict(config, sed_flux_type=None), logger=logger)
    with np.testing.assert_raises(ValueError) as e:
        input.makeStars(logger=logger)[0].data.sed_eff
    assert "flux_type is required" in str(e.exception)

    input = piff.InputFiles(dict(config, sed_wave_type='bad_wave'), logger=logger)
    with np.testing.assert_raises(ValueError) as e:
        input.makeStars(logger=logger)[0].data.sed_eff
    assert "Invalid sed_wave_type" in str(e.exception)

    input = piff.InputFiles(dict(config, sed_flux_type='bad_flux'), logger=logger)
    with np.testing.assert_raises(ValueError) as e:
        input.makeStars(logger=logger)[0].data.sed_eff
    assert "Invalid sed_flux_type" in str(e.exception)

    # Existing non-FITS file fails when forced through FITS fallback.
    input = piff.InputFiles(dict(config, sed_file_name='table_xsl_dr3.dat'), logger=logger)
    with np.testing.assert_raises(ValueError) as e:
        input.makeStars(logger=logger)[0].data.sed_eff
    assert "Could not read SED file" in str(e.exception)

    # FITS image HDU that is not a table fails table parsing.
    input = piff.InputFiles(dict(config, sed_file_name='test_input_image_00.fits'),
                            logger=logger)
    with np.testing.assert_raises(ValueError) as e:
        input.makeStars(logger=logger)[0].data.sed_eff
    assert "Could not parse SED file" in str(e.exception)
    assert "as a FITS table" in str(e.exception)

    # Invalid FITS keys raise errors.
    input = piff.InputFiles(dict(config, sed_wave_key='NO_WAVE'), logger=logger)
    with np.testing.assert_raises(ValueError) as e:
        input.makeStars(logger=logger)[0].data.sed_eff
    assert "sed_wave_key" in str(e.exception)

    input = piff.InputFiles(dict(config, sed_flux_key='NO_FLUX'), logger=logger)
    with np.testing.assert_raises(ValueError) as e:
        input.makeStars(logger=logger)[0].data.sed_eff
    assert "sed_flux_key" in str(e.exception)

    config6 = dict(config)
    del config6['bandpass']
    with np.testing.assert_raises(ValueError) as e:
        piff.InputFiles(config6, logger=logger).getRawImageData(0)
    assert "bandpass is required" in str(e.exception)


@timer
def test_sed_thin():
    """Test SED reduction on first access (sed_tol, sed_max_samples)."""
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    config = {
        'dir': 'input',
        'image_file_name': 'test_input_image_00.fits',
        'cat_file_name': 'test_input_cat_00.fits',
        'x_col': 'x',
        'y_col': 'y',
        'sed_file_name': 'xsl_spectrum_X0203_merged.fits',
        'sed_wave_type': 'nm',
        'sed_flux_type': 'erg cm**(-2) s**(-1) angstrom**(-1)',
        'bandpass': {'type': 'RomanBandpass', 'name': 'H158'},
    }

    bandpass = galsim.roman.getBandpasses()['H158']
    flat_bandpass = make_flat(bandpass)

    def weighted_line_fit(wave, flux):
        weights = np.empty_like(wave)
        weights[0] = 0.5 * (wave[1] - wave[0])
        weights[-1] = 0.5 * (wave[-1] - wave[-2])
        weights[1:-1] = 0.5 * (wave[2:] - wave[:-2])
        X = np.column_stack([np.ones_like(wave), wave])
        Xw = X * np.sqrt(weights)[:, np.newaxis]
        yw = flux * np.sqrt(weights)
        return np.linalg.lstsq(Xw, yw, rcond=None)[0]

    # First default is no thinning.
    piff.StarData._sed_cache = {}
    input = piff.InputFiles(config, logger=logger)
    props = input.getRawImageData(0).extra_props
    seds = [star.data.sed_eff for star in input.makeStars(logger=logger)]
    sed = seds[0]
    assert seds[0] is seds[1]
    assert props['sed_tol'][0] == 0.0
    assert props['sed_max_samples'][0] == 0
    np.testing.assert_allclose(
        sed.calculateFlux(flat_bandpass),
        1.0,
        rtol=1.0e-12,
        atol=0.0,
    )

    # Now test with a non-trivial thinning value.
    piff.StarData._sed_cache = {}
    thin_config = dict(config, sed_tol=0.1)
    input = piff.InputFiles(thin_config, logger=logger)
    thin_props = input.getRawImageData(0).extra_props
    thin_seds = [star.data.sed_eff for star in input.makeStars(logger=logger)]
    thin_sed = thin_seds[0]
    assert thin_seds[0] is thin_seds[1]
    assert thin_props['sed_tol'][0] == 0.1
    assert thin_props['sed_max_samples'][0] == 0
    assert thin_sed is not sed
    assert len(thin_sed.wave_list) < len(sed.wave_list)
    np.testing.assert_allclose(
        thin_sed.calculateFlux(flat_bandpass), 1.0, rtol=1.0e-12, atol=0.0
    )
    assert thin_sed.blue_limit == bandpass.blue_limit
    assert thin_sed.red_limit == bandpass.red_limit

    # Hard cap the number of samples and refit their values for the best piecewise-linear
    # approximation of the original effective SED.
    piff.StarData._sed_cache = {}
    sample_config = dict(config, sed_max_samples=2)
    input = piff.InputFiles(sample_config, logger=logger)
    sample_props = input.getRawImageData(0).extra_props
    sample_seds = [star.data.sed_eff for star in input.makeStars(logger=logger)]
    sample_sed = sample_seds[0]
    assert sample_seds[0] is sample_seds[1]
    assert sample_props['sed_tol'][0] == 0.0
    assert sample_props['sed_max_samples'][0] == 2
    assert len(sample_sed.wave_list) == 2
    np.testing.assert_allclose(
        sample_sed.calculateFlux(flat_bandpass), 1.0, rtol=1.0e-12, atol=0.0
    )
    wave = np.array(sed.wave_list, dtype=float)
    flux = np.array([sed(w) for w in wave], dtype=float)
    sample_wave = np.array(sample_sed.wave_list, dtype=float)
    sample_flux = np.array([sample_sed(w) for w in sample_wave], dtype=float)
    fit0, fit1 = weighted_line_fit(wave, flux)
    sample0, sample1 = weighted_line_fit(sample_wave, sample_flux)
    np.testing.assert_allclose(sample1, fit1, rtol=1.0e-3, atol=0.0)

    # The two options can be used together: first use sed_tol to choose candidate samples,
    # then trim to a maximum count and refit their values.
    piff.StarData._sed_cache = {}
    combo_config = dict(config, sed_tol=0.1, sed_max_samples=4)
    input = piff.InputFiles(combo_config, logger=logger)
    combo_props = input.getRawImageData(0).extra_props
    combo_seds = [star.data.sed_eff for star in input.makeStars(logger=logger)]
    combo_sed = combo_seds[0]
    assert combo_props['sed_tol'][0] == 0.1
    assert combo_props['sed_max_samples'][0] == 4
    assert len(combo_sed.wave_list) == 4
    np.testing.assert_allclose(
        combo_sed.calculateFlux(flat_bandpass), 1.0, rtol=1.0e-12, atol=0.0
    )

    # A large enough sed_max_samples should be a no-op after the sed_tol thinning stage.
    piff.StarData._sed_cache = {}
    no_op_config = dict(config, sed_tol=0.1, sed_max_samples=100)
    input = piff.InputFiles(no_op_config, logger=logger)
    no_op_props = input.getRawImageData(0).extra_props
    no_op_seds = [star.data.sed_eff for star in input.makeStars(logger=logger)]
    no_op_sed = no_op_seds[0]
    assert no_op_props['sed_tol'][0] == 0.1
    assert no_op_props['sed_max_samples'][0] == 100
    assert len(no_op_sed.wave_list) == len(thin_sed.wave_list)
    np.testing.assert_array_equal(
        [no_op_sed(w) for w in no_op_sed.wave_list],
        [thin_sed(w) for w in thin_sed.wave_list],
    )

    # sed_max_samples must be >= 2 if provided.
    piff.StarData._sed_cache = {}
    bad_config = dict(config, sed_max_samples=1)
    with np.testing.assert_raises(ValueError):
        piff.InputFiles(bad_config, logger=logger).makeStars(logger=logger)[0].data.sed_eff

@timer
def test_sed_star_io():
    """Test that star serialization stores SED metadata without requiring the SED files on read.
    """
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    config = {
        'dir': 'input',
        'image_file_name': 'test_input_image_00.fits',
        'cat_file_name': 'test_input_cat_00.fits',
        'x_col': 'x',
        'y_col': 'y',
        'sed_col': 'sed_file',
        'sed_wave_type': 'nm',
        'sed_flux_type': 'erg cm**(-2) s**(-1) angstrom**(-1)',
        'sed_tol': 0.1,
        'sed_max_samples': 6,
        'bandpass': {'type': 'RomanBandpass', 'name': 'H158'},
    }
    piff.StarData._sed_cache = {}
    stars = piff.InputFiles(config, logger=logger).makeStars(logger=logger)
    assert len(stars) > 10
    assert isinstance(stars[0].data.sed_eff, galsim.SED)
    assert 'sed_eff' not in stars[0].data.properties
    assert 'sed_file_name' in stars[0].data.properties
    assert 'sed_wave_type' in stars[0].data.properties
    assert 'sed_flux_type' in stars[0].data.properties
    assert 'sed_wave_key' in stars[0].data.properties
    assert 'sed_flux_key' in stars[0].data.properties
    assert 'sed_tol' in stars[0].data.properties
    assert 'sed_max_samples' in stars[0].data.properties

    file_name = os.path.join('output', 'sed_star_io.fits')
    with piff.writers.FitsWriter.open(file_name) as w:
        piff.Star.write(stars, w, 'stars')

    with fitsio.FITS(file_name) as f:
        cols = f['stars'].get_colnames()
    assert 'sed' not in cols
    assert 'sed_file_name' in cols
    assert 'sed_wave_type' in cols
    assert 'sed_flux_type' in cols
    assert 'sed_wave_key' in cols
    assert 'sed_flux_key' in cols
    assert 'sed_tol' in cols
    assert 'sed_max_samples' in cols

    bandpass = galsim.roman.getBandpasses()['H158']
    piff.StarData._sed_cache = {}
    with piff.readers.FitsReader.open(file_name) as r:
        stars_no_bandpass = piff.Star.read(r, 'stars')
    assert stars_no_bandpass[0]['sed_file_name'] == stars[0]['sed_file_name']
    assert not piff.StarData._sed_cache
    with np.testing.assert_raises(ValueError):
        stars_no_bandpass[0].data.sed_eff
    with piff.readers.FitsReader.open(file_name) as r:
        stars2 = piff.Star.read(r, 'stars', bandpass=bandpass)
    assert not piff.StarData._sed_cache
    for s1, s2 in zip(stars, stars2):
        assert isinstance(s2.data.sed_eff, galsim.SED)
        with np.testing.assert_raises(KeyError):
            s2['sed_eff']
        assert s1['sed_file_name'] == s2['sed_file_name']
        assert s1['sed_wave_type'] == s2['sed_wave_type']
        assert s1['sed_flux_type'] == s2['sed_flux_type']
        assert s1['sed_wave_key'] == s2['sed_wave_key']
        assert s1['sed_flux_key'] == s2['sed_flux_key']
        assert s1['sed_tol'] == s2['sed_tol'] == 0.1
        assert s1['sed_max_samples'] == s2['sed_max_samples'] == 6
        np.testing.assert_allclose(
            float(s2.data.sed_eff(1500.0)),
            float(s1.data.sed_eff(1500.0)),
            rtol=1.0e-12,
            atol=0.0,
        )
    # Same file names should still share one cached SED after deserialization.
    assert stars2[0].data.sed_eff is stars2[4].data.sed_eff
    assert stars2[1].data.sed_eff is stars2[5].data.sed_eff

    # With no SED metadata, the optional attribute is None and unknown keys still fail.
    plain_star = piff.Star.makeTarget(x=0, y=0, scale=0.2)
    assert plain_star.data.sed_eff is None
    with np.testing.assert_raises(KeyError):
        plain_star['sed_eff']


@timer
def test_wcs_bandpass_io():
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    file_name = os.path.join('output', 'wcs_bandpass_io.fits')
    wcs = {1: galsim.PixelScale(0.2)}
    pointing = galsim.CelestialCoord(6 * galsim.hours, -30 * galsim.degrees)
    bandpass = galsim.roman.getBandpasses()['H158']

    with piff.writers.FitsWriter.open(file_name) as w:
        w.write_wcs_map('wcs', wcs, pointing)
        w.write_bandpass('bandpass', bandpass)

    with piff.readers.FitsReader.open(file_name) as r:
        wcs2, pointing2 = r.read_wcs_map('wcs', logger=logger)
        bandpass2 = r.read_bandpass('bandpass')

    assert list(wcs2.keys()) == [1]
    assert repr(wcs2[1]) == repr(wcs[1])
    assert pointing2 == pointing
    assert bandpass2.blue_limit == bandpass.blue_limit
    assert bandpass2.red_limit == bandpass.red_limit
    np.testing.assert_allclose(bandpass2(1500.0), bandpass(1500.0), rtol=0.0, atol=0.0)


@timer
def test_input_bandpass():
    if __name__ == '__main__':
        logger = piff.config.setup_logger(verbose=2)
    else:
        logger = None

    config = {
        'input': {
            'dir': 'input',
            'image_file_name': 'test_input_image_00.fits',
            'cat_file_name': 'test_input_cat_00.fits',
            'flag_col': 'flag',
            'use_flag': 1,
            'skip_flag': 4,
            'stamp_size': 15,
            'bandpass': {'type': 'RomanBandpass', 'name': 'H158'},
        },
        'psf': {
            'model': {'type': 'Gaussian', 'fastfit': True, 'include_pixel': False},
            'interp': {'type': 'Mean'},
            'min_iter': 1,
            'max_iter': 1,
        },
    }

    objects, wcs, pointing, bandpass = piff.Input.process(config['input'], logger=logger)
    assert len(objects) > 0
    assert wcs is not None
    assert pointing is None
    assert bandpass is not None

    # Bandpass queries also read metadata automatically before any image processing.
    assert piff.InputFiles(config['input']).getBandpass(logger) == bandpass

    # PSF.process creates a PSF object without the wcs, pointing, bandpass context yet.
    psf = piff.PSF.process(config['psf'], logger=logger)
    assert psf.wcs is None
    assert psf.pointing is None
    assert psf.bandpass is None

    # set_context assigns them as attributes of the psf.
    psf.set_context(wcs, pointing, bandpass)
    assert psf.wcs == wcs
    assert psf.pointing == pointing
    assert psf.bandpass == bandpass

    psf2 = piff.process(config, logger=logger)
    assert psf2.wcs == wcs
    assert psf2.pointing == pointing
    assert psf2.bandpass == bandpass

    # The old pattern was to provide wcs and pointing to fit rather than process.
    # It is still supported, but should emit a deprecation warning and be equivalent.
    with CaptureLog() as cl:
        psf_old = piff.PSF.process(config['psf'], logger=cl.logger)
        psf_old.fit(objects, wcs, pointing, logger=cl.logger)
    assert "wcs should now be set with set_context" in cl.output
    assert psf_old.bandpass is None  # Old pattern didn't include bandpass
    test_im_old = psf_old.draw(x=123.4, y=234.5, chipnum=0)
    test_im_new = psf2.draw(x=123.4, y=234.5, chipnum=0)
    np.testing.assert_allclose(test_im_old.array, test_im_new.array, atol=1.0e-12)

    # Check roundtrip through file
    file_name = os.path.join('output', 'input_bandpass.piff')
    psf2.write(file_name, logger=logger)
    psf3 = piff.read(file_name, logger=logger)
    assert psf3.wcs == wcs
    assert psf3.pointing == pointing
    assert psf3.bandpass == bandpass

@timer
def test_asdf():
    """Test reading ASDF files."""
    asdf = pytest.importorskip('asdf')

    # Make an asdf file with all the possible data arrays we might want to read.
    y, x = np.mgrid[:128, :128]
    sky = 15 + 0.01 * x + 0.02 * y
    gain = 2 + 0.002 * x + 0.003 * y
    signal = galsim.ImageD(128, 128, scale=0.2)
    positions = [(32.3, 35.7), (90.1, 41.2), (65.6, 93.4)]
    for pos, flux in zip(positions, [1000, 2000, 1500]):
        profile = galsim.Moffat(beta=3.5, fwhm=0.7, flux=flux).shear(g1=0.04, g2=-0.02)
        profile.drawImage(image=signal, center=galsim.PositionD(*pos), add_to_image=True)
    science = signal.array + sky
    variance = 4 + science / gain
    badpix = np.zeros(science.shape, dtype=np.uint32)
    badpix[20, 20] = 1 << 20
    science[30, 30] = np.nan
    file_name = os.path.join('output', 'input_data.asdf')
    cat_name = os.path.join('output', 'input_asdf_cat.fits')
    tree = {
        'data_arrays': {
            'science': science,
            'half': science.astype(np.float16),
            'second': science + 5,
            'weight': 1.0 / variance,
            'badpix': badpix,
            'sky': sky,
            'gain': gain,
        },
    }
    with asdf.AsdfFile(tree) as af:
        af.write_to(file_name)
    fitsio.write(cat_name, np.array(positions, dtype=[('x', float), ('y', float)]), clobber=True)

    # The extension values are "paths" in the asdf file using . to connect the levels.
    config = {
        'image_file_name': file_name,
        'cat_file_name': cat_name,
        'image_ext': 'data_arrays.science',
        'weight_ext': 'data_arrays.weight',
        'badpix_ext': 'data_arrays.badpix',
        'sky_ext': 'data_arrays.sky',
        'gain_ext': 'data_arrays.gain',
        'remove_signal_from_weight': True,
        'stamp_size': 24,
        'wcs': {'type': 'PixelScale', 'scale': 0.2},
    }
    reader = piff.InputFiles(config)
    data = reader.getRawImageData(0)
    expected_image = signal.array.copy()
    expected_image[30, 30] = -sky[30, 30]
    expected_weight = 1.0 / (4 + sky / gain)
    expected_weight[badpix != 0] = 0
    expected_weight[30, 30] = 0
    np.testing.assert_allclose(data.image.array, expected_image, atol=1.e-12)
    np.testing.assert_allclose(data.weight.array, expected_weight)
    np.testing.assert_array_equal(data.gain_image.array, gain)
    assert data.image.wcs == galsim.PixelScale(0.2)
    assert data.image_pos == [galsim.PositionD(*pos) for pos in positions]

    # Make stars from these input data.
    stars = reader.makeStars()
    assert len(stars) == len(positions)
    for star in stars:
        bounds = star.image.bounds
        np.testing.assert_allclose(star.image.array, data.image[bounds].array)
        np.testing.assert_allclose(star.weight.array, data.weight[bounds].array)
        np.testing.assert_array_equal(star.data.gain_image.array, data.gain_image[bounds].array)

    # Multiple data arrays in an asdf file at different paths can represent mutliple input images.
    multi_config = {
        'image_file_name': file_name,
        'cat_file_name': cat_name,
        'image_ext': ['data_arrays.science', 'data_arrays.second'],
    }
    multi = piff.InputFiles(multi_config)
    assert multi.nimages == 2
    for i in range(2):
        expected = science + 5 * i
        expected[30, 30] = 0
        data = multi.getRawImageData(i)
        np.testing.assert_array_equal(data.image.array, expected)
        assert data.image.wcs == galsim.PixelScale(1.0)

    # Half-precision science arrays are promoted to a GalSim-supported image dtype.
    half_config = {
        'image_file_name': file_name,
        'cat_file_name': cat_name,
        'image_ext': 'data_arrays.half',
    }
    half_data = piff.InputFiles(half_config).getRawImageData(0)
    expected = science.astype(np.float16).astype(np.float32)
    expected[30, 30] = 0
    assert half_data.image.dtype == np.float32
    np.testing.assert_array_equal(half_data.image.array, expected)

    # Auxiliary ASDF planes also require dotted paths rather than FITS extension numbers.
    invalid = dict(config, weight_ext=1)
    np.testing.assert_raises(ValueError, piff.InputFiles(invalid).getRawImageData, 0)

    # It's allowed to get the main image from asdf and another (e.g. weight) from FITS.
    weight_name = os.path.join('output', 'asdf_weight.fits')
    galsim.Image(1.0 / variance).write(weight_name)
    mixed_config = dict(config)
    mixed_config.pop('weight_ext')
    mixed_config['weight_file_name'] = weight_name
    mixed = piff.InputFiles(mixed_config).getRawImageData(0)
    np.testing.assert_allclose(mixed.weight.array, expected_weight)

    # It's also allowed get the main image from FITS and others from ASDF.
    science_name = os.path.join('output', 'asdf_science.fits')
    galsim.Image(science).write(science_name)
    mixed_config = dict(config)
    mixed_config['image_file_name'] = science_name
    mixed_config.pop('image_ext')
    for plane in ['weight', 'badpix', 'sky', 'gain']:
        mixed_config[plane + '_file_name'] = file_name
    mixed = piff.InputFiles(mixed_config).getRawImageData(0)
    np.testing.assert_allclose(mixed.image.array, expected_image, atol=1.e-12)
    np.testing.assert_allclose(mixed.weight.array, expected_weight)
    np.testing.assert_array_equal(mixed.gain_image.array, gain)

    # There is no default ext for asdf.
    # Also check invalid ext values, including an integer.
    for ext in [None, 1, 'data_arrays.missing', 'invalid']:
        invalid = dict(config, image_ext=ext)
        error = KeyError if isinstance(ext, str) else ValueError
        np.testing.assert_raises(error, piff.InputFiles(invalid).readMetadata)

if __name__ == '__main__':
    setup()
    test_basic()
    test_extensions()
    test_invalid()
    test_cols()
    test_boolarray()
    test_chipnum()
    test_weight()
    test_lsst_weight()
    test_gain_image()
    test_stars()
    test_select_min_sep()
    test_pointing()
    test_sky()
    test_sep_sky()
    test_sep_detection()
    test_sed_col()
    test_single_sed()
    test_sed_star_io()
    test_wcs_bandpass_io()
    test_input_bandpass()
    test_asdf()
