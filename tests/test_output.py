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
import numpy as np
import galsim
import fitsio
import piff

from piff_test_helper import timer, CaptureLog

@timer
def test_ensure_dir():
    """Test the ensure_dir utiltity
    """
    d = os.path.join('output', 'test_dir')
    if os.path.exists(d):
        shutil.rmtree(d)

    assert not os.path.exists(d)

    f = os.path.join(d, 'test_file')

    # ensure that the directory needed to write f exisits
    piff.util.ensure_dir(f)

    assert os.path.exists(d)
    assert os.path.isdir(d)

    # write something to f
    with open(f,'w') as fout:
        fout.write('test')

    # doing it again doesn't destroy f
    piff.util.ensure_dir(f)

    assert os.path.exists(d)
    assert os.path.isdir(d)

    with open(f) as fin:
        s = fin.read()
    print(s)
    assert s == 'test'


@timer
def test_base_output():
    """Test the base Output class.
    """
    # A bit gratuitous, since no one should ever call these, but just check that the
    # trivial implementation (or NotImplementedErrors) in the base class work as expected.
    config = { 'file_name' : 'dummy_file' }

    out = piff.Output()

    kwargs = out.parseKwargs(config, config)
    assert kwargs == config

    np.testing.assert_raises(NotImplementedError, out.write, None)
    np.testing.assert_raises(NotImplementedError, out.read)

@timer
def test_parsekwargs():
    # Can use GalSim's config parsing if desired to get the values.
    config = {
        'base_name': 'model.piff',
        'dir_name': 'output/test_output_dir',
        'output': {
            'file_name': '@base_name',
            'dir': '$@dir_name',
        },
    }
    kwargs = piff.OutputFile.parseKwargs(config['output'], config)
    assert kwargs['file_name'] == 'model.piff'
    assert kwargs['dir'] == 'output/test_output_dir'


@timer
def test_log_file():
    """Test the top level log_file option for piffify runs.
    """
    # Generate a simple image and catalog for a short, real model fit.
    image = galsim.Gaussian(sigma=1.3, flux=1000).drawImage(nx=25, ny=25, scale=1.0)
    image_file = os.path.join('output', 'test_log_image.fits')
    catalog_file = os.path.join('output', 'test_log_catalog.fits')
    image.write(image_file)
    catalog = np.array([(13.0, 13.0)], dtype=[('x', float), ('y', float)])
    fitsio.write(catalog_file, catalog, clobber=True)

    # Remove any output from previous test runs.
    directory = os.path.join('output', 'test_piffify_log')
    if os.path.exists(directory):
        shutil.rmtree(directory)

    # A typical kind of real world use case would let the log output file be evaluated
    # automatically from other fields, like a version or run number.
    # This is particularly worth checking because that can add eval detritus to the
    # config dict with downstream uses need to be able to handle.
    config = {
        'version': 32,
        'log_file': '$f"output/test_piffify_log/run_v{@version}.log"',
        'input': {
            'image_file_name': image_file,
            'cat_file_name': catalog_file,
            'stamp_size': 25,
            'noise': 1.0,
        },
        'psf': {
            'type': 'Simple',
            'model': {'type': 'Gaussian'},
            'interp': {'type': 'Mean'},
        },
        'output': {
            'dir': directory,
            'file_name': 'run.piff',
        },
    }

    # Check that the logging info output to the screen matches what was written to the file.
    log_file = os.path.join(directory, 'run_v32.log')
    with CaptureLog(level=1) as cl:
        piff.piffify(config, cl.logger)
        with open(log_file) as fin:
            log_text = fin.read()
        assert log_text == cl.stream.getvalue()
        assert 'Iteration 1' in log_text
        assert os.path.isfile(os.path.join(directory, 'run.piff'))

        # If the user writes anything else to the logger, that doesn't go to the log_file.
        cl.logger.info('After the run')
        with open(log_file) as fin:
            assert fin.read() == log_text


@timer
def test_invalid():
    # Invalid output type
    config = { 'type': 'invalid' }
    with np.testing.assert_raises(ValueError):
        piff.Output.process(config)

    # Also check errors when registering other type names
    class NoOutput1(piff.Output):
        pass
    assert NoOutput1 not in piff.Output.valid_output_types.values()
    class NoOutput2(piff.Output):
        _type_name = None
    assert NoOutput2 not in piff.Output.valid_output_types.values()
    class ValidOutput1(piff.Output):
        _type_name = 'valid'
    assert ValidOutput1 in piff.Output.valid_output_types.values()
    assert ValidOutput1 == piff.Output.valid_output_types['valid']
    with np.testing.assert_raises(ValueError):
        class ValidOutput2(piff.Output):
            _type_name = 'valid'
    with np.testing.assert_raises(ValueError):
        class ValidOutput3(ValidOutput1):
            pass

if __name__ == '__main__':
    test_ensure_dir()
    test_base_output()
    test_parsekwargs()
    test_log_file()
    test_invalid()
