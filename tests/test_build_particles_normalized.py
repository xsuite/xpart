# copyright ############################### #
# This file is part of the Xpart Package.   #
# Copyright (c) CERN, 2021.                 #
# ######################################### #

import json
from pathlib import Path

import numpy as np
import pytest

import xpart as xp
import xtrack as xt
import xobjects as xo

from xobjects.test_helpers import for_all_test_contexts

XT_TEST_DATA_FOLDER = Path(__file__).parent / '../../xtrack/test_data'

@for_all_test_contexts
def test_build_particles_normalized(test_context):
    # Build a reference particle
    p0 = xp.Particles(mass0=xp.PROTON_MASS_EV, q0=1, p0c=7e12, x=1, y=3,
                      delta=[10], _context=test_context)


    # Load machine model (from pymask)
    filename = XT_TEST_DATA_FOLDER.joinpath('lhc_no_bb/line_and_particle.json')
    with open(filename, 'r') as fid:
        input_data = json.load(fid)
    line = xt.Line.from_dict(input_data['line'])
    line.build_tracker(_context=test_context)

    # Built a set of three particles with different x coordinates
    particles = xp.build_particles(_context=test_context,
                                   line=line, particle_ref=p0,
                                   zeta=0, delta=1e-3,
                                   x_norm=[1, 0, -1],  # in sigmas
                                   px_norm=[0, 1, 0],  # in sigmas
                                   nemitt_x=3e-6, nemitt_y=3e-6)

    dct = particles.to_dict() # transfers it to cpu
    xo.assert_allclose(dct['x'], [-0.0003883 , -0.0006076 , -0.00082689],
                       rtol=0, atol=1e-7)
    xo.assert_allclose(dct['pzeta'][1] * dct['beta0'][1], 1e-3, rtol=0, atol=1e-9)
    xo.assert_allclose(
        1/(dct['rpp'][1]) - 1, 1e-3, rtol=0, atol=1e-10)
    assert np.all(dct['p0c'] == 7e12)

    # Same as before with R matrix provided as input
    tw = line.twiss(particle_ref=p0)
    R_matrix = tw.R_matrix
    particle_on_co = tw.particle_on_co.copy()
    particles = xp.build_particles(_context=test_context,
                                   particle_on_co=particle_on_co,
                                   R_matrix=R_matrix,
                                   zeta=0, delta=1e-3,
                                   x_norm=[1, 0, -1],  # in sigmas
                                   px_norm=[0, 1, 0],  # in sigmas
                                   nemitt_x=3e-6, nemitt_y=3e-6)
    dct = particles.to_dict() # transfers it to cpu
    xo.assert_allclose(dct['x'], [-0.0003883, -0.0006076, -0.00082689],
                       rtol=0, atol=1e-7)
    xo.assert_allclose(dct['pzeta'][1] * dct['beta0'][1], 1e-3, rtol=0, atol=1e-9)
    xo.assert_allclose(
        1/(dct['rpp'][1]) - 1, 1e-3, rtol=0, atol=1e-10)
    assert np.all(dct['p0c'] == 7e12)

    # Test the 4d mode
    for ee in line.elements:
        if isinstance(ee, xt.Cavity):
            ee.voltage = 0

    # Built a set of three particles with different x coordinates
    particles = xp.build_particles(_context=test_context, method='4d',
                                   line=line, particle_ref=p0,
                                   zeta=0, delta=1e-3,
                                   x_norm=[1,0,-1], # in sigmas
                                   px_norm=[0,1,0], # in sigmas
                                   nemitt_x=3e-6, nemitt_y=3e-6)

    dct = particles.to_dict() # transfers it to cpu
    xo.assert_allclose(dct['x'], [-0.00038813 , -0.00060738 , -0.00082664],
                       rtol=0, atol=1e-7)
    xo.assert_allclose(dct['pzeta'][1] * dct['beta0'][1], 1e-3, rtol=0, atol=1e-9)
    xo.assert_allclose(
        1/(dct['rpp'][1]) - 1, 1e-3, rtol=0, atol=1e-10)
    assert np.all(dct['p0c'] == 7e12)


@for_all_test_contexts
def test_build_particles_normalized_ions(test_context):
    filename = XT_TEST_DATA_FOLDER.joinpath('sps_ions/line_and_particle.json')
    with open(filename, 'r') as fid:
        input_data = json.load(fid)
    line = xt.Line.from_dict(input_data)
    p0 = line.particle_ref
    line.build_tracker(_context=test_context)

    # Built a set of three particles with different x coordinates
    particles = xp.build_particles(_context=test_context,
                                   line=line, particle_ref=p0,
                                   zeta=0, delta=1e-5,
                                   x_norm=[1, 0, -1],  # in sigmas
                                   px_norm=[0, 1, 0],  # in sigmas
                                   nemitt_x=3e-6, nemitt_y=3e-6)

    dct = particles.to_dict() # transfers it to cpu
    xo.assert_allclose(dct['x'], [6.5404e-3, 1.21e-5, -6.5163e-3],
                       rtol=0, atol=1e-7)
    xo.assert_allclose(dct['pzeta'][1] * dct['beta0'][1], 9.906e-6, rtol=0, atol=1e-9)
    xo.assert_allclose(
        1/(dct['rpp'][1]) - 1, 1e-5, rtol=0, atol=1e-10)
    xo.assert_allclose(dct['p0c'], 1.4024063e+12, rtol=0, atol=1e3)


@for_all_test_contexts
def test_build_particles_normalized_closed_orbit(test_context):
    # Build a reference particle
    p0 = xp.Particles(mass0=xp.PROTON_MASS_EV, q0=1, p0c=7e12, x=1, y=3,
                      delta=[10], _context=test_context)


    # Load machine model (from pymask)
    filename = XT_TEST_DATA_FOLDER.joinpath('lhc_no_bb/line_and_particle.json')
    with open(filename, 'r') as fid:
        input_data = json.load(fid)
    line = xt.Line.from_dict(input_data['line'])
    line.build_tracker(_context=test_context)

    co_guess = xp.build_particles(particle_ref=p0)
    particle_on_co = line.find_closed_orbit(co_guess=co_guess)

    # Built a set of three particles with different x coordinates
    particles = xp.build_particles(_context=test_context,
                                   line=line, particle_ref=p0,
                                   zeta=particle_on_co._xobject.zeta[0],
                                   delta=particle_on_co._xobject.delta[0],
                                   x_norm=0, # in sigmas
                                   px_norm=0, # in sigmas
                                   nemitt_x=3e-6, nemitt_y=3e-6)

    dct = particles.to_dict()
    dct_co = particle_on_co.to_dict()

    for nn in 'x px y py zeta delta pzeta rvv rpp gamma0 beta0 p0c'.split():
        xo.assert_allclose(dct[nn], dct_co[nn], atol=1e-15, rtol=0)


@for_all_test_contexts
def test_build_particles_normalized_match_at_s(test_context):
    # Build a reference particle
    p0 = xp.Particles(mass0=xp.PROTON_MASS_EV, q0=1, p0c=7e12, x=1, y=3,
                      delta=[10], _context=test_context)

    # Load machine model (from pymask)
    filename = XT_TEST_DATA_FOLDER.joinpath('lhc_no_bb/line_and_particle.json')
    with open(filename, 'r') as fid:
        input_data = json.load(fid)
    line = xt.Line.from_dict(input_data['line'])

    at_element = 'ip6'
    i_start = line.element_names.index(at_element)
    tt = line.get_table()
    s_start = tt['s', i_start]
    # Find first active element
    for iele in range(i_start, len(line)):
        ee = line[iele]
        if not isinstance(ee, (xt.Drift, xt.Marker)):
            i_next_active = iele
            break

    match_at_s = tt['s', i_next_active] - 0.11

    # Ensure there is a Marker between at_element and match_at_s (to test behave_likes_drift)
    line.insert('test_marker', obj=xt.Marker(), at=s_start + 0.3*(match_at_s-s_start))

    line.build_tracker(_context=test_context)

    # Built a set of three particles with different x coordinates
    particles = xp.build_particles(_context=test_context,
                                   line=line, particle_ref=p0,
                                   x=0.02, # in meters
                                   px_norm=np.random.normal(scale=0.1, size=300), # in sigmas
                                   y_norm=np.random.normal(scale=0.1, size=300),  # in sigmas
                                   py_norm=np.random.normal(scale=0.1, size=300), # in sigmas
                                   zeta=np.random.normal(scale=0.05, size=300),   # in meters
                                   delta=np.random.normal(scale=1e-4, size=300),
                                   nemitt_x=3e-6, nemitt_y=3e-6,
                                   at_element=at_element, match_at_s=match_at_s)

    particles.move(_context=xo.context_default)
    assert not np.allclose(particles.x, 0.02, atol=1e-20)
    line.discard_tracker()
    line.insert('match_at_s', obj=xt.Marker(), at=match_at_s)
    line.build_tracker(_context=test_context)
    particles.move(_context=test_context)
    line.track(particles, ele_stop='match_at_s')
    particles.move(_context=xo.context_default)
    assert (np.unique(particles.at_element[particles.state>0])[0]
                     == line.element_names.index('match_at_s'))
    xo.assert_allclose(particles.x, 0.02, atol=1e-14, rtol=0)


@pytest.mark.parametrize('at_element', ['start', 1])
@pytest.mark.parametrize('cross_kick', [False, True])
def test_match_at_s_interval(at_element, cross_kick):
    line = xt.Line(
        elements=[xt.LineSegmentMap(length=100., qx=0.31, qy=0.32,
                                    betx=5., bety=7., qs=0.01, bets=20.),
                  xt.Marker(), xt.Drift(length=0.5), xt.Marker(),
                  xt.Multipole(knl=[1e-3]), xt.Drift(length=0.5), xt.Marker()],
        element_names=['ring', 'start', 'd1', 'marker', 'kick', 'd2', 'target'],
        particle_ref=xt.Particles(p0c=7e12))
    line.build_tracker()
    kwargs = dict(line=line, at_element=at_element, x=2e-3, px_norm=0.,
                  zeta=0., delta=0.)

    if cross_kick:
        # A pure drift would miss the kick and land 0.5 mm off target.
        with pytest.raises(ValueError, match='No active element'):
            xp.build_particles(match_at_s=101., **kwargs)
    else:
        # The kick at the matching position has not yet been applied.
        particles = xp.build_particles(match_at_s=100.5, **kwargs)
        line.track(particles, ele_stop='kick')
        np.testing.assert_allclose(particles.x, 2e-3, rtol=0, atol=1e-14)


@for_all_test_contexts
def test_build_perticles_dispersion(test_context):

    # Load machine model (from pymask)
    filename = XT_TEST_DATA_FOLDER.joinpath('lhc_no_bb/line_and_particle.json')
    with open(filename, 'r') as fid:
        input_data = json.load(fid)

    line=xt.Line.from_dict(input_data['line'])
    line.particle_ref = xp.Particles(mass0=xp.PROTON_MASS_EV,
                                               q0=1, p0c=7e12)
    line.build_tracker(_context=test_context)

    particles = line.build_particles(nemitt_x=3e-6, nemitt_y=3e-6,
                    x=[1e-3, -1e-3], x_norm=0, px_norm=0, y_norm=0, py_norm=0)


    tw = line.twiss()
    norm_coords = tw.get_normalized_coordinates(
                                    particles, nemitt_x=3e-6, nemitt_y=3e-6)
    particles.move(_context=xo.ContextCpu())

    xo.assert_allclose(particles.x, [1e-3, -1e-3], atol=1e-10, rtol=0)
    xo.assert_allclose((particles.x-tw.x[0])/particles.delta, tw.dx[0],
                       atol=5e-3, rtol=0)

    xo.assert_allclose(norm_coords['x_norm'], 0, atol=1e-12)
    xo.assert_allclose(norm_coords['px_norm'], 0, atol=1e-12)
    xo.assert_allclose(norm_coords['y_norm'], 0, atol=1e-12)
    xo.assert_allclose(norm_coords['py_norm'], 0, atol=1e-12)

    particles = line.build_particles(nemitt_x=3e-6, nemitt_y=3e-6,
                    x=[1e-3, -1e-3], x_norm=[0.3, 0.4], px_norm=[0.5, 0.6],
                    y_norm=[0.7, 0.8], py_norm=[0.9, 1.0])

    tw = line.twiss()
    norm_coords = tw.get_normalized_coordinates(
                                    particles, nemitt_x=3e-6, nemitt_y=3e-6)
    particles.move(_context=xo.ContextCpu())

    xo.assert_allclose(particles.x, [1e-3, -1e-3], atol=1e-10, rtol=0)

    xo.assert_allclose(norm_coords['x_norm'], [0.3, 0.4], 1e-12)
    xo.assert_allclose(norm_coords['px_norm'], [0.5, 0.6], 1e-12)
    xo.assert_allclose(norm_coords['y_norm'], [0.7, 0.8], 1e-12)
    xo.assert_allclose(norm_coords['py_norm'], [0.9, 1.0], 1e-12)
