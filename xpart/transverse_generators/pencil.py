# copyright ############################### #
# This file is part of the Xpart Package.   #
# Copyright (c) CERN, 2021.                 #
# ######################################### #

import numpy as np
from .polar import generate_2D_uniform_circular_sector
from ..build_particles import _trasport_twiss_over_drift
from ..general import _print

import xpart as xp

def generate_2D_pencil(num_particles, pos_cut_sigmas, dr_sigmas,
                       side='+'):

    """
    Generate a 2D pencil distribution in normalized coordinates.

    The generated points lie outside a position cut and within a radial
    thickness `dr_sigmas`, expressed in units of the normalized beam size. For
    `side='+'`, the cut is applied on the positive side of the first
    coordinate; for `side='-'`, on the negative side. With `side='+-'`, the
    particles are split between the two sides.

    Parameters
    ----------
    num_particles : int
        Number of points to generate.
    pos_cut_sigmas : float
        Position cut in units of sigma.
    dr_sigmas : float
        Radial thickness of the pencil distribution in units of sigma.
    side : {'+', '-', '+-'}, optional
        Side on which to generate the pencil distribution.

    Returns
    -------
    x_norm : np.ndarray
        First normalized coordinate.
    px_norm : np.ndarray
        Second normalized coordinate.
    r_points : np.ndarray
        Radial coordinate of the generated points.
    theta_points : np.ndarray
        Angular coordinate in rad of the generated points.

    Example
    -------

    .. code-block:: python

        import numpy as np
        import xpart as xp

        np.random.seed(12345)

        x_norm, px_norm, r, theta = xp.generate_2D_pencil(
            num_particles=4,
            pos_cut_sigmas=6.0,
            dr_sigmas=0.1,
            side='-')

        x_norm  # [-6.042132, -6.023206, -6.015881, -6.002956]
        px_norm # [0.785794, 0.322182, 0.178111, 0.46048]
        r       # [6.093015, 6.031817, 6.018517, 6.020591]
        theta   # [3.012266, 3.088153, 3.111994, 3.065034]
    """

    assert side == '+' or side == '-' or side == '+-'

    if side == '+-':
        n_plus = int(num_particles/2)
        n_minus = num_particles - n_plus
        x_plus, px_plus, r_plus, theta_plus = generate_2D_pencil(n_plus,
                                                 pos_cut_sigmas, dr_sigmas, side='+')
        x_minus, px_minus, r_minus, theta_minus = generate_2D_pencil(n_minus,
                                                 pos_cut_sigmas, dr_sigmas, side='-')
        x_norm = np.concatenate([x_minus, x_plus])
        px_norm = np.concatenate([px_minus, px_plus])
        r_points = np.concatenate([r_minus, r_plus])
        theta_points = np.concatenate([theta_minus, theta_plus])

        return x_norm, px_norm, r_points, theta_points

    else:

        r_min = np.abs(pos_cut_sigmas)
        r_max = r_min + dr_sigmas
        theta_max = np.arccos(pos_cut_sigmas/(np.abs(pos_cut_sigmas) + dr_sigmas))
        target_area = r_max**2/2*(2 * theta_max - np.sin(2 * theta_max))
        generated_area = (r_max**2 - r_min**2) * theta_max

        n_gen = int(num_particles*generated_area/target_area)

        x_gen, px_gen, r_points, theta_points = generate_2D_uniform_circular_sector(
                # Should avoid regen most of the times
                num_particles=int(n_gen*1.5+100),
                r_range=(r_min, r_max),
                theta_range=(-theta_max, theta_max))

        mask = x_gen > r_min
        x_norm = x_gen[mask]
        px_norm = px_gen[mask]
        r_points = r_points[mask]
        theta_points = theta_points[mask]

        assert len(x_norm) > num_particles

        x_norm = x_norm[:num_particles]
        px_norm = px_norm[:num_particles]
        r_points = r_points[:num_particles]
        theta_points = theta_points[:num_particles]

        if side == '-':
            x_norm = -x_norm
            theta_points = np.arctan2(px_norm, x_norm)

        return x_norm, px_norm, r_points, theta_points


def generate_2D_pencil_with_absolute_cut(num_particles,
    plane, absolute_cut, dr_sigmas, side='+', tracker=None, line=None,
    nemitt_x=None, nemitt_y=None, gemitt_x=None, gemitt_y=None,
    at_element=None, match_at_s=None, twiss=None, **kwargs):

    """
    Generate a 2D pencil distribution with a cut in physical coordinates.

    The requested `absolute_cut` is converted to normalized coordinates at the
    selected location using the line optics and the provided normalized
    emittances. A normalized pencil distribution is then generated with
    `generate_2D_pencil` and converted back to physical coordinates.

    Parameters
    ----------
    num_particles : int
        Number of points to generate.
    plane : {'x', 'y'}
        Plane in which to generate the pencil distribution.
    absolute_cut : float
        Position cut in m.
    dr_sigmas : float
        Radial thickness of the pencil distribution in units of sigma.
    side : {'+', '-'}, optional
        Side on which to generate the pencil distribution.
    tracker : xtrack.Tracker, optional
        Deprecated. Use `line` instead.
    line : xtrack.Line
        Line used to compute the optics and physical coordinates.
    gemitt_x, gemitt_y : float, optional
        Geometric transverse emittances, as alternatives to ``nemitt_x`` and
        ``nemitt_y``. Provide only one form per plane.
    nemitt_x : float
        Normalized horizontal emittance in m rad.
    nemitt_y : float
        Normalized vertical emittance in m rad.
    at_element : int or str, optional
        Element at which the cut is defined. If not provided, the start of the
        line is used.
    match_at_s : float, optional
        Longitudinal position in m at which the cut is defined, downstream of
        `at_element`. If provided, `at_element` must also be provided.
    twiss : xtrack.TwissTable or table row, optional
        Twiss data at the selected location. If not provided, it is computed
        from `line`.
    **kwargs
        Additional keyword arguments passed to `line.twiss` and
        `line.build_particles`.

    Returns
    -------
    v : np.ndarray
        Physical coordinate in the selected plane, `x` for `plane='x'` or `y`
        for `plane='y'`, in m.
    pv : np.ndarray
        Conjugate physical coordinate in the selected plane, `px` for
        `plane='x'` or `py` for `plane='y'`.

    Example
    -------

    .. code-block:: python

        import numpy as np
        import xpart as xp
        import xtrack as xt

        np.random.seed(12345)

        line = xt.Line(elements=[
            xt.LineSegmentMap(
                length=1.0,
                betx=2.0, qx=0.31,
                bety=3.0, qy=0.32,
            )
        ])
        line.set_particle_ref('proton', p0c=7e12)

        x, px = xp.generate_2D_pencil_with_absolute_cut(
            num_particles=4,
            plane='x',
            absolute_cut=2e-3,
            dr_sigmas=0.2,
            side='+',
            line=line,
            nemitt_x=2e-6,
            nemitt_y=2e-6,
            method='4d')

        x   # [0.002001065, 0.002000729, 0.002000124, 0.002001496]
        px  # [2.005039e-05, 1.110235e-05, 2.871550e-05, -3.370225e-05]
    """

    if line is not None and tracker is not None:
        raise ValueError(
            'line and tracker cannot be provided at the same time.')

    if tracker is not None:
        _print('Warning! '
            "The argument tracker is deprecated. Please use line instead.")
        line = tracker.line

    if line is not None:
        if not line._has_valid_tracker():
            line.build_tracker()

    # kwargs are passed to line.twiss

    assert side == '+' or side == '-'
    assert plane == 'x' or plane == 'y'
    assert line is not None

    if match_at_s is not None:
        assert at_element is not None

    if at_element is None:
        at_element = 0

    if match_at_s is not None:
        import xtrack as xt
        tt = line.get_table()
        drift_to_at_s = xt.Drift(_context=line._context,
            length=match_at_s - tt['s', at_element])
    else:
        drift_to_at_s = None

    twiss_given = twiss is not None
    if twiss is None:
        twiss = line.twiss(**kwargs).rows[at_element]
        if match_at_s is not None:
            tt = line.tracker._tracker_data_base._line_table
            ds = match_at_s - tt['s', at_element]
            assert ds > 0
            tw_init = twiss.get_twiss_init(at_element=0)
            twiss = _trasport_twiss_over_drift(line.env, tw_init, ds).rows['_end_point']
    if side=='+':
        assert twiss[plane][0] < absolute_cut, 'The cut is on the wrong side'
    else:
        assert twiss[plane][0] > absolute_cut, 'The cut is on the wrong side'

    # The Twiss row already contains the optics at the matching position.
    # Preserve the existing path for explicit particle-building overrides.
    if len(twiss.s) == 1 and kwargs.keys() <= {'method'} and (
            not twiss_given or kwargs.get('method', twiss.method) == twiss.method):
        tw_init = twiss.get_twiss_init(at_element=0)
        kwargs = dict(kwargs, W_matrix=tw_init.W_matrix, particle_on_co=tw_init.particle_on_co)

    # Generate a particle exactly on the jaw with no amplitude in other eigenvectors
    p_on_cut_at_element = line.build_particles(
        nemitt_x=nemitt_x, nemitt_y=nemitt_y,
        gemitt_x=gemitt_x, gemitt_y=gemitt_y,
        x={'x': absolute_cut, 'y': None}[plane],
        y={'x': None, 'y': absolute_cut}[plane],
        x_norm={'x': None, 'y': 0}[plane],
        y_norm={'x': 0, 'y': None}[plane],
        px_norm=0, py_norm=0,
        zeta_norm=0, pzeta_norm=0,
        at_element=at_element, match_at_s=match_at_s, **kwargs)
    if drift_to_at_s is not None:
        p_on_cut_at_s = p_on_cut_at_element.copy()
        drift_to_at_s.track(p_on_cut_at_s)
    else:
        p_on_cut_at_s = p_on_cut_at_element

    # Get cut in (accurate) sigmas
    geometric_emittances = {}
    if gemitt_x is not None:
        geometric_emittances['gemitt_x'] = gemitt_x
    if gemitt_y is not None:
        geometric_emittances['gemitt_y'] = gemitt_y
    p_on_cut_norm = twiss.get_normalized_coordinates(p_on_cut_at_s,
                                        nemitt_x=nemitt_x, nemitt_y=nemitt_y,
                                        **geometric_emittances,
                                        _force_at_element=0 # the twiss has only this element
                                        )
    if plane == 'x':
        pencil_cut_sigmas = np.abs(p_on_cut_norm.x_norm)[0]
    else:
        pencil_cut_sigmas = np.abs(p_on_cut_norm.y_norm)[0]

    # Generate normalized pencil in the selected plane (here w is x or y according to plane)
    w_in_sigmas, pw_in_sigmas, r_points, theta_points = xp.generate_2D_pencil(
                             num_particles=num_particles,
                             pos_cut_sigmas=pencil_cut_sigmas,
                             dr_sigmas=dr_sigmas,
                             side=side)

    # Generate geometric coordinates in the selected plane only
    # (by construction y_cut is preserved)
    p_pencil_at_element = line.build_particles(
                    nemitt_x=nemitt_x, nemitt_y=nemitt_y,
                    gemitt_x=gemitt_x, gemitt_y=gemitt_y,
                    x_norm={'x': w_in_sigmas, 'y': None}[plane],
                    px_norm={'x': pw_in_sigmas, 'y': None}[plane],
                    y_norm={'x': None, 'y': w_in_sigmas}[plane],
                    py_norm={'x': None, 'y': pw_in_sigmas}[plane],
                    zeta_norm=0, pzeta_norm=0,
                    at_element=at_element, match_at_s=match_at_s, **kwargs)

    if drift_to_at_s is not None:
        p_pencil_at_s = p_pencil_at_element.copy()
        drift_to_at_s.track(p_pencil_at_s)
    else:
        p_pencil_at_s = p_pencil_at_element

    if plane=='x':
        return p_pencil_at_s.x, p_pencil_at_s.px
    else:
        return p_pencil_at_s.y, p_pencil_at_s.py
