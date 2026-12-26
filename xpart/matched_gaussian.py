# copyright ############################### #
# This file is part of the Xpart Package.   #
# Copyright (c) CERN, 2021.                 #
# ######################################### #

import functools

import numpy as np
from xtrack._filling_pattern import _FillingPattern

from .general import _print

from .longitudinal import generate_longitudinal_coordinates, _characterize_line
from .build_particles import build_particles

# To get the right Particles class depending on pyheatail interface state
import xpart as xp

def generate_matched_gaussian_bunch(num_particles,
                                    nemitt_x=None, nemitt_y=None, gemitt_x=None, gemitt_y=None,
                                    sigma_z=None,
                                    total_intensity_particles=None,
                                    particle_on_co=None,
                                    R_matrix=None,
                                    circumference=None,
                                    momentum_compaction_factor=None,
                                    rf_harmonic=None,
                                    rf_voltage=None,
                                    rf_phase=None,
                                    energy_ref_increment=None,
                                    tracker=None,
                                    line=None,
                                    particle_ref=None,
                                    engine=None,
                                    return_matcher=False,
                                    _context=None, _buffer=None, _offset=None,
                                    _capacity=None,
                                    **kwargs,  # Passed to build_particles
                                    ):
    """
    Generate a matched Gaussian bunch.

    The transverse coordinates are generated from independent Gaussian
    distributions in normalized phase space and converted to physical
    coordinates using `build_particles`. The longitudinal coordinates are
    matched to the RF bucket using `generate_longitudinal_coordinates` with
    `distribution='gaussian'`.

    Parameters
    ----------
    num_particles : int
        Number of macroparticles to generate.
    gemitt_x, gemitt_y : float, optional
        Geometric transverse emittances, as alternatives to ``nemitt_x`` and
        ``nemitt_y``. Provide only one form per plane.
    nemitt_x : float
        Normalized horizontal emittance in m rad.
    nemitt_y : float
        Normalized vertical emittance in m rad.
    sigma_z : float
        RMS bunch length in m.
    total_intensity_particles : float, optional
        Total bunch intensity in physical particles. If not provided, the
        particle weights are set to one.
    particle_on_co : xpart.Particles, optional
        Particle on the closed orbit used as reference for the generated bunch.
        Cannot be provided together with `particle_ref`.
    R_matrix : array_like, optional
        Linear transfer matrix passed to `build_particles`.
    circumference : float, optional
        Ring circumference in m. Required when no `line` is provided.
    momentum_compaction_factor : float, optional
        Momentum compaction factor. Required when no `line` is provided.
    rf_harmonic : float or array_like, optional
        RF harmonic number or numbers. Required when no `line` is provided.
    rf_voltage : float or array_like, optional
        RF voltage or voltages in V. Required when no `line` is provided.
    rf_phase : float or array_like, optional
        RF phase or phases in rad. Required when no `line` is provided.
    energy_ref_increment : float, optional
        Reference energy increment used for the longitudinal matching.
    tracker : xtrack.Tracker, optional
        Deprecated. Use `line` instead.
    line : xtrack.Line, optional
        Line for which the bunch is generated. If provided, missing RF and
        lattice parameters are inferred from the line.
    particle_ref : xpart.Particles, optional
        Reference particle. If not provided, `line.particle_ref` is used when
        available. Cannot be provided together with `particle_on_co`.
    engine : str, optional
        Longitudinal matching engine passed to
        `generate_longitudinal_coordinates`.
    return_matcher : bool, optional
        If True, also return the longitudinal matcher object.
    _context : xobjects.Context, optional
        Context on which to allocate the returned particles.
    _buffer : xobjects.Buffer, optional
        Buffer on which to allocate the returned particles.
    _offset : int, optional
        Offset in `_buffer` at which to allocate the returned particles.
    _capacity : int, optional
        Capacity of the returned particles object. If not provided, it defaults
        to `num_particles`. Must be at least `num_particles`.
    **kwargs
        Additional keyword arguments passed to `generate_longitudinal_coordinates`
        and `build_particles`. With a line, the default Twiss settings for
        matching are `method='6d'` and `chrom=True`, independent of
        `line.twiss_default`.

    Returns
    -------
    particles : xpart.Particles
        Generated matched Gaussian bunch.
    matcher : object
        Longitudinal matcher used for the generation. Returned only when
        `return_matcher` is True.

    Example
    -------

    .. code-block:: python

        import numpy as np
        import xpart as xp
        import xtrack as xt

        np.random.seed(12345)

        circumference = 26658.883
        line = xt.Line(elements=[
            xt.LineSegmentMap(
                length=circumference,
                betx=1.0, qx=0.31,
                bety=1.0, qy=0.32,
                longitudinal_mode='linear_fixed_rf',
                voltage_rf=16e6,
                frequency_rf=400.8e6,
                phase_rf=np.pi,
                slippage_length=circumference,
                momentum_compaction_factor=3.225e-4,
            )
        ])
        line.set_particle_ref('proton', p0c=7e12)

        particles = xp.generate_matched_gaussian_bunch(
            num_particles=4,
            total_intensity_particles=1e11,
            nemitt_x=2e-6,
            nemitt_y=2e-6,
            sigma_z=0.08,
            line=line)

        len(particles.x)  # 4
        particles.weight  # [2.5e+10, 2.5e+10, 2.5e+10, 2.5e+10]
        particles.zeta    # [-0.077427, -0.044981, 0.025293, -0.110336]
    """

    for plane, nemitt, gemitt in (('x', nemitt_x, gemitt_x),
                                 ('y', nemitt_y, gemitt_y)):
        if nemitt is not None and gemitt is not None:
            raise ValueError(f'Cannot provide both nemitt_{plane} and gemitt_{plane}.')
        if nemitt is None and gemitt is None:
            raise ValueError(f'nemitt_{plane} or gemitt_{plane} must be provided.')
    if sigma_z is None:
        raise ValueError('sigma_z must be provided.')

    if line is not None and tracker is not None:
        raise ValueError(
            'line and tracker cannot be provided at the same time.')

    if tracker is not None:
        _print(
            "The argument tracker is deprecated. Please use line instead.",
            DeprecationWarning)
        line = tracker.line

    if line is not None and line.tracker is None:
        line.build_tracker()

    if particle_ref is not None and particle_on_co is not None:
        raise ValueError("`particle_ref` and `particle_on_co`"
                         " cannot be provided at the same time")

    if particle_ref is None:
        if particle_on_co is not None:
            particle_ref = particle_on_co
        elif line is not None and line.particle_ref is not None:
            particle_ref = line.particle_ref
        else:
            raise ValueError(
                "`line`, `particle_ref` or `particle_on_co` must be provided!")

    if line is not None:
        # Use the same optics for the longitudinal match and build_particles.
        # A 4D Twiss gives a placeholder bets0 instead of the longitudinal beta.
        if kwargs.get('method') is None:
            kwargs['method'] = '6d'
        if kwargs.get('chrom') is None:
            kwargs['chrom'] = True

    zeta, delta, matcher = generate_longitudinal_coordinates(
        distribution='gaussian',
        num_particles=num_particles,
        particle_ref=(particle_ref if particle_ref is not None
                      else particle_on_co),
        line=line,
        circumference=circumference,
        momentum_compaction_factor=momentum_compaction_factor,
        rf_harmonic=rf_harmonic,
        rf_voltage=rf_voltage,
        rf_phase=rf_phase,
        energy_ref_increment=energy_ref_increment,
        sigma_z=sigma_z,
        engine=engine,
        return_matcher=True,
        **kwargs)

    assert len(zeta) == len(delta) == num_particles

    x_norm = np.random.normal(size=num_particles)
    px_norm = np.random.normal(size=num_particles)
    y_norm = np.random.normal(size=num_particles)
    py_norm = np.random.normal(size=num_particles)

    if total_intensity_particles is None:
        # go to particles.weight = 1
        total_intensity_particles = num_particles

    part = build_particles(_context=_context, _buffer=_buffer, _offset=_offset,
                      _capacity=_capacity,
                      R_matrix=R_matrix,
                      particle_on_co=particle_on_co,
                      particle_ref=(
                          particle_ref if particle_on_co is  None else None),
                      line=line,
                      zeta=zeta, delta=delta,
                      x_norm=x_norm, px_norm=px_norm,
                      y_norm=y_norm, py_norm=py_norm,
                      nemitt_x=nemitt_x, nemitt_y=nemitt_y,
                      gemitt_x=gemitt_x, gemitt_y=gemitt_y,
                      weight=total_intensity_particles/num_particles,
                      **kwargs)
    if return_matcher:
        return part, matcher
    else:
        return part


def _accept_filling_inputs(func):
    """Accept legacy and sparse filling keywords with the canonical signature."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if 'filling_scheme' in kwargs:
            if 'filling_pattern' in kwargs:
                raise ValueError(
                    'Only one of `filling_pattern` and `filling_scheme` can '
                    'be provided.')
            kwargs['filling_pattern'] = kwargs.pop('filling_scheme')
        if ('filled_slots' in kwargs and 'filling_pattern' not in kwargs
                and len(args) == 0):
            # The wrapped multibunch generator retains its historically
            # required first positional argument for signature compatibility.
            kwargs['filling_pattern'] = None
        return func(*args, **kwargs)
    return wrapper


def split_filling_pattern(filling_pattern=None, n_chunk=1, *,
                          filled_slots=None, num_slots=None,
                          filling_scheme=None):
    """
    Distribute the filling pattern between the processes, i.e. assign to each
    processor its bunches. A sparse ``filled_slots`` list can be provided
    instead. The legacy ``filling_scheme`` keyword is accepted as a
    compatibility alias.
    """
    filling = _FillingPattern.from_inputs(
        filling_pattern=filling_pattern,
        filled_slots=filled_slots,
        filling_scheme=filling_scheme,
        num_slots=num_slots,
        allow_none=False)
    filling_pattern = filling.filling_pattern
    total_n_bunches = len(filling_pattern.nonzero()[0])
    if n_chunk > 1:

        # create the array containing the id of the bunches on each rank
        # (copied from PyHEADTAIL.mpi.mpi_data)
        n_bunches = total_n_bunches
        n_bunches_on_rank = [n_bunches//n_chunk+1 if i < n_bunches % n_chunk
                             else n_bunches // n_chunk + 0
                             for i in range(n_chunk)]
        n_tasks_cumsum = np.insert(np.cumsum(n_bunches_on_rank), 0, 0)
        total_bunch_ids = np.unique(
            np.cumsum(filling_pattern == 1)) - 1
        bunches_per_rank = [total_bunch_ids[n_tasks_cumsum[i]:
                                            n_tasks_cumsum[i + 1]]
                            for i in range(n_chunk)]
    else:
        bunches_per_rank = [np.linspace(0,
                                        total_n_bunches - 1,
                                        total_n_bunches)]

    bunches_per_rank = list(map(np.int64, bunches_per_rank))

    return bunches_per_rank


def split_scheme(filling_scheme, n_chunk=1):
    """Compatibility alias for :func:`split_filling_pattern`."""
    return split_filling_pattern(filling_scheme, n_chunk=n_chunk)


@_accept_filling_inputs
def generate_matched_gaussian_multibunch_beam(filling_pattern,
                                              bunch_num_particles,
                                              nemitt_x=None, nemitt_y=None, gemitt_x=None, gemitt_y=None,
                                              sigma_z=None,
                                              bunch_intensity_particles=None,
                                              particle_on_co=None,
                                              R_matrix=None,
                                              circumference=None,
                                              momentum_compaction_factor=None,
                                              rf_harmonic=None,
                                              rf_voltage=None,
                                              rf_phase=None,
                                              bucket_length = None,
                                              energy_ref_increment=None,
                                              tracker=None,
                                              line=None,
                                              particle_ref=None,
                                              engine=None,
                                              _context=None, _buffer=None, _offset=None,
                                              bunch_selection=None,
                                              bunch_spacing_buckets=1,
                                              prepare_line_and_particles_for_mpi_wake_sim=False,
                                              communicator=None,
                                              filled_slots=None,
                                              num_slots=None,
                                              **kwargs,  # Passed to build_particles
                                              ):
    """
    Generate a matched Gaussian multibunch beam.

    Each selected bunch is generated with `generate_matched_gaussian_bunch` and
    then shifted in `zeta` according to the filled bucket positions in
    `filling_pattern`. The returned object contains the selected bunches
    concatenated in bunch-selection order.

    Parameters
    ----------
    filling_pattern : array_like
        One-dimensional binary array indicating which RF buckets are filled.
        The legacy ``filling_scheme`` keyword is accepted as a compatibility
        alias.
    filled_slots : array_like, optional
        Sparse list of filled physical slots. Mutually exclusive with
        `filling_pattern`.
    num_slots : int, optional
        Total number of slots represented by `filled_slots`. If omitted, it is
        inferred from the largest filled slot and the pattern is subsequently
        padded to the number of slots in the ring.
    bunch_num_particles : int
        Number of macroparticles to generate per bunch.
    gemitt_x, gemitt_y : float, optional
        Geometric transverse emittances, as alternatives to ``nemitt_x`` and
        ``nemitt_y``. Provide only one form per plane.
    nemitt_x : float
        Normalized horizontal emittance in m rad.
    nemitt_y : float
        Normalized vertical emittance in m rad.
    sigma_z : float
        RMS bunch length of each bunch in m.
    bunch_intensity_particles : float, optional
        Intensity of each bunch in physical particles.
    particle_on_co : xpart.Particles, optional
        Particle on the closed orbit used as reference for the generated
        bunches. Cannot be provided together with `particle_ref`.
    R_matrix : array_like, optional
        Linear transfer matrix passed to `build_particles`.
    circumference : float, optional
        Ring circumference in m. If not provided, it is taken from `line`.
    momentum_compaction_factor : float, optional
        Momentum compaction factor passed to the longitudinal matching.
    rf_harmonic : float or array_like, optional
        RF harmonic number or numbers. Used to infer the bucket length when
        `bucket_length` is not provided.
    rf_voltage : float or array_like, optional
        RF voltage or voltages in V. Used together with `rf_harmonic` for the
        longitudinal matching and to infer the main harmonic.
    rf_phase : float or array_like, optional
        RF phase or phases in rad.
    bucket_length : float, optional
        Bucket spacing in m. If provided, `rf_harmonic` and `rf_voltage` must
        not be provided.
    energy_ref_increment : float, optional
        Reference energy increment used for the longitudinal matching.
    tracker : xtrack.Tracker, optional
        Deprecated. Use `line` instead.
    line : xtrack.Line, optional
        Line for which the beam is generated. If provided, missing RF and
        lattice parameters are inferred from the line.
    particle_ref : xpart.Particles, optional
        Reference particle. If not provided, `line.particle_ref` is used when
        available.
    engine : str, optional
        Longitudinal matching engine passed to
        `generate_longitudinal_coordinates`.
    _context : xobjects.Context, optional
        Context on which to allocate the returned particles.
    _buffer : xobjects.Buffer, optional
        Buffer on which to allocate the returned particles.
    _offset : int, optional
        Offset in `_buffer` at which to allocate the returned particles.
    bunch_selection : iterable of int, optional
        Indices, within the list of filled buckets, of the bunches to generate.
        If not provided, all filled bunches are generated, unless MPI wake
        preparation is enabled.
    bunch_spacing_buckets : int, optional
        Spacing between consecutive entries of `filling_pattern`, expressed in
        RF buckets. The physical spacing is
        `bunch_spacing_buckets * bucket_length`.
    prepare_line_and_particles_for_mpi_wake_sim : bool, optional
        If True, split the filled bunches over MPI ranks when `bunch_selection`
        is not provided and configure the line and particles for wakefield
        simulations.
    communicator : mpi4py communicator, optional
        MPI communicator used when
        `prepare_line_and_particles_for_mpi_wake_sim` is True. If not provided,
        `mpi4py.MPI.COMM_WORLD` is used.
    **kwargs
        Additional keyword arguments passed to
        `generate_matched_gaussian_bunch`.

    Returns
    -------
    particles : xpart.Particles
        Particles object containing the generated selected bunches.

    Example
    -------

    .. code-block:: python

        import numpy as np
        import xpart as xp
        import xtrack as xt

        np.random.seed(12345)

        circumference = 26658.883
        line = xt.Line(elements=[
            xt.LineSegmentMap(
                length=circumference,
                betx=1.0, qx=0.31,
                bety=1.0, qy=0.32,
                longitudinal_mode='linear_fixed_rf',
                voltage_rf=16e6,
                frequency_rf=400.8e6,
                phase_rf=np.pi,
                slippage_length=circumference,
                momentum_compaction_factor=3.225e-4,
            )
        ])
        line.set_particle_ref('proton', p0c=7e12)

        filling_pattern = np.zeros(4, dtype=int)
        filling_pattern[[0, 2]] = 1

        particles = xp.generate_matched_gaussian_multibunch_beam(
            filling_pattern=filling_pattern,
            bunch_num_particles=3,
            bunch_intensity_particles=1e11,
            nemitt_x=2e-6,
            nemitt_y=2e-6,
            sigma_z=0.08,
            line=line,
            bucket_length=299792458 / 400.8e6)

        len(particles.x)       # 6
        particles.weight[:3]   # [3.333333e+10, 3.333333e+10, 3.333333e+10]
        particles.zeta         # [-0.016377, 0.038315, -0.041555, ...]
    """

    filling = _FillingPattern.from_inputs(
        filling_pattern=filling_pattern,
        filled_slots=filled_slots,
        num_slots=num_slots,
        allow_none=False)
    filling_pattern = filling.filling_pattern

    if particle_ref is None and line is not None:
        particle_ref = line.particle_ref

    assert ((line is not None and particle_ref is not None) or
            (rf_harmonic is not None and rf_voltage is not None) or
            bucket_length is not None)

    if circumference is None:
        circumference = line.get_length()
    assert circumference > 0.0

    if bucket_length is not None:
        assert (rf_harmonic is None and rf_voltage is None),(
                'Cannot provide bucket length together with RF voltage+harmonic')
    else:
        if rf_harmonic is not None and rf_voltage is not None:
            main_harmonic_number = rf_harmonic[np.argmax(rf_voltage)]
        else:
            dct_line = _characterize_line(line, particle_ref)
            assert len(dct_line['voltage_list']) > 0
            main_harmonic_number = int(np.floor(
                        dct_line['h_list'][np.argmax(dct_line['voltage_list'])]+0.5))
        bucket_length = circumference/main_harmonic_number
    bunch_spacing = bunch_spacing_buckets * bucket_length
    assert filling_pattern is not None
    assert len(filling_pattern) <= np.floor(circumference/bunch_spacing+0.5)

    if len(filling_pattern) < np.floor(circumference/bunch_spacing+0.5):
        filling_pattern = np.concatenate(
            (filling_pattern,
            np.zeros(int(np.floor(circumference/bunch_spacing+0.5) - len(filling_pattern)),
                    dtype=np.int64)))

    if prepare_line_and_particles_for_mpi_wake_sim and bunch_selection is None:
        if communicator is None:
            from mpi4py import MPI
            communicator = MPI.COMM_WORLD

        if communicator.Get_size() <= 1:
            raise ValueError('when `prepare_line_and_particles_for_mpi_wake_sim` is True, '
                             'MPI communicator must have more than one rank')
        bunch_selection_rank = split_filling_pattern(
            filling_pattern=filling_pattern,
            n_chunk=int(communicator.Get_size()))
        bunch_selection = bunch_selection_rank[communicator.Get_rank()]

    bunch_selection = filling.normalize_bunch_selection(bunch_selection)

    macro_bunch = generate_matched_gaussian_bunch(
        num_particles=bunch_num_particles * len(bunch_selection),
        nemitt_x=nemitt_x, nemitt_y=nemitt_y, sigma_z=sigma_z,
        gemitt_x=gemitt_x, gemitt_y=gemitt_y,
        total_intensity_particles=bunch_intensity_particles * len(bunch_selection),
        particle_on_co=particle_on_co,
        R_matrix=R_matrix,
        circumference=circumference,
        momentum_compaction_factor=momentum_compaction_factor,
        rf_harmonic=rf_harmonic,
        rf_voltage=rf_voltage,
        rf_phase=rf_phase,
        energy_ref_increment=energy_ref_increment,
        tracker=tracker,
        line=line,
        particle_ref=particle_ref,
        engine=engine,
        _context=_context, _buffer=_buffer, _offset=_offset,
        **kwargs,  # They are passed to build_particles
    )

    filled_buckets = filling_pattern.nonzero()[0]
    count = 0
    for bunch_number in bunch_selection:
        bucket_n = filled_buckets[bunch_number]
        macro_bunch.zeta[count * bunch_num_particles:
                         (count+1) * bunch_num_particles] -= (bunch_spacing *
                                                        bucket_n)
        count += 1

    if prepare_line_and_particles_for_mpi_wake_sim:
        import xwakes as xw
        xw.config_pipeline_for_wakes(
            particles=macro_bunch,
            line=line,
            communicator=communicator)

    return macro_bunch
