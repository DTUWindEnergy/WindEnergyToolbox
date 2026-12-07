"""Configure prescribed-operation HAWC2 turbine models with WETB."""

from dataclasses import dataclass
from itertools import product
from math import pi
from os.path import relpath
from pathlib import Path
from typing import Optional

import numpy as np

from wetb.hawc2.htc_file import HTCFile
from wetb.hawc2.st_file import StFile


@dataclass(frozen=True)
class HAWC2BladeSpan:
    """Sensor position along a blade's c2_def arc length.

    ``fraction`` is relative to blade length (0=root, 1=tip). ``None`` requests
    one sensor at every c2_def station. Use this in an output sensor's values.
    """

    body: str = 'blade1'
    fraction: Optional[float] = None


@dataclass
class HAWC2TurbineModel:
    """Inputs for a prescribed-operation, three-bladed HAWC2 turbine.

    ``master_htc`` is relative to ``model_path`` or absolute. The master must
    use the IEA reference-model structure: towertop, connector, shaft, hub1-3,
    blade1-3, shaft_rot and pitch1-3 bearings. Controller DLLs, hydrodynamics
    and aerodynamic drag are removed for actuator-line use.

    Angles are in degrees, speed in rpm, time in seconds, wind speed in m/s
    and density in kg/m³. ``stiffness_scale`` multiplies beam stiffness only;
    geometry and mass properties remain unchanged. Set it to 1 for flexibility.
    ``aerodynamics=None`` retains the master's aerodynamic models; otherwise
    supply dynstall_method, induction_method, tiploss_method, unsteady and
    near_wake settings using native HAWC2 options. The latter two are dictionaries.

    ``output_sensors`` extends the standard time, wind and rotor channels with
    (type, sensor, values, comment) tuples passed to ``output.add_sensor``.
    Values may include ``HAWC2BladeSpan`` positions resolved from the master.
    Optional output filenames and logfile override the case-name defaults;
    relative paths are interpreted by HAWC2 relative to ``model_path``.
    ``radial_output_filename`` applies to every output_at_time section, whose
    sampling time is set to ``time_stop``. Output filenames omit extensions.
    """

    model_path: Path
    master_htc: Path
    case_name: str
    time_stop: float
    time_step: float
    wind_speed: float
    density: float
    omega_rpm: float
    pitch_in_deg: float
    tilt_in_deg: float
    yaw_in_deg: float
    cone_in_deg: float
    gravity: bool
    initial_condition: int
    aerodynamic_sections_per_blade: int
    stiffness_scale: float = 1.
    aerodynamics: Optional[dict] = None
    output_sensors: tuple = ()
    output_filename: Optional[Path] = None
    radial_output_filename: Optional[Path] = None
    logfile: Optional[Path] = None
    output_format: str = 'gtsdf64'


def configure_master_htc(model: HAWC2TurbineModel, path: Path) -> HTCFile:
    """Save a configured copy of a master HTC and return its ``HTCFile``.

    The destination may be outside the model directory. References remain
    relative to ``model.model_path``; pass that directory as ``modelpath``
    when reloading the saved HTC. Scaled structural files are saved beside
    the destination in ``<stem>_stiff/``. Original HTC and structural files
    are preserved. Sensors, output paths and format are configured from the
    dataclass before saving; the returned object is ready for simulation.

    Parameters
    ----------
    model : HAWC2TurbineModel
        Turbine, prescribed operation, inflow, simulation and output settings.
    path : str or pathlib.Path
        Destination HTC, distinct from the master HTC.

    Returns
    -------
    HTCFile
        Configured HTC whose filename is the destination.
    """
    model_path = Path(model.model_path).resolve()
    master_htc = (model_path / model.master_htc).resolve()
    destination = Path(path).resolve()
    if destination == master_htc or (destination.exists() and destination.samefile(master_htc)):
        raise ValueError('The destination must differ from the master HTC')

    htc = HTCFile(str(master_htc), modelpath=str(model_path))
    for name in ('dll', 'aerodrag', 'hydro', 'output'):
        htc[name].delete()
    for key, line in list(htc.wind.contents.items()):
        if line.name_ in ('mann', 'tower_shadow_potential_2', 'wind_ramp_factor', 'wind_ramp_abs'):
            htc.wind[key].delete()
    htc.wind.tower_shadow_method = 0
    htc.simulation.on_no_convergence = 'stop'
    # Prescribe shaft speed and blade pitch instead of retaining controller bearings.
    constraint = htc.new_htc_structure.constraint
    constraint.get_section('shaft_rot').delete()
    shaft = constraint.add_section('bearing3')
    shaft.name, shaft.body1, shaft.body2 = 'shaft_rot', ['connector', 'last'], ['shaft', 1]
    shaft.bearing_vector, shaft.omegas = [2, 0, 0, -1], 0
    for blade in range(1, 4):
        constraint.get_section(f'pitch{blade}').delete()
        fixed = constraint.add_section('fix1', allow_duplicate=True)
        fixed.mbdy1, fixed.mbdy2 = [f'hub{blade}', 'last'], [f'blade{blade}', 1]
    # Rebuild outputs without references to the removed controller DLLs.
    output = htc.add_section('output')
    output.filename, output.time, output.buffer = 'case', [0, 1], 10000
    output.add_sensor('general', 'time')
    output.add_sensor('wind', 'free_wind_center_pos0', [1])
    for sensor in ('omega', 'torque', 'power', 'thrust'):
        output.add_sensor('aero', sensor)
    radial = htc.add_section(f'output_at_time aero {model.time_stop}')
    radial.filename = f'./res/{model.case_name}_radial'
    for sensor in ('ct_local', 'cq_local', 'alfa', 'vrel', 'cl', 'cd', 'cm', 'lift', 'drag', 'chord'):
        radial.add_sensor('', sensor, [1])
    for sensor in ('velocity', 'induc', 'windspeed', 'position'):
        for component in (1, 2):
            radial.add_sensor('', sensor, [1, component, 4])
    for frame in (1, 4):
        for component in (1, 2):
            radial.add_sensor('', 'secforce', [1, component, frame])
    htc.set_name(model.case_name)
    htc.set_time(0, model.time_stop, step=model.time_step)
    htc.simulation.initial_condition = model.initial_condition
    htc.output.data_format = model.output_format
    if model.output_filename is not None:
        htc.output.filename = str(model.output_filename)
    if model.logfile is not None:
        htc.simulation.logfile = str(model.logfile)
    for name, section in htc.contents.items():
        if name.startswith('output_at_time'):
            section.time = model.time_stop
            if model.radial_output_filename is not None:
                section.filename = str(model.radial_output_filename)
    for sensor_type, sensor, values, comment in model.output_sensors:
        positions = []
        for value in values:
            if isinstance(value, HAWC2BladeSpan):
                blade = htc.new_htc_structure.get_section(value.body)
                centerline = np.array([line.values[1:4] for line in blade.c2_def if line.name_ == 'sec'])
                stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centerline, axis=0), axis=1))]
                positions.append(stations if value.fraction is None else [value.fraction * stations[-1]])
            else:
                positions.append([value])
        for sensor_values in product(*positions):
            htc.output.add_sensor(sensor_type, sensor, list(sensor_values), comment=comment)
    htc.wind.wsp, htc.wind.density = model.wind_speed, model.density
    htc.wind.turb_format, htc.wind.tint, htc.wind.shear_format = 0, 0, [1, 0]
    for body in htc.new_htc_structure:
        if body.name_ == 'main_body':
            if 'copy_main_body' not in body:
                body.gravity = int(model.gravity)
    # HAWC2 13.2 supports Newmark solvers 1/2, not rigid/solvertype=3 commands.
    # Approximate a rigid turbine with stiff beam data; preserve geometry and inertia.
    if model.stiffness_scale != 1:
        stiff_path = destination.parent / (destination.stem + '_stiff')
        stiff_path.mkdir(parents=True, exist_ok=True)
        for body in htc.new_htc_structure:
            if body.name_ != 'main_body' or 'timoschenko_input' not in body:
                continue
            source = model_path / body.timoschenko_input.filename[0]
            data = StFile(str(source))
            for subsets in data.main_data_sets.values():
                for table in subsets.values():
                    if table.shape[1] == 30:  # Full symmetric 6x6 stiffness matrix.
                        table[:, 9:] *= model.stiffness_scale
                    else:  # Isotropic Young's and shear moduli.
                        table[:, 8:10] *= model.stiffness_scale
            target = stiff_path / source.name.lower()
            data.save(str(target), precision='%24.16e')
            body.timoschenko_input.filename = relpath(target, model_path)

    omega = model.omega_rpm * pi / 30
    orientation = htc.new_htc_structure.orientation
    orientation.get_section('towertop', 'mbdy2').mbdy2_eulerang = [0, 0, model.yaw_in_deg]
    orientation.get_section('connector', 'mbdy2').mbdy2_eulerang__2 = [model.tilt_in_deg, 0, 0]
    orientation.get_section('shaft', 'mbdy2').mbdy2_ini_rotvec_d1 = [0, 0, -1, omega]
    htc.new_htc_structure.constraint.get_section('shaft_rot').omegas = omega
    for blade in range(1, 4):
        orientation.get_section(f'hub{blade}', 'mbdy2').mbdy2_eulerang__3 = [model.cone_in_deg, 0, 0]
        orientation.get_section(f'blade{blade}', 'mbdy2').mbdy2_eulerang = [0, 0, -model.pitch_in_deg]

    htc.aero.aerosections = model.aerodynamic_sections_per_blade
    if model.aerodynamics is not None:
        for name in ('dynstall_method', 'induction_method', 'tiploss_method'):
            setattr(htc.aero, name, model.aerodynamics[name])
        unsteady_block = 'dynstall_ateflap' if 'dynstall_ateflap' in htc.aero else 'dynstall_mhh'
        for block, values in ((unsteady_block, model.aerodynamics['unsteady']),
                               ('nearwake_method', model.aerodynamics['near_wake'])):
            section = htc.aero.add_section(block)
            for name, value in values.items():
                setattr(section, name, value)
        if '3d_correct_method' in htc.aero:
            htc.aero['3d_correct_method'].delete()

    htc.save(str(destination))
    return htc
