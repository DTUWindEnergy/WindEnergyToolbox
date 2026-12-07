"""Configure prescribed-operation HAWC2 turbine models with WETB."""

from dataclasses import dataclass
from math import pi
from os.path import relpath
from pathlib import Path
from typing import Optional

from wetb.hawc2.htc_file import HTCFile
from wetb.hawc2.st_file import StFile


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


def configure_master_htc(model: HAWC2TurbineModel, path: Path) -> HTCFile:
    """Save a configured copy of a master HTC and return its ``HTCFile``.

    The destination may be outside the model directory. References remain
    relative to ``model.model_path``; pass that directory as ``modelpath``
    when reloading the saved HTC. Scaled structural files are saved beside
    the destination in ``<stem>_stiff/``. Original HTC and structural files
    are preserved. Output channels can be extended on the returned object,
    then persisted with ``htc.save()``.

    Parameters
    ----------
    model : HAWC2TurbineModel
        Turbine, prescribed operation, inflow and simulation settings.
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
    htc.output.data_format = 'gtsdf64'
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
