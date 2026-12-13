'''
Created on 20/01/2014

@author: MMPE

See documentation of HTCFile below

'''
import os
from dataclasses import dataclass
from itertools import product
from math import pi
from pathlib import Path
from typing import Optional

from wetb.hawc2 import mainbody


@dataclass(frozen=True)
class HAWC2Value:
    """Edit one native command component, leaving other rotations in order.

    The path identifies the section, command and occurrence (e.g. __2).
    The command defines its coordinate frame; component is zero based.
    Native value = offset + sign * requested angle in degrees (or speed
    in rad/s for a rotor-speed binding). DLL constants can be bound too.
    """

    path: str
    component: int = 0
    sign: float = 1.
    offset: float = 0.

    def set(self, htc, value):
        htc[self.path][self.component] = self.offset + self.sign * value

    @classmethod
    def orientation(cls, htc, body, command, component, sign=1., offset=0., field='mbdy2'):
        orientation = htc.new_htc_structure.orientation
        section = orientation.get_section(body, field)
        key = next(k for k, v in orientation.contents.items() if v is section)
        return cls(f'new_htc_structure.orientation.{key}.{command}', component, sign, offset)


@dataclass(frozen=True)
class HAWC2Pitch:
    """Pitch edits: orientation and/or retained bearing/DLL command bindings.

    If fixed_joint is given, replace only that named constraint with fix1,
    preserving its endpoints and nodes. Otherwise retain the pitch mechanism
    and its DLLs; values can prescribe its angle through native constants.
    """

    values: tuple
    fixed_joint: Optional[str] = None


@dataclass(frozen=True)
class HAWC2ModelLayout:
    """Explicit bindings for a master's operation and controller topology.

    Rotor velocity keeps the master's initial rotation axis; rotor_joint keeps
    the original endpoints, nodes and bearing vector/frame. rotor_speed_sign
    maps requested rpm to that bearing's positive rotation convention.
    Only the explicitly listed DLLs and sections are removed.
    """

    rotor_joint: str
    rotor_velocity: HAWC2Value
    yaw: tuple = ()
    tilt: tuple = ()
    cone: tuple = ()
    pitch: tuple = ()
    rotor_speed_sign: float = 1.
    remove_dlls: tuple = ()
    remove_sections: tuple = ()

    @classmethod
    def iea_22mw(cls, htc):
        """IEA-22MW joint/rotation conventions, following native body links.

        Alignment and blade azimuth rotations stay intact. Other topologies
        should supply their own bindings rather than use this model preset.
        """
        structure = htc.new_htc_structure
        orientation = structure.orientation
        blades = [line[2] for line in htc.aero if line.name_ == 'link']
        blade_relations = [orientation.get_section(body, 'mbdy2') for body in blades]
        hubs = [section.mbdy1[0] for section in blade_relations]
        shaft = orientation.get_section(hubs[0], 'mbdy2').mbdy1[0]
        connector = orientation.get_section(shaft, 'mbdy2').mbdy1[0]
        yaw_body = orientation.get_section(connector, 'mbdy2').mbdy1[0]
        joints = {joint.mbdy2[0]: joint.name[0] for joint in structure.constraint
                  if joint.name_.startswith('bearing')}
        return cls(
            rotor_joint=joints[shaft],
            rotor_velocity=HAWC2Value.orientation(htc, shaft, 'mbdy2_ini_rotvec_d1', 3),
            yaw=(HAWC2Value.orientation(htc, yaw_body, 'mbdy2_eulerang', 2),),
            tilt=(HAWC2Value.orientation(htc, connector, 'mbdy2_eulerang__2', 0),),
            cone=tuple(HAWC2Value.orientation(htc, hub, 'mbdy2_eulerang__3', 0) for hub in hubs),
            pitch=tuple(HAWC2Pitch((HAWC2Value.orientation(htc, blade, 'mbdy2_eulerang', 2, -1),),
                                   joints[blade]) for blade in blades),
            remove_dlls=('dtu_we_controller', 'generator_servo', 'mech_brake',
                         'servo_with_limits', 'towerclearance_mblade'),
            remove_sections=('hydro', 'aerodrag'))


@dataclass
class HAWC2TurbineModel:
    """Prescribed-operation inputs; configure in memory, then save explicitly.

    Angles use degrees, speed rpm, gravity m/s², time seconds, density kg/m³.
    rigid=True requires a native HAWC2 core supporting solver 3 and rigid
    main bodies, in both standalone and H2Lib; structural files are unchanged.
    solvertype=None retains the master's solver for flexible operation.
    aerodynamics=None preserves native settings, including 3d_correct_method.
    Use an explicit '3d_correct_method': None to remove that command.
    radial_output_policy is 'replace' or 'preserve': preserve retains existing
    radial sections/sensors, creating defaults only when none exist. Retained
    sections sample at time_stop and receive distinct indexed destinations.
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
    gravity_in_m_s2: float
    initial_condition: int
    aerodynamic_sections_per_blade: int
    rigid: bool = False
    solvertype: Optional[int] = None
    aerodynamics: Optional[dict] = None
    output_sensors: tuple = ()
    output_filename: Optional[Path] = None
    radial_output_filename: Optional[Path] = None
    logfile: Optional[Path] = None
    output_format: str = 'gtsdf64'
    radial_output_policy: str = 'replace'


class HTCDefaults(object):

    empty_htc = """begin simulation;
        time_stop 600;
        solvertype    2;    (newmark)
        begin newmark;
          deltat    0.02;
        end newmark;
        log_deltat 1;
    end simulation;
    ;
    begin wind ;
      density                 1.225 ;
      wsp                     10   ;
      tint                    1;
      horizontal_input        1     ;            0=false, 1=true
      windfield_rotations     0 0.0 0.0 ;    yaw, tilt, rotation
      center_pos0             0 0 -30 ; hub heigth
      shear_format            1   0;0=none,1=constant,2=log,3=power,4=linear
      turb_format             0     ;  0=none, 1=mann,2=flex
      tower_shadow_method     0     ;  0=none, 1=potential flow, 2=jet
    end wind;
    ;
    begin output;
      filename    ./tmp;
      data_format gtsdf;
      general time;
    end output;
    exit;"""

    def add_mann_turbulence(self, L=33.6, ae23=1, Gamma=3.9, seed=1001, high_frq_compensation=True,
                            filenames=None,
                            no_grid_points=(16384, 32, 32), box_dimension=(6000, 100, 100),
                            dont_scale=False,
                            std_scaling=None):
        wind = self.add_section('wind')
        wind.turb_format = 1
        mann = wind.add_section('mann')
        if 'create_turb_parameters' in mann:
            mann.create_turb_parameters.values = [L, ae23, Gamma, seed, int(high_frq_compensation)]
        else:
            mann.add_line('create_turb_parameters', [L, ae23, Gamma, seed, int(high_frq_compensation)],
                          "L, alfaeps, gamma, seed, highfrq compensation")
        if filenames is None:

            import numpy as np
            dxyz = tuple(np.array(box_dimension) / np.array(no_grid_points))
            from wetb.wind.turbulence import mann_turbulence
            filenames = ["./turb/" + mann_turbulence.name_format %
                         ((L, ae23, Gamma, high_frq_compensation) + no_grid_points + dxyz + (seed, uvw))
                         for uvw in ['u', 'v', 'w']]
        if isinstance(filenames, str):
            filenames = ["./turb/%s_s%04d%s.bin" % (filenames, seed, c) for c in ['u', 'v', 'w']]
        for filename, c in zip(filenames, ['u', 'v', 'w']):
            setattr(mann, 'filename_%s' % c, filename)
        for c, n, dim in zip(['u', 'v', 'w'], no_grid_points, box_dimension):
            setattr(mann, 'box_dim_%s' % c, "%d %.4f" % (n, dim / n))
        if dont_scale:
            mann.dont_scale = 1
        else:
            try:
                del mann.dont_scale
            except KeyError:
                pass
        if std_scaling is not None:
            mann.std_scaling = "%f %f %f" % std_scaling
        else:
            try:
                del mann.std_scaling
            except KeyError:
                pass

    def add_turb_export(self, filename="export_%s.turb", samplefrq=None):
        exp = self.wind.add_section('turb_export', allow_duplicate=True)
        for uvw in 'uvw':
            exp.add_line('filename_%s' % uvw, [filename % uvw])
        sf = samplefrq or max(1, int(self.wind.mann.box_dim_u[1] / (self.wind.wsp[0] * self.deltat())))
        exp.samplefrq = sf
        if "time" in self.output:
            exp.time_start = self.output.time[0]
        else:
            exp.time_start = 0
        exp.nsteps = (self.simulation.time_stop[0] - exp.time_start[0]) / self.deltat()
        for vw in 'vw':
            exp.add_line('box_dim_%s' % vw, self.wind.mann['box_dim_%s' % vw].values)

    def import_dtu_we_controller_input(self, filename):
        dtu_we_controller = [dll for dll in self.dll if dll.name[0] == 'dtu_we_controller'][0]
        with open(filename) as fid:
            lines = fid.readlines()
        K_r1 = float(lines[1].replace("K = ", '').replace("[Nm/(rad/s)^2]", ''))
        Kp_r2 = float(lines[4].replace("Kp = ", '').replace("[Nm/(rad/s)]", ''))
        Ki_r2 = float(lines[5].replace("Ki = ", '').replace("[Nm/rad]", ''))
        Kp_r3 = float(lines[7].replace("Kp = ", '').replace("[rad/(rad/s)]", ''))
        Ki_r3 = float(lines[8].replace("Ki = ", '').replace("[rad/rad]", ''))
        KK = lines[9].split("]")
        KK1 = float(KK[0].replace("K1 = ", '').replace("[deg", ''))
        KK2 = float(KK[1].replace(", K2 = ", '').replace("[deg^2", ''))
        cs = dtu_we_controller.init
        cs.constant__11.values[1] = "%.6E" % K_r1
        cs.constant__12.values[1] = "%.6E" % Kp_r2
        cs.constant__13.values[1] = "%.6E" % Ki_r2
        cs.constant__16.values[1] = "%.6E" % Kp_r3
        cs.constant__17.values[1] = "%.6E" % Ki_r3
        cs.constant__21.values[1] = "%.6E" % KK1
        cs.constant__22.values[1] = "%.6E" % KK2

    def add_hydro(self, mudlevel, mwl, gravity=9.81, rho=1027):
        wp = self.add_section("hydro").add_section('water_properties')
        wp.mudlevel = mudlevel
        wp.mwl = mwl
        wp.gravity = gravity
        wp.rho = rho


class HTCExtensions(object):
    def get_shear(self):
        shear_type, parameter = self.wind.shear_format.values
        z0 = -self.wind.center_pos0[2]
        wsp = self.wind.wsp[0]
        if shear_type == 1:  # constant
            return lambda z: wsp
        elif shear_type == 3:
            from wetb.wind.shear import power_shear
            return power_shear(parameter, z0, wsp)
        else:
            raise NotImplementedError

    def configure_turbine(self, model, layout):
        """Configure this HTC in memory for EL3D, VF or standalone operation.

        layout is explicit because pitch topology and rotation conventions
        cannot be inferred safely from arbitrary master files. Saving remains
        a separate call; modelpath stays attached to copies stored elsewhere.
        """
        for name in layout.remove_sections:
            if name in self:
                self[name].delete()
        if 'dll' in self:
            for dll in list(self.dll):
                if 'name' in dll and dll.name[0] in layout.remove_dlls:
                    dll.delete()
            if not self.dll.contents:
                del self.dll
        self.set_structure(model.rigid, model.gravity_in_m_s2, model.solvertype)
        self.set_prescribed_operation(layout, model.omega_rpm, model.pitch_in_deg,
                                      model.yaw_in_deg, model.tilt_in_deg, model.cone_in_deg)
        self.set_aerodynamics(model.aerodynamic_sections_per_blade, model.aerodynamics)
        for key, line in list(self.wind.contents.items()):
            if line.name_ in ('mann', 'tower_shadow_potential_2', 'user_defined_shear',
                              'wind_ramp_factor', 'wind_ramp_abs'):
                self.wind[key].delete()
        self.wind.tower_shadow_method = 0
        self.wind.wsp, self.wind.density = model.wind_speed, model.density
        self.wind.turb_format, self.wind.tint, self.wind.shear_format = 0, 0, [1, 0]
        self.simulation.on_no_convergence = 'stop'
        self.simulation.initial_condition = model.initial_condition
        self.configure_outputs(model)
        return self

    def set_structure(self, rigid, gravity_in_m_s2, solvertype=None):
        """Use native rigidity and physical gravity, including copy sources."""
        if rigid:
            self.simulation.solvertype = 3
        elif solvertype is not None:
            self.simulation.solvertype = solvertype
        for body in self.new_htc_structure:
            if body.name_ == 'main_body':
                body.gravity = gravity_in_m_s2
                if rigid:
                    body.rigid = 1
                else:
                    del body.rigid

    def set_prescribed_operation(self, layout, omega_rpm, pitch_in_deg, yaw_in_deg, tilt_in_deg, cone_in_deg):
        """Prescribe speed and pitch without modifying unrelated constraints."""
        omega = omega_rpm * pi / 30
        layout.rotor_velocity.set(self, omega)
        constraint = self.new_htc_structure.constraint
        original = constraint.get_section(layout.rotor_joint)
        endpoints = [original.mbdy1.values[:], original.mbdy2.values[:]]
        vector = original.bearing_vector.values[:]
        original.delete()
        rotor = constraint.add_section('bearing3', allow_duplicate=True)
        rotor.name = layout.rotor_joint
        rotor.mbdy1, rotor.mbdy2 = endpoints
        rotor.bearing_vector = vector
        rotor.omegas = layout.rotor_speed_sign * omega
        for bindings, angle in ((layout.yaw, yaw_in_deg), (layout.tilt, tilt_in_deg), (layout.cone, cone_in_deg)):
            for binding in bindings:
                binding.set(self, angle)
        for pitch in layout.pitch:
            for binding in pitch.values:
                binding.set(self, pitch_in_deg)
            if pitch.fixed_joint is not None:
                joint = constraint.get_section(pitch.fixed_joint)
                endpoints = [joint.mbdy1.values[:], joint.mbdy2.values[:]]
                joint.delete()
                fixed = constraint.add_section('fix1', allow_duplicate=True)
                fixed.mbdy1, fixed.mbdy2 = endpoints

    def set_aerodynamics(self, sections_per_blade, settings=None):
        """Set native aerodynamic options; None preserves master settings."""
        self.aero.aerosections = sections_per_blade
        if settings is None:
            return
        for name, value in settings.items():
            if name not in ('unsteady', 'near_wake'):
                if value is None:
                    if name in self.aero:
                        self.aero[name].delete()
                else:
                    setattr(self.aero, name, value)
        if 'unsteady' in settings or 'dynstall_method' in settings:
            method = self.aero.dynstall_method[0]
            blocks = {2: 'dynstall_mhh', 3: 'dynstall_ateflap'}
            for name in blocks.values():
                if name in self.aero and name != blocks.get(method):
                    self.aero[name].delete()
            if method in blocks and 'unsteady' in settings:
                section = self.aero.add_section(blocks[method])
                for name, value in settings['unsteady'].items():
                    setattr(section, name, value)
        if 'near_wake' in settings:
            section = self.aero.add_section('nearwake_method')
            for name, value in settings['near_wake'].items():
                setattr(section, name, value)

    def configure_outputs(self, model):
        """Replace time series; preserve or replace radial sections explicitly."""
        for section in list(self):
            if section.name_ == 'output':
                section.delete()
        output = self.add_section('output')
        output.buffer = 10000
        output.add_sensor('general', 'time')
        output.add_sensor('wind', 'free_wind_center_pos0', [1])
        for sensor in ('omega', 'torque', 'power', 'thrust'):
            output.add_sensor('aero', sensor)
        if model.radial_output_policy == 'replace':
            for section in list(self):
                if section.name_ == 'output_at_time':
                    section.delete()
        radial = [section for section in self if section.name_ == 'output_at_time']
        if not radial:
            section = self.add_section(f'output_at_time aero {model.time_stop}')
            radial = [section]
            for sensor in ('ct_local', 'cq_local', 'alfa', 'vrel', 'cl', 'cd', 'cm', 'lift', 'drag', 'chord'):
                section.add_sensor('', sensor, [1])
            for sensor in ('velocity', 'induc', 'windspeed', 'position'):
                for component in (1, 2):
                    section.add_sensor('', sensor, [1, component, 4])
            for frame in (1, 4):
                for component in (1, 2):
                    section.add_sensor('', 'secforce', [1, component, frame])
        self.set_name(model.case_name)
        self.set_time(0, model.time_stop, step=model.time_step)
        output.data_format = model.output_format
        if model.output_filename is not None:
            output.filename = [str(model.output_filename)]
        if model.logfile is not None:
            self.simulation.logfile = [str(model.logfile)]
        base = str(model.radial_output_filename or f'./res/{model.case_name}_radial')
        for index, section in enumerate(radial, 1):
            section.time = model.time_stop
            section.filename = [base + (f'_{index}' if len(radial) > 1 else '')]
        for sensor_type, sensor, values, comment in model.output_sensors:
            positions = [value.positions(self) if isinstance(value, mainbody.HAWC2BladeSpan) else [value] for value in values]
            for sensor_values in product(*positions):
                output.add_sensor(sensor_type, sensor, list(sensor_values), comment=comment)
