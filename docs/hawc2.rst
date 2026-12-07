HAWC2 tools
===========================

``wetb`` includes functions to help with the writing of HAWC2 input
files, also know as htc files. The documentation is in a Jupyter
notebook format. You can download the source notebooks from the
``wetb`` repository, under ``docs/source/hawc2``.

.. toctree::
    :caption: HAWC2

    notebooks/hawc2/InputFileWriting
    notebooks/hawc2/OutputFilePostProcessing
    notebooks/hawc2/DLBWorkflow
    notebooks/hawc2/RunningSimulations
    notebooks/hawc2/RunningSimulationsJess

Prescribed-operation master HTC
------------------------------

``wetb.hawc2.helpers.configure_master_htc`` configures a copy of an IEA-style,
three-bladed master model for actuator-line simulations. Its only inputs are a
``HAWC2TurbineModel`` dataclass and the destination HTC path. It uses WETB to
prescribe speed and pitch, configure inflow and aerodynamics, and optionally
scale beam stiffness while preserving geometry and mass properties. It removes
the controller DLLs, hydrodynamics and aerodynamic drag; it does not configure
the flow solver or run HAWC2.

.. code-block:: python

    from pathlib import Path
    from wetb.hawc2.helpers import HAWC2TurbineModel, configure_master_htc

    model = HAWC2TurbineModel(
        model_path=Path('/models/IEA-22-280-RWT-Monopile'),
        master_htc=Path('htc/iea_22mw_rwt_steps.htc'),
        case_name='uniform', time_stop=150., time_step=0.02,
        wind_speed=6., density=1.225, omega_rpm=3.693242031,
        pitch_in_deg=2., tilt_in_deg=0., yaw_in_deg=0., cone_in_deg=0.,
        gravity=False, initial_condition=1,
        aerodynamic_sections_per_blade=64, stiffness_scale=1e5,
    )
    htc = configure_master_htc(model, Path('/runs/uniform/configured.htc'))
    htc.output.add_sensor('aero', 'azimuth', [1])
    htc.save()

The original HTC and structural files are preserved. Scaled structural files
are written beside the destination in ``configured_stiff/``. Reload the saved
HTC with ``HTCFile(path, modelpath=str(model.model_path))`` so model-relative
references resolve correctly. The master must use the body and bearing names
listed in the dataclass documentation. With ``aerodynamics=None``, aerodynamic
model settings are retained from the master.
