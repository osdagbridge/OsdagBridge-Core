"""Headless command-line interface and Python API for OsdagBridge plate-girder design.

Run ``python -m osdagbridge_core.cli.plate_girder --help``; Python API in
:mod:`osdagbridge_core.cli.plate_girder.api`.

This sub-package only *adds* functionality; it never modifies the existing OsdagBridge package. It drives
the existing backend (``core.bridge_types.plate_girder.plategirderbridge.PlateGirderBridge``) exactly as the
desktop GUI does, without Qt.

Heavy dependencies (openseespy, opensees_analyzer, osdag_core) are imported only when a design is actually run, so
``validate``, ``template``, ``keys`` and the results/plot/report commands on saved runs work without them.

Module map (data flows top to bottom)::

    app.py            terminal commands (argparse) -> api.py
    api.py            workflow: config -> input -> design -> results -> plots/reports -> run folder
    config.py         read YAML/JSON/.osi, validate against the schema (templates.py has examples)
    model.py          DesignCase: typed design-variable view of a configuration (used by the optimizer)
    input_builder.py  build the GUI-equivalent input dictionary (uses materials, location, section_sync)
    session.py        run PlateGirderBridge.design() headless (in-process or in a child process)
    results.py        turn the finished bridge object into results.json (uses framework_checks, quantities)
    plots.py / report.py  figures, HTML summary, the package's own LaTeX/PDF report
    io_utils.py, errors.py, integrity.py, keys.py   helpers

Where the core is used (read only): see the "Core touchpoints" line of each module docstring. The desktop
GUI (``osdagbridge.desktop``) is never imported; its behaviour is replicated.
"""
__version__ = "0.1.0"
