"""Synthetic-demand harness for tests that must run WITHOUT OpenSees.

It drives the *real* OsdagBridge code for everything except the grillage
analysis: the input dictionary is built by the CLI, the bridge pre-stages run
(unit conversion, DTOs, material resolution), and the package's own
``run_design_check`` and ``design_deck_slab`` are executed with **hand-made
demand envelopes** instead of analysis output. The numbers it produces are NOT
design results; they only exercise the result-extraction, plotting and
reporting code paths with realistically shaped package objects.
"""
from __future__ import annotations

import copy

DEFAULT_DEMAND = dict(Mu_kNm=6200.0, Vu_kN=950.0, M_construction_kNm=2600.0, M_girder_sw_kNm=320.0,
                      M_sls_kNm=4300.0, V_sls_kN=640.0, delta_live_mm=24.0, delta_total_mm=41.0,
                      delta_dl_mm=12.0, stress_range_MPa=38.0, shear_range_MPa=9.0, Vr_kN=260.0)


def synthetic_run(input_dict: dict, demand: dict | None = None):
    """Return a completed ``DesignRun`` whose bridge carries real package check results."""
    from osdagbridge_core.core.bridge_types.plate_girder.designer import DemandEnvelope, run_design_check
    from osdagbridge_core.cli.plate_girder.session import DesignRun, _make_headless_class

    HeadlessBridge, _ = _make_headless_class()
    b = HeadlessBridge()
    b.set_input(copy.deepcopy(input_dict))
    b._resolve_optimized_bounds_to_mm()
    b._convert_girder_dims_mm_to_m()
    b._validate_inputs()
    b._solve_layout_ = None
    b.output_dict = dict(b.input_dict)
    b._build_dtos()
    b.material_props = b._build_material_props()
    n = b._girder_count()
    b.result_data = {"girders": {f"G{i + 1}": {} for i in range(n)}}
    d = dict(DEFAULT_DEMAND, **(demand or {}))
    nsc = int(float(b.input_dict.get("design_options_cont.fatigue.load_cycles", 2000000)))
    per = {}
    per_lc = {}
    for i in range(n):
        f = 1.0 if i in (0, n - 1) else 0.92        # exterior girders slightly more loaded
        env = DemandEnvelope(**{k: v * f for k, v in d.items()}, Nsc=nsc, member=f"G{i + 1}", source="synthetic")
        per[f"G{i + 1}"] = env
        per_lc[f"G{i + 1}"] = {"Envelope ULS": env}
    _, engine, dr = run_design_check(plate_girder_bridge=b, per_girder_demands=per, per_girder_per_lc=per_lc,
                                     deflections_cache={}, print_report=False)
    b.design_results = dr
    b.store_design_results(dr)
    b.deck_design_results = b.design_deck_slab()
    return DesignRun(status="COMPLETED", submitted_input=copy.deepcopy(input_dict), bridge=b, runtime_s=0.0,
                     started_at="synthetic")
