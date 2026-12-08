"""A PlateGirderBridge carried to just before the analysis (no OpenSees).

Used for the package's deck design (Stage I) and for the girder checks against
frozen demands (Stage II). Only existing package methods are called.

Called by: :mod:`.stage1` (deck design of each candidate) and :mod:`.stage2` (``FrozenDemandChecker``).
Core touchpoints: ``PlateGirderBridge`` and its internal set-up methods, called in the same order as
``PlateGirderBridge.design()`` calls them before the analysis stage.
"""
from __future__ import annotations

import contextlib
import copy
import io


@contextlib.contextmanager
def quiet():
    """Silence the package's console prints (single-threaded use only)."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def prepared_bridge(input_dict: dict):
    """A ``PlateGirderBridge`` set up exactly as ``design()`` does before the grillage analysis.

    Steps (all existing package methods): ``set_input`` (deep copy), resolve Optimized-mode bounds to mm,
    convert girder plate dimensions to m, validate the inputs, copy the inputs into ``output_dict``, build
    the data-transfer objects and material properties. No OpenSees model is created, so this is cheap and
    safe to call many times in one process.
    """
    from osdagbridge_core.core.bridge_types.plate_girder.plategirderbridge import PlateGirderBridge
    b = PlateGirderBridge()
    b.set_input(copy.deepcopy(input_dict))
    b._resolve_optimized_bounds_to_mm()
    b._convert_girder_dims_mm_to_m()
    b._validate_inputs()
    b.output_dict = dict(b.input_dict)
    b._build_dtos()
    b.material_props = b._build_material_props()
    b.design_results = None
    return b
