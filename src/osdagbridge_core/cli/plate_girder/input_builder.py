"""Build a complete, GUI-equivalent OsdagBridge input dictionary without the GUI.

The desktop application prepares ``input_dict`` in several places before it
calls ``PlateGirderBridge.set_input(); design()`` (traced in
``desktop/ui/template_page.py::common_design_func``):

1. start from ``defaults.BASIC_INPUT_DICT`` and the values typed in the input dock;
2. ``InputDock._prime_material_inputs`` — material properties (see :mod:`.materials`);
3. ``defaults.solve_extend_basic_input_dict`` — all Additional-Inputs defaults,
   the transverse layout and the per-girder dynamic keys;
4. (only if the Additional-Inputs dialog was opened) its compute functions.

:func:`build_input` performs 1–3 with the package's own functions, then layers
the user's configuration on top through :mod:`.section_sync`, which keeps all
derived keys consistent. Step 4 is deliberately *not* emulated: a headless run
therefore corresponds to a GUI session in which the Additional-Inputs dialog
was never opened (the backend computes the seismic coefficients itself).

Every key that ends up different from the package defaults is recorded with
its origin (``provenance``), so a run can be audited.

Called by: :func:`.api.validate` and :func:`.api.run_all` (step 2), and :meth:`.model.DesignCase.build`
(used by the optimizer for every candidate).
Calls: :mod:`.materials` (material priming), :mod:`.section_sync` (layout, girder sections, stiffener
defaults, cross-bracing count, stiffener/cross-frame alignment), :mod:`.location` (project location dictionary).
Core touchpoints (read only): ``plate_girder.defaults.BASIC_INPUT_DICT`` and
``solve_extend_basic_input_dict``; ``plate_girder.validator.BridgeInputValidator``;
``utils.osi_validator.validate_osi_inputs``; key names from ``utils.common``. The GUI module
``desktop/ui/template_page.py`` was only *read* to reproduce its order of operations; it is not imported.

Build order inside :func:`build_input`::

    1 starting dict  (BASIC_INPUT_DICT + bridge/materials, or a GUI .osi)
    2 design mode    (Custom if plate sizes are given)
    3 design options (rebar grade, studs, deck covers, footpath width, no. of cross-frames)
    4 layout         (n, spacing, overhang -> every per-girder key re-derived)
    5 girder sections (Custom mode) + derived section properties
    6 stiffeners     (+ re-derived stiffener defaults)
    7 location / wind keys
    8 raw overrides  (managed keys are refused)
    9 alignment      (stiffener spacing reduced so cross-frames sit on stiffeners)
   10 final validation (package validators + layout identity + environment assumptions)
"""
from __future__ import annotations

import contextlib
import copy
import io
from dataclasses import dataclass, field
from typing import Any

from osdagbridge_core.core.bridge_types.plate_girder.defaults import (
    BASIC_INPUT_DICT,
    solve_extend_basic_input_dict,
)
from osdagbridge_core.core.bridge_types.plate_girder.validator import BridgeInputValidator
from osdagbridge_core.core.utils.common import (
    KEY_CARRIAGEWAY_WIDTH,
    KEY_CB_HEIGHT,
    KEY_CROSS_BRACING,
    KEY_DECK_CONCRETE_GRADE_BASIC,
    KEY_DESIGN_MODE,
    KEY_DS_BOTTOM_CLEAR_COVER,
    KEY_DS_REINF_BOUNDS,
    KEY_DS_REINF_MATERIAL,
    KEY_DS_STUD_COUNT,
    KEY_DS_STUD_DIAMETER,
    KEY_DS_STUD_HEIGHT,
    KEY_DS_STUD_TRANSVERSE_SPACING,
    KEY_DS_STUD_ULTIMATE_STRENGTH,
    KEY_DS_STUD_YIELD_STRENGTH,
    KEY_DS_TOP_CLEAR_COVER,
    KEY_END_DIAPHRAGM,
    KEY_FOOTPATH,
    KEY_RL_WIDTH,
    KEY_GIRDER,
    KEY_INCLUDE_MEDIAN,
    KEY_MATERIAL_DECK_FCK,
    KEY_MATERIAL_GIRDER_G,
    KEY_MP_CB_NO_OF_CROSS_BRACINGS,
    KEY_MP_CB_SPACING,
    KEY_MP_GIRDER_BOTTOM_FLANGE_WIDTH,
    KEY_MP_GIRDER_DEPTH,
    KEY_MP_GIRDER_TOP_FLANGE_WIDTH,
    KEY_MP_STIFFENER_BEARING_OUTSTAND,
    KEY_MP_STIFFENER_BEARING_THICKNESS,
    KEY_MP_STIFFENER_DESIGN_METHOD,
    KEY_MP_STIFFENER_INTERMEDIATE,
    KEY_MP_STIFFENER_INTERMEDIATE_OUTSTAND,
    KEY_MP_STIFFENER_INTERMEDIATE_SPACING,
    KEY_MP_STIFFENER_INTERMEDIATE_THICKNESS,
    KEY_MP_STIFFENER_NO_BEARING_STIFFENERS,
    KEY_MP_STIFFENER_SPACING,
    KEY_PROJECT_LOCATION,
    KEY_RL_HEIGHT,
    KEY_SKEW_ANGLE,
    KEY_SPAN,
    KEY_STRUCTURE_TYPE,
    KEY_TS_DECK_OVERHANG,
    KEY_TS_DECK_THICKNESS,
    KEY_TS_FOOTPATH_WIDTH,
    KEY_TS_GIRDER_SPACING,
    KEY_TS_NO_OF_GIRDERS,
    KEY_TS_OVERALL_WIDTH,
    KEY_WL_AVG_EXPOSED_HEIGHT,
    KEY_WL_BASIC_WIND_SPEED,
    KEY_WL_TERRAIN_TYPE,
    SAIL_APPROVED_THICKNESS_VALUES,
)
from osdagbridge_core.core.utils.osi_validator import validate_osi_inputs

from . import materials as mat
from .config import LoadedConfig
from .errors import InputValidationError
from .io_utils import as_float
from .location import build_location, z_value_of
from .section_sync import (
    DIM_KEYS,
    LAYOUT_KEYS,
    GirderDims,
    align_stiffeners_with_cross_frames,
    apply_girder_sections,
    apply_layout,
    ensure_design_mode,
    girder_dims,
    refresh_stiffener_defaults,
    set_cross_bracing_count,
    suffix,
)

# Keys that the structured configuration manages; raw ``overrides`` must not
# touch them because derived keys would go out of sync.
_MANAGED_PREFIXES = (
    "member_properties.girder_details.section_input.",
    "member_properties.girder_details.section_properties.",
    "member_properties.girder_details.material_properties.",
)
_MANAGED_KEYS = set(LAYOUT_KEYS) | {KEY_SPAN, KEY_CARRIAGEWAY_WIDTH, KEY_FOOTPATH, KEY_INCLUDE_MEDIAN,
                                    KEY_MP_CB_NO_OF_CROSS_BRACINGS, KEY_MP_CB_SPACING, KEY_DESIGN_MODE}

# Keys the backend reads for wind (PlateGirderBridge.add_wind_loads) — note these are NOT
# the dotted keys the GUI writes, so GUI wind inputs currently have no effect on the analysis.
_BACKEND_WIND_KEYS = ("basic_wind_speed", "avg_exposed_height", "terrain_type",
                      "railing_height", "crash_barrier_height")


@dataclass
class BuiltInput:
    """A ready-to-run input dictionary plus an audit trail."""

    input_dict: dict
    provenance: list[dict] = field(default_factory=list)   # {key, value, source}
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    layout: dict = field(default_factory=dict)
    mode: str = "Optimized"

    def summary_lines(self) -> list[str]:
        """Human-readable summary of the main inputs (span, widths, layout, deck, cross-frames, mode, materials
        and, in Custom mode, every girder's plate sizes); printed by ``validate`` and ``run``.
        """
        d = self.input_dict
        lines = [
            f"span                 : {d.get(KEY_SPAN)} m",
            f"carriageway width    : {d.get(KEY_CARRIAGEWAY_WIDTH)} m",
            f"overall width        : {d.get(KEY_TS_OVERALL_WIDTH)} m",
            f"girders              : {d.get(KEY_TS_NO_OF_GIRDERS)} @ {d.get(KEY_TS_GIRDER_SPACING)} m, "
            f"overhang {d.get(KEY_TS_DECK_OVERHANG)} m",
            f"deck thickness       : {d.get(KEY_TS_DECK_THICKNESS)} mm",
            f"cross-frames         : {d.get(KEY_MP_CB_NO_OF_CROSS_BRACINGS)} @ {d.get(KEY_MP_CB_SPACING)} m",
            f"design mode          : {d.get(KEY_DESIGN_MODE)}",
            f"steel / deck         : {d.get(KEY_GIRDER)} / {d.get(KEY_DECK_CONCRETE_GRADE_BASIC)}",
        ]
        for gi in range(int(d.get(KEY_TS_NO_OF_GIRDERS) or 0)):
            dims = girder_dims(d, gi)
            if dims is not None and d.get(KEY_DESIGN_MODE) == "Custom":
                lines.append(f"G{gi + 1} (mm)              : D={dims.D:g} bft={dims.bf_top:g} tft={dims.tf_top:g} "
                             f"bfb={dims.bf_bot:g} tfb={dims.tf_bot:g} tw={dims.tw:g}")
        return lines


class _Tracker:
    """Records which keys each build step changed (for the provenance table)."""

    def __init__(self, d: dict):
        """Start tracking ``d``; keeps a deep copy to diff against at the next :meth:`mark`."""
        self.d = d
        self.snapshot = copy.deepcopy(d)
        self.records: dict[str, dict] = {}

    def mark(self, source: str) -> None:
        """Record every key added, changed or removed since the previous call under ``source``, then take a new
        snapshot. The last source that changed a key wins.
        """
        for k, v in self.d.items():
            if k not in self.snapshot or self.snapshot[k] != v:
                self.records[k] = {"key": k, "value": copy.deepcopy(v), "source": source}
        for k in list(self.snapshot):
            if k not in self.d:
                self.records[k] = {"key": k, "value": None, "source": f"{source} (removed)"}
        self.snapshot = copy.deepcopy(self.d)


@contextlib.contextmanager
def _quiet(capture: list[str]):
    """The package's default/layout helpers print [DEBUG] lines; keep them out of the console."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield
    capture.extend(line for line in buf.getvalue().splitlines() if line.strip())


def build_input(cfg: LoadedConfig) -> BuiltInput:
    """Translate a loaded configuration into a validated input dictionary."""
    data = cfg.data
    warnings: list[str] = list(cfg.warnings)
    notes: list[str] = []
    assumptions: list[str] = []
    debug_lines: list[str] = []

    # ---- 1. starting dictionary ------------------------------------------
    if cfg.base_input is not None:
        d = copy.deepcopy(cfg.base_input)
        res = validate_osi_inputs(d)
        osi_errors = _package_errors(d, res.errors)
        if osi_errors:
            raise InputValidationError("The .osi input dictionary failed OsdagBridge's own validation",
                                       details=osi_errors)
        warnings += list(res.warnings)
        if any(v is not None for v in (data.get("bridge") or {}).values() if v not in (0.0, "None", False,
                                                                                        "Highway Bridge")):
            raise InputValidationError(
                "bridge.* cannot be combined with base_osi",
                hint="Change span/carriageway in the GUI or start from a CLI configuration; "
                     "re-solving the basic geometry would reset every Additional-Inputs value of the .osi.")
        tracker = _Tracker(d)
        if not d.get(KEY_TS_NO_OF_GIRDERS):
            with _quiet(debug_lines):
                solve_extend_basic_input_dict(d)
            notes.append(".osi had no solved layout; ran solve_extend_basic_input_dict (GUI defaults)")
        _apply_materials(d, data.get("materials") or {}, force=False)
        tracker.mark("base_osi + material priming")
    else:
        d = copy.deepcopy(BASIC_INPUT_DICT)
        tracker = _Tracker(d)
        b = data["bridge"]
        d[KEY_SPAN] = float(b["span_m"])
        d[KEY_CARRIAGEWAY_WIDTH] = float(b["carriageway_width_m"])
        d[KEY_SKEW_ANGLE] = float(b.get("skew_angle_deg") or 0.0)
        d[KEY_FOOTPATH] = b.get("footpath") or "None"
        d[KEY_INCLUDE_MEDIAN] = "Yes" if b.get("include_median") else "No"
        d[KEY_STRUCTURE_TYPE] = b.get("structure_type") or "Highway Bridge"
        _validate_basic(d)
        _apply_materials(d, data.get("materials") or {}, force=True)
        tracker.mark("config: bridge/materials")
        with _quiet(debug_lines):
            solve_extend_basic_input_dict(d)
        tracker.mark("package defaults (solve_extend_basic_input_dict)")

    layout_cfg = data.get("layout") or {}
    design_cfg = data.get("design") or {}

    # ---- 2. design mode ---------------------------------------------------
    has_dims = bool(any(v is not None for v in (design_cfg.get("girder") or {}).values())
                    or design_cfg.get("per_girder"))
    mode = design_cfg.get("mode") or ("Custom" if has_dims else str(d.get(KEY_DESIGN_MODE) or "Optimized"))
    if has_dims and mode != "Custom":
        raise InputValidationError(
            "Girder plate dimensions were given but design.mode is 'Optimized'",
            hint="In Optimized mode OsdagBridge replaces plate sizes by its empirical initial sizing; "
                 "use design.mode: Custom to analyse your own section.")
    ensure_design_mode(d, mode)

    # ---- 3. secondary design options (before the layout regenerates keys) -
    _apply_design_options(d, design_cfg, data.get("materials") or {}, warnings)
    if layout_cfg.get("footpath_width_m") is not None:
        if str(d.get(KEY_FOOTPATH)) in ("None", ""):
            raise InputValidationError("layout.footpath_width_m given but bridge.footpath is 'None'")
        d[KEY_TS_FOOTPATH_WIDTH] = float(layout_cfg["footpath_width_m"])
    if layout_cfg.get("n_cross_bracings") is not None:
        set_cross_bracing_count(d, int(layout_cfg["n_cross_bracings"]))
    tracker.mark("config: design options")

    # ---- 4. transverse layout (re-derives every dynamic girder key) -------
    layout_changed = any(layout_cfg.get(k) is not None for k in
                         ("n_girders", "girder_spacing_m", "deck_overhang_m", "n_cross_bracings", "footpath_width_m"))
    mode_changed = cfg.base_input is not None and str(cfg.base_input.get(KEY_DESIGN_MODE) or "") != mode
    if cfg.base_input is None or layout_changed or mode_changed:
        with _quiet(debug_lines):
            layout = apply_layout(d, n_girders=layout_cfg.get("n_girders"),
                                  girder_spacing_m=layout_cfg.get("girder_spacing_m"),
                                  deck_overhang_m=layout_cfg.get("deck_overhang_m"))
        tracker.mark("derived: layout (BridgeConfigurationSolver + _on_no_of_girders_changed)")
        if cfg.base_input is not None and not has_dims:
            warnings.append("The layout of the .osi was re-solved: per-girder sections were regenerated from the "
                            "package's initial sizing. Give design.girder to keep specific plate sizes.")
    else:   # keep the .osi exactly as saved by the GUI
        layout = {"overall_width_m": d.get(KEY_TS_OVERALL_WIDTH), "n_girders": d.get(KEY_TS_NO_OF_GIRDERS),
                  "girder_spacing_m": d.get(KEY_TS_GIRDER_SPACING), "deck_overhang_m": d.get(KEY_TS_DECK_OVERHANG)}
    if layout_cfg.get("deck_thickness_mm") is not None:
        d[KEY_TS_DECK_THICKNESS] = float(layout_cfg["deck_thickness_mm"])
        tracker.mark("config: deck thickness")

    # ---- 5. girder sections (Custom mode) -----------------------------------
    n = int(d[KEY_TS_NO_OF_GIRDERS])
    if has_dims:
        sections = _resolve_sections(design_cfg, n)
        notes += apply_girder_sections(d, sections, precision=design_cfg.get("section_property_precision") or "gui",
                                       sync_stiffener_defaults=False)
        tracker.mark("config: girder plate dimensions + derived section properties")
    elif mode == "Custom":
        notes.append("Custom mode without plate dimensions: the package's initial sizing is used "
                     "(D = L/18, b_f = 0.3D/0.35D, t_f = b_f/24, t_w = d/200, thicknesses snapped to SAIL)")

    # ---- 6. stiffeners --------------------------------------------------------
    user_stiff_keys = _apply_stiffeners(d, design_cfg.get("stiffeners") or {}, n)
    if has_dims:
        notes += refresh_stiffener_defaults(d, user_keys=user_stiff_keys)
    tracker.mark("config: stiffeners (+ re-derived stiffener defaults)")

    # ---- 7. location / environment ---------------------------------------------
    loc_cfg = data.get("location") or {}
    loc, loc_notes = build_location(loc_cfg)
    notes += loc_notes
    if loc is not None:
        d[KEY_PROJECT_LOCATION] = loc
    analysis = data.get("analysis") or {}
    if analysis.get("apply_wind_inputs_to_backend"):
        weather = (d.get(KEY_PROJECT_LOCATION) or {}).get("weather_data") or {}
        d["basic_wind_speed"] = d.get(KEY_WL_BASIC_WIND_SPEED) or weather.get("wind_speed")
        d["avg_exposed_height"] = d.get(KEY_WL_AVG_EXPOSED_HEIGHT)
        d["terrain_type"] = d.get(KEY_WL_TERRAIN_TYPE)
        d["railing_height"] = d.get(KEY_RL_HEIGHT)
        d["crash_barrier_height"] = d.get(KEY_CB_HEIGHT)
        warnings.append("apply_wind_inputs_to_backend=true: the short wind keys read by "
                        "PlateGirderBridge.add_wind_loads were written. Results will differ from the GUI, "
                        "which never writes these keys (backend then uses 33 m/s, h=10 m, plain terrain).")
    tracker.mark("config: location / environment")

    # ---- 8. raw overrides --------------------------------------------------------
    overrides = data.get("overrides") or {}
    bad = [k for k in overrides if k in _MANAGED_KEYS or k.startswith(_MANAGED_PREFIXES)]
    if bad:
        raise InputValidationError(
            "Raw overrides may not change keys managed by the structured configuration",
            details=[f"{k}" for k in bad],
            hint="Use the layout:/design:/bridge: sections, which re-derive the dependent keys.")
    for k, v in overrides.items():
        if k not in d:
            warnings.append(f"override key {k!r} did not exist in the input dictionary (check spelling); "
                            "it was added")
        d[k] = v
    tracker.mark("config: raw overrides")

    # ---- 9. cross-frames on stiffeners ---------------------------------------------
    warnings += align_stiffeners_with_cross_frames(d)
    tracker.mark("derived: stiffener spacing aligned with the cross-frames")

    # ---- 10. final validation ------------------------------------------------------
    built = BuiltInput(input_dict=d, warnings=warnings, notes=notes, assumptions=assumptions,
                       layout=layout, mode=mode)
    _final_validation(built, analysis, design_cfg)
    built.provenance = sorted(tracker.records.values(), key=lambda r: r["key"])
    built.notes += [f"[package] {line}" for line in debug_lines if "DEBUG" in line]
    return built


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _validate_basic(d: dict) -> None:
    """Run the package's basic-input validator (span, carriageway width, skew), as the GUI does when the user
    types them; raises :class:`.InputValidationError` with all rejected values.
    """
    v = BridgeInputValidator()
    errors = []
    for key in (KEY_SPAN, KEY_CARRIAGEWAY_WIDTH, KEY_SKEW_ANGLE):
        res = v.validate_basic_inputs(key, d)
        if res is not None:
            errors.append(f"{key} = {d.get(key)!r}: {res[1]}")
    if errors:
        raise InputValidationError("Basic inputs rejected by OsdagBridge's BridgeInputValidator", details=errors)


def _apply_materials(d: dict, mcfg: dict, *, force: bool) -> None:
    """Copy the material grades of the ``materials:`` section into ``d`` and, if needed, derive the material
    properties (E, G, f_y, f_ck, ...) with :func:`.materials.prime_material_inputs`.

    ``force`` is true for a fresh configuration; for an ``.osi`` the properties are only re-derived when a
    grade was changed or the property keys are missing.
    """
    for key, name in ((KEY_GIRDER, "girder"), (KEY_CROSS_BRACING, "cross_bracing"),
                      (KEY_END_DIAPHRAGM, "end_diaphragm"), (KEY_DECK_CONCRETE_GRADE_BASIC, "deck_concrete")):
        if mcfg.get(name):
            d[key] = str(mcfg[name]).strip()
    need = force or any(mcfg.get(k) for k in ("girder", "cross_bracing", "end_diaphragm", "deck_concrete")) \
        or d.get(KEY_MATERIAL_GIRDER_G) in (None, "") or d.get(KEY_MATERIAL_DECK_FCK) in (None, "")
    if need:
        mat.prime_material_inputs(d)


def _apply_design_options(d: dict, design_cfg: dict, mcfg: dict, warnings: list[str]) -> None:
    """Apply the secondary design options of the configuration: reinforcement grade (checked against the
    material database), shear-stud data, deck clear covers and rebar-diameter bounds. Values are stored as
    text, as the GUI's Additional-Inputs boxes do.
    """
    if mcfg.get("reinforcement"):
        grade = str(mcfg["reinforcement"]).strip()
        if grade not in mat.rebar_grade_table():
            raise InputValidationError(f"Reinforcement grade {grade!r} not in the material database",
                                       details=[f"available: {', '.join(mat.rebar_grade_table())}"])
        d[KEY_DS_REINF_MATERIAL] = grade
    studs = design_cfg.get("studs") or {}
    for cfg_key, key in (("diameter_mm", KEY_DS_STUD_DIAMETER), ("height_mm", KEY_DS_STUD_HEIGHT),
                         ("count_per_section", KEY_DS_STUD_COUNT),
                         ("transverse_spacing_mm", KEY_DS_STUD_TRANSVERSE_SPACING),
                         ("fy_mpa", KEY_DS_STUD_YIELD_STRENGTH), ("fu_mpa", KEY_DS_STUD_ULTIMATE_STRENGTH)):
        if studs.get(cfg_key) is not None:
            d[key] = _gui_text(studs[cfg_key])
    deck = design_cfg.get("deck") or {}
    if deck.get("top_cover_mm") is not None:
        d[KEY_DS_TOP_CLEAR_COVER] = _gui_text(deck["top_cover_mm"])
    if deck.get("bottom_cover_mm") is not None:
        d[KEY_DS_BOTTOM_CLEAR_COVER] = _gui_text(deck["bottom_cover_mm"])
    if deck.get("rebar_dia_min_mm") is not None or deck.get("rebar_dia_max_mm") is not None:
        lo, hi = deck.get("rebar_dia_min_mm"), deck.get("rebar_dia_max_mm")
        if lo is not None and hi is not None and lo > hi:
            raise InputValidationError("design.deck.rebar_dia_min_mm exceeds rebar_dia_max_mm")
        d[KEY_DS_REINF_BOUNDS] = {"lower": lo, "upper": hi}


def _gui_text(v: Any) -> str:
    """The GUI stores Additional-Inputs text boxes as strings."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _resolve_sections(design_cfg: dict, n: int) -> dict[int, GirderDims]:
    """Merge ``design.girder`` (all girders) with ``design.per_girder.G<i>`` (overrides) into one
    :class:`.section_sync.GirderDims` per girder index; every one of the six plate dimensions is required.
    """
    base = design_cfg.get("girder") or {}
    per = design_cfg.get("per_girder") or {}
    sections: dict[int, GirderDims] = {}
    errors: list[str] = []
    for name in per:
        if not (name.upper().startswith("G") and name[1:].isdigit() and 1 <= int(name[1:]) <= n):
            errors.append(f"design.per_girder.{name}: expected G1..G{n}")
    if errors:
        raise InputValidationError("Invalid per-girder section keys", details=errors)
    for gi in range(n):
        merged = {k: v for k, v in base.items() if v is not None}
        override = per.get(f"G{gi + 1}") or per.get(f"g{gi + 1}") or {}
        merged.update({k: v for k, v in override.items() if v is not None})
        missing = [k for k in ("total_depth_mm", "top_flange_width_mm", "top_flange_thickness_mm",
                               "bottom_flange_width_mm", "bottom_flange_thickness_mm", "web_thickness_mm")
                   if merged.get(k) is None]
        if missing:
            errors.append(f"G{gi + 1}: missing {', '.join(missing)}")
            continue
        sections[gi] = GirderDims.from_config(merged)
    if errors:
        raise InputValidationError("Incomplete girder plate dimensions", details=errors)
    return sections


_STIFF_MAP = {
    "intermediate": KEY_MP_STIFFENER_INTERMEDIATE,
    "intermediate_spacing_mm": KEY_MP_STIFFENER_INTERMEDIATE_SPACING,
    "intermediate_thickness_mm": KEY_MP_STIFFENER_INTERMEDIATE_THICKNESS,
    "intermediate_outstand_mm": KEY_MP_STIFFENER_INTERMEDIATE_OUTSTAND,
    "bearing_count_each_end": KEY_MP_STIFFENER_NO_BEARING_STIFFENERS,
    "bearing_spacing_mm": KEY_MP_STIFFENER_SPACING,
    "bearing_thickness_mm": KEY_MP_STIFFENER_BEARING_THICKNESS,
    "bearing_outstand_mm": KEY_MP_STIFFENER_BEARING_OUTSTAND,
    "shear_buckling_method": KEY_MP_STIFFENER_DESIGN_METHOD,
}


def _apply_stiffeners(d: dict, scfg: dict, n: int) -> set[str]:
    """Apply stiffener inputs to every girder; return the base keys the user set."""
    user_keys: set[str] = set()
    for cfg_key, key in _STIFF_MAP.items():
        val = scfg.get(cfg_key)
        if val is None:
            continue
        if cfg_key == "intermediate":
            val = "Yes" if val else "No"
        elif isinstance(val, (int, float)):
            val = _gui_text(val)
        user_keys.add(key)
        for gi in range(n):
            d[key + suffix(gi)] = val
        d[key] = val
    return user_keys


def _girder_view(d: dict, gi: int) -> dict:
    """The dialog validates un-suffixed keys; present girder ``gi`` that way."""
    view = dict(d)
    for key in list(DIM_KEYS.values()) + [KEY_MP_STIFFENER_BEARING_OUTSTAND,
                                          KEY_MP_STIFFENER_INTERMEDIATE_OUTSTAND,
                                          KEY_MP_STIFFENER_INTERMEDIATE_SPACING,
                                          KEY_MP_STIFFENER_SPACING]:
        if key + suffix(gi) in d:
            view[key] = d[key + suffix(gi)]
    return view


def _package_errors(d: dict, errors: list[str]) -> list[str]:
    """The errors of the package's ``validate_osi_inputs`` that apply to this input.

    Without a footpath there is no railing: the package's defaults then set the railing width to 0, which
    its own validator (minimum 0.1 m) rejects. That rule is dropped when no railing exists.
    """
    no_railing = str(d.get(KEY_FOOTPATH) or "None").strip() in ("None", "")
    return [e for e in errors if not (no_railing and e.startswith(KEY_RL_WIDTH + ":"))]


def _final_validation(built: BuiltInput, analysis: dict, design_cfg: dict) -> None:
    """Last checks before the input is returned; raises :class:`.InputValidationError` listing every problem
    found.

    (a) the package's own ``.osi`` validation of the whole dictionary;
    (b) per-girder geometry and stiffener rules of ``BridgeInputValidator`` (Custom mode), plus a warning
       for thicknesses not in the SAIL list;
    (c) layout identity W = (n−1)s + 2·overhang;
    (d) material property keys present;
    (e) environment: without a location the run is refused unless ``analysis.allow_default_environment`` is
       set; the known backend behaviour for wind, temperature and lateral restraint is recorded in
       ``built.assumptions``.
    """
    d = built.input_dict
    validator = BridgeInputValidator()
    errors: list[str] = []

    # (a) the package's own load-time validation of the whole dictionary
    res = validate_osi_inputs(d)
    errors += _package_errors(d, res.errors)
    built.warnings += [w for w in res.warnings if w not in built.warnings]

    # (b) per-girder geometry & stiffener rules (validator works on un-suffixed keys)
    n = int(d[KEY_TS_NO_OF_GIRDERS])
    if d.get(KEY_DESIGN_MODE) == "Custom":
        for gi in range(n):
            view = _girder_view(d, gi)
            for key in (KEY_MP_GIRDER_DEPTH, KEY_MP_GIRDER_TOP_FLANGE_WIDTH, KEY_MP_GIRDER_BOTTOM_FLANGE_WIDTH,
                        KEY_MP_STIFFENER_BEARING_OUTSTAND, KEY_MP_STIFFENER_INTERMEDIATE_OUTSTAND,
                        KEY_MP_STIFFENER_INTERMEDIATE_SPACING, KEY_MP_STIFFENER_SPACING):
                r = validator.validate_additional_inputs(key, view)
                if r is not None:
                    errors.append(f"G{gi + 1} {key} = {view.get(key)!r}: {r[1]}")
            dims = girder_dims(d, gi)
            if dims is not None:
                sail = {float(s) for s in SAIL_APPROVED_THICKNESS_VALUES}
                odd = [f"{a}={getattr(dims, a):g}" for a in ("tf_top", "tf_bot", "tw") if getattr(dims, a) not in sail]
                if odd:
                    built.warnings.append(f"G{gi + 1}: plate thickness not in the SAIL-approved list "
                                          f"({', '.join(odd)} mm)")
    deck_cfg = design_cfg.get("deck") or {}
    if deck_cfg.get("rebar_dia_min_mm") is not None and deck_cfg.get("rebar_dia_max_mm") is not None:
        # Only validated when the user sets both bounds: the package default {None, None}
        # ("no bound") is itself rejected by this validator rule.
        r = validator.validate_additional_inputs(KEY_DS_REINF_BOUNDS, d)
        if r is not None:
            errors.append(f"{KEY_DS_REINF_BOUNDS}: {r[1]}")

    # (c) layout identity W = (n-1)s + 2·overhang
    w, s, o = (as_float(d.get(k)) for k in (KEY_TS_OVERALL_WIDTH, KEY_TS_GIRDER_SPACING, KEY_TS_DECK_OVERHANG))
    if None not in (w, s, o) and abs((n - 1) * s + 2 * o - w) > 1e-3:
        errors.append(f"layout inconsistent: (n-1)·s + 2·overhang = {(n - 1) * s + 2 * o:.4f} m ≠ W = {w:.4f} m")

    # (d) required material keys present (designer hard-fails otherwise)
    for key in (KEY_MATERIAL_GIRDER_G, KEY_MATERIAL_DECK_FCK):
        if d.get(key) in (None, ""):
            errors.append(f"{key} missing after material priming")

    if errors:
        raise InputValidationError(f"{len(errors)} input problem(s) found", details=errors)

    # (e) environment completeness + known backend behaviour
    z = z_value_of(d.get(KEY_PROJECT_LOCATION))
    if z is None:
        msg = ("No project location: the backend will silently use seismic zone factor Z = 0.10 "
               "(Zone II) and basic wind speed 33 m/s.")
        if not analysis.get("allow_default_environment"):
            raise InputValidationError(msg, hint="Add a 'location:' section, or set "
                                                 "analysis.allow_default_environment: true to accept these defaults.")
        built.assumptions.append(msg)
    if not analysis.get("apply_wind_inputs_to_backend") and not any(k in d for k in _BACKEND_WIND_KEYS):
        built.assumptions.append(
            "Wind: PlateGirderBridge.add_wind_loads reads the keys 'basic_wind_speed', 'avg_exposed_height', "
            "'terrain_type', 'railing_height', 'crash_barrier_height', which the GUI never writes; the analysis "
            "therefore uses V_b = 33 m/s, h = 10 m, plain terrain and zero railing/barrier height, exactly as the "
            "desktop app does. (Existing-package behaviour, reported, not changed.)")
    if "temperature_load_kN_m2" not in d:
        built.assumptions.append(
            "Temperature: PlateGirderBridge.add_temperature_load reads 'temperature_load_kN_m2', which is never "
            "written by the GUI, so no temperature load case is analysed (existing-package behaviour).")
    built.assumptions.append(
        "Lateral restraint force criteria (0.025·F_ft ≤ F_total, 0.01·F_ft ≤ F_i) are assumed satisfied and "
        "reported as ASSUMED (FW-LRF).")
