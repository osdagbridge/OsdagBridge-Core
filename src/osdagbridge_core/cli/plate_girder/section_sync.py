"""Consistent modification of an OsdagBridge input dictionary.

The flat ``input_dict`` contains many *derived* keys (girder spacing and deck
overhang from the girder count, per-girder ``.G{i}.M1`` dynamic keys, section
properties from plate dimensions, stiffener defaults from flange widths, ...).
Changing one primary value without re-deriving the others gives a silently
inconsistent model. Every function here changes primary values **and**
re-derives their dependants, using the package's own solvers:

* layout: ``BridgeConfigurationSolver._solve_layout`` + ``defaults._on_no_of_girders_changed``
* section properties: ``BridgeConfigurationSolver.compute_section_properties``
  (exactly what the GUI's ``_compute_welded_section_properties`` calls)
* stiffener defaults: the same formulas as ``_on_no_of_girders_changed``

This module is shared by the CLI and (later) the optimizer: a candidate design
is produced by applying its variables to a deep copy of a base dictionary
through these functions.

Units: the dictionary stores girder plate dimensions in **mm** (as the GUI
does; ``PlateGirderBridge.design`` converts them to m), girder spacing,
overhang and widths in **m**, deck thickness in **mm**, section properties in
**SI (m, m2, m4, ...)**.

Called by: :func:`.input_builder.build_input` (steps 2–6) and ``input_builder._final_validation``
(``girder_dims``).
Core touchpoints (read only): ``plate_girder.defaults._on_no_of_girders_changed`` and
``plate_girder.initial_sizing.BridgeConfigurationSolver`` (``_solve_layout``,
``compute_section_properties``); key names from ``utils.common``.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from osdagbridge_core.core.bridge_types.plate_girder.defaults import _on_no_of_girders_changed
from osdagbridge_core.core.bridge_types.plate_girder.initial_sizing import BridgeConfigurationSolver
from osdagbridge_core.core.utils.common import (
    KEY_CARRIAGEWAY_WIDTH,
    KEY_CB_WIDTH,
    KEY_DESIGN_MODE,
    KEY_FOOTPATH,
    KEY_MD_WIDTH,
    KEY_MP_CB_NO_OF_CROSS_BRACINGS,
    KEY_MP_GIRDER_BOTTOM_FLANGE_THICKNESS,
    KEY_MP_GIRDER_BOTTOM_FLANGE_WIDTH,
    KEY_MP_GIRDER_DEPTH,
    KEY_MP_GIRDER_ELASTIC_MODULUS_ZY,
    KEY_MP_GIRDER_ELASTIC_MODULUS_ZZ,
    KEY_MP_GIRDER_MASS,
    KEY_MP_GIRDER_PLASTIC_MODULUS_ZUY,
    KEY_MP_GIRDER_PLASTIC_MODULUS_ZUZ,
    KEY_MP_GIRDER_RADIUS_GYRATION_Y,
    KEY_MP_GIRDER_RADIUS_GYRATION_Z,
    KEY_MP_GIRDER_SECTIONAL_AREA,
    KEY_MP_GIRDER_SECTIONAL_IY,
    KEY_MP_GIRDER_SECTIONAL_IZ,
    KEY_MP_GIRDER_SYMMETRY,
    KEY_MP_GIRDER_TOP_FLANGE_THICKNESS,
    KEY_MP_GIRDER_TOP_FLANGE_WIDTH,
    KEY_MP_GIRDER_TORSION_CONSTANT_IT,
    KEY_MP_GIRDER_TYPE,
    KEY_MP_GIRDER_WARPING_CONSTANT_IW,
    KEY_MP_GIRDER_WEB_DEPTH,
    KEY_MP_GIRDER_WEB_THICKNESS,
    KEY_MP_STIFFENER_BEARING_OUTSTAND,
    KEY_MP_STIFFENER_INTERMEDIATE,
    KEY_MP_STIFFENER_INTERMEDIATE_OUTSTAND,
    KEY_MP_STIFFENER_INTERMEDIATE_SPACING,
    KEY_RL_WIDTH,
    KEY_SPAN,
    KEY_TS_DECK_OVERHANG,
    KEY_TS_FOOTPATH_WIDTH,
    KEY_TS_GIRDER_SPACING,
    KEY_TS_NO_OF_GIRDERS,
    KEY_TS_OVERALL_WIDTH,
)

from .errors import InputValidationError
from .io_utils import as_float

# Dimension keys (mm in input_dict) in a fixed order, matching GirderDims fields
DIM_KEYS = {
    "D": KEY_MP_GIRDER_DEPTH,
    "bf_top": KEY_MP_GIRDER_TOP_FLANGE_WIDTH,
    "tf_top": KEY_MP_GIRDER_TOP_FLANGE_THICKNESS,
    "bf_bot": KEY_MP_GIRDER_BOTTOM_FLANGE_WIDTH,
    "tf_bot": KEY_MP_GIRDER_BOTTOM_FLANGE_THICKNESS,
    "tw": KEY_MP_GIRDER_WEB_THICKNESS,
}

# section-property key  ->  key in BridgeConfigurationSolver.compute_section_properties()
PROP_KEYS = {
    KEY_MP_GIRDER_MASS: "Mass",
    KEY_MP_GIRDER_SECTIONAL_AREA: "Area",
    KEY_MP_GIRDER_SECTIONAL_IZ: "I_z",
    KEY_MP_GIRDER_SECTIONAL_IY: "I_y",
    KEY_MP_GIRDER_RADIUS_GYRATION_Z: "r_z",
    KEY_MP_GIRDER_RADIUS_GYRATION_Y: "r_y",
    KEY_MP_GIRDER_ELASTIC_MODULUS_ZZ: "Z_ez",
    KEY_MP_GIRDER_ELASTIC_MODULUS_ZY: "Z_ey",
    KEY_MP_GIRDER_PLASTIC_MODULUS_ZUZ: "Z_pz",
    KEY_MP_GIRDER_PLASTIC_MODULUS_ZUY: "Z_py",
    KEY_MP_GIRDER_TORSION_CONSTANT_IT: "I_t",
    KEY_MP_GIRDER_WARPING_CONSTANT_IW: "I_w",
}

LAYOUT_KEYS = frozenset({KEY_TS_NO_OF_GIRDERS, KEY_TS_GIRDER_SPACING, KEY_TS_DECK_OVERHANG,
                         KEY_TS_OVERALL_WIDTH})


def suffix(gi: int) -> str:
    """Dynamic-key suffix for girder ``gi`` (0-based) — the package uses ``.G{n}.M1``."""
    return f".G{gi + 1}.M1"


@dataclass(frozen=True)
class GirderDims:
    """Welded I-girder plate dimensions in mm."""

    D: float
    bf_top: float
    tf_top: float
    bf_bot: float
    tf_bot: float
    tw: float

    @property
    def web_depth(self) -> float:
        """Clear web depth d = D − t_f,top − t_f,bot (mm)."""
        return self.D - self.tf_top - self.tf_bot

    @property
    def symmetric(self) -> bool:
        """True if both flanges have the same width and thickness (the package's "Girder Symmetric")."""
        return math.isclose(self.bf_top, self.bf_bot) and math.isclose(self.tf_top, self.tf_bot)

    def area_mm2(self) -> float:
        """Steel area of the section (mm²)."""
        return self.bf_top * self.tf_top + self.bf_bot * self.tf_bot + self.web_depth * self.tw

    def as_dict(self) -> dict:
        """The six dimensions as a plain dictionary."""
        return asdict(self)

    def problems(self) -> list[str]:
        """Geometric impossibilities (not code checks)."""
        out = [f"{k} must be > 0 (got {v})" for k, v in self.as_dict().items() if not v or v <= 0]
        if not out and self.web_depth <= 0:
            out.append(f"web depth D - tf_top - tf_bot = {self.web_depth:.1f} mm must be > 0")
        if not out and self.tw >= min(self.bf_top, self.bf_bot):
            out.append("web thickness must be smaller than both flange widths")
        return out

    @classmethod
    def from_config(cls, d: dict) -> "GirderDims":
        """Create from a configuration ``design.girder`` block (``total_depth_mm``, ``top_flange_width_mm``,
        ...).
        """
        return cls(D=float(d["total_depth_mm"]), bf_top=float(d["top_flange_width_mm"]),
                   tf_top=float(d["top_flange_thickness_mm"]), bf_bot=float(d["bottom_flange_width_mm"]),
                   tf_bot=float(d["bottom_flange_thickness_mm"]), tw=float(d["web_thickness_mm"]))


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def _railing_width_m(value) -> float:
    """Same normalisation as defaults.solve_extend_basic_input_dict (mm values > 10 -> m)."""
    if value in (None, ""):
        return 0.0
    width = float(value)
    return width / 1000.0 if width > 10 else width


def layout_solver(inp: dict) -> BridgeConfigurationSolver:
    """Construct the solver exactly as ``solve_extend_basic_input_dict`` does."""
    footpath = str(inp.get(KEY_FOOTPATH, "None")).strip()
    if footpath in ("None", ""):
        n_fp, fp_w, rl_w = 0, 0.0, 0.0
    else:
        n_fp = 2 if "Both" in footpath else 1
        fp_w = float(inp.get(KEY_TS_FOOTPATH_WIDTH) or 0.0)
        rl_w = _railing_width_m(inp.get(KEY_RL_WIDTH))
    return BridgeConfigurationSolver(
        carriageway_width=float(inp[KEY_CARRIAGEWAY_WIDTH]),
        crash_barrier_width=float(inp[KEY_CB_WIDTH]),
        footpath_width=fp_w,
        railing_width=rl_w,
        median_width=float(inp.get(KEY_MD_WIDTH) or 0.0),
        n_footpaths=n_fp,
    )


def apply_layout(inp: dict, *, n_girders: int | None = None, girder_spacing_m: float | None = None,
                 deck_overhang_m: float | None = None) -> dict:
    """Set the transverse layout and regenerate every dependent dynamic key.

    * only ``n_girders``: spacing = W/n, overhang = spacing/2 (the GUI rule)
    * ``n_girders`` + ``girder_spacing_m``: overhang = (W - (n-1)s)/2
    * ``n_girders`` + ``deck_overhang_m``: spacing = (W - 2·overhang)/(n-1)

    Returns the solved layout as a dict. Raises :class:`InputValidationError`
    when the package's solver rejects the layout (e.g. spacing < 1.0 m).
    Note: regenerating the dynamic keys resets girder sections to the
    package's initial sizing; apply sections *after* the layout.
    """
    if girder_spacing_m is not None and deck_overhang_m is not None:
        raise InputValidationError("Give either layout.girder_spacing_m or layout.deck_overhang_m, not both")
    n = int(n_girders if n_girders is not None else inp[KEY_TS_NO_OF_GIRDERS])
    solver = layout_solver(inp)
    try:
        if girder_spacing_m is not None:
            res = solver._solve_layout(no_of_girders=n, girder_spacing=float(girder_spacing_m),
                                       changed_field="spacing")
        elif deck_overhang_m is not None:
            res = solver._solve_layout(no_of_girders=n, deck_overhang=float(deck_overhang_m),
                                       changed_field="overhang")
        else:
            res = solver._solve_layout(no_of_girders=n, changed_field="girders")
    except ValueError as exc:
        raise InputValidationError(f"Layout rejected by the OsdagBridge layout solver: {exc}") from exc
    inp.update({
        KEY_TS_OVERALL_WIDTH: res.overall_width,
        KEY_TS_NO_OF_GIRDERS: res.no_of_girders,
        KEY_TS_GIRDER_SPACING: res.girder_spacing,
        KEY_TS_DECK_OVERHANG: res.deck_overhang,
    })
    _on_no_of_girders_changed(inp)
    return {"overall_width_m": res.overall_width, "n_girders": res.no_of_girders,
            "girder_spacing_m": res.girder_spacing, "deck_overhang_m": res.deck_overhang}


def set_cross_bracing_count(inp: dict, count: int) -> None:
    """Fix the number of intermediate cross-frames (spacing = span/(count+1)).

    ``last_computed_span_for_cb`` is set to the current span so that the
    package's default-filling (``_update_cross_bracing_defaults``) does not
    overwrite a user value. Call :func:`apply_layout` afterwards to regenerate
    the per-pair dynamic keys.
    """
    inp[KEY_MP_CB_NO_OF_CROSS_BRACINGS] = int(count)
    inp["last_computed_span_for_cb"] = float(inp[KEY_SPAN])


def cross_frame_spacing_mm(span_m: float, n_cross_bracings: int) -> float:
    """Spacing of the intermediate cross-frames (mm): the package places them evenly, ``L / (N + 1)``."""
    return float(span_m) * 1000.0 / (int(n_cross_bracings) + 1)


def aligned_stiffener_spacing(cross_frame_spacing: float, spacing: float) -> tuple[int, float]:
    """Largest intermediate-stiffener spacing ≤ ``spacing`` that divides the cross-frame spacing exactly.

    Returns ``(k, c)`` with ``k = ceil(s_cb / spacing)`` stiffener panels per cross-frame bay and
    ``c = s_cb / k`` (floored to 0.1 mm), so every k-th intermediate stiffener carries a cross-frame. A
    spacing that already divides ``s_cb`` (k panels within 0.5 mm plus the 0.1 mm rounding per panel) is
    returned unchanged. Reducing the spacing only shortens the web panels, so the shear-buckling checks stay
    on the safe side.
    """
    ratio = cross_frame_spacing / spacing
    k = round(ratio)
    if k >= 1 and abs(k * spacing - cross_frame_spacing) <= 0.5 + 0.1 * k:
        return k, spacing
    k = max(1, math.ceil(ratio - 1e-9))
    return k, math.floor(cross_frame_spacing / k * 10.0) / 10.0


def align_stiffeners_with_cross_frames(inp: dict) -> list[str]:
    """Reduce the intermediate-stiffener spacing of every girder so that the cross-frames sit on stiffeners.

    Cross-frames are at ``L / (N + 1)``; the stiffener spacing ``c`` of each girder is reduced to
    ``L / ((N + 1)·k)`` (:func:`aligned_stiffener_spacing`), so the cross-frame spacing is an exact multiple
    of ``c``. Nothing is changed when intermediate stiffeners are not provided. Returns one message per
    distinct change (reported as a warning by the input builder).
    """
    n = int(inp[KEY_TS_NO_OF_GIRDERS])
    s_cb = cross_frame_spacing_mm(float(inp[KEY_SPAN]), int(as_float(inp.get(KEY_MP_CB_NO_OF_CROSS_BRACINGS), 1)))
    changes: dict[tuple[float, float, int], list[str]] = {}
    for key, flag, label in ([(KEY_MP_STIFFENER_INTERMEDIATE_SPACING + suffix(gi),
                               inp.get(KEY_MP_STIFFENER_INTERMEDIATE + suffix(gi), inp.get(KEY_MP_STIFFENER_INTERMEDIATE)),
                               f"G{gi + 1}") for gi in range(n)]
                             + [(KEY_MP_STIFFENER_INTERMEDIATE_SPACING, inp.get(KEY_MP_STIFFENER_INTERMEDIATE), None)]):
        c = as_float(inp.get(key))
        if c is None or c <= 0 or str(flag if flag is not None else "Yes").strip() != "Yes":
            continue
        k, c_new = aligned_stiffener_spacing(s_cb, c)
        if c_new != c:
            inp[key] = f"{c_new:g}"
            if label:
                changes.setdefault((c, c_new, k), []).append(label)
    return [f"intermediate stiffener spacing {c:g} mm -> {c_new:g} mm ({', '.join(g)}) so that the cross-frames "
            f"(L/(N+1) = {s_cb:g} mm) sit on stiffeners: {k} stiffener panel(s) per cross-frame bay"
            for (c, c_new, k), g in changes.items()]


# ---------------------------------------------------------------------------
# Girder sections
# ---------------------------------------------------------------------------


def section_properties(dims: GirderDims, span_m: float, precision: str = "gui") -> dict:
    """Section properties keyed by package keys, computed by the package's solver.

    ``precision='gui'`` reproduces the desktop app, which stores these values as
    ``f"{value:.2e}"`` strings (3 significant figures); ``'full'`` keeps floats.
    """
    symmetry = "Girder Symmetric" if dims.symmetric else "Girder Unsymmetric"
    props = BridgeConfigurationSolver(carriageway_width=1.0).compute_section_properties(
        span=span_m, symmetry=symmetry, user_depth=dims.D / 1000.0,
        B_top=dims.bf_top / 1000.0, B_bot=dims.bf_bot / 1000.0,
        t_f_top=dims.tf_top / 1000.0, t_f_bot=dims.tf_bot / 1000.0, t_w=dims.tw / 1000.0,
    )
    if precision == "gui":
        return {k: f"{props[v]:.2e}" for k, v in PROP_KEYS.items()}
    return {k: float(props[v]) for k, v in PROP_KEYS.items()}


def apply_girder_sections(inp: dict, sections: dict[int, GirderDims], *, precision: str = "gui",
                          sync_stiffener_defaults: bool = True) -> list[str]:
    """Write user plate dimensions for girders (0-based index -> dims) in Custom mode.

    All girders must be covered. Writes dimensions, symmetry, web depth and
    section properties for each ``.G{i}.M1`` key, then mirrors G1 into the
    legacy un-suffixed keys (as ``_on_no_of_girders_changed`` does). Returns
    notes about derived values that were updated.
    """
    n = int(inp[KEY_TS_NO_OF_GIRDERS])
    missing = [i for i in range(n) if i not in sections]
    if missing:
        raise InputValidationError(f"Girder dimensions missing for girders {[f'G{i + 1}' for i in missing]}")
    span = float(inp[KEY_SPAN])
    notes: list[str] = []
    for gi in range(n):
        dims = sections[gi]
        probs = dims.problems()
        if probs:
            raise InputValidationError(f"Invalid plate dimensions for G{gi + 1}", details=probs)
        sfx = suffix(gi)
        values = {key: getattr(dims, attr) for attr, key in DIM_KEYS.items()}
        values[KEY_MP_GIRDER_WEB_DEPTH] = dims.web_depth
        values[KEY_MP_GIRDER_SYMMETRY] = "Girder Symmetric" if dims.symmetric else "Girder Unsymmetric"
        values[KEY_MP_GIRDER_TYPE] = "Welded"
        values.update(section_properties(dims, span, precision))
        for key, val in values.items():
            inp[key + sfx] = val
            if gi == 0:
                inp[key] = val
    if sync_stiffener_defaults:
        notes += refresh_stiffener_defaults(inp)
    return notes


def girder_dims(inp: dict, gi: int) -> GirderDims | None:
    """Read plate dimensions (mm) of girder ``gi`` from an input dictionary (None if unresolved)."""
    vals = {}
    for attr, key in DIM_KEYS.items():
        v = as_float(inp.get(key + suffix(gi)), as_float(inp.get(key)))
        if v is None:
            return None
        vals[attr] = v
    return GirderDims(**vals)


def refresh_stiffener_defaults(inp: dict, user_keys: set[str] | None = None) -> list[str]:
    """Re-derive stiffener defaults that depend on plate dimensions.

    ``_on_no_of_girders_changed`` fills the outstands as floor((min(bf) - tw)/2, 5 mm)
    and the intermediate spacing as floor(1.5·d_web, 5 mm) only when the keys are
    *empty*; after the plate sizes change those stale defaults would remain.
    Keys listed in ``user_keys`` (base key names) are left untouched.
    """
    user_keys = user_keys or set()
    notes: list[str] = []
    n = int(inp[KEY_TS_NO_OF_GIRDERS])
    for gi in range(n):
        dims = girder_dims(inp, gi)
        if dims is None:
            continue
        sfx = suffix(gi)
        max_os = max(0.0, (min(dims.bf_top, dims.bf_bot) - dims.tw) / 2.0)
        outstand = str(int(math.floor(max_os / 5.0) * 5))
        spacing = str(int(math.floor(dims.web_depth * 1.5 / 5.0) * 5))
        for key, val in ((KEY_MP_STIFFENER_BEARING_OUTSTAND, outstand),
                         (KEY_MP_STIFFENER_INTERMEDIATE_OUTSTAND, outstand),
                         (KEY_MP_STIFFENER_INTERMEDIATE_SPACING, spacing)):
            if key in user_keys:
                continue
            if inp.get(key + sfx) != val:
                notes.append(f"{key}{sfx}: {inp.get(key + sfx)!r} -> {val!r} (re-derived from plate sizes)")
            inp[key + sfx] = val
            if gi == 0:
                inp[key] = val
    return notes


def ensure_design_mode(inp: dict, mode: str) -> None:
    """Set the design mode key to ``Optimized`` or ``Custom``; any other value raises
    :class:`.InputValidationError`.
    """
    if mode not in ("Optimized", "Custom"):
        raise InputValidationError(f"design mode must be Optimized or Custom, got {mode!r}")
    inp[KEY_DESIGN_MODE] = mode
