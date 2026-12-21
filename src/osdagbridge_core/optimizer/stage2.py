"""Stage II building blocks: design variables, their grids and the frozen-demand checker.

Stage II itself is the particle swarm search of :mod:`.pso`. This module provides what it needs:

* :class:`Stage2Variables` — the design variables and their bounds;
* :class:`_Space` — the index grid of the variables (10 mm for depth and widths, SAIL list or a
  user-given list for thicknesses, whole numbers for counts); a grid point is always a buildable design;
* :class:`FrozenDemandChecker` — the package's own girder checks for any trial section against the
  demand envelopes of one full analysis (~30 ms per trial):

  - geometric rules first (class, depth limits, minimum plates, stiffener spacing bounds) — a
    section that fails them is rejected without running any check;
  - demands follow the trial section: girder self-weight change added, fatigue stress/shear
    ranges scaled by the composite bottom-fibre modulus / web area, deflections by the
    composite inertia.

Cross-frames sit on intermediate stiffeners. The package places the N cross-frames evenly at
s_cb = L/(N+1); the stiffener spacing is therefore not a free variable but follows from the number
of stiffener panels per cross-frame bay, k:  c = s_cb / k. Every k-th stiffener carries a cross-frame.

Called by: :mod:`.pso` (``FrozenDemandChecker``, ``_Space``, ``Stage2Variables``, ``_quantities``).
Calls: :func:`.geometry.section_ratios`, CLI :func:`.quantities.take_off`,
:func:`osdagbridge_core.cli.plate_girder.section_sync.aligned_stiffener_spacing`.
Core touchpoints (read only): ``plate_girder.designer`` (``BridgeConfig``, ``run_design_check`` — the
package's own girder checks run on a prepared bridge with substituted demands),
``results_data.composite_stiffness_props``, ``girder_self_weight_kN_m``, ``IRC6_2017.table_B2``.
"""
from __future__ import annotations

import math
from typing import Union
from dataclasses import dataclass, replace

from osdagbridge_core.cli.plate_girder.errors import InputValidationError
from osdagbridge_core.cli.plate_girder.model import DesignCase, GirderSection, Stiffeners
from osdagbridge_core.cli.plate_girder.quantities import take_off
from osdagbridge_core.cli.plate_girder.section_sync import aligned_stiffener_spacing, cross_frame_spacing_mm
from osdagbridge_core.core.bridge_components.super_structure.plate_girder.geometry import girder_self_weight_kN_m
from osdagbridge_core.core.bridge_types.plate_girder.designer import BridgeConfig, run_design_check
from osdagbridge_core.core.bridge_types.plate_girder.results_data import composite_stiffness_props
from osdagbridge_core.core.utils.codes.irc6_2017 import IRC6_2017
from osdagbridge_core.core.utils.common import (
    KEY_COMP_I, KEY_COMP_S_BOT, KEY_MATERIAL_GIRDER_FY, KEY_MP_CB_NO_OF_CROSS_BRACINGS)

from .analysis import Analysis
from .bridge import prepared_bridge, quiet
from .geometry import min_stiffener_thickness_mm, section_ratios
from .sizing import PLATES_MM, SizingRules

_GIRDER = ("total_depth_mm", "top_flange_width_mm", "top_flange_thickness_mm",
           "bottom_flange_width_mm", "bottom_flange_thickness_mm", "web_thickness_mm")
# girder variables when the flanges are symmetric: one flange width and thickness for top and bottom
_GIRDER_SYMMETRIC = ("total_depth_mm", "flange_width_mm", "flange_thickness_mm", "web_thickness_mm")
_PANELS = "stiffeners.panels_per_bay"
_SPACING = "stiffeners.intermediate_spacing_mm"
_THICKNESS_FIELDS = ("flange_thickness_mm", "web_thickness_mm", "stiffener_thickness_mm", "bearing_thickness_mm")

Thicknesses = Union[tuple[float, float], list[float], set[float], frozenset[float]]
"""A thickness variable: ``(min, max)`` for the SAIL plates in the range, or a list/set of the allowed values."""


@dataclass(frozen=True)
class Stage2Variables:
    """Design variables and their bounds (mm). ``None`` keeps the value of the case.

    Each thickness (flange, web, intermediate and bearing stiffeners) is given either as

    * a tuple ``(min, max)``: the SAIL plate thicknesses within the range, e.g. ``(8, 40)``; or
    * a list (or set) of the allowed values, e.g. ``[10, 12, 16, 20]``: exactly these thicknesses
      (sorted, duplicates removed; they need not be SAIL plates).

    A tuple always means a range, so a set of two thicknesses is written as a list, ``[16, 20]``.

    ``symmetric_flanges=True`` keeps the top and bottom flanges equal: one width and one thickness
    variable are searched for both (four flange variables become two).
    """

    depth_mm: tuple[float, float] = (500.0, 3000.0)          # upper bound = D_max
    flange_width_mm: tuple[float, float] = (200.0, 1200.0)
    flange_thickness_mm: Thicknesses = (8.0, 80.0)           # (min, max) SAIL range or list of values
    web_thickness_mm: Thicknesses = (8.0, 40.0)
    stiffener_thickness_mm: Thicknesses | None = (8.0, 40.0)    # intermediate stiffeners
    bearing_thickness_mm: Thicknesses | None = (8.0, 63.0)      # bearing stiffeners
    stiffener_spacing_mm: tuple[float, float] | None = None
    """(min, max) intermediate-stiffener spacing, e.g. (1000, 3000). When given, the variable is the number of
    stiffener panels per cross-frame bay k and the spacing is c = L/((N+1)·k), so every cross-frame sits on a
    stiffener; spacings outside (min, max) fail the geometric screen. ``None``: the spacing of the case (the
    input builder still reduces it to divide L/(N+1))."""
    cross_bracings: tuple[int, int] | None = None
    """(min, max) intermediate cross-frames per span N as a design variable; None = as in the case."""
    separate_exterior: bool = False          # exterior girders get their own section
    symmetric_flanges: bool = False          # top flange = bottom flange (one width, one thickness)
    width_step_mm: float = 10.0

    def __post_init__(self):
        """Check the thickness inputs; a list or set of values is stored sorted, as a list."""
        for name in _THICKNESS_FIELDS:
            spec = getattr(self, name)
            if spec is not None and not isinstance(spec, tuple):
                object.__setattr__(self, name, _thickness_grid(spec, name))
            elif spec is not None:
                _thickness_grid(spec, name)


# ---------------------------------------------------------------------------------------------
# results helpers
# ---------------------------------------------------------------------------------------------

def _quantities(results: dict) -> tuple[float, float, float]:
    """(steel + shear studs t, rebar t, concrete m³) from a CLI results dictionary (steel includes the package
    BOQ cross-bracing).
    """
    t = results["quantities"]["totals"]
    return ((t.get("structural_steel_t") or 0.0) + (t.get("shear_connectors_t") or 0.0),
            t.get("reinforcement_t") or 0.0, t.get("concrete_m3") or 0.0)



def _boq_bracing_t(results: dict) -> float | None:
    """Cross-bracing steel (t) that the take-off took from the package BOQ, i.e. of the designed bracing
    members; ``None`` when the BOQ could not quantify it (bracing members not designed).
    """
    masses = [l["mass_t"] for l in results["quantities"]["lines"]
              if l["item"].startswith("Cross-bracing") and l["status"] == "OK" and l["mass_t"] is not None]
    return sum(masses) if masses else None


def _girder_states(bridge, n: int) -> list[dict]:
    """Per girder: steel area, composite inertia, composite bottom-fibre modulus, web area (package values)."""
    out = []
    for i in range(n):
        cfg = BridgeConfig.from_plate_girder_bridge(bridge, girder_index=i)
        props, _ = composite_stiffness_props(cfg)
        out.append({"A": cfg.section.A_steel, "I": props[KEY_COMP_I], "S": props[KEY_COMP_S_BOT],
                    "Aw": cfg.section.Aw})
    return out


# ---------------------------------------------------------------------------------------------
# frozen-demand checker
# ---------------------------------------------------------------------------------------------

BRACE_NO_SECTION_RATIO = 1.05
"""Reference ratio given to a cross-bracing member for which the bracing design found no section (no DCR)."""
BRACE_FAIL_LIMIT = 0.999
"""Threshold for the predicted cross-bracing ratios (the framework check fails at DCR 1.00)."""


def _bracing_ratios(results: dict | None) -> dict[str, float]:
    """Ratios of the intermediate cross-bracing member designs (framework check FW-BRACE) of a full analysis.

    End diaphragms are left out: their forces come from the supports and no Stage-II variable changes them. A
    member for which no section was found (status FAIL without a DCR) gets ``BRACE_NO_SECTION_RATIO``.
    """
    out: dict[str, float] = {}
    for r in (results or {}).get("framework_checks") or []:
        if r.get("id") != "FW-BRACE" or not str(r.get("name", "")).startswith("Cross-bracing"):
            continue
        dcr, status = r.get("dcr"), r.get("status")
        if dcr is None and status != "FAIL":
            continue                                  # not designed / not reported: nothing to predict
        ratio = float(dcr) if dcr is not None else BRACE_NO_SECTION_RATIO
        if status == "FAIL":
            ratio = max(ratio, 1.0 + 1e-6)
        key = "brace: " + str(r["name"])
        out[key] = max(out.get(key, 0.0), ratio)
    return out


@dataclass
class Trial:
    """Result of one frozen-demand evaluation: every ratio (geometric and code checks), the total violation
    (sum of ratio − limit over the code checks; geometric failures add 10 + excess), feasibility and the
    steel mass (only when the code checks ran).
    """
    ratios: dict
    violation: float
    feasible: bool
    steel_t: float | None = None


class FrozenDemandChecker:
    """The package's girder checks for any trial section, against the demands of one analysis."""

    def __init__(self, analysed: DesignCase, analysis: Analysis, *, limit: float, rules: SizingRules,
                 max_class: int, construction: bool = False,
                 stiffener_spacing_mm: tuple[float, float] | None = None):
        """Prepare the reference state of the analysed design.

        Args:
            analysed: the design case that was analysed.
            analysis: its full analysis (``analysis.demands`` are the frozen per-girder envelopes).
            limit: DCR limit used inside the search (e.g. 0.97 to leave room for demand drift).
            rules: geometric sizing rules.
            max_class: worst allowed section class (1 plastic … 3 semi-compact).
            construction: include the construction-stage LTB check (ID 5).
            stiffener_spacing_mm: (min, max) intermediate-stiffener spacing; a spacing outside it fails the
                geometric screen (the spacing is derived from the cross-frame spacing, see :class:`_Space`).
        """
        self.limit, self.rules, self.max_class, self.construction = limit, rules, max_class, construction
        self.spacing_bounds = stiffener_spacing_mm
        s = analysed.superstructure
        self.span, self.deck, self.n = s.span_m, s.deck_thickness_mm, int(s.n_girders)
        inp = analysed.build().input_dict
        self.fy = float(inp[KEY_MATERIAL_GIRDER_FY])
        # Cross-bracing ratios of the analysed design, scaled in evaluate() with the bay length L/(N+1).
        self.n_cb_ref = int(s.n_cross_bracings if s.n_cross_bracings is not None
                            else inp[KEY_MP_CB_NO_OF_CROSS_BRACINGS])
        self.bracing = _bracing_ratios(getattr(analysis, "results", None))
        with quiet():
            self.ref = _girder_states(prepared_bridge(inp), self.n)
        self.demands = analysis.demands
        self.g_dl = IRC6_2017.table_B2("dead_load", "adding", "basic")

    def _adjusted(self, env, ref: dict, new: dict):
        """Demand envelope corrected for a trial section (see the module docstring).

        Self-weight change Δw = weight(A_new − A_ref) added to ULS/SLS/construction moments and shears (and, when
        the analysis splits the SLS moment by stage, to its bare-steel part, which carries the girder's own weight);
        fatigue stress range × S_ref/S_new (composite bottom-fibre modulus); shear range × Aw_ref/Aw_new;
        deflections × I_ref/I_new (composite inertia).
        """
        dw = girder_self_weight_kN_m((new["A"] - ref["A"]) * 1e-6)            # kN/m, own girder
        L = self.span
        extra = {}
        stages = getattr(env, "M_sls_stages_kNm", None)                        # OpenSees Analyzer envelopes
        if stages:
            extra["M_sls_stages_kNm"] = dict(stages, steel=stages["steel"] + dw * L * L / 8)
        return replace(env, **extra,
                       Mu_kNm=env.Mu_kNm + self.g_dl * dw * L * L / 8, Vu_kN=env.Vu_kN + self.g_dl * dw * L / 2,
                       M_girder_sw_kNm=env.M_girder_sw_kNm + dw * L * L / 8,
                       M_construction_kNm=env.M_construction_kNm + dw * L * L / 8,
                       M_sls_kNm=env.M_sls_kNm + dw * L * L / 8, V_sls_kN=env.V_sls_kN + dw * L / 2,
                       stress_range_MPa=env.stress_range_MPa * ref["S"] / new["S"],
                       shear_range_MPa=env.shear_range_MPa * ref["Aw"] / new["Aw"],
                       delta_live_mm=env.delta_live_mm * ref["I"] / new["I"],
                       delta_total_mm=env.delta_total_mm * ref["I"] / new["I"],
                       delta_dl_mm=env.delta_dl_mm * ref["I"] / new["I"])

    def evaluate(self, case: DesignCase) -> Trial:
        """Evaluate a trial case against the frozen demands and return a :class:`Trial`.

        Order: geometric ratios (no checks run if any > 1) → package input validation → prepared bridge and
        section states → corrected demands → package ``run_design_check`` → collect DCRs (LTB skipped unless
        ``construction``; a FAIL status counts as > 1) → cross-bracing ratios of the analysed design scaled by
        the bay length L/(N+1) (threshold 0.999) → violation against ``limit`` → steel mass by the CLI take-off.
        """
        s = case.superstructure
        ratios: dict[str, float] = {}
        for label, g in (("girder", s.girder), ("exterior", s.exterior_girder)):
            if g is not None:
                ratios.update(section_ratios(g, fy=self.fy, span_m=self.span, deck_mm=self.deck, rules=self.rules,
                                             max_class=self.max_class, stiffeners=s.stiffeners, prefix=label + ": "))
        c = s.stiffeners.intermediate_spacing_mm if s.stiffeners else None
        if self.spacing_bounds and c:
            ratios["girder: stiffener spacing >= min"] = self.spacing_bounds[0] / c
            ratios["girder: stiffener spacing <= max"] = c / self.spacing_bounds[1]
        geo = sum(max(0.0, r - 1.0) for r in ratios.values())
        if geo > 0:                                     # geometric screen: no check is run
            return Trial(ratios, 10.0 + geo, False)
        try:
            inp = case.build().input_dict
        except InputValidationError as exc:                 # rejected by the package validators
            return Trial({"input: " + ("; ".join(exc.details) or exc.message): math.inf}, 100.0, False)
        with quiet():
            b = prepared_bridge(inp)
            new = _girder_states(b, self.n)
            per = {g: self._adjusted(env, self.ref[i], new[i]) for i, (g, env) in enumerate(self.demands.items())}
            b.result_data = {"girders": {g: {} for g in per}}
            _, _, dr = run_design_check(plate_girder_bridge=b, per_girder_demands=per,
                                        per_girder_per_lc={g: {"Envelope ULS": e} for g, e in per.items()},
                                        deflections_cache={}, print_report=False)
        for g, pg in dr["per_girder"].items():
            for c in pg["checks"]:
                if c["check_id"] == 5 and not self.construction:   # LTB (construction stage): final check only
                    continue
                r = c["dcr"] if c["dcr"] is not None else 0.0
                if c["status"] == "FAIL":
                    r = max(r, 1.0 + 1e-6)
                key = f"{g} {c['check_id']} {c['name']}"
                ratios[key] = max(ratios.get(key, 0.0), r)
        # Cross-bracing members (FW-BRACE): the frame forces scale with the bay length L/(N+1), so the ratios
        # of the analysed design are scaled by the ratio of bay lengths. They are judged at their own failure
        # threshold (DCR 1.00 fails), not at the search limit, because only N changes them.
        n_new = int(s.n_cross_bracings if s.n_cross_bracings is not None else self.n_cb_ref)
        for key, r in self.bracing.items():
            ratios[key] = r * (self.n_cb_ref + 1) / (n_new + 1)
        # Deb's rules: the total violation ranks infeasible trials; feasible trials are ranked by steel
        # mass.
        viol = sum(max(0.0, r - self.limit) for k, r in ratios.items()
                   if not k.startswith(("girder:", "exterior:", "brace:")))
        viol += sum(max(0.0, r - BRACE_FAIL_LIMIT) for k, r in ratios.items() if k.startswith("brace:"))
        steel = take_off(dr, b.input_dict, b.output_dict, None)["totals"]["structural_steel_t"]
        return Trial(ratios, viol, viol == 0.0, steel)


# ---------------------------------------------------------------------------------------------
# design-variable grid
# ---------------------------------------------------------------------------------------------

def _grid(lo: float, hi: float, step: float) -> list[float]:
    """Values ``lo, lo+step, …`` up to ``hi`` (inclusive, rounded)."""
    return [round(lo + i * step, 6) for i in range(int(math.floor((hi - lo) / step + 1e-9)) + 1)]


def _plates(lo: float, hi: float) -> list[float]:
    """SAIL plate thicknesses within ``[lo, hi]``."""
    return [t for t in PLATES_MM if lo - 1e-9 <= t <= hi + 1e-9]


def _thickness_grid(spec: Thicknesses, name: str = "thickness") -> list[float]:
    """Allowed thicknesses (mm, ascending) of one variable.

    ``spec`` is a tuple ``(min, max)`` (SAIL plates within the range) or a list/set of values (exactly
    those values). Raises ``ValueError`` for a tuple that is not a pair, an empty set of values, or a
    value that is not positive.
    """
    if isinstance(spec, tuple):
        if len(spec) != 2:
            raise ValueError(f"{name}: a tuple is a (min, max) range; give a set of thicknesses as a list, "
                             f"e.g. {list(spec)}")
        lo, hi = (float(b) for b in spec)
        if lo > hi:
            raise ValueError(f"{name}: minimum {lo:g} mm is larger than maximum {hi:g} mm")
        grid = _plates(lo, hi)
        if not grid:
            raise ValueError(f"{name}: no SAIL plate thickness between {lo:g} and {hi:g} mm")
    else:
        try:
            grid = sorted({float(t) for t in spec})
        except (TypeError, ValueError):
            raise ValueError(f"{name}: give (min, max) as a tuple or the allowed thicknesses as a list, "
                             f"got {spec!r}") from None
        if not grid:
            raise ValueError(f"{name}: the list of thicknesses is empty")
    if grid[0] <= 0.0:
        raise ValueError(f"{name}: thicknesses must be positive, got {grid[0]:g} mm")
    return grid


class _Space:
    """Index grid of the design variables of one candidate.

    Variables (in order): six plates of the girder (four with symmetric flanges; and of the exterior girder
    if separate), then optional
    intermediate stiffener thickness, bearing stiffener thickness, number of cross-frames N and stiffener
    panels per cross-frame bay k. A point is a tuple of grid indices; :meth:`case` turns it into a
    :class:`DesignCase` with the stiffener spacing c = L/((N+1)·k).
    """

    def __init__(self, v: Stage2Variables, start: DesignCase):
        """Build the grids from the variable bounds; ``start`` provides everything that is not a variable."""
        self.start = start
        s = start.superstructure
        st = s.stiffeners or Stiffeners()
        self.span_m = float(s.span_m)
        # N of the start case (the package default when the case leaves it open)
        self.n_cb = int(s.n_cross_bracings if s.n_cross_bracings is not None
                        else start.build().input_dict[KEY_MP_CB_NO_OF_CROSS_BRACINGS])
        self.spacing_bounds = v.stiffener_spacing_mm
        self.names, self.grids, self.kind = [], [], []
        groups = ["girder", "exterior"] if v.separate_exterior else ["girder"]
        self.symmetric = v.symmetric_flanges
        for grp in groups:
            for key in (_GIRDER_SYMMETRIC if self.symmetric else _GIRDER):
                if key == "total_depth_mm":
                    grid, kind = _grid(*v.depth_mm, v.width_step_mm), "depth"
                elif "width" in key:
                    grid, kind = _grid(*v.flange_width_mm, v.width_step_mm), "width"
                elif key == "web_thickness_mm":
                    grid, kind = _thickness_grid(v.web_thickness_mm, "web_thickness_mm"), "plate"
                else:
                    grid, kind = _thickness_grid(v.flange_thickness_mm, "flange_thickness_mm"), "plate"
                self.names.append(f"{grp}.{key}"); self.grids.append(grid); self.kind.append(kind)
        for key, bounds, field_name in (("intermediate_thickness_mm", v.stiffener_thickness_mm, "stiffener_thickness_mm"),
                                        ("bearing_thickness_mm", v.bearing_thickness_mm, "bearing_thickness_mm")):
            if bounds is not None:
                self.names.append(f"stiffeners.{key}"); self.grids.append(_thickness_grid(bounds, field_name))
                self.kind.append("plate")
        n_lo = self.n_cb
        if v.cross_bracings is not None:
            n_lo, hi = (int(b) for b in v.cross_bracings)
            self.names.append("layout.n_cross_bracings"); self.grids.append(list(range(n_lo, hi + 1)))
            self.kind.append("count")
        if v.stiffener_spacing_mm is not None:
            # k from 1 (stiffeners only at the cross-frames) to the value that reaches the minimum spacing in
            # the longest possible bay (fewest cross-frames)
            k_hi = max(1, math.ceil(cross_frame_spacing_mm(self.span_m, n_lo) / v.stiffener_spacing_mm[0]))
            self.names.append(_PANELS); self.grids.append(list(range(1, k_hi + 1))); self.kind.append("count")
        self.base_stiffeners = st
        self.fy = float(start.build().input_dict[KEY_MATERIAL_GIRDER_FY])

    def _n_cb(self, vals: dict) -> int:
        """Number of cross-frames of a point (variable or fixed)."""
        return int(vals.get("layout.n_cross_bracings", self.n_cb))

    def spacing(self, n_cb: int, k: int) -> float:
        """Stiffener spacing (mm) for N cross-frames and k panels per bay, floored to 0.1 mm."""
        return math.floor(cross_frame_spacing_mm(self.span_m, n_cb) / k * 10.0) / 10.0

    def values(self, x: tuple[int, ...]) -> dict:
        """Variable values of a point for tables and plots; k is reported as the stiffener spacing it gives."""
        vals = {}
        for n, g, i in zip(self.names, self.grids, x):
            grp, key = n.split(".")
            if key in ("flange_width_mm", "flange_thickness_mm"):   # symmetric: same plate on top and bottom
                vals[f"{grp}.top_{key}"] = vals[f"{grp}.bottom_{key}"] = g[i]
            else:
                vals[n] = g[i]
        if _PANELS in vals:
            vals[_SPACING] = self.spacing(self._n_cb(vals), vals.pop(_PANELS))
        return vals

    def index_of(self, case: DesignCase) -> tuple[int, ...]:
        """Grid indices of ``case`` (values rounded up onto the grid; unset values start at the smallest value,
        or mid-grid for the cross-frame count and k; k is taken from the case's stiffener spacing).
        """
        s = case.superstructure
        st = s.stiffeners or Stiffeners()
        x = []
        for name, grid in zip(self.names, self.grids):
            grp, key = name.split(".")
            if name == _PANELS:
                n_cb = int(s.n_cross_bracings if s.n_cross_bracings is not None else self.n_cb)
                c = st.intermediate_spacing_mm
                val = None if not c else aligned_stiffener_spacing(cross_frame_spacing_mm(self.span_m, n_cb), c)[0]
            elif key in ("flange_width_mm", "flange_thickness_mm"):   # symmetric: the larger of the two flanges
                sec = s.girder if grp == "girder" else (s.exterior_girder or s.girder)
                tops = getattr(sec, f"top_{key}"), getattr(sec, f"bottom_{key}")
                val = max(t for t in tops if t is not None) if any(t is not None for t in tops) else None
            else:
                val = (getattr(s.girder, key) if grp == "girder" else
                       getattr(s.exterior_girder or s.girder, key) if grp == "exterior" else
                       getattr(s, key) if grp == "layout" else getattr(st, key))
            if key in ("intermediate_thickness_mm", "bearing_thickness_mm"):
                # start no thinner than the outstand rule needs (IS 800 Cl. 509.7.1.2, 20·t·ε)
                need = max(min_stiffener_thickness_mm(g, self.fy) for g in (s.girder, s.exterior_girder) if g)
                val = max(val or 0.0, need) or None
            if val is None:                     # not set in the case: mid-grid for counts, else smallest
                x.append(len(grid) // 2 if name in ("layout.n_cross_bracings", _PANELS) else 0)
            else:                               # round up onto the grid
                x.append(next((i for i, g in enumerate(grid) if g >= val - 1e-9), len(grid) - 1))
        return tuple(x)

    def case(self, x: tuple[int, ...]) -> DesignCase:
        """The design case for grid indices ``x`` (all other inputs from the start case)."""
        vals = self.values(x)
        girder = GirderSection(**{k: vals[f"girder.{k}"] for k in _GIRDER})
        ext = GirderSection(**{k: vals[f"exterior.{k}"] for k in _GIRDER}) if "exterior.web_thickness_mm" in vals \
            else None
        st = replace(self.base_stiffeners, **{n.split(".")[1]: v for n, v in vals.items()
                                              if n.startswith("stiffeners.")})
        layout = {"n_cross_bracings": int(vals["layout.n_cross_bracings"])} if "layout.n_cross_bracings" in vals \
            else {}
        return self.start.with_(girder=girder, exterior_girder=ext, stiffeners=st, **layout)

    def initial_steps(self) -> list[int]:
        """Initial spread per variable, in grid points (depth 10, width 5, plate 2, count 1); used to place the
        initial particle cloud.
        """
        return [{"depth": 10, "width": 5, "plate": 2, "count": 1}[k] for k in self.kind]
