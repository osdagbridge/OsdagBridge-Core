"""Geometric screening: rejects candidates before any analysis or check is run.

Every rule is expressed as a ratio that must be ≤ 1, so the same numbers serve as
pass/fail and as a measure of how far a candidate is from feasibility.

* deck thickness (Stage I):   d ≥ max(200 mm, (S + 3000)/30)   S = girder spacing in mm
  (200 mm floor; (S + 3000)/30 is the AASHTO LRFD
  rule-of-thumb minimum for deck slabs, used here only as a screening rule);
* girder section (Stage II): section class ≤ max_class (package classifiers, IS 800
  Table 2), L/30 ≤ D_steel and L/25 ≤ D_comp (IRC 22 amendment), IRC:24 Cl. 504.7.1
  minimum plate thickness, optional D_max. The stiffener outstand rule (20·t·ε, IS 800
  Cl. 509.7.1.2) is not screened here: it is one of the package's checks (a soft violation the
  search can reduce one plate at a time); :func:`min_stiffener_thickness_mm` only sets the
  Stage II start.

Called by: :mod:`.stage1` (``deck_min_thickness_mm``) and :mod:`.stage2` (``section_ratios`` in
``FrozenDemandChecker.evaluate``, which also screens every PSO particle). Core touchpoints: none directly
(class limits come from :func:`.sizing.class_limits`, which calls the package IRC 22 classifiers).
"""
from __future__ import annotations

from osdagbridge_core.cli.plate_girder.model import GirderSection, Stiffeners

from .sizing import CLASS_NAMES, SizingRules, class_limits

import math

DECK_MIN_MM = 200.0


def stiffener_outstand_mm(g: GirderSection) -> float:
    """The package's default stiffener outstand from the web face: (min(b_top, b_bot) − t_w)/2, floored to
    5 mm (``plate_girder.defaults``, used when the outstand is not given)."""
    h = max(0.0, (min(g.top_flange_width_mm, g.bottom_flange_width_mm) - g.web_thickness_mm) / 2.0)
    return math.floor(h / 5.0) * 5.0


def min_stiffener_thickness_mm(g: GirderSection, fy: float) -> float:
    """Smallest stiffener thickness whose outstand limit 20·t·ε (IS 800 Cl. 509.7.1.2) covers the default
    outstand of section ``g``."""
    return stiffener_outstand_mm(g) / (20.0 * math.sqrt(250.0 / fy))


def deck_min_thickness_mm(spacing_m: float, floor_mm: float = DECK_MIN_MM) -> float:
    """Screening lower bound of the deck thickness for a girder spacing."""
    return max(floor_mm, (spacing_m * 1000.0 + 3000.0) / 30.0)


def section_ratios(g: GirderSection, *, fy: float, span_m: float, deck_mm: float, rules: SizingRules,
                   max_class: int = 3, stiffeners: Stiffeners | None = None,
                   max_depth_mm: float | None = None, prefix: str = "") -> dict[str, float]:
    """Geometric rule ratios of one girder section (≤ 1 means satisfied)."""
    web_lim, fl_lim = class_limits(fy)
    cls = CLASS_NAMES[max_class]
    r = {
        "web class": (g.web_depth_mm / g.web_thickness_mm) / web_lim[cls],
        "top flange class": ((g.top_flange_width_mm - g.web_thickness_mm) / 2.0 / g.top_flange_thickness_mm)
        / fl_lim[cls],
        "L/30 <= D_steel": span_m * 1000.0 / rules.depth_ratio_steel / g.total_depth_mm,
        # Composite depth here is D + deck thickness (no haunch). This is the check FW-DEPTH-C repeats after
        # a full analysis; a design exactly at L/25 passes here but fails there (DCR 1.00 = FAIL).
        "L/25 <= D_comp": span_m * 1000.0 / rules.depth_ratio_composite / (g.total_depth_mm + deck_mm),
        "t_w min": rules.min_web_thickness_mm / g.web_thickness_mm,
        "t_ft min": rules.min_flange_thickness_mm / g.top_flange_thickness_mm,
        "t_fb min": rules.min_flange_thickness_mm / g.bottom_flange_thickness_mm,
    }
    if stiffeners is not None:
        for name, t in (("t_stiff min", stiffeners.intermediate_thickness_mm),
                        ("t_bearing min", stiffeners.bearing_thickness_mm)):
            if t:
                r[name] = rules.min_web_thickness_mm / t

    if max_depth_mm:
        r["D <= D_max"] = g.total_depth_mm / max_depth_mm
    return {prefix + k: v for k, v in r.items()}
