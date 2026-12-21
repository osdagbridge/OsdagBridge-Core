"""Material take-off of a completed design (the basis of the future cost objective).

Every line states its formula and whether it could be evaluated. Nothing is
estimated silently: when a quantity cannot be derived from the design results
it is reported with ``status = "NOT_AVAILABLE"`` and excluded from the totals,
and the totals list what they omit.

Scope and conventions
---------------------
* Main girders: actual plate areas of each designed girder × span, ρ = 7850 kg/m³.
  The grillage edge beams are fictitious analysis members and are **not** steel.
* Intermediate stiffeners: n = ceil(L/c) − 1 locations per girder (ends carry
  bearing stiffeners), two-sided (plates on both faces of the web, as in the
  package design), plate = outstand × thickness × web depth. Spacings aligned
  to the cross-frames divide the span to within 0.1 mm per panel, so a 1 %
  panel tolerance is applied before rounding up.
* Bearing stiffeners: "no. of bearing stiffeners" is per face of the web at
  each support; two faces × two supports per girder, plate = outstand ×
  thickness × web depth.
* Cross-bracing, end diaphragms and shear studs: taken from the package's own
  BOQ routine (``core/boq/boq_generator.calculate_material_quantities``), i.e.
  identical to report Chapter 7.
* Deck concrete: overall width × deck thickness × span (as the package BOQ;
  haunches are not modelled by the package, ``haunch_depth = 0``).
* Deck reinforcement: from the bars actually selected by ``deckdesign``
  (bottom, top and longitudinal mats over the full deck plan; the overhang top
  mat replaces the interior top mat over the overhangs when it is heavier).
  No laps, hooks, chairs or wastage are included.
* Welds, splices, bolts, bearings, formwork and wearing course are outside the
  scope and are not quantified.

Called by: :func:`.results.extract_results` (``take_off``); the optimizer: ``stage2.FrozenDemandChecker``
(``take_off`` for the steel mass of each trial section) and ``stage1`` (``_rebar_lines``,
``STEEL_DENSITY``); the PSO/Stage II costs read ``results["quantities"]["totals"]``.
Core touchpoints (read only): ``core.boq.boq_generator.calculate_material_quantities`` (cross-bracing, end
diaphragms and shear studs, the same routine as report Chapter 7).
"""
from __future__ import annotations

import math

from .io_utils import as_float

STEEL_DENSITY = 7850.0  # kg/m3


def _line(item, *, quantity=None, unit="", volume_m3=None, mass_t=None, basis="", category="structural_steel",
          status="OK", note="") -> dict:
    """One take-off line: item, category, quantity and unit, volume (m³), mass (t), the formula used
    (``basis``), ``status`` (OK / NOT_AVAILABLE) and a note.
    """
    return {"item": item, "category": category, "quantity": quantity, "unit": unit,
            "volume_m3": None if volume_m3 is None else round(volume_m3, 6),
            "mass_t": None if mass_t is None else round(mass_t, 6), "basis": basis, "status": status, "note": note}


def take_off(design_results: dict, input_dict: dict, out: dict, deck_results: dict | None) -> dict:
    """Material take-off of a completed design.

    Args:
        design_results: ``output_dict["design_results"]`` (span, per-girder sections, stiffener results).
        input_dict: the input dictionary that was analysed (widths, deck thickness, stiffener inputs).
        out: the whole ``output_dict`` (passed to the package BOQ).
        deck_results: ``output_dict["deck_design_results"]`` (selected deck bars).

    Returns:
        ``{"lines": [...], "totals": {...}, "scope_notes": [...]}``. Only lines with status OK enter the
        totals; ``totals["not_quantified"]`` lists the others.
    """
    lines: list[dict] = []
    dr = design_results or {}
    span = as_float(dr.get("span_m")) or as_float(input_dict.get("geometry.span"))
    per_girder = {k: v for k, v in (dr.get("per_girder") or {}).items() if not str(k).startswith("EB")}

    # ---- main girders ---------------------------------------------------------
    for g_name, g in per_girder.items():
        s = g.get("section") or {}
        try:
            dw = float(s.get("dw_mm") or (float(s["D_mm"]) - float(s["tf_top_mm"]) - float(s["tf_bot_mm"])))
            a_mm2 = float(s["bf_top_mm"]) * float(s["tf_top_mm"]) + float(s["bf_bot_mm"]) * float(s["tf_bot_mm"]) \
                + dw * float(s["tw_mm"])
            vol = a_mm2 * 1e-6 * span
            lines.append(_line(f"Girder {g_name}", quantity=1, unit="no.", volume_m3=vol,
                               mass_t=vol * STEEL_DENSITY / 1000.0,
                               basis=f"A = {a_mm2:,.0f} mm² × L = {span:g} m"))
        except (KeyError, TypeError, ValueError):
            lines.append(_line(f"Girder {g_name}", status="NOT_AVAILABLE", note="section dimensions missing"))

    # ---- stiffeners -----------------------------------------------------------------
    lines += _stiffener_lines(dr, input_dict, per_girder, span)

    # ---- bracing and studs from the package BOQ ---------------------------------------
    boq = {}
    try:
        from osdagbridge_core.core.boq.boq_generator import calculate_material_quantities
        boq = calculate_material_quantities(dict(input_dict), dict(out or {}))
    except Exception as exc:  # noqa: BLE001 - reported, not hidden
        lines.append(_line("Package BOQ", status="NOT_AVAILABLE", note=f"{type(exc).__name__}: {exc}"))
    for prefix, label in (("bracing_top", "Cross-bracing top chords"), ("bracing_bot", "Cross-bracing bottom chords"),
                          ("bracing_diag", "Cross-bracing diagonals")):
        mass = as_float(boq.get(f"{prefix}_wt_total"))
        vol = as_float(boq.get(f"{prefix}_vol_total"))
        qty = boq.get(f"{prefix}_qty")
        if mass is None:
            lines.append(_line(label, status="NOT_AVAILABLE", note="package BOQ returned N.A. (no designed bracing "
                                                                     "section or geometry in the outputs)"))
        else:
            lines.append(_line(label, quantity=qty, unit="no.", volume_m3=vol, mass_t=mass,
                               basis="package BOQ (report Chapter 7)"))
    ed_mass = as_float(boq.get("end_diaphragm_wt_total"))
    if ed_mass is None:
        lines.append(_line("End diaphragms", status="NOT_AVAILABLE",
                           note="package BOQ returned N.A. (no designed end-diaphragm section in the outputs)"))
    else:
        lines.append(_line("End diaphragms", quantity=2, unit="supports", volume_m3=ed_mass * 1000.0 / STEEL_DENSITY,
                           mass_t=ed_mass, basis="package BOQ (report Chapter 7), both supports"))
    stud_mass = as_float(boq.get("shear_studs_wt_total"))
    lines.append(_line("Shear studs", category="shear_connectors", quantity=boq.get("shear_studs_qty"), unit="no.",
                       volume_m3=as_float(boq.get("shear_studs_vol_total")), mass_t=stud_mass,
                       basis="package BOQ (report Chapter 7)",
                       status="OK" if stud_mass is not None else "NOT_AVAILABLE"))

    # ---- deck --------------------------------------------------------------------------------
    width = as_float(input_dict.get("typical_section.overall_bridge_width"))
    t_mm = as_float(input_dict.get("typical_section.deck_thickness"))
    if width and t_mm and span:
        vol = width * t_mm / 1000.0 * span
        lines.append(_line("Deck concrete", category="concrete", quantity=round(vol, 4), unit="m³", volume_m3=vol,
                           basis=f"W = {width:g} m × t = {t_mm:g} mm × L = {span:g} m"))
    else:
        lines.append(_line("Deck concrete", category="concrete", status="NOT_AVAILABLE"))
    lines += _rebar_lines(deck_results or {}, input_dict, width, span)

    totals = _totals(lines)
    return {"lines": lines, "totals": totals,
            "scope_notes": [
                "Structural steel = main girders + stiffeners + cross-bracing + end diaphragms.",
                "Shear studs reported separately (category shear_connectors).",
                "Deck reinforcement from the designed bar layout, no laps/wastage.",
                "Welds, splices, bolts, bearings, formwork, wearing course: not quantified.",
            ]}


def _stiffener_lines(dr: dict, inp: dict, per_girder: dict, span: float) -> list[dict]:
    """Take-off lines for intermediate and bearing stiffeners of all girders.

    Custom mode uses the provided spacing/thickness (``is_c_mm``, ``is_tq_mm``), Optimized mode the required
    ones (``stiff_int_space_req`` ...). The web depth used is the largest of all girders. Both stiffener
    types are two-sided, as in the package design (``is_n_sides`` / ``bs_n_sides``).
    """
    lines: list[dict] = []
    custom = str(inp.get("geometry.design_mode", "")).strip().lower() == "custom"
    n_g = len(per_girder) or int(as_float(inp.get("typical_section.no_of_girders"), 0) or 0)
    dw = None
    secs = [g.get("section") or {} for g in per_girder.values()]
    if secs:
        dws = [as_float(s.get("dw_mm")) for s in secs if as_float(s.get("dw_mm"))]
        dw = max(dws) if dws else None

    provided = str(inp.get("member_properties.stiffener_details.intermediate_stiffener", "Yes")).strip() == "Yes"
    c = as_float(dr.get("is_c_mm")) if custom else as_float(dr.get("stiff_int_space_req"))
    t = as_float(dr.get("is_tq_mm")) if custom else as_float(dr.get("stiff_int_thick_req"))
    h = as_float(dr.get("is_H_mm")) or as_float(inp.get("member_properties.stiffener_details.intermediate_stiffener_outstand"))
    sides = min(max(int(as_float(dr.get("is_n_sides"), 2) or 2), 1), 2)
    if not provided:
        lines.append(_line("Intermediate stiffeners", quantity=0, unit="no.", volume_m3=0.0, mass_t=0.0,
                           basis="not provided (intermediate_stiffener = No)"))
    elif None in (c, t, h, dw) or not c or not span:
        lines.append(_line("Intermediate stiffeners", status="NOT_AVAILABLE",
                           note=f"spacing/thickness/outstand not resolved (c={c}, t={t}, b={h}, d_w={dw})"))
    else:
        n_per = max(0, math.ceil(span * 1000.0 / c - 0.01) - 1) * sides
        vol = n_per * n_g * h * t * dw * 1e-9
        lines.append(_line("Intermediate stiffeners", quantity=n_per * n_g, unit="plates", volume_m3=vol,
                           mass_t=vol * STEEL_DENSITY / 1000.0,
                           basis=f"(ceil(L/c)-1)×{sides} side(s) per girder, c={c:g} mm, plate {h:g}×{t:g}×{dw:g} mm"))

    bt = as_float(dr.get("bs_tq_mm")) or (None if custom else as_float(dr.get("stiff_end_thick_req")))
    bh = as_float(dr.get("bs_H_mm")) or as_float(inp.get("member_properties.stiffener_details.bearing_stiffener_outstand"))
    per_face = int(as_float(dr.get("bs_n_plates"), 0) or 0) or \
        int(as_float(inp.get("member_properties.stiffener_details.no_bearing_stiffeners_each_end"), 0) or 0)
    b_sides = min(max(int(as_float(dr.get("bs_n_sides"), 2) or 2), 1), 2)
    if None in (bt, bh, dw) or not per_face:
        lines.append(_line("Bearing stiffeners", status="NOT_AVAILABLE",
                           note=f"thickness/outstand/count not resolved (t={bt}, b={bh}, n={per_face})"))
    else:
        n_pl = per_face * b_sides * 2 * n_g
        vol = n_pl * bh * bt * dw * 1e-9
        lines.append(_line("Bearing stiffeners", quantity=n_pl, unit="plates", volume_m3=vol,
                           mass_t=vol * STEEL_DENSITY / 1000.0,
                           basis=f"{per_face} per face × {b_sides} faces × 2 supports × {n_g} girders, "
                                 f"plate {bh:g}×{bt:g}×{dw:g} mm"))
    return lines


def _rebar_lines(deck: dict, inp: dict, width: float | None, span: float | None) -> list[dict]:
    """Deck reinforcement lines from the bars chosen by the package deck design: bottom, top and longitudinal
    mats over the full width, plus the extra steel of the overhang top mat where it is heavier than the
    interior top mat. No laps or wastage.
    """
    if not deck or not width or not span:
        return [_line("Deck reinforcement", category="reinforcement", status="NOT_AVAILABLE",
                      note="deck design results unavailable")]
    lines = []
    overhang = as_float(inp.get("typical_section.deck_overhang"), 0.0) or 0.0
    as_top = as_float(deck.get("rebar_top_area"), 0.0) or 0.0
    for key, label, area_w in (("bottom", "bottom transverse mat", width), ("top", "top transverse mat", width),
                               ("long", "longitudinal distribution mat", width)):
        a = as_float(deck.get(f"rebar_{key}_area"))
        if a is None:
            lines.append(_line(f"Deck rebar – {label}", category="reinforcement", status="NOT_AVAILABLE"))
            continue
        vol = a * 1e-6 * area_w * span
        lines.append(_line(f"Deck rebar – {label}", category="reinforcement", volume_m3=vol,
                           mass_t=vol * STEEL_DENSITY / 1000.0,
                           basis=f"Ø{deck.get(f'rebar_{key}_dia')} @ {deck.get(f'rebar_{key}_spacing')} mm "
                                 f"= {a:g} mm²/m over {area_w:g} m × {span:g} m"))
    a_oh = as_float(deck.get("rebar_overhang_area"))
    if a_oh is not None and overhang > 0 and a_oh > as_top:
        vol = (a_oh - as_top) * 1e-6 * 2 * overhang * span
        lines.append(_line("Deck rebar – overhang top mat (excess over interior top mat)", category="reinforcement",
                           volume_m3=vol, mass_t=vol * STEEL_DENSITY / 1000.0,
                           basis=f"({a_oh:g} − {as_top:g}) mm²/m over 2 × {overhang:g} m × {span:g} m"))
    return lines


def _totals(lines: list[dict]) -> dict:
    """Totals per category (structural steel t and m³, shear connectors t, reinforcement t, concrete m³) of the
    lines with status OK, and the list of items not quantified.
    """
    def tot(cat, field):
        """Sum of ``field`` over the OK lines of category ``cat`` (``None`` if there are none)."""
        vals = [l[field] for l in lines if l["category"] == cat and l["status"] == "OK" and l[field] is not None]
        return round(sum(vals), 6) if vals else None
    missing = [l["item"] for l in lines if l["status"] != "OK"]
    return {"structural_steel_t": tot("structural_steel", "mass_t"),
            "structural_steel_m3": tot("structural_steel", "volume_m3"),
            "shear_connectors_t": tot("shear_connectors", "mass_t"),
            "reinforcement_t": tot("reinforcement", "mass_t"),
            "concrete_m3": tot("concrete", "volume_m3"),
            "not_quantified": missing}
