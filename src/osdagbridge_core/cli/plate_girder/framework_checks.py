"""Checks added by this framework on top of the OsdagBridge verdict.

The package's girder verdict (``designer.collect_girder_verdict``) aggregates
check IDs 1–18 only. Requirements that are computed but *excluded* from that verdict, or not
implemented by the package, are evaluated here, each clearly labelled with its basis, so the package verdict
and the extended verdict can be reported side by side:

==========  ============================================================  ==========================
ID          Requirement                                                   Basis
==========  ============================================================  ==========================
FW-CLASS    governing section class ≤ ``checks.max_section_class``
            (the package classifies but never fails a Slender section)  IRC 22 Table 2, IS 800 T2
FW-DEPTH-C  L_e/25 ≤ D_comp  (D_steel + slab + haunch)                   IRC 22 amendment
FW-DEPTH-S  L_e/30 ≤ D_steel                                             IRC 22 amendment
FW-TMIN-*   plate thickness ≥ 8 mm (Cl.504.7.1(a)) or 10 mm (504.7.1(b),  IRC:24 Cl.504.7.1
            per checks.corrosion_protection) — web, flanges, stiffeners
FW-FLAT     stiffener outstand (flat) ≥ 50 mm                            IRC:24 Cl.504.7.4
FW-ANGLE    bracing angles not smaller than 65 × 45 mm                   IRC:24 Cl.504.7.4
FW-STIFF    package stiffener checks (IDs 20, 21) — computed by the      IRC 24 Cl.509.7
            package, excluded from its verdict
FW-BRACE    cross-bracing / end-diaphragm member designs (osdag_core)    IS 800 via Osdag
FW-LRF      lateral restraint force on the bracing system                reported as ASSUMED       
==========  ============================================================  ==========================

Statuses: PASS / WARN / FAIL (same DCR thresholds as the package), plus
ASSUMED, NOT_CONFIGURED, NOT_AVAILABLE and INFO, which never count as FAIL but
are always listed as flags in the results.

Called by: :func:`.results.extract_results` (``evaluate``, ``summarize``) and the optimizer's
``Stage1._rules_from_case`` (``min_thickness``).
Core touchpoints (read only): DCR thresholds from ``osdagbridge_core.core.utils.codes.keyfile``;
``results_data._extract_osdag_summary`` to read the osdag_core cross-bracing and end-diaphragm member-design
results that the package stored in ``output_dict``. Nothing here runs osdag_core itself.
"""
from __future__ import annotations

from typing import Any, Iterable

from .io_utils import as_float

CLASS_ORDER = {"Plastic": 1, "Compact": 2, "Semi-Compact": 3, "Slender": 4}
FLAG_STATUSES = ("ASSUMED", "NOT_CONFIGURED", "NOT_AVAILABLE")

try:  # the package's own thresholds (keyfile) — identical classification everywhere
    from osdagbridge_core.core.utils.codes.keyfile import DCR_FAIL_THRESHOLD, DCR_PASS_THRESHOLD
except Exception:  # pragma: no cover
    DCR_PASS_THRESHOLD, DCR_FAIL_THRESHOLD = 0.90, 1.00


def classify(dcr: float | None) -> str:
    """PASS / WARN / FAIL for a demand-to-capacity ratio, with the package's own thresholds
    (``DCR_PASS_THRESHOLD`` = 0.90, ``DCR_FAIL_THRESHOLD`` = 1.00 by default); ``None`` → ``NOT_AVAILABLE``.

    Note: a DCR of exactly 1.00 is a FAIL here (same as the package).
    """
    if dcr is None:
        return "NOT_AVAILABLE"
    if dcr < DCR_PASS_THRESHOLD:
        return "PASS"
    if dcr < DCR_FAIL_THRESHOLD:
        return "WARN"
    return "FAIL"


def _row(check_id: str, name: str, basis: str, *, girder: str = "", demand=None, capacity=None, unit="",
         dcr=None, status: str | None = None, note: str = "", stage: str = "service") -> dict:
    """One framework-check row (the same columns as the package's girder-check rows).

    ``status`` is derived from ``dcr`` via :func:`classify` unless given explicitly.
    """
    if status is None:
        status = classify(dcr)
    return {"id": check_id, "name": name, "basis": basis, "girder": girder, "demand": demand,
            "capacity": capacity, "unit": unit, "dcr": None if dcr is None else round(float(dcr), 4),
            "status": status, "note": note, "stage": stage}


def min_thickness(cfg: dict, key: str) -> tuple[float, str, str]:
    """IRC:24-2010 Cl.504.7.1 minimum thickness of plates of all members (except parapets/packings).

    (a) 8 mm when both sides are accessible for painting, in close contact with other
        plates, or adequately protected (Annex D) — welded I-girders in the open: web,
        flanges and stiffeners; the top flange's upper face is in contact with the deck.
    (b) one side not accessible/protected: the calculated thickness + 1.5 mm when it is
        below 12.5 mm, and not less than 10 mm in total. The package does not report a
        "calculated" thickness, so only the 10 mm floor is enforced here (flagged in the note).

    A value in ``checks.<key>`` overrides the clause-derived minimum.
    """
    user = as_float((cfg or {}).get(key))
    if user is not None:
        return user, "user value (checks." + key + ")", ""
    if (cfg or {}).get("corrosion_protection") == "one_side_inaccessible":
        return 10.0, "IRC:24 Cl.504.7.1(b)", ("+1.5 mm corrosion allowance on calculated thickness < 12.5 mm "
                                              "is not applied (calculated thickness not available)")
    return 8.0, "IRC:24 Cl.504.7.1(a)", "both sides accessible / protected"


_ANGLE_RX = None


def _angle_legs(designation: Any) -> tuple[float, float] | None:
    """Leg sizes of an angle designation such as 'IS 100 x 100 x 10' or '2-ISA 75X50X8'."""
    import re
    global _ANGLE_RX
    if _ANGLE_RX is None:
        _ANGLE_RX = re.compile(r"(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)")
    m = _ANGLE_RX.search(str(designation or ""))
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    return max(a, b), min(a, b)


def angle_rows(input_dict: dict, out: dict, cfg: dict) -> list[dict]:
    """IRC:24 Cl.504.7.4 — no angle smaller than 65 × 45 mm (bracing members).

    Checks every distinct angle designation that will be built: the designed cross-bracing
    sections in ``output_dict`` (Optimized mode) and the section designations of the
    cross-bracing / end-diaphragm inputs (Custom mode / defaults).
    """
    legs_min = [float(x) for x in ((cfg or {}).get("min_angle_legs_mm") or [65.0, 45.0])][:2]
    long_min, short_min = max(legs_min), min(legs_min)
    designations: set[str] = set()
    for src in (out, input_dict):
        for k, v in src.items():
            if isinstance(k, str) and isinstance(v, str) and ("cross_bracing" in k or "end_diaphragm" in k) \
                    and ("desig" in k or k.endswith(".section")) and _angle_legs(v):
                designations.add(v.strip())
    rows = []
    for des in sorted(designations):
        a, b = _angle_legs(des)
        ok = a >= long_min and b >= short_min
        rows.append(_row("FW-ANGLE", f"angle {des} ≥ {long_min:g} × {short_min:g}", "IRC:24 Cl.504.7.4",
                         demand=f"{long_min:g}x{short_min:g}", capacity=f"{a:g}x{b:g}", unit="mm",
                         status="PASS" if ok else "FAIL", stage="geometry"))
    return rows


def _ratio(a, b) -> str:
    """``a / b`` formatted with one decimal, or ``"n/a"`` (used for the web slenderness note)."""
    a, b = as_float(a), as_float(b)
    return f"{a / b:.1f}" if a and b else "n/a"


def lateral_restraint_force_check(**_: Any) -> dict:
    """Lateral restraint force on the bracing system (reported as ASSUMED).

    Data used by the criteria: the maximum compression force in
    the top flange F_ft during construction (from the construction-stage moment
    and the bare-steel section), the lateral resistance of the bracing system
    F_total and of each restraint F_i (from the designed cross-frame members and
    their connections). Criteria: 0.025·F_ft ≤ F_total and 0.01·F_ft ≤ F_i.
    """
    return _row("FW-LRF", "Lateral restraint force (0.025·F_ft ≤ F_total; 0.01·F_ft ≤ F_i)",
                "lateral restraint criteria", status="ASSUMED", stage="construction",
                note="Assumed satisfied.")


def evaluate(design_results: dict, input_dict: dict, out: dict, cfg: dict) -> list[dict]:
    """Evaluate every framework check; returns one row per check (and girder).

    Args:
        design_results: ``output_dict["design_results"]`` of the finished bridge (per-girder sections and
            checks, span, slab and haunch).
        input_dict: the input dictionary that was analysed (design mode, bracing designations).
        out: the whole ``output_dict`` (cross-bracing member design results, angle designations).
        cfg: the ``checks:`` section of the configuration.

    Order of rows: per girder (section class, depth limits, minimum web/flange thickness, package stiffener
    checks 20/21), then stiffener thickness and outstand, bracing angle sizes, cross-bracing member designs and
    the lateral restraint force row. Edge beams (``EB*``) are skipped.
    """
    cfg = cfg or {}
    rows: list[dict] = []
    per_girder = (design_results or {}).get("per_girder") or {}
    span_m = as_float((design_results or {}).get("span_m"))
    slab_mm = as_float((design_results or {}).get("slab_thickness_mm"))
    haunch_mm = as_float((design_results or {}).get("haunch_depth_mm"), 0.0) or 0.0
    max_class = int(cfg.get("max_section_class") or 3)

    for g_name, g in per_girder.items():
        if str(g_name).startswith("EB"):
            continue
        sec = g.get("section") or {}
        cls = sec.get("section_class")
        cls_no = CLASS_ORDER.get(str(cls))
        if cls_no is None:
            rows.append(_row("FW-CLASS", "Section class", "IS 800 Table 2", girder=g_name,
                             status="NOT_AVAILABLE", note=f"class {cls!r} not reported", stage="geometry"))
        else:
            rows.append(_row("FW-CLASS", f"Section class ≤ {max_class}", "IS 800 Table 2",
                             girder=g_name, demand=cls_no, capacity=max_class, unit="class",
                             status="PASS" if cls_no <= max_class else "FAIL", stage="geometry",
                             note=f"{cls} (web d/t_w = {_ratio(sec.get('dw_mm'), sec.get('tw_mm'))}; package classifies the web "
                                  f"with the IS 800 Table 2 bending limits 84ε/105ε/126ε)"))

        D = as_float(sec.get("D_mm"))
        if cfg.get("depth_limits", True) and span_m and D:
            rc = float(cfg.get("depth_ratio_composite") or 25.0)
            rs = float(cfg.get("depth_ratio_steel") or 30.0)
            # Composite depth as the package reports it; the optimizer's geometric screen
            # (optimizer/geometry.py) uses D + deck thickness, without the haunch.
            d_comp = D + (slab_mm or 0.0) + haunch_mm
            need_c, need_s = span_m * 1000.0 / rc, span_m * 1000.0 / rs
            rows.append(_row("FW-DEPTH-C", f"L/{rc:g} ≤ D_comp", "IRC 22 amendment",
                             girder=g_name, demand=round(need_c, 1), capacity=round(d_comp, 1), unit="mm",
                             dcr=need_c / d_comp, stage="geometry", note=f"D_comp = D + slab + haunch = {D:g} + {slab_mm or 0:g} + {haunch_mm:g}"))
            rows.append(_row("FW-DEPTH-S", f"L/{rs:g} ≤ D_steel", "IRC 22 amendment",
                             girder=g_name, demand=round(need_s, 1), capacity=round(D, 1), unit="mm",
                             dcr=need_s / D, stage="geometry"))

        for label, attrs, key in (("web", ("tw_mm",), "min_web_thickness_mm"),
                                  ("flange", ("tf_top_mm", "tf_bot_mm"), "min_flange_thickness_mm")):
            tmin, basis, note = min_thickness(cfg, key)
            t = min(as_float(sec.get(a), 1e9) for a in attrs)
            rows.append(_row(f"FW-TMIN-{label.upper()}", f"t_{label} ≥ {tmin:g} mm", basis,
                             girder=g_name, demand=tmin, capacity=t, unit="mm",
                             status="PASS" if t >= tmin else "FAIL", stage="geometry", note=note))

        for chk in g.get("checks") or []:
            if chk.get("check_id") in (20, 21):
                rows.append(_row("FW-STIFF", chk.get("name", ""), f"package check {chk.get('check_id')} "
                                 f"{chk.get('clause', '')}", girder=g_name, demand=chk.get("demand"),
                                 capacity=chk.get("capacity"), unit=chk.get("demand_unit", ""),
                                 dcr=chk.get("dcr"), status=chk.get("status"), note=chk.get("note", ""),
                                 stage="service-ULS"))

    dr = design_results or {}
    # In Optimized mode the package may report a required thickness instead of the provided one, so both
    # keys are tried.
    custom = str((input_dict or {}).get("geometry.design_mode", "")).strip().lower() == "custom"
    tmin_st, basis_st, note_st = min_thickness(cfg, "min_stiffener_thickness_mm")
    flat_min = as_float(cfg.get("min_flat_width_mm"), 50.0) or 50.0
    for label, t_keys, h_keys in (
            ("intermediate", ("is_tq_mm",) if custom else ("is_tq_mm", "stiff_int_thick_req"), ("is_H_mm",)),
            ("bearing", ("bs_tq_mm",) if custom else ("bs_tq_mm", "stiff_end_thick_req"), ("bs_H_mm",))):
        t = next((as_float(dr.get(k)) for k in t_keys if as_float(dr.get(k))), None)
        if t:
            rows.append(_row("FW-TMIN-STIFF", f"t_{label} stiffener ≥ {tmin_st:g} mm", basis_st, demand=tmin_st,
                             capacity=t, unit="mm", status="PASS" if t >= tmin_st else "FAIL", stage="geometry",
                             note=note_st))
        else:
            rows.append(_row("FW-TMIN-STIFF", f"t_{label} stiffener ≥ {tmin_st:g} mm", basis_st,
                             status="NOT_AVAILABLE", stage="geometry", note="stiffener thickness not reported"))
        h = next((as_float(dr.get(k)) for k in h_keys if as_float(dr.get(k))), None)
        if h:
            rows.append(_row("FW-FLAT", f"{label} stiffener outstand ≥ {flat_min:g} mm", "IRC:24 Cl.504.7.4",
                             demand=flat_min, capacity=h, unit="mm", status="PASS" if h >= flat_min else "FAIL",
                             stage="geometry"))
    rows += angle_rows(input_dict or {}, out or {}, cfg)

    rows += bracing_rows(out)
    rows.append(lateral_restraint_force_check())
    return rows


def _iter_osdag_leaves(obj: Any, path: tuple = ()) -> Iterable[tuple[tuple, dict]]:
    """Yield ``(path, leaf)`` for every osdag_core member-design result nested in ``obj``.

    A leaf is a dictionary that has ``design_status`` or dotted keys (the osdag_core output format);
    ``path`` is the list of keys leading to it (e.g. girder pair and member).
    """
    if isinstance(obj, dict):
        if "design_status" in obj or any("." in str(k) for k in obj):
            yield path, obj
            return
        for k, v in obj.items():
            yield from _iter_osdag_leaves(v, path + (str(k),))


def bracing_rows(out: dict) -> list[dict]:
    """One row per designed cross-bracing / end-diaphragm member (from osdag_core results)."""
    rows: list[dict] = []
    try:
        from osdagbridge_core.core.bridge_types.plate_girder.results_data import _extract_osdag_summary
    except Exception:  # pragma: no cover - environment
        _extract_osdag_summary = None
    for key, label in (("crossbracing_design_results", "Cross-bracing"),
                       ("end_diaphragm_design_results", "End diaphragm")):
        data = (out or {}).get(key)
        if not data:
            note = "no member design results returned by the pipeline"
            rows.append(_row("FW-BRACE", f"{label} member design", "osdag_core (IS 800)", status="NOT_AVAILABLE",
                             note=note, stage="service-ULS"))
            continue
        leaves = list(_iter_osdag_leaves(data))
        if not leaves:
            rows.append(_row("FW-BRACE", f"{label} member design", "osdag_core (IS 800)", status="INFO",
                             stage="service-ULS",
                             note="results present but not in the Osdag member-design format "
                                  "(e.g. rolled/welded end diaphragm)"))
            continue
        for path, leaf in leaves:
            summ = _extract_osdag_summary(leaf) if _extract_osdag_summary else {}
            ok = summ.get("design_status")
            eff = as_float(summ.get("efficiency"))
            if ok is False:
                status = "FAIL"
            elif ok is True:
                status = classify(eff) if eff is not None else "PASS"
            else:
                status = "NOT_AVAILABLE"
            rows.append(_row("FW-BRACE", f"{label} {' / '.join(path)}", "osdag_core (IS 800)",
                             girder=path[0] if path else "", demand=None, capacity=summ.get("capacity_kN"),
                             unit="kN", dcr=eff, status=status, stage="service-ULS",
                             note=f"section {summ.get('section') or '—'}"))
    return rows


def summarize(rows: list[dict]) -> dict:
    """Aggregate framework rows into the block stored as ``results["verdict"]["framework"]``:
    status (FAIL if any row fails), number of failures and flags, maximum DCR, and readable lists of the
    failing and flagged checks.
    """
    fails = [r for r in rows if r["status"] == "FAIL"]
    flags = [r for r in rows if r["status"] in FLAG_STATUSES]
    dcrs = [r["dcr"] for r in rows if r.get("dcr") is not None]
    return {"status": "FAIL" if fails else "PASS", "n_fail": len(fails), "n_flags": len(flags),
            "max_dcr": max(dcrs) if dcrs else None,
            "failing": [f"{r['id']} {r['girder']} {r['name']}".strip() for r in fails],
            "flags": [f"{r['id']} {r['girder']} {r['name']}: {r['status']}".replace("  ", " ") for r in flags]}
