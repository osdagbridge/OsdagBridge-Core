"""Structured extraction of results from a completed OsdagBridge design run.

Everything here is *read* from objects the existing pipeline produced
(``bridge.output_dict``, ``output_dict["design_results"]`` and its per-girder
check tables, the deck design results, the deflection cache, the cross-bracing
designs). No design value is recomputed. Additions made by this CLI are:

* a construction/service *stage* tag on every girder check (from its ID/name);
* completeness: which required checks were not produced for a girder;
* the framework checks of :mod:`.framework_checks` and an *extended* verdict;
* the material take-off of :mod:`.quantities`.

Called by: :func:`.api.run_all` (step 4), ``session._isolated_worker`` and the optimizer's
``analysis._worker`` (``extract_results``); ``cmd_results`` in :mod:`.app` (``flat_tables``,
``summary_text``, ``overall_exit_status``).
Calls: :func:`.framework_checks.evaluate` / ``summarize``, :func:`.quantities.take_off`, :mod:`.io_utils`
helpers.
Core touchpoints (read only): ``bridge.output_dict`` and key names from ``utils.common``.

Verdict logic in :func:`extract_results`::

    package verdict  = girder verdict PASS and deck verdict PASS  (as the GUI shows)
    extended verdict = FAIL        if package FAIL or a framework check FAILs
                       INCOMPLETE  if a required check is missing for some girder
                       PASS        otherwise
"""
from __future__ import annotations

import re
from typing import Any

from . import framework_checks, quantities
from .io_utils import as_float, to_jsonable

# Leading "[YYYY-MM-DD HH:MM:SS]" stamp some core log messages carry; dropped so results are repeatable.
_TIMESTAMP = re.compile(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\]\s*")

RESULTS_SCHEMA_VERSION = 1

# Check-ID -> (stage, category label). LTB (ID 5) is split by name below.
_CHECK_STAGE = {
    1: ("service-ULS", "Flexure"), 2: ("service-ULS", "Shear"), 3: ("service-ULS", "Interaction"),
    4: ("service-ULS", "Interaction"), 5: ("construction", "Lateral torsional buckling"),
    6: ("service-ULS", "Longitudinal shear (studs)"), 7: ("service-ULS", "Longitudinal shear (studs)"),
    8: ("service-fatigue", "Fatigue"), 9: ("service-fatigue", "Fatigue"),
    11: ("service-SLS", "Stress limitation"), 13: ("service-SLS", "Deflection"),
    14: ("service-SLS", "Deflection"), 18: ("service-SLS", "Deflection"),
    20: ("service-ULS", "Intermediate stiffener"), 21: ("service-ULS", "Bearing stiffener"),
}
DEFAULT_REQUIRED_CHECK_IDS = (1, 2, 3, 5, 7, 8, 11, 13, 14)


def check_stage(check: dict) -> str:
    """Design stage of a package girder check, from its check ID (see ``_CHECK_STAGE``). LTB (ID 5) is split by
    its name into construction stage 1 (girder self-weight) and stage 2 (wet concrete).
    """
    cid = check.get("check_id")
    stage = _CHECK_STAGE.get(cid, ("unclassified", ""))[0]
    name = str(check.get("name", ""))
    if cid == 5:
        if "SW" in name or "Self" in name:
            return "construction-1 (girder self-weight, bare steel)"
        return "construction-2 (wet concrete, bare steel)"
    return stage


def extract_results(run, *, checks_cfg: dict | None = None, built=None, config_meta: dict | None = None) -> dict:
    """Assemble the machine-readable results of a completed :class:`.session.DesignRun`.

    Args:
        run: the finished run (holds the live bridge, stage timings and log records).
        checks_cfg: the ``checks:`` section of the configuration (required check IDs, limits).
        built: the :class:`.input_builder.BuiltInput` (its warnings and assumptions are copied).
        config_meta: configuration metadata written by :func:`.api.config_meta`.

    Returns:
        A JSON-safe dictionary (``results.json``) with run info, layout, materials, sections, demands, every
        girder check (with stage and category), governing checks, deck results, deflections, framework
        checks, the three-level verdict, quantities, assumptions and warnings.
    """
    from osdagbridge_core.core.utils.common import (
        KEY_DD_VERDICT, KEY_SD_VERDICT, KEY_TS_DECK_OVERHANG, KEY_TS_DECK_THICKNESS, KEY_TS_GIRDER_SPACING,
        KEY_TS_NO_OF_GIRDERS, KEY_TS_OVERALL_WIDTH, KEY_UTIL_DEFLECTION_CRACK, KEY_UTIL_FATIGUE, KEY_UTIL_FLEXURE,
        KEY_UTIL_INTERACTION, KEY_UTIL_LONG_TRANS_SHEAR, KEY_UTIL_LTB, KEY_UTIL_SHEAR, KEY_UTIL_STRESS_LIMITATION,
    )

    checks_cfg = checks_cfg or {}
    bridge = run.bridge
    out = dict(bridge.output_dict) if bridge is not None else {}
    inp = bridge.input_dict if bridge is not None else {}
    dr = out.get("design_results") or {}
    per_girder = dr.get("per_girder") or {}
    required = tuple(checks_cfg.get("required_check_ids") or DEFAULT_REQUIRED_CHECK_IDS)

    # ---- girder checks (all girders, every row the package produced) -------------
    girder_checks: list[dict] = []
    completeness: dict[str, Any] = {"required_check_ids": list(required), "missing": {}}
    for g_name, g in per_girder.items():
        ids = set()
        for chk in g.get("checks") or []:
            ids.add(chk.get("check_id"))
            row = {"girder": g_name, **{k: chk.get(k) for k in ("check_id", "name", "clause", "demand",
                                                               "demand_unit", "capacity", "capacity_unit",
                                                               "dcr", "status", "note")}}
            row["stage"] = check_stage(chk)
            row["category"] = _CHECK_STAGE.get(chk.get("check_id"), ("", ""))[1]
            row["in_package_verdict"] = chk.get("check_id") not in (20, 21)
            girder_checks.append(row)
        missing = [cid for cid in required if cid not in ids]
        if missing:
            completeness["missing"][g_name] = missing
    completeness["complete"] = not completeness["missing"]

    sections = {}
    for g_name, g in per_girder.items():
        s = dict(g.get("section") or {})
        s["max_dcr"] = g.get("max_dcr")
        s["overall_status"] = g.get("overall_status")
        s["governing_combination"] = (g.get("demand") or {}).get("governing_combination")
        sections[g_name] = s
    demands = {k: v.get("demand") for k, v in per_girder.items()}

    # ---- deck --------------------------------------------------------------------------------
    deck = out.get("deck_design_results") or {}
    deck_checks = [{"check": k, "ur": as_float(v)} for k, v in deck.items()
                   if isinstance(k, str) and k.startswith("ur_")]

    # ---- verdicts ------------------------------------------------------------------------------
    sd_verdict = to_jsonable(out.get(KEY_SD_VERDICT) or {})
    dd_verdict = to_jsonable(out.get(KEY_DD_VERDICT) or {})
    package_status = "PASS" if (sd_verdict.get("status") == "PASS" and dd_verdict.get("status") == "PASS") else "FAIL"
    fw_rows = framework_checks.evaluate(dr, inp, out, checks_cfg)
    fw_summary = framework_checks.summarize(fw_rows)
    if package_status == "FAIL" or fw_summary["status"] == "FAIL":
        extended = "FAIL"
    elif not completeness["complete"]:
        extended = "INCOMPLETE"
    else:
        extended = "PASS"
    stage_summary = _stage_summary(girder_checks, fw_rows)

    governing = sorted((r for r in girder_checks if r.get("dcr") is not None),
                       key=lambda r: r["dcr"], reverse=True)[:10]

    util = {name: as_float(out.get(key)) for name, key in (
        ("flexure", KEY_UTIL_FLEXURE), ("shear", KEY_UTIL_SHEAR), ("interaction", KEY_UTIL_INTERACTION),
        ("ltb", KEY_UTIL_LTB), ("long_trans_shear", KEY_UTIL_LONG_TRANS_SHEAR), ("fatigue", KEY_UTIL_FATIGUE),
        ("stress_limitation", KEY_UTIL_STRESS_LIMITATION), ("deflection_crack", KEY_UTIL_DEFLECTION_CRACK))}

    layout = {
        "span_m": dr.get("span_m"), "overall_width_m": inp.get(KEY_TS_OVERALL_WIDTH),
        "carriageway_width_m": dr.get("carriageway_width_m"), "n_girders": inp.get(KEY_TS_NO_OF_GIRDERS),
        "girder_spacing_m": inp.get(KEY_TS_GIRDER_SPACING), "deck_overhang_m": inp.get(KEY_TS_DECK_OVERHANG),
        "deck_thickness_mm": inp.get(KEY_TS_DECK_THICKNESS),
        "cross_bracing_spacing_m": dr.get("cross_bracing_spacing_m"), "support_type": dr.get("support_type"),
    }
    material = {k: dr.get(k) for k in ("steel_grade", "fy_MPa", "fu_MPa", "concrete_grade", "fck_MPa", "fctm_MPa",
                                      "Ecm_MPa", "rebar_grade", "fy_rebar_MPa", "gamma_m0", "gamma_m1", "gamma_v")}

    takeoff = quantities.take_off(dr, inp, out, deck)

    result = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "run": {"status": run.status, "runtime_s": round(run.runtime_s, 3), "started_at": run.started_at,
                "stages": run.stage_table(), "log_path": run.log_path, "error": run.error,
                "logger_reported_safe": run.is_safe_reported},
        "config": config_meta or {},
        "layout": layout,
        "material": material,
        "sections": sections,
        "demands": demands,
        "girder_checks": girder_checks,
        "governing_checks": governing,
        "category_utilization_percent": util,
        "controlling_girder": _controlling(per_girder),
        "deck": {"results": {k: v for k, v in deck.items() if k not in ("deck_design_check",)},
                 "checks": deck_checks, "verdict": dd_verdict},
        "deflections": to_jsonable(getattr(bridge, "_deflections_cache", None) or {}),
        "framework_checks": fw_rows,
        "verdict": {
            "package": {"status": package_status, "girder": sd_verdict, "deck": dd_verdict,
                        "note": "OsdagBridge verdict as shown in the GUI (girder check IDs 1-18 + deck)"},
            "framework": fw_summary,
            "completeness": completeness,
            "extended_status": extended,
            "stages": stage_summary,
        },
        "quantities": takeoff,
        "assumptions": list(getattr(built, "assumptions", []) or []),
        "warnings": list(getattr(built, "warnings", []) or []) + [_TIMESTAMP.sub("", r["message"])
                                                                  for r in run.log_records
                                                                  if r.get("level") == "warning"],
        "analysis_summary": to_jsonable({"load_cases": getattr(bridge, "_lc_summary", None),
                                         "reactions": getattr(bridge, "_reaction_summary", None)}),
    }
    return to_jsonable(result)


def _controlling(per_girder: dict) -> dict:
    """Girder with the largest max DCR: ``{"girder", "max_dcr", "status"}`` (empty if none)."""
    if not per_girder:
        return {}
    name = max(per_girder, key=lambda g: per_girder[g].get("max_dcr") or 0.0)
    g = per_girder[name]
    return {"girder": name, "max_dcr": g.get("max_dcr"), "status": g.get("overall_status")}


def _stage_summary(girder_checks: list[dict], fw_rows: list[dict]) -> dict:
    """Worst DCR and status per design stage (construction stages reported separately)."""
    out: dict[str, dict] = {}
    for r in girder_checks + [dict(fr, stage=fr.get("stage", "service")) for fr in fw_rows]:
        st = r.get("stage") or "unclassified"
        rec = out.setdefault(st, {"n_checks": 0, "max_dcr": None, "status": "PASS", "failing": [], "flagged": []})
        rec["n_checks"] += 1
        if r.get("status") in framework_checks.FLAG_STATUSES:
            rec["flagged"].append(f"{r.get('girder', '')} {r.get('name', '')}: {r.get('status')}".strip())
        dcr = r.get("dcr")
        if dcr is not None:
            rec["max_dcr"] = dcr if rec["max_dcr"] is None else max(rec["max_dcr"], dcr)
        if r.get("status") == "FAIL":
            rec["status"] = "FAIL"
            rec["failing"].append(f"{r.get('girder', '')} {r.get('name', '')}".strip())
    return out


def overall_exit_status(results: dict) -> str:
    """'PASS' | 'FAIL' | 'INCOMPLETE' | 'ERROR' for the process exit code."""
    if results.get("run", {}).get("status") != "COMPLETED":
        return "ERROR"
    return results.get("verdict", {}).get("extended_status", "FAIL")


def flat_tables(results: dict) -> dict[str, list[dict]]:
    """CSV-ready tables derived from a results dictionary."""
    sections = [{"girder": g, **{k: v for k, v in s.items()}} for g, s in (results.get("sections") or {}).items()]
    deck = [{"check": c["check"], "ur": c["ur"]} for c in (results.get("deck") or {}).get("checks", [])]
    return {
        "girder_checks": results.get("girder_checks") or [],
        "framework_checks": results.get("framework_checks") or [],
        "sections": sections,
        "deck_checks": deck,
        "quantities": (results.get("quantities") or {}).get("lines") or [],
        "stages": [{"stage": k, **v} for k, v in (results.get("verdict", {}).get("stages") or {}).items()],
    }


def summary_text(results: dict) -> str:
    """Compact terminal summary."""
    v = results.get("verdict", {})
    lay = results.get("layout", {})
    lines = [
        "=" * 72,
        f" OsdagBridge plate-girder design — {results.get('config', {}).get('project_name', '')}",
        "=" * 72,
        f" span {lay.get('span_m')} m | {lay.get('n_girders')} girders @ {lay.get('girder_spacing_m')} m | "
        f"overhang {lay.get('deck_overhang_m')} m | deck {lay.get('deck_thickness_mm')} mm",
    ]
    for g, s in (results.get("sections") or {}).items():
        lines.append(f" {g}: {s.get('designation')} mm  class {s.get('section_class')}  "
                     f"max DCR {s.get('max_dcr')}  {s.get('overall_status')}")
    lines.append("-" * 72)
    lines.append(f" {'check':<44}{'girder':<8}{'DCR':>8}  status")
    for r in results.get("governing_checks", [])[:8]:
        lines.append(f" {str(r.get('name'))[:43]:<44}{str(r.get('girder'))[:7]:<8}{r.get('dcr', 0):>8.3f}  {r.get('status')}")
    lines.append("-" * 72)
    for st, rec in (v.get("stages") or {}).items():
        mx = rec.get("max_dcr")
        flag = f"  ({len(rec.get('flagged') or [])} flagged)" if rec.get("flagged") else ""
        lines.append(f" stage {st:<44} max DCR {mx if mx is None else round(mx, 3)!s:<7} {rec['status']}{flag}")
    lines.append("-" * 72)
    pk = v.get("package", {})
    fw = v.get("framework", {})
    lines.append(f" OsdagBridge verdict (GUI-equivalent): {pk.get('status')}")
    lines.append(f" Framework checks: {fw.get('status')}  ({fw.get('n_fail', 0)} fail, {fw.get('n_flags', 0)} flagged)")
    if not v.get("completeness", {}).get("complete", True):
        lines.append(f" Missing required checks: {v['completeness']['missing']}")
    lines.append(f" EXTENDED VERDICT: {v.get('extended_status')}")
    tot = (results.get("quantities") or {}).get("totals") or {}
    lines.append(f" steel {tot.get('structural_steel_t')} t | rebar {tot.get('reinforcement_t')} t | "
                 f"concrete {tot.get('concrete_m3')} m³")
    for f in fw.get("flags", [])[:6]:
        lines.append(f"   flag: {f}")
    lines.append("=" * 72)
    return "\n".join(lines)
