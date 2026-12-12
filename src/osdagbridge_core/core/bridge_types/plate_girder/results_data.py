"""
results_data.py
---------------
Builds the caches and summaries the designer, report and plots read from the
analysis results dataset: load-case classification, load effects, deflections,
stiffener connection forces and the forces summary.
"""

from __future__ import annotations
import json
from pathlib import Path

import openseespy.opensees as ops

from .initial_sizing import composite_section_properties
from osdagbridge_core.core.utils.codes.irc22_2015 import IRC22_2014
from osdagbridge_core.core.utils.common import (
    KEY_COMP_I,
    KEY_SD_DEFL_LIVE_RAW,
    KEY_SD_DEFL_TOTAL_RAW,
    KEY_SD_DEFL_DL_RAW,
)


_TOOLS_DIR = Path(__file__).resolve().parents[5] / "tools"

# ---------------- LOADCASE CLASSIFICATION ---------------- #

def classify_loadcases(loadcases) -> dict:
    """
    Group load-case names into the buckets the design layer scopes its checks by.

    Purely name-based: the only input is the list of load-case names, which is
    exactly ``result_data["loadcases"]``. Nothing here touches the xarray
    dataset, so the designer can classify from ``result_data`` alone, with no
    analysis-results handler in sight.

    Items are returned *as passed in*, never coerced to ``str``, so callers
    handing in numpy string scalars from ``ds.coords["Loadcase"]`` get those
    same objects back and can feed them straight to ``.sel()``.

    Returns a dict of ``{group_name: [load cases]}`` — see the literal at the
    end for the full key set. Every key is always present (empty list when the
    model carries no case of that kind).
    """
    all_lc = list(loadcases)

    vehicle_static    = []
    dead_loads        = []
    sw_cases          = []
    uls_basic         = []
    uls_accidental    = []
    uls_seismic       = []
    sls_frequent      = []
    sls_rare          = []
    sls_quasi         = []
    envelope_uls      = []
    envelope_sls      = []
    dl_ll_cases       = []
    dl_only_cases     = []
    fatigue_cases     = []
    sv_cases          = []

    for lc in all_lc:
        name       = str(lc)
        name_lower = name.lower()

        # Fatigue vehicle (IRC:6 Cl.204.6) — the static "Fatigue" case and every
        # increment of "Moving Fatigue at global position [...]". Matched early:
        # these names hit none of the rules below and would otherwise fall through
        # to the dead-load bucket at the end of the loop.
        if name_lower.startswith("fatigue") or name_lower.startswith("moving fatigue"):
            fatigue_cases.append(lc)
            continue

        # Special Vehicle (IRC:6 Cl.204.5) — "SV +300", "SV -300", and on median
        # decks "SV-L +300 | R: 2xClassA", ... Matched early: plain SV names hit
        # none of the rules below and would fall through to the dead-load
        # bucket, and the median names contain "classa"/"70r" and would be
        # mistaken for Table 6A live-load cases.
        if name_lower.startswith(("sv ", "sv-")):
            sv_cases.append(lc)
            continue

        # Envelope pseudo-LCs injected by create_envelope_load_case()
        if name == "Envelope ULS":
            envelope_uls.append(lc)
            continue
        if name == "Envelope SLS":
            envelope_sls.append(lc)
            continue

        # ULS combinations (BASIC_*, ACCIDENTAL_*, SEISMIC_*)
        if name.startswith("BASIC_"):
            uls_basic.append(lc)
            continue
        if name.startswith("ACCIDENTAL_"):
            uls_accidental.append(lc)
            continue
        if name.startswith("SEISMIC_"):
            uls_seismic.append(lc)
            continue

        # SLS combinations (SLS_FREQUENT_*, SLS_RARE_*, SLS_QP_*)
        if name.startswith("SLS_FREQUENT_"):
            sls_frequent.append(lc)
            continue
        if name.startswith("SLS_RARE_"):
            sls_rare.append(lc)
            continue
        if name.startswith("SLS_QP_") or name.startswith("SLS_OP_"):
            sls_quasi.append(lc)
            continue

        # Total-service combination from create_dl_ll_combination(), e.g. "1.0 DL + 1.0 LL".
        # Must be checked before the live-load rule below — it also ends in "LL" and
        # would otherwise be swallowed into vehicle_static (live-load-only) by mistake.
        if " DL + " in name and name_lower.endswith("ll"):
            dl_ll_cases.append(lc)
            continue

        # Live load: Class A, 70R, and LL envelope cases
        if name_lower.startswith("case") or "classa" in name_lower or "70r" in name_lower or name_lower.endswith("ll"):
            vehicle_static.append(lc)
            continue

        # Self-weight individual case
        if name == "SW":
            sw_cases.append(lc)
            dead_loads.append(lc)
            continue

        # Dead-load-only combination from create_dead_load_combination() — "X.X DL".
        # The "+" guard rejects a combination that merely ends in a DL term
        # ("… + 1.0 DL"), which the name test alone would accept. Also kept in
        # dead_loads, as SW is, so consumers of "dead" are unaffected.
        if name.strip().upper().endswith(" DL") and "+" not in name:
            dl_only_cases.append(lc)
            dead_loads.append(lc)
            continue

        # Dead loads (DL, DD, DW, SIDL, etc.)
        dead_loads.append(lc)

    return {
        "all":                  all_lc,
        "dead":                 dead_loads,
        "vehicle_static":       vehicle_static,
        "vehicle_moving":       [],          # moving load cases removed from analyser
        "sw":                   sw_cases,
        "uls_basic":            uls_basic,
        "uls_accidental":       uls_accidental,
        "uls_seismic":          uls_seismic,
        "sls_frequent":         sls_frequent,
        "sls_rare":             sls_rare,
        "sls_quasi_permanent":  sls_quasi,
        "envelope_uls":         envelope_uls,
        "envelope_sls":         envelope_sls,
        "dl_ll":                dl_ll_cases,
        "dl_only":              dl_only_cases,
        "fatigue":              fatigue_cases,
        "sv":                   sv_cases,
    }


def _build_nodes_members() -> tuple[dict, dict]:
    """Read node coords and element connectivity from the live openseespy model."""
    nodes = {
        int(n): list(map(float, ops.nodeCoord(n)))
        for n in ops.getNodeTags()
    }
    members = {
        int(e): list(map(int, ops.eleNodes(e)))
        for e in ops.getEleTags()
    }
    return nodes, members


def _extract_osdag_summary(result: dict) -> dict:
    if not result:
        return {}
    def _first(*keys, as_float: bool = False):
        for k in keys:
            v = result.get(k)
            if v is not None and v != "":
                if as_float:
                    try:
                        return float(v)
                    except (TypeError, ValueError):
                        continue
                return v
        return None

    # A failed Osdag design returns every value as "" (no section satisfied the
    # demand), so "no values" alone cannot tell failure apart from "not run" —
    # run_calculation records the module's own design_status for that.
    status = result.get("design_status")

    return {
        "section":     _first("section_size.designation", "Optimum.Designation", "Section", "Designation"),
        "capacity_kN": _first("Member.tension_capacity", "Member.compression_capacity", "Member.capacity", "Design.Strength", "Capacity", as_float=True),
        "efficiency":  _first("Member.efficiency", "Optimum.UR", "Efficiency", "UR", as_float=True),
        "slenderness": _first("Member.Slenderness", "Member.slenderness", "Slenderness", as_float=True),
        "connection":  "Welded" if "Weld.Type" in result else "Bolted",
        "design_status": bool(status) if status is not None else None,
    }


def enrich_crossbracing_dump(pair_designs: dict) -> None:
    """
    Update tools/crossbracing_results.json with Osdag design results.

    Parameters
    ----------
    pair_designs : dict
        {
            "G1-G2": {
                "diagonal": {"tension": result_or_None, "compression": result_or_None},
                "chord":    {"tension": result_or_None, "compression": result_or_None},
            }, ...
        }
    """
    out_path = _TOOLS_DIR / "crossbracing_results.json"
    if not out_path.exists():
        return

    with open(out_path) as f:
        data = json.load(f)

    for entry in data.values():
        pair    = entry.get("girder_pair")
        designs = pair_designs.get(pair, {})

        diag_designs  = designs.get("diagonal", {})
        # Top/bottom chords are split into their own entries only when their
        # sections differ; otherwise both share the single "chord" run.
        chord_designs = designs.get("chord") or designs.get("top_chord") or \
                        designs.get("bottom_chord") or {}

        if entry.get("critical_tension"):
            entry["critical_tension"]["osdag_diagonal"] = _extract_osdag_summary(
                diag_designs.get("tension") or {}
            )
            entry["critical_tension"]["osdag_chord"] = _extract_osdag_summary(
                chord_designs.get("tension") or {}
            )

        if entry.get("critical_compression"):
            entry["critical_compression"]["osdag_diagonal"] = _extract_osdag_summary(
                diag_designs.get("compression") or {}
            )
            entry["critical_compression"]["osdag_chord"] = _extract_osdag_summary(
                chord_designs.get("compression") or {}
            )

    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)

    print("=" * 60)
    print(f"[crossbracing] enriched with Osdag designs → {out_path.resolve()}")
    print("=" * 60)


def build_load_effects_cache(result_handler) -> dict:
    """
    Pre-compute per-girder, per-load-case max/min Mz and Vy for all non-vehicle
    load cases.  Called once at the end of design() and stored on the bridge as
    ``_load_effects_cache``.

    Structure returned::

        {
            "G1": {
                "SW":      {"Mz_max": 123.4, "Mz_min": -45.6, "Vy_max": 78.9, "Vy_min": -12.3},
                "BASIC_1": {"Mz_max": ..., ...},
                ...
            },
            "G2": { ... },
        }

    Values are in kNm (Mz) and kN (Vy).
    Vehicle static / moving load cases are excluded so the table only shows
    dead loads and combination load cases.  Any load case whose name contains
    "moving" is also excluded.
    """
    ds = result_handler.ds
    if ds is None:
        return {}

    g_map, _ = result_handler.build_girders(verbose=False)
    classified = result_handler.classify_loadcases()

    exclude = set(
        classified.get("vehicle_static", []) +
        classified.get("vehicle_moving", [])
    )
    lcs = [
        lc for lc in classified.get("all", [])
        if lc not in exclude and "moving" not in str(lc).lower()
    ]

    cache: dict = {}
    gi = 1
    known_elements = set(ds["Element"].values.tolist())
    for girder, gdata in g_map.items():
        if girder.startswith("EB"):
            continue
        girder_label = f"G{gi}"
        gi += 1
        elements = [eid for eid in gdata["elements"] if eid in known_elements]
        cache[girder_label] = {}
        for lc in lcs:
            forces = ds["forces"].sel(Loadcase=lc, Element=elements)
            mz_vals = (forces.sel(Component=["Mz_i", "Mz_j"]).transpose("Component", "Element").values.ravel() / 1000.0).tolist()
            vy_vals = (forces.sel(Component=["Vy_i", "Vy_j"]).transpose("Component", "Element").values.ravel() / 1000.0).tolist()
            if mz_vals or vy_vals:
                cache[girder_label][str(lc)] = {
                    "Mz_max": round(max(mz_vals), 3) if mz_vals else None,
                    "Mz_min": round(min(mz_vals), 3) if mz_vals else None,
                    "Vy_max": round(max(vy_vals), 3) if vy_vals else None,
                    "Vy_min": round(min(vy_vals), 3) if vy_vals else None,
                }
    return cache


def _peak_location(ds, lc, element_map, component, nodes_coords):
    """x (m) of the node with the largest |component| along one girder's elements, or None."""
    known = set(ds["Element"].values.tolist())
    element_map = [entry for entry in element_map if entry[0] in known]
    if not element_map:
        return None
    values = ds["forces"].sel(Loadcase=lc, Element=[entry[0] for entry in element_map],
                              Component=[f"{component}_i", f"{component}_j"]).transpose("Element", "Component").values / 1000.0
    best_abs, location = 0.0, None
    for (_, n1, n2), (val_i, val_j) in zip(element_map, values):
        for val, node in ((val_i, n1), (val_j, n2)):
            if abs(val) > best_abs:
                best_abs = abs(val)
                if node in nodes_coords:   # as the original loop: a node without coordinates keeps the last location
                    location = round(nodes_coords[node][0], 3)
    return location


def composite_stiffness_props(config) -> tuple[dict, float]:
    """Short-term composite section properties + the composite/steel stiffness ratio.

    The grillage is modelled on the BARE STEEL section, so every displacement it
    reports is a steel-basis value. Dividing by ``I_comp / I_steel`` refers it to
    the stiffer composite section that actually carries the load — an extraction
    correction that applies to *every* deflection, which is why it lives here in
    the results layer and not in the designer.

    Single source of truth: ``build_deflections_cache`` uses it for the cached
    deflections, and the designer uses it for the per-load-case deflections it
    reads straight off the dataset — so the two can never disagree.

    Returns ``(props, stiffness_ratio)``. The ratio is floored at 1.0: the
    composite section is never softer than the bare steel it is built on.
    """
    sec, mat, slab, geo = config.section, config.material, config.slab, config.geometry
    beff_mm = min(geo.span * 1000.0 / 4.0, geo.beam_spacing * 1000.0)
    mod = IRC22_2014.cl_604_3_modular_ratio(Ecm=mat.Ecm, Kc=0.5)
    props = composite_section_properties(
        beff_mm=beff_mm, ds_mm=slab.thickness, h_haunch_mm=slab.haunch_depth,
        A_steel_mm2=sec.A_steel, Iz_steel_mm4=sec.Iz_steel,
        y_cg_from_bot_mm=sec.y_cg_from_bot, D_steel_mm=sec.D, n=mod["m_short_term"],
    )
    return props, max(props[KEY_COMP_I] / sec.Iz_steel, 1.0)


def build_deflections_cache(config, result_data) -> dict:
    """
    Pre-compute maximum vertical (y) deflection per girder for:
      - live load only  (worst of every vehicle arrangement)
      - dead load only  (load case "1.0 DL"    = SW+DC+DD+SIDL, not DW)
      - total load      (load case "1.0 DL + 1.0 LL")
      - per_lc          (that girder's sag in each individual load case)

    All are divided by the composite/steel stiffness ratio (see
    ``composite_stiffness_props``) so the values leaving here are already on the
    composite section — the raw grillage numbers are steel-basis and must never
    be reported as-is. This is the only place that correction is applied, so
    per-case and summary values cannot drift apart. Camber is NOT applied here:
    it is a design decision, and the designer layer subtracts it via
    ``apply_camber_to_deflections_cache``.
    Returns::

        {
            "G1": {KEY_SD_DEFL_LIVE_RAW: 12.3, KEY_SD_DEFL_TOTAL_RAW: 25.6,
                   KEY_SD_DEFL_DL_RAW: 13.3,
                   "per_lc": {"case1": 8.0, "case2": 12.3, ...}},
            "G2": {...},
        }

    Values are in mm (converted from metres, which is OpenSees' native unit).

    Girders come from ``result_data["girders"]`` (post-processing) — the same skew-safe,
    transverse-projection source ``_extract_demands_from_result_data`` uses.
    """
    disps = result_data.get("displacements")
    if not disps:
        return {}

    all_lcs = [str(lc) for lc in result_data.get("loadcases", [])]
    lc_groups = classify_loadcases(all_lcs)

    # All individual vehicle positions — NOT the single "1.0 LL" case, which is the position
    # with the largest moment, not the largest sag. Deflection needs the worst sag per girder,
    # so take the max over every position; "1.0 LL" alone can under-report it.
    live_lcs = list(lc_groups["vehicle_static"])

    # DL + LL combination created by create_dl_ll_combination(dl_factor=1.0, ll_factor=1.0)
    dl_ll_case = next(iter(lc_groups["dl_ll"]), None)
    # DL-only case created by create_dead_load_combination() — "X.X DL" (no "+").
    dl_case = next(iter(lc_groups["dl_only"]), None)

    # Skew-safe girders from post-processing result_data (NOT result_handler.build_girders(),
    # whose x-equality support detection collapses under skew). Keyed G1..Gn, main girders only.
    girders  = result_data.get("girders")
    # Node tags the displacement tables actually carry. Every load case covers the
    # same nodes, so the first is representative. Tables are keyed by string while
    # the girders' node lists hold ints, hence the cast.
    node_set = {int(n) for n in next(iter(disps.values()), {})}

    # Steel-basis → composite-basis correction, applied to every case below.
    _, stiffness_ratio = composite_stiffness_props(config)

    def _max_defl_mm(lc_name: str | None, nodes: list) -> float | None:
        if lc_name is None or not nodes:
            return None
        try:
            table = disps[str(lc_name)]
            vals = []
            for node in nodes:
                if node not in node_set:
                    continue
                v = float(table[str(node)]["y"]) * 1000.0
                vals.append(v)
            return round(max(abs(v) for v in vals) / stiffness_ratio, 3) if vals else None
        except Exception:
            return None

    def _per_lc_defl(nodes: list) -> dict:
        # Worst sag for one girder in EVERY load case: {lc: mm} — max|y| over the girder's
        # nodes, case by case. Same composite-basis correction as _max_defl_mm, so per-case
        # and summary values agree. Scaling by 1000/stiffness_ratio is positive, so taking
        # the max before it rather than after gives the same answer.
        valid = [n for n in nodes if n in node_set]
        if not valid:
            return {}
        out: dict = {}
        for lc in all_lcs:
            table = disps[lc]
            worst = max(abs(float(table[str(n)]["y"])) for n in valid)
            out[lc] = round(worst * 1000.0 / stiffness_ratio, 3)
        return out

    def _max_defl_over_lcs(lc_names: list, nodes: list) -> float | None:
        # Worst sag for one girder across the given load cases — the max of each case's own max.
        # Only ever called with live_lcs (the vehicle arrangements); DL, DL+LL and the ULS/SLS
        # combinations are separate groups and are never passed in here.
        vals = [v for v in (_max_defl_mm(lc, nodes) for lc in lc_names) if v is not None]
        return max(vals) if vals else None

    cache: dict = {}
    for girder_label, g in girders.items():
        nodes = g.get("nodes", [])
        cache[girder_label] = {
            # Keyed by the KEY_SD_DEFL_*_RAW constants: these are the pre-camber,
            # composite-basis values, which is exactly what those keys name. The
            # designer subtracts camber and adds its own post-camber fields.
            KEY_SD_DEFL_LIVE_RAW:  _max_defl_over_lcs(live_lcs, nodes),
            KEY_SD_DEFL_TOTAL_RAW: _max_defl_mm(dl_ll_case, nodes),
            KEY_SD_DEFL_DL_RAW:    _max_defl_mm(dl_case,    nodes),
            "per_lc":              _per_lc_defl(nodes),
        }

    return cache


def build_stiffener_connection_forces(result_data: dict) -> tuple:
    """Forces the transverse grillage members put into each girder node, for the
    IRC 24 Cl.509.7.2.5 combined stiffener check.

    Every grillage member that joins nodes of two different girders is treated as a
    cross-bracing (interior node) or end diaphragm (girder end node) connection, and the
    stiffener at that node as its connection stiffener. Members to edge beams (deck
    overhang) are not between girders and are skipped. Forces are global (Y vertical,
    Z transverse); for a transverse member Vy is the vertical shear, Mx the bending in
    the cross-section plane and Vz the horizontal (axial) force.

    Per girder node and load case the member end forces framing into the node are
    summed (net load on the stiffener): Fx = |ΣVy|, Mx = ΣMx, Vz = ΣVz. V is the largest
    |Vy| of the girder elements meeting at the node (girder shear at the stiffener).

    Returns (per_girder, uls_lcs):
        per_girder = {g_name: {"int": {lc: [point, ...]}, "brg": {lc: [point, ...]}}}
        uls_lcs    = ULS combination load-case names (the envelope run's scope)
    """
    def _num(v):
        return 0.0 if v is None or v != v else float(v)

    girders = result_data.get("girders") or {}
    members = {str(k): (str(v[0]), str(v[1]))
               for k, v in (result_data.get("members") or {}).items()}

    node_girder: dict[str, str] = {}
    girder_ends_at_node: dict[str, list] = {}     # node → [(element, "i"/"j"), ...]
    end_nodes: set = set()
    for g_name, g in girders.items():
        degree: dict[str, int] = {}
        for m in g.get("members", []):
            m = str(m)
            if m not in members:
                continue
            for n, end in zip(members[m], ("i", "j")):
                node_girder[n] = g_name
                girder_ends_at_node.setdefault(n, []).append((m, end))
                degree[n] = degree.get(n, 0) + 1
        # A girder end node belongs to only one girder element
        end_nodes.update(n for n, k in degree.items() if k == 1)

    conn_ends_at_node: dict[str, list] = {}
    for m, (n1, n2) in members.items():
        g1, g2 = node_girder.get(n1), node_girder.get(n2)
        if g1 is None or g2 is None or g1 == g2:
            continue
        conn_ends_at_node.setdefault(n1, []).append((m, "i"))
        conn_ends_at_node.setdefault(n2, []).append((m, "j"))

    lc_groups = classify_loadcases(result_data.get("loadcases", []))
    uls_lcs = tuple(str(lc) for key in ("uls_basic", "uls_seismic", "uls_accidental")
                    for lc in lc_groups.get(key, []))

    forces = result_data.get("forces") or {}
    out = {g: {"int": {}, "brg": {}} for g in girders}
    for lc in result_data.get("loadcases", []):
        lc_str = str(lc)
        if lc_str.startswith("Envelope"):          # pseudo cases, copies of a combination
            continue
        f_lc = forces.get(lc_str) or {}
        if not f_lc:
            continue
        for n, ends in conn_ends_at_node.items():
            rows = [(f_lc[m], end) for m, end in ends if m in f_lc]
            if not rows:
                continue
            Fy = sum(_num(r.get(f"Vy_{end}")) for r, end in rows)
            Fz = sum(_num(r.get(f"Vz_{end}")) for r, end in rows)
            Mx = sum(_num(r.get(f"Mx_{end}")) for r, end in rows)
            V  = max((abs(_num(f_lc[m].get(f"Vy_{end}")))
                      for m, end in girder_ends_at_node.get(n, []) if m in f_lc),
                     default=0.0)
            kind = "brg" if n in end_nodes else "int"
            out[node_girder[n]][kind].setdefault(lc_str, []).append({
                "node":   n,
                "Fx_kN":  abs(Fy) / 1e3,     # N → kN
                "Mx_kNm": Mx / 1e3,          # N·m → kN·m
                "Vz_kN":  Fz / 1e3,
                "V_kN":   V / 1e3,
            })
    return out, uls_lcs


def build_forces_summary(result_handler, load_effects_cache: dict) -> dict:
    """
    Build Chapter 4 Table 4.1 data by reusing load_effects_cache for Mz/Vy
    values and fetching only x-locations and reactions from the dataset.

    Called once from compute_load_effects_cache() immediately after
    build_load_effects_cache() so the cache is already available.

    Parameters
    ----------
    result_handler   : PlateGirderAnalysisResults
    load_effects_cache : dict — output of build_load_effects_cache()
        Structure: {girder_label: {lc_name: {Mz_max, Mz_min, Vy_max, Vy_min}}}

    Returns
    -------
    dict with three keys:
        "load_cases" : {lc_name: {max_bm, bm_girder, bm_location,
                                   max_sf, sf_girder, sf_location}}
        "reactions"  : {lc_name: {left_kN, right_kN}}
            "support_reactions": {
            lc_name: {
                girder_label: {
                    "left_kN": value,
                    "right_kN": value,
                }
            }
        }
    """
    ds = result_handler.ds
    if ds is None or not load_effects_cache:
        return {"load_cases": {}, "reactions": {}, "support_reactions": {}}

    # Build girder map and node coords once — reused for both location and reactions
    g_map, _ = result_handler.build_girders(verbose=False)
    nodes_coords, _, _ = result_handler.build_grillage_connectivity()

    # Map cache labels (G1, G2, …) → g_map keys (which may be EB1/G2/G3/EB2 when edge_dist > 0)
    # Mirrors the exact skip-and-recount logic in build_load_effects_cache
    cache_label_to_gmap_key = {}
    gi = 1
    for girder_name in g_map:
        if girder_name.startswith("EB"):
            continue
        cache_label_to_gmap_key[f"G{gi}"] = girder_name
        gi += 1

    # Collect the same filtered load case list the cache was built with.
    # Keep classify_loadcases() order; append any cache-only cases without reordering.
    cache_lcs = {lc for girder_data in load_effects_cache.values() for lc in girder_data.keys()}
    classified = result_handler.classify_loadcases()
    all_lcs = [str(lc) for lc in classified.get("all", []) if str(lc) in cache_lcs]
    seen_lcs = set(all_lcs)
    for girder_data in load_effects_cache.values():
        for lc in girder_data.keys():
            if lc not in seen_lcs:
                seen_lcs.add(lc)
                all_lcs.append(lc)

    lc_summary = {}
    rxn_summary = {}
    support_reactions = {}
    reaction_query = getattr(result_handler, "_get_reactions_df", None)
    excluded_reaction_lcs = set(
        classified.get("vehicle_static", [])
        + classified.get("vehicle_moving", [])
    )

    for lc in all_lcs:
        # ── 1. Derive max_bm / bm_girder and max_sf / sf_girder from cache ──
        global_bm, bm_girder = 0.0, "—"
        global_sf, sf_girder = 0.0, "—"

        for girder_label, lc_data in load_effects_cache.items():
            entry = lc_data.get(lc)
            if not entry:
                continue

            # correct — check both max and min, take whichever has larger magnitude
            mz_max = entry.get("Mz_max")
            mz_min = entry.get("Mz_min")
            mz = mz_max if (mz_max is not None and abs(mz_max) >= abs(mz_min or 0.0)) else mz_min

            vy_max = entry.get("Vy_max")
            vy_min = entry.get("Vy_min")
            vy = vy_max if (vy_max is not None and abs(vy_max) >= abs(vy_min or 0.0)) else vy_min

            if mz is not None and abs(mz) > abs(global_bm):
                global_bm = mz
                bm_girder = girder_label
            if vy is not None and abs(vy) > abs(global_sf):
                global_sf = vy
                sf_girder = girder_label

        # ── 2. Fetch x-location for the winning girder's max Mz and max Vy ──
        bm_location = None
        sf_location = None

        bm_gmap_key = cache_label_to_gmap_key.get(bm_girder)
        sf_gmap_key = cache_label_to_gmap_key.get(sf_girder)

        if bm_gmap_key:
            bm_location = _peak_location(ds, lc, g_map[bm_gmap_key].get("element_map", []), "Mz", nodes_coords)

        if sf_gmap_key:
            sf_location = _peak_location(ds, lc, g_map[sf_gmap_key].get("element_map", []), "Vy", nodes_coords)

        lc_summary[lc] = {
            "max_bm":      round(global_bm, 3),
            "bm_girder":   bm_girder,
            "bm_location": bm_location,
            "max_sf":      round(global_sf, 3),
            "sf_girder":   sf_girder,
            "sf_location": sf_location,
        }

        # ── 3. Reactions — sum Ra and Rb across all interior girders ──
        left_total  = 0.0
        right_total = 0.0

        for gmap_key in cache_label_to_gmap_key.values():
            element_map = g_map[gmap_key].get("element_map", [])
            if not element_map:
                continue
            eid_start, n1_start, _ = element_map[0]
            eid_end,   _,  n2_end  = element_map[-1]
            try:
                # Upward reaction = −(end shear) at both ends, so a downward load gives two positive reactions.
                ra = -float(ds.sel(
                    Loadcase=lc, Element=eid_start, Component="Vy_i"
                )["forces"]) / 1000.0
                rb = -float(ds.sel(
                    Loadcase=lc, Element=eid_end, Component="Vy_j"
                )["forces"]) / 1000.0
                left_total  += ra
                right_total += rb
            except Exception:
                pass

        rxn_summary[lc] = {
            "left_kN":  round(left_total,  3),
            "right_kN": round(right_total, 3),
        }
        # ── 4. Individual vertical support reactions for Table 4.2 ──
        if lc not in excluded_reaction_lcs and "moving" not in lc.lower():
            reaction_rows = (
                reaction_query(lc) if callable(reaction_query) else None
            )

            reaction_by_girder = {}
            if reaction_rows is not None and not reaction_rows.empty:
                reaction_by_girder = {
                    str(row["Girder"]): row
                    for _, row in reaction_rows.iterrows()
                }

            support_reactions[lc] = {}

            for girder_label, gmap_key in cache_label_to_gmap_key.items():
                row = reaction_by_girder.get(gmap_key)

                support_reactions[lc][girder_label] = {
                    "left_kN": (
                        float(row["Ra (kN)"]) if row is not None else None
                    ),
                    "right_kN": (
                        float(row["Rb (kN)"]) if row is not None else None
                    ),
                }
    return {
        "load_cases": lc_summary,
        "reactions": rxn_summary,
        "support_reactions": support_reactions,
    }


