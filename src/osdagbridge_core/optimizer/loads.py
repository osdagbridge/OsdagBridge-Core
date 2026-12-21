"""Approximate girder load effects for Stage-I screening (classical lever rule).

Transverse distribution is by the lever rule (deck simply supported between adjacent
girders, cantilevering past the outer ones); each girder is then a simply supported
beam. All load data come from the existing package so the screening uses the same
loads as the grillage analysis:

* dead loads: deck slab, wearing course, footpath, crash barrier, railing and median
  intensities from ``bridge_components.*.geometry`` and the input dictionary;
* vehicles: IRC:6-2017 Class A and Class 70R (wheeled) axle trains, nose-to-tail
  spacing, design lanes (Table 6), vehicle combinations (Table 6A), impact factor
  (as used by the analyser), lane reduction factors (``keyfile``);
* ULS factors: IRC:6-2017 Table B.2, basic combination, live load leading.

Simplifications (Stage I only; Stage II verifies with the grillage): vehicles are
centred in design lanes; skew is ignored; each vehicle's peak longitudinal effect is
added (vehicles side by side reach their peaks together); vehicles that relieve a
girder are left off it; wind, temperature and seismic actions are not included.

Called by: :mod:`.stage1` (``girder_effects`` for every candidate layout).
Core touchpoints (read only): the dead-load functions of ``bridge_components.super_structure.*.geometry``,
``plate_girder.bridge_geometry.CrossSectionLayout`` (transverse components), ``IRC6_2017`` (vehicles, lanes
Table 6/6A, impact factor, Table B.2 load factors), ``keyfile.LANE_REDUCTION_FACTORS``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

import numpy as np

from osdagbridge_core.core.bridge_components.super_structure.crash_barrier.geometry import (
    crash_barrier_dead_load_kN_m, crash_barrier_load_from_inputs)
from osdagbridge_core.core.bridge_components.super_structure.deck.geometry import (
    slab_dead_load_kN_m2, wearing_course_dead_load_kN_m2)
from osdagbridge_core.core.bridge_components.super_structure.footpath.geometry import footpath_dead_load_kN_m2
from osdagbridge_core.core.bridge_components.super_structure.median.geometry import median_dead_load_kN_m
from osdagbridge_core.core.bridge_components.super_structure.plate_girder.geometry import girder_self_weight_kN_m
from osdagbridge_core.core.bridge_components.super_structure.railing.geometry import (
    railing_dead_load_kN_m, railing_load_from_inputs)
from osdagbridge_core.core.bridge_types.plate_girder.bridge_geometry import CrossSectionLayout
from osdagbridge_core.core.utils.codes.irc6_2017 import IRC6_2017
from osdagbridge_core.core.utils.codes.keyfile import LANE_REDUCTION_FACTORS
from osdagbridge_core.core.utils.common import (
    KEY_SPAN, KEY_TS_DECK_OVERHANG, KEY_TS_DECK_THICKNESS, KEY_TS_GIRDER_SPACING, KEY_TS_NO_OF_GIRDERS,
    KEY_TS_OVERALL_WIDTH, KEY_WC_DENSITY, KEY_WC_THICKNESS)

_VEHICLES = {  # name -> (axle data, nose-to-tail spacing key, lanes occupied)
    "ClassA": (IRC6_2017.cl_204_1_ClassA_vehicle, "spacing_ClassA", 1),
    "Class70R": (IRC6_2017.cl_204_1_Class70R_vehicle_wheel, "spacing_Class70R", 2),
}
_STEP_M = 0.1          # longitudinal position step of the moving vehicle train
_STRIP_POINTS = 400    # integration points across a loaded strip


@dataclass(frozen=True)
class GirderEffects:
    """Unfactored and ULS effects for one girder (kNm, kN)."""

    girder: str
    z_m: float
    M_dead: float
    V_dead: float
    M_surfacing: float
    V_surfacing: float
    M_live: float
    V_live: float
    M_uls: float
    V_uls: float


def lever_shares(girder_z: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Reaction of each girder to a unit load at each transverse position z (n_girders × len(z))."""
    g = np.asarray(girder_z, float)
    z = np.atleast_1d(np.asarray(z, float))
    k = np.clip(np.searchsorted(g, z) - 1, 0, len(g) - 2)    # bay index (outer bays extended)
    s = g[k + 1] - g[k]
    out = np.zeros((len(g), len(z)))
    cols = np.arange(len(z))
    out[k, cols] = (g[k + 1] - z) / s
    out[k + 1, cols] += (z - g[k]) / s
    return out


def _strip(girder_z, q_kN_m2: float, z0: float, z1: float) -> np.ndarray:
    """Line load on each girder (kN/m) from a uniform strip load over [z0, z1]."""
    if q_kN_m2 == 0 or z1 <= z0:
        return np.zeros(len(girder_z))
    dz = (z1 - z0) / _STRIP_POINTS
    z = z0 + (np.arange(_STRIP_POINTS) + 0.5) * dz
    return lever_shares(girder_z, z).sum(axis=1) * q_kN_m2 * dz


def _line(girder_z, w_kN_m: float, z: float) -> np.ndarray:
    """Share of a line load ``w_kN_m`` at transverse position ``z`` carried by each girder (kN/m)."""
    return lever_shares(girder_z, [z])[:, 0] * w_kN_m


@lru_cache(maxsize=None)
def _train_peaks(name: str, span: float) -> tuple[float, float]:
    """Max bending moment (kNm) and shear (kN) of one lane's vehicle train on a simple span."""
    data_fn, spacing_key, _ = _VEHICLES[name]
    d = data_fn()
    loads = np.asarray(d["wheel_loads"], float) / 1000.0           # axle loads, N -> kN
    offs = np.asarray(d["x"][:len(loads)], float)                  # from the vehicle nose
    period = float(d["x"][-1]) + float(d[spacing_key])             # vehicle length + nose-to-tail gap
    copies = int(span // period) + 2
    offs = np.concatenate([offs - i * period for i in range(copies)])
    loads = np.tile(loads, copies)
    m_max = v_max = 0.0
    for x0 in np.arange(0.0, span + offs.max() - offs.min() + _STEP_M, _STEP_M):
        x = x0 - (offs.max() - offs)                               # train enters from x = 0
        on = (x >= 0) & (x <= span)
        if not on.any():
            continue
        xs, ps = x[on], loads[on]
        ra = float(np.sum(ps * (span - xs)) / span)
        rb = float(ps.sum()) - ra
        v_max = max(v_max, ra, rb)
        m_at = ra * xs - np.array([np.sum(ps[xs < xi] * (xi - xs[xs < xi])) for xi in xs])
        m_max = max(m_max, float(m_at.max()))
    return m_max, v_max


def _lane_arrangements(z0: float, z1: float) -> list[list[tuple[str, float]]]:
    """Every Table-6A vehicle combination placed in every lane order: [(vehicle, centre z), ...]."""
    width = z1 - z0
    n_lanes = IRC6_2017.table_6(width)
    lane_w = width / n_lanes
    out = []
    for combo in IRC6_2017.table_6A(width)["vehicle_combinations"]:
        tokens = [v for v, k in combo.items() for _ in range(int(k))]
        for order in set(permutations(tokens)):
            lane, placed = 0, []
            for v in order:
                occ = _VEHICLES[v][2]
                placed.append((v, z0 + (lane + occ / 2.0) * lane_w))
                lane += occ
            out.append(placed)
    return out


def _vehicle_shares(name: str, centre: float, girder_z) -> np.ndarray:
    """Share of one vehicle carried by each girder (two wheel lines, half the axle load each)."""
    gauge = IRC6_2017.cl_204_1_ClassA_vehicle()["z"] if name == "ClassA" else \
        IRC6_2017.cl_204_1_Class70R_vehicle_wheel()["z"]
    return 0.5 * lever_shares(girder_z, [centre + dz for dz in gauge]).sum(axis=1)


def girder_effects(input_dict: dict, layout: CrossSectionLayout, *,
                   girder_area_m2: float = 0.0) -> list[GirderEffects]:
    """Lever-rule load effects for every girder of a built (validated) input dictionary.

    Steps: girder positions from overhang and spacing; permanent loads (slab, girder self-weight from
    ``girder_area_m2``, footpaths, crash barriers, railings, median) and surfacing as line loads per girder;
    every vehicle arrangement of every carriageway (:func:`_lane_arrangements`), each girder taking the
    worst sum of its vehicle shares × train peaks with lane reduction factors, × (1 + impact factor); simply
    supported moments wL²/8 and shears wL/2; ULS = Table B.2 basic combination (live load leading).

    Returns:
        One :class:`GirderEffects` per girder (G1 at the left edge).
    """
    span = float(input_dict[KEY_SPAN])
    n = int(input_dict[KEY_TS_NO_OF_GIRDERS])
    s = float(input_dict[KEY_TS_GIRDER_SPACING])
    oh = float(input_dict[KEY_TS_DECK_OVERHANG])
    width = float(input_dict[KEY_TS_OVERALL_WIDTH])
    gz = oh + s * np.arange(n)
    comps = {c.name: c for c in layout.components}

    # ---- permanent loads (kN/m on each girder) -------------------------------
    dead = _strip(gz, slab_dead_load_kN_m2(float(input_dict[KEY_TS_DECK_THICKNESS]) / 1000.0), 0.0, width)
    dead += girder_self_weight_kN_m(girder_area_m2)
    surf = np.zeros(n)
    wc = wearing_course_dead_load_kN_m2(float(input_dict[KEY_WC_THICKNESS]) / 1000.0,
                                        density_kN_m3=float(input_dict[KEY_WC_DENSITY]))
    for name, c in comps.items():
        if name.startswith("carriageway"):
            surf += _strip(gz, wc, c.z_start, c.z_end)
        elif name.startswith("footpath"):
            dead += _strip(gz, footpath_dead_load_kN_m2(), c.z_start, c.z_end)
        elif name.startswith("crash_barrier"):
            dead += _line(gz, crash_barrier_dead_load_kN_m(crash_barrier_load_from_inputs(input_dict)),
                          (c.z_start + c.z_end) / 2)
        elif name.startswith("railing"):
            dead += _line(gz, railing_dead_load_kN_m(railing_load_from_inputs(input_dict)),
                          (c.z_start + c.z_end) / 2)
        elif name == "median":
            dead += _line(gz, median_dead_load_kN_m(None), (c.z_start + c.z_end) / 2)

    # ---- vehicles -------------------------------------------------------------
    peaks = {v: _train_peaks(v, span) for v in _VEHICLES}
    dla = 1.0 + float(IRC6_2017.cl_208_3_impact_factor(span))
    strips = [c for nm, c in comps.items() if nm.startswith("carriageway")]
    arrangements = [[]]
    for c in strips:                                   # every carriageway is loaded at the same time
        arrangements = [a + b for a in arrangements for b in _lane_arrangements(c.z_start, c.z_end)]
    m_live = np.zeros(n)
    v_live = np.zeros(n)
    for arr in arrangements:
        shares = [(_vehicle_shares(v, zc, gz), v) for v, zc in arr]
        for i in range(n):
            for k, out in ((0, m_live), (1, v_live)):
                contrib = sorted((sh[i] * peaks[v][k] for sh, v in shares if sh[i] > 0), reverse=True)
                total = sum(c * LANE_REDUCTION_FACTORS[min(j, len(LANE_REDUCTION_FACTORS) - 1)]
                            for j, c in enumerate(contrib))
                out[i] = max(out[i], total * dla)

    g_dl = IRC6_2017.table_B2("dead_load", "adding", "basic")
    g_sf = IRC6_2017.table_B2("surfacing", "adding", "basic")
    g_ll = IRC6_2017.table_B2("live_load", "leading", "basic")
    res = []
    for i in range(n):
        md, vd = dead[i] * span ** 2 / 8, dead[i] * span / 2
        ms, vs = surf[i] * span ** 2 / 8, surf[i] * span / 2
        res.append(GirderEffects(f"G{i + 1}", float(gz[i]), md, vd, ms, vs, float(m_live[i]), float(v_live[i]),
                                 g_dl * md + g_sf * ms + g_ll * m_live[i], g_dl * vd + g_sf * vs + g_ll * v_live[i]))
    return res


def train_peak_effects(span: float) -> dict[str, tuple[float, float]]:
    """Peak (M, V) of each vehicle train on the span; handy for hand checks."""
    return {v: _train_peaks(v, span) for v in _VEHICLES}


__all__ = ["GirderEffects", "girder_effects", "lever_shares", "train_peak_effects"]
