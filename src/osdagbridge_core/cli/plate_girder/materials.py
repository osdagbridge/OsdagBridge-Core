"""Headless replacement for the GUI's material "priming" step.

In the desktop app, ``InputDock._prime_material_inputs`` opens an invisible
``MaterialPropertiesDialog`` for every material combo box and copies the
dialog's exported fields into ``input_dict``. The design pipeline *requires*
some of those keys (``BridgeConfig.from_plate_girder_bridge`` hard-fails
without ``material.girder.g`` and ``material.deck.fck/fctm/ecm``).

The dialog is a Qt widget, so it cannot be used headless. Underneath, it only
runs two SQLite queries against the package's own ``Intg_osdag.sqlite`` and
derives G = E / (2(1+nu)). This module performs exactly those steps, with the
same number formatting, so the resulting ``input_dict`` is identical to the
one the GUI submits. ``tests/cli_plate_girder/test_materials.py`` compares the
two implementations whenever PySide6 is importable.

Mirrors: ``osdagbridge/desktop/ui/dialogs/material_properties.py``
(``_load_steel_material_values_from_db``, ``_load_concrete_grade_values_from_db``,
``_steel_defaults``/``_load_material_info_for_view``, ``_deck_defaults``,
``get_export_fields``) as of the inspected revision.

Called by: :func:`.input_builder._apply_materials` (``prime_material_inputs``) and
``input_builder._apply_design_options`` (``rebar_grade_table``); ``cmd_doctor`` in :mod:`.app` prints
``database_path``.
Core touchpoints (read only): the package database ``core/data/ResourceFiles/Intg_osdag.sqlite`` (opened
read-only with plain ``sqlite3`` queries), ``IRC6_2017.cl_203_dead_load`` for unit weights, key names from
``utils.common``.
"""
from __future__ import annotations

import sqlite3
from functools import lru_cache
from pathlib import Path

from osdagbridge_core.core.utils.codes.irc6_2017 import IRC6_2017
from osdagbridge_core.core.utils.common import (
    KEY_CROSS_BRACING,
    KEY_DECK_CONCRETE_GRADE_BASIC,
    KEY_END_DIAPHRAGM,
    KEY_GIRDER,
    KEY_MATERIAL_DECK_DENSITY,
    KEY_MATERIAL_DECK_ECM,
    KEY_MATERIAL_DECK_FCK,
    KEY_MATERIAL_DECK_FCTM,
    KEY_MATERIAL_DECK_THERMAL,
    KEY_MATERIAL_GIRDER_DENSITY,
    KEY_MATERIAL_GIRDER_E,
    KEY_MATERIAL_GIRDER_FU,
    KEY_MATERIAL_GIRDER_FY,
    KEY_MATERIAL_GIRDER_G,
    KEY_MATERIAL_GIRDER_POISSON,
    KEY_MATERIAL_GIRDER_THERMAL,
)

from .errors import InputValidationError

# Same constants as material_properties.py
STEEL_THERMAL_COEFF = 11.7
_DEAD = IRC6_2017.cl_203_dead_load()
STEEL_WEIGHT_DENSITY = round(_DEAD["steel"] * 9.8, 2)                          # kN/m3
CONCRETE_WEIGHT_DENSITY = round(_DEAD["concrete_cement_reinforced"] * 9.8, 2)  # kN/m3
ECM_FACTOR_DEFAULT = 1.0   # "Quartzite/granite aggregates = 1" (the dialog's default)

STEEL_MEMBER_KEYS = {
    KEY_GIRDER: "material.girder",
    KEY_CROSS_BRACING: "material.cross_bracing",
    KEY_END_DIAPHRAGM: "material.end_diaphragm",
}


def database_path() -> Path:
    """Location of the package's material database (same file the GUI uses)."""
    from osdagbridge_core.core.utils import common
    return Path(common.__file__).resolve().parents[1] / "data" / "ResourceFiles" / "Intg_osdag.sqlite"


def _query(sql: str) -> list[tuple]:
    """Run one SELECT on the package material database and return all rows (connection closed afterwards)."""
    path = database_path()
    if not path.exists():
        raise InputValidationError(f"Material database not found: {path}")
    con = sqlite3.connect(str(path))
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _norm_steel(name: str) -> str:
    """Normalise a steel grade name for lookup (upper case, no whitespace)."""
    return "".join(str(name or "").upper().split())


def _norm_concrete(name: str) -> str:
    """Normalise a concrete grade name for lookup (upper case, no spaces)."""
    return (name or "").replace(" ", "").upper()


@lru_cache(maxsize=1)
def steel_grade_table() -> dict[str, dict[str, float]]:
    """All steel grades of the database, keyed by normalised name, with f_y, f_u, E, Poisson's ratio and G = E
    / (2(1+ν)) rounded as the GUI dialog does. Cached for the process.
    """
    rows = _query('SELECT Grade, [Yield Strength], [Ultimate Tensile Strength], '
                  '[Modulus of Elasticity], [Poisson\'s Ratio] FROM Steel_Grade_Properties')
    out: dict[str, dict[str, float]] = {}
    for grade, fy, fu, e, nu in rows:
        key = _norm_steel(grade)
        if not key:
            continue
        e, nu = float(e), float(nu)
        out[key] = {"grade": str(grade), "Fy": float(fy), "Fu": float(fu), "E": e,
                    "Poisson": nu, "G": round(e / (2 * (1 + nu)), 1)}
    return out


@lru_cache(maxsize=1)
def concrete_grade_table() -> dict[str, dict[str, float]]:
    """All concrete grades of the database (f_ck, f_ctm, E_cm), keyed by normalised name. Cached."""
    rows = _query("SELECT Grade, fck, fctm, Ecm FROM Concrete_Grade_Properties")
    return {_norm_concrete(g): {"grade": str(g), "fck": float(a), "fctm": float(b), "Ecm": float(c)}
            for g, a, b, c in rows}


@lru_cache(maxsize=1)
def rebar_grade_table() -> dict[str, dict[str, float]]:
    """All reinforcement grades of the database (f_y, f_u, E_s), keyed by grade name. Cached."""
    rows = _query("SELECT Grade, fy, fu, Es FROM Rebar_Grade_Properties")
    return {str(g).strip(): {"fy": float(a), "fu": float(b), "Es": float(c)} for g, a, b, c in rows}


def steel_grades() -> list[str]:
    """Display names of every steel grade in the database."""
    return [v["grade"] for v in steel_grade_table().values()]


def concrete_grades() -> list[str]:
    """Display names of every concrete grade in the database."""
    return [v["grade"] for v in concrete_grade_table().values()]


def steel_fields(grade: str, prefix: str = "material.girder") -> dict[str, str]:
    """The fields the GUI exports for a DB steel grade, with member prefix applied."""
    values = steel_grade_table().get(_norm_steel(grade))
    if values is None:
        raise InputValidationError(
            f"Steel grade {grade!r} is not in the material database",
            details=[f"available: {', '.join(steel_grades())}"])
    fields = {
        KEY_MATERIAL_GIRDER_DENSITY: "{:.1f}".format(STEEL_WEIGHT_DENSITY),
        KEY_MATERIAL_GIRDER_FY: "{:.1f}".format(values["Fy"]),
        KEY_MATERIAL_GIRDER_FU: "{:.1f}".format(values["Fu"]),
        KEY_MATERIAL_GIRDER_E: "{:.1f}".format(values["E"]),
        KEY_MATERIAL_GIRDER_G: "{:.1f}".format(values["G"]),
        KEY_MATERIAL_GIRDER_POISSON: "{:.2f}".format(values["Poisson"]),
        KEY_MATERIAL_GIRDER_THERMAL: "{:.1f}".format(STEEL_THERMAL_COEFF),
    }
    return {k.replace("material.girder", prefix, 1): v for k, v in fields.items()}


def deck_fields(grade: str, ecm_factor: float = ECM_FACTOR_DEFAULT) -> dict[str, str]:
    """The deck-concrete fields the GUI exports for ``grade`` (density, f_ck, f_ctm, E_cm × ``ecm_factor``,
    thermal coefficient), formatted as text with one decimal like the dialog.
    """
    data = concrete_grade_table().get(_norm_concrete(grade))
    if data is None:
        raise InputValidationError(
            f"Concrete grade {grade!r} is not in the material database",
            details=[f"available: {', '.join(concrete_grades())}"])
    return {
        KEY_MATERIAL_DECK_DENSITY: "{:.1f}".format(CONCRETE_WEIGHT_DENSITY),
        KEY_MATERIAL_DECK_FCK: "{:.1f}".format(data["fck"]),
        KEY_MATERIAL_DECK_FCTM: "{:.1f}".format(data["fctm"]),
        KEY_MATERIAL_DECK_ECM: "{:.1f}".format(round(data["Ecm"] * ecm_factor, 1)),
        KEY_MATERIAL_DECK_THERMAL: "{:.1f}".format(STEEL_THERMAL_COEFF),
    }


def prime_material_inputs(input_dict: dict) -> dict[str, str]:
    """Write the material fields for the grades already selected in ``input_dict``.

    Returns the dictionary of keys written (for provenance logging).
    """
    written: dict[str, str] = {}
    for key, prefix in STEEL_MEMBER_KEYS.items():
        grade = input_dict.get(key)
        if grade:
            written.update(steel_fields(str(grade).strip(), prefix))
    deck = input_dict.get(KEY_DECK_CONCRETE_GRADE_BASIC)
    if deck:
        written.update(deck_fields(str(deck).strip()))
    input_dict.update(written)
    return written
