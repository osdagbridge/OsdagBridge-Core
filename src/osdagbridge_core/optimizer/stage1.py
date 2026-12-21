"""Stage I: screen (number of girders, deck thickness) combinations.

For every combination in the user's bounds:

1. derive the layout with the package (spacing, overhang, overall width);
2. design the deck slab with the package's deck design; u_d = worst utilization of the
   checks in the package's deck verdict (flexure, shear, punching, SLS stresses, cracking);
3. lever-rule girder effects without girder self-weight → size the girder
   (:mod:`.sizing`) → repeat with the girder self-weight until the section is stable;
4. girder utilizations u_M,g and u_S,g;
5. cost C = c_st·M_girders + c_rb·M_rebar + c_c·V_concrete (Eq. 22 with steel and
   rebar priced per tonne; unit costs include carbon cost).

Geometric screening runs first and costs nothing: a deck thinner than
max(200 mm, (S + 3000)/30) for its girder spacing S is SCREENED without any design
(:func:`.geometry.deck_min_thickness_mm`). Per number of girders the deck thickness
is scanned upward and the scan stops once the cost has risen ``early_stop`` times
in a row (cost is unimodal in d: rebar falls, concrete and girder steel rise).

A candidate is FEASIBLE when u_d, u_M,g, u_S,g ≤ 1 (and D ≤ max_depth_mm if given).
Candidates the package rejects (e.g. girder spacing below its minimum) are INVALID;
software errors are ERROR, never silently "infeasible". The ranked feasible
candidates are handed to Stage II as full :class:`DesignCase` objects.

Called by: user scripts / examples (``Stage1(base, costs).run()``); the result feeds :class:`.pso.PSO`.
Calls: :meth:`.DesignCase.build` (CLI input builder), :func:`.bridge.prepared_bridge` + ``design_deck_slab``
(package deck design), :func:`.loads.girder_effects`, :func:`.sizing.size_girder`,
:func:`.geometry.deck_min_thickness_mm`, ``quantities._rebar_lines`` (CLI).
Core touchpoints (read only): ``deckdesign._DECK_VERDICT_UR_FIELDS`` / ``collect_deck_verdict`` (the
package's own deck verdict), ``CrossSectionLayout``, ``girder_self_weight_kN_m``, ``IRC6_2017.table_B2``. No
OpenSees model is built in Stage I.
"""
from __future__ import annotations

import csv
import traceback
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from osdagbridge_core.cli.plate_girder.errors import InputValidationError
from osdagbridge_core.cli.plate_girder.framework_checks import min_thickness
from osdagbridge_core.cli.plate_girder.model import DesignCase, GirderSection
from osdagbridge_core.cli.plate_girder.quantities import STEEL_DENSITY, _rebar_lines
from osdagbridge_core.core.bridge_components.super_structure.plate_girder.geometry import girder_self_weight_kN_m
from osdagbridge_core.core.bridge_types.plate_girder.bridge_geometry import CrossSectionLayout
from osdagbridge_core.core.bridge_types.plate_girder.deckdesign import _DECK_VERDICT_UR_FIELDS, collect_deck_verdict
from osdagbridge_core.core.utils.codes.irc6_2017 import IRC6_2017
from osdagbridge_core.core.utils.common import (
    KEY_MATERIAL_GIRDER_FY, KEY_TS_DECK_OVERHANG, KEY_TS_GIRDER_SPACING, KEY_TS_OVERALL_WIDTH)

from .bridge import prepared_bridge, quiet
from .geometry import DECK_MIN_MM, deck_min_thickness_mm
from .loads import girder_effects
from .sizing import SizedGirder, SizingRules, size_girder

DECK_MOMENT_RATIOS = ("ur_bot_uls", "ur_top_uls", "ur_oh_uls")
DECK_VERDICT_FIELDS = tuple(f for fs in _DECK_VERDICT_UR_FIELDS.values() for f in fs)   # package deck verdict
DECK_THICKNESS_LIMITS_MM = (100.0, 500.0)      # package validator range
MIN_GIRDER_SPACING_M = 1.0                      # package layout solver (initial_sizing.MIN_GIRDER_SPACING)


@dataclass(frozen=True)
class UnitCosts:
    """Unit costs including carbon cost (any currency): steel and rebar per tonne, concrete per m³."""

    steel_per_t: float
    rebar_per_t: float
    concrete_per_m3: float
    currency: str = "INR"


@dataclass(frozen=True)
class Stage1Bounds:
    """Search bounds. ``None`` uses the package limits."""

    n_girders: tuple[int, int] | None = None              # inclusive; default 2 .. W / 1.0 m
    deck_thickness_mm: tuple[float, float] | None = None  # inclusive; default 100 .. 500 mm
    deck_step_mm: float = 10.0
    max_depth_mm: float | None = None                     # D_max (clearance), optional
    deck_min_mm: float = DECK_MIN_MM                      # screening floor; with the (S+3000)/30 rule
    early_stop: int | None = 2                            # stop a deck scan after this many cost rises


@dataclass
class Stage1Result:
    """Outcome of one (number of girders, deck thickness) candidate: status and reason, the solved layout, deck
    and girder utilisations, the sized girder, quantities and cost. ``details`` keeps the deck ratios, deck
    bars and resistances for later inspection.
    """
    n_girders: int
    deck_thickness_mm: float
    status: str                                 # FEASIBLE | INFEASIBLE | INVALID | SCREENED | ERROR
    reason: str = ""
    girder_spacing_m: float | None = None
    deck_overhang_m: float | None = None
    overall_width_m: float | None = None
    u_deck: float | None = None
    u_M: float | None = None
    u_V: float | None = None
    M_uls_kNm: float | None = None
    V_uls_kN: float | None = None
    section: GirderSection | None = None
    web_class: str | None = None
    flange_class: str | None = None
    sizing_governed_by: str | None = None
    steel_t: float | None = None
    rebar_t: float | None = None
    concrete_m3: float | None = None
    cost: float | None = None
    details: dict = field(default_factory=dict, repr=False)

    @property
    def feasible(self) -> bool:
        """True if the status is FEASIBLE."""
        return self.status == "FEASIBLE"

    def row(self) -> dict:
        """Flat dictionary of the result for the CSV file (girder plates as ``girder_*`` columns)."""
        r = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("section", "details")}
        r.update({f"girder_{k}": v for k, v in (asdict(self.section) if self.section else {}).items()})
        return r


class Stage1:
    """Stage-I screening around a base :class:`DesignCase` (all other inputs stay fixed)."""

    def __init__(self, base: DesignCase, costs: UnitCosts, bounds: Stage1Bounds = Stage1Bounds(),
                 rules: SizingRules | None = None):
        """Args:
            base: the design case all candidates are derived from (span, width, materials, site ...).
            costs: unit costs of the objective.
            bounds: search bounds and screening options.
            rules: sizing rules; by default read from the case's ``checks`` section.
        """
        self.base, self.costs, self.bounds = base, costs, bounds
        self.rules = rules or self._rules_from_case(base)

    @staticmethod
    def _rules_from_case(case: DesignCase) -> SizingRules:
        """Sizing rules from the case's ``checks:`` section (minimum plate thicknesses, depth ratios) and its
        intermediate stiffener spacing, so Stage I uses the same limits as the CLI framework checks.
        """
        checks = dict(case.extra.get("checks") or {})
        st = case.superstructure.stiffeners
        spacing = st.intermediate_spacing_mm if (st and st.intermediate) else None
        return SizingRules(
            min_web_thickness_mm=min_thickness(checks, "min_web_thickness_mm")[0],
            min_flange_thickness_mm=min_thickness(checks, "min_flange_thickness_mm")[0],
            depth_ratio_steel=float(checks.get("depth_ratio_steel") or 30.0),
            depth_ratio_composite=float(checks.get("depth_ratio_composite") or 25.0),
            stiffener_spacing_mm=spacing)

    # ---- search space -------------------------------------------------------------
    def candidates(self) -> list[tuple[int, float]]:
        """Every (n, deck thickness) pair inside the bounds, n ascending, deck in ``deck_step_mm`` steps."""
        n_lo, n_hi = self.bounds.n_girders or (2, self._n_max())
        d_lo, d_hi = self.bounds.deck_thickness_mm or DECK_THICKNESS_LIMITS_MM
        decks = np.arange(d_lo, d_hi + 1e-9, self.bounds.deck_step_mm)
        return [(n, float(round(d, 3))) for n in range(int(n_lo), int(n_hi) + 1) for d in decks]

    def _n_max(self) -> int:
        """Largest number of girders the package layout solver allows: W / 1.0 m."""
        width = float(self.base.build().input_dict[KEY_TS_OVERALL_WIDTH])
        return max(2, int(width // MIN_GIRDER_SPACING_M))

    # ---- one candidate ------------------------------------------------------------
    def evaluate(self, n_girders: int, deck_thickness_mm: float) -> Stage1Result:
        """Evaluate one candidate and return its :class:`Stage1Result` (never raises).

        Steps: build the case (package validation → INVALID if rejected); deck design on a prepared bridge
        and the package deck verdict; girder sizing with self-weight iteration; quantities and cost;
        FEASIBLE if every deck verdict ratio, u_M and u_V are ≤ 1 (and D ≤ D_max). Software errors become
        ERROR with the traceback in ``details``.
        """
        res = Stage1Result(n_girders, deck_thickness_mm, status="ERROR")
        try:
            case = self.base.with_(n_girders=n_girders, deck_thickness_mm=deck_thickness_mm)
            try:
                inp = case.build().input_dict
            except InputValidationError as exc:
                res.status, res.reason = "INVALID", "; ".join(exc.details) or exc.message
                return res
            res.girder_spacing_m = float(inp[KEY_TS_GIRDER_SPACING])
            res.deck_overhang_m = float(inp[KEY_TS_DECK_OVERHANG])
            res.overall_width_m = float(inp[KEY_TS_OVERALL_WIDTH])
            span = case.superstructure.span_m

            with quiet():
                bridge = prepared_bridge(inp)
                deck = bridge.design_deck_slab()
            ratios = {k: float(deck[k]) for k in DECK_MOMENT_RATIOS if deck.get(k) is not None}
            if not ratios:
                raise RuntimeError(f"deck design returned none of {DECK_MOMENT_RATIOS}")
            verdict = collect_deck_verdict(deck)
            res.u_deck = float(verdict["max_ur"])
            deck_fails = [k for k in DECK_VERDICT_FIELDS if float(deck.get(k) or 0.0) > 1.0]
            layout = CrossSectionLayout(**asdict(bridge.deck_layout))

            sized = self._size_with_self_weight(inp, layout, span, deck_thickness_mm)
            g = sized.section
            res.section, res.u_M, res.u_V = g, sized.u_M, sized.u_V
            res.M_uls_kNm, res.V_uls_kN = sized.M_kNm, sized.V_kN
            res.web_class, res.flange_class, res.sizing_governed_by = sized.web_class, sized.flange_class, sized.governing

            res.steel_t = n_girders * g.area_mm2 * 1e-6 * span * STEEL_DENSITY / 1000.0
            res.rebar_t = sum(l["mass_t"] for l in _rebar_lines(deck, inp, res.overall_width_m, span)
                              if l["mass_t"] is not None)
            res.concrete_m3 = res.overall_width_m * deck_thickness_mm / 1000.0 * span
            c = self.costs
            res.cost = c.steel_per_t * res.steel_t + c.rebar_per_t * res.rebar_t + c.concrete_per_m3 * res.concrete_m3
            res.details = {"deck_ratios": ratios, "deck_ur": {k: deck[k] for k in DECK_VERDICT_FIELDS if k in deck},
                           "deck_rebar": {k: deck.get(k) for k in deck if k.startswith("rebar_")},
                           "Md_kNm": sized.Md_kNm, "Vd_kN": sized.Vd_kN}

            failed = [f"deck {k} {deck[k]:.3f} > 1" for k in deck_fails]
            failed += [f"{name} {u:.3f} > 1" for name, u in (("girder u_M,g", res.u_M), ("girder u_S,g", res.u_V))
                       if not u <= 1.0]
            if self.bounds.max_depth_mm is not None and g.total_depth_mm > self.bounds.max_depth_mm:
                failed.append(f"D = {g.total_depth_mm:g} mm > D_max {self.bounds.max_depth_mm:g} mm")
            res.status = "INFEASIBLE" if failed else "FEASIBLE"
            res.reason = "; ".join(failed)
        except Exception as exc:  # noqa: BLE001 - recorded as ERROR with the traceback, never as infeasible
            res.status, res.reason = "ERROR", f"{type(exc).__name__}: {exc}"
            res.details = {"traceback": traceback.format_exc()}
        return res

    def _size_with_self_weight(self, inp, layout, span, deck_t) -> SizedGirder:
        """Figure 1: size without, then with the girder self-weight, until the section is stable."""
        fy = float(inp[KEY_MATERIAL_GIRDER_FY])
        eff = girder_effects(inp, layout)                      # lever rule once; self-weight added below
        m0, v0 = max(e.M_uls for e in eff), max(e.V_uls for e in eff)
        g_dl = IRC6_2017.table_B2("dead_load", "adding", "basic")
        sized = None
        for _ in range(6):
            w = girder_self_weight_kN_m(sized.section.area_mm2 * 1e-6) if sized else 0.0   # own girder only
            new = size_girder(m0 + g_dl * w * span ** 2 / 8, v0 + g_dl * w * span / 2, fy=fy, span_m=span,
                              deck_thickness_mm=deck_t, rules=self.rules)
            if sized is not None and new.section == sized.section:
                break
            sized = new
        return new

    # ---- the screening -----------------------------------------------------------
    def run(self, candidates: Iterable[tuple[int, float]] | None = None, *,
            progress: Callable[[Stage1Result], None] | None = None) -> "Stage1Run":
        """Run the screening over ``candidates`` (default: :meth:`candidates`) and return a :class:`Stage1Run`.

        For each number of girders the decks are taken thinnest first: decks below the geometric minimum are
        SCREENED, and after ``early_stop`` consecutive cost rises the remaining thicker decks are SCREENED
        too. ``progress`` is called with every result.
        """
        width = float(self.base.build().input_dict[KEY_TS_OVERALL_WIDTH])
        by_n: dict[int, list[float]] = {}
        for n, d in (candidates if candidates is not None else self.candidates()):
            by_n.setdefault(int(n), []).append(float(d))
        results = []
        for n, decks in by_n.items():
            # Spacing approximated as W / n (the package default rule) so screening needs no layout solve.
            d_min = deck_min_thickness_mm(width / n, self.bounds.deck_min_mm)   # package rule: s = W / n
            last_cost, rises = None, 0
            for d in sorted(decks):
                if d < d_min - 1e-9:
                    r = Stage1Result(n, d, "SCREENED", f"deck {d:g} mm < max({self.bounds.deck_min_mm:g}, "
                                                       f"(S+3000)/30) = {d_min:.0f} mm at S = {width / n:.2f} m",
                                     girder_spacing_m=width / n)
                elif self.bounds.early_stop and rises >= self.bounds.early_stop:
                    r = Stage1Result(n, d, "SCREENED", f"cost rose {rises} times in a row at thinner decks",
                                     girder_spacing_m=width / n)
                else:
                    r = self.evaluate(n, d)
                    if r.feasible:
                        rises = rises + 1 if (last_cost is not None and r.cost > last_cost) else 0
                        last_cost = r.cost
                results.append(r)
                if progress:
                    progress(r)
        return Stage1Run(self, results)

    def design_case(self, result: Stage1Result) -> DesignCase:
        """The full design case of a Stage-I candidate (input to Stage II / the CLI)."""
        return self.base.with_(n_girders=result.n_girders, deck_thickness_mm=result.deck_thickness_mm,
                               girder=result.section, exterior_girder=None)


@dataclass
class Stage1Run:
    """All Stage-I results plus helpers to rank them and hand the best ones to Stage II."""
    stage: Stage1
    results: list[Stage1Result]

    @property
    def ranked(self) -> list[Stage1Result]:
        """Feasible candidates, cheapest first."""
        return sorted((r for r in self.results if r.feasible), key=lambda r: r.cost)

    @property
    def best(self) -> Stage1Result | None:
        """The cheapest feasible candidate (``None`` if none is feasible)."""
        return self.ranked[0] if self.ranked else None

    @property
    def best_per_n(self) -> dict[int, Stage1Result]:
        """Cheapest feasible candidate for each number of girders."""
        out: dict[int, Stage1Result] = {}
        for r in self.ranked:
            out.setdefault(r.n_girders, r)
        return dict(sorted(out.items()))

    def top_per_n(self, k: int = 3) -> dict[int, list[Stage1Result]]:
        """The k cheapest feasible candidates for each number of girders."""
        out: dict[int, list[Stage1Result]] = {}
        for r in self.ranked:
            if len(out.setdefault(r.n_girders, [])) < k:
                out[r.n_girders].append(r)
        return dict(sorted(out.items()))

    def top(self, k: int = 10) -> list[DesignCase]:
        """The k cheapest feasible candidates as design cases for Stage II."""
        return [self.stage.design_case(r) for r in self.ranked[:k]]

    def counts(self) -> dict[str, int]:
        """Number of candidates per status."""
        out: dict[str, int] = {}
        for r in self.results:
            out[r.status] = out.get(r.status, 0) + 1
        return out

    def save(self, out_dir: str | Path) -> Path:
        """Write every candidate (including screened ones and their reasons) to one CSV file."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rows = [r.row() for r in self.results]
        cols = list(dict.fromkeys(k for row in rows for k in row))
        path = out / "stage1_candidates.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        return path
