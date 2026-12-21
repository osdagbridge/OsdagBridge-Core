"""Stage II by particle swarm optimization: girder plates, intermediate stiffeners, cross-frames.

Each Stage-I candidate passed in (number of girders and deck thickness fixed) gets its own
sub-swarm. A particle is a vector of real-valued positions on the design grids (10 mm for
depth and widths, SAIL list or a user-given list for thicknesses, whole numbers for the cross-frame count N and for
the stiffener panels per cross-frame bay k); it is rounded to the nearest grid point before it
is scored, so every scored particle is a buildable design. The stiffener spacing follows from N
and k, c = L/((N+1)·k), so every cross-frame sits on an intermediate stiffener.

Demands come from full OsdagBridge analyses of each sub-swarm's best design:

* at the fractions ``analyse_at`` of the iterations (default 0, 30 %, 90 %, 100 %), and
* after every one of the last ``final_window`` iterations,

skipping a sub-swarm whose best has not changed since its last analysis. Each analysis
refreshes that sub-swarm's demands (every personal best is re-scored). The run stops at
``iterations``, or earlier when the best cost has improved by less than ``tol`` (relative)
for ``patience`` iterations in a row; the final bests are then analysed once more.

Between analyses a particle is scored with the package's own girder checks against the
frozen demands (:class:`.stage2.FrozenDemandChecker`, construction stage included):

* geometric rules first (class, depth limits, minimum plates): a section failing them
  is ranked by how far it fails, without running any check;
* Deb's rules instead of penalties: feasible beats infeasible, feasible particles are
  compared by cost, infeasible ones by total constraint violation.

Cost = steel (girders, stiffeners, cross-frames) + the candidate's rebar and concrete from
Stage I. Cross-frame steel is counted once: for a particle it is estimated from the input's
angle sections (the bracing members are not designed while scoring); for a fully analysed
design it is the package BOQ of the designed bracing members, already part of the take-off's
structural steel, and the estimate is used only if the BOQ could not quantify it. A design is
accepted only when its full analysis passes (extended verdict); the optimum is the cheapest
accepted design (status "optimised").

Repair: if no analysed design passes, the closest one (cheapest with a passing deck and a
worst girder DCR ≤ 1.10, else the cheapest with a passing deck) is repaired. Against the demands
of its own full analysis, with each code check scaled by the ratio of its full-analysis DCR to
the frozen-demand prediction, variables are stepped up one grid point at a time (deeper web,
wider or thicker plates, more cross-frames, closer stiffeners, thicker stiffeners), always taking
the step with the largest violation drop per unit of added cost, until every check passes. The
repaired design is then fully analysed; up to ``repair_analyses`` rounds. A passing repaired
design is the optimum with status "repaired"; otherwise the run ends without an optimum and
reports the failing checks of the last repair (status "not found").

Called by: user scripts and ``examples/plate_girder/optimizer/*`` (``PSO(costs).run(stage1_run)``);
:mod:`~osdagbridge_core.optimizer.plots` reads the returned :class:`PSORun`.
Calls: :class:`.stage2.FrozenDemandChecker` (particle scoring), :class:`.stage2._Space` (grids),
:func:`.analysis.analyse_many` (full analyses), ``stage2._quantities``, ``Stage1._rules_from_case``.
Core touchpoints: none directly; only through the checker (``run_design_check``) and the full analyses
(``PlateGirderBridge.design()``, including the osdag_core cross-bracing member design).

Main loop of :meth:`PSO.run`::

    it = 0
    loop:
        if it in planned analysis iterations or final:
            analyse(it)        # full analysis of each swarm best that changed;
                               # refresh that swarm's frozen demands, re-score personal bests;
                               # drop swarms with failed analysis / failed deck / cost > (1+prune) x best
        if final or no active swarm: stop
        every active swarm: step()   # velocity update, move, score, update personal/swarm bests
        it += 1; early stop if best improved < tol for `patience` iterations (after >= 2 analyses)
    optimum = cheapest analysed design whose full analysis PASSes          (status "optimised")
    if none: repair the closest analysed design, ≤ repair_analyses rounds  (status "repaired")
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from osdagbridge_core.cli.plate_girder.model import DesignCase
from osdagbridge_core.core.utils.common import KEY_TS_GIRDER_SPACING

from .analysis import Analysis, analyse_many
from .stage1 import Stage1, Stage1Result, Stage1Run, UnitCosts
from .stage2 import BRACE_FAIL_LIMIT, FrozenDemandChecker, Stage2Variables, Trial, _boq_bracing_t, _Space, _quantities

STEEL_T_PER_MM3 = 7.85e-9
PSO_VARIABLES = Stage2Variables(bearing_thickness_mm=None, stiffener_spacing_mm=(1000, 3000), cross_bracings=(2, 9))
"""Default variables: girder plates, intermediate stiffener thickness, cross-frames N = 2…9 and the stiffener
spacing through k (1000–3000 mm)."""


@dataclass(frozen=True)
class PSOSettings:
    """Settings of the PSO version of Stage II.

    Defaults are the constriction-coefficient PSO of Clerc & Kennedy (w = 0.729, c1 = c2 = 1.494) with
    velocity clamping. The hyperparameter study found 72 particles with a longer stopping rule (larger
    ``patience``) clearly better than the default 12 particles.
    """
    candidates: int = 1                      # default: this many cheapest Stage-I candidates
    particles: int = 40                      # per sub-swarm
    iterations: int = 35                      # maximum
    analyse_at: tuple[float, ...] = (0.0, 0.3, 0.9, 1.0)   # fractions of the iterations
    final_window: int = 10                    # also analyse after each of the last N iterations
    tol: float = 1e-3                         # stop: relative improvement of the best cost below tol ...
    patience: int = 5                         # ... for this many iterations in a row
    inertia: float = 0.729                    # constriction coefficients (Clerc & Kennedy 2002)
    cognitive: float = 1.494
    social: float = 1.494
    max_velocity: float = 0.2                 # per iteration, as a fraction of each variable's range
    seed_spread: float = 3.0                  # initial cloud: Stage-I section ± spread × grid steps
    random_fraction: float = 0.2              # share of particles placed uniformly at random
    dcr_limit: float = 0.97                   # margin for demand changes between analyses
    prune_margin: float = 0.10                # drop a sub-swarm whose best costs > (1 + margin) × overall best
    workers: int = 3                          # parallel analyses
    seed: int = 1
    repair_analyses: int = 3                  # full analyses for the repair when no design passed (0 = off)
    repair_dcr_limit: float = 0.95            # check limit inside the repair search
    repair_evals: int = 400                   # frozen-demand evaluations per repair round


@dataclass
class Design:
    """A design confirmed by a full analysis (quantities for the whole bridge)."""

    case: DesignCase
    cost: float
    steel_t: float                            # girders + stiffeners + studs (full analysis)
    bracing_t: float                          # cross-frames: package BOQ of the designed members (else estimate)
    rebar_t: float
    concrete_m3: float
    max_dcr: float                            # worst girder check DCR of the full analysis
    passed: bool
    candidate: str
    iteration: int                            # PSO iteration after which it was analysed
    predicted_dcr: float | None               # worst check ratio predicted with the previous frozen demands
    results: dict = field(repr=False)
    runtime_s: float = 0.0                    # wall time of the full analysis
    best_before: float | None = None          # swarm-best key value before the demand refresh
    best_after: float | None = None           # ... and after re-scoring with the new demands
    origin: str = "pso"                       # "pso" (swarm best) | "repair"
    analysis: Analysis | None = field(default=None, repr=False)   # the full analysis (demand envelopes)

    def row(self, k: int) -> dict:
        """One flat row for analyses.csv (k = analysis number)."""
        s = self.case.superstructure
        g, st, gov = s.girder, s.stiffeners, self.governing()
        cats = sorted({c["category"] for c in self.results["girder_checks"] if c.get("category")})
        return {"analysis": k, "iteration": self.iteration, "candidate": self.candidate, "origin": self.origin,
                "n_girders": s.n_girders, "deck_mm": s.deck_thickness_mm, "n_cross_bracings": s.n_cross_bracings,
                "depth_mm": g.total_depth_mm, "top_flange_width_mm": g.top_flange_width_mm,
                "top_flange_thickness_mm": g.top_flange_thickness_mm, "bottom_flange_width_mm": g.bottom_flange_width_mm,
                "bottom_flange_thickness_mm": g.bottom_flange_thickness_mm, "web_thickness_mm": g.web_thickness_mm,
                "stiffener_thickness_mm": st.intermediate_thickness_mm, "stiffener_spacing_mm": st.intermediate_spacing_mm,
                "bearing_thickness_mm": st.bearing_thickness_mm,
                "cost": round(self.cost, 1), "steel_t": round(self.steel_t, 4), "bracing_t": round(self.bracing_t, 4),
                "rebar_t": round(self.rebar_t, 4), "concrete_m3": round(self.concrete_m3, 3), "passed": self.passed,
                "extended_status": self.results["verdict"]["extended_status"],
                "deck_status": (self.results.get("deck", {}).get("verdict") or {}).get("status"),
                "max_dcr": round(self.max_dcr, 4),
                "predicted_dcr": None if self.predicted_dcr is None else round(self.predicted_dcr, 4),
                **{f"dcr_{c}": round(self.category_dcr(c), 4) for c in cats},
                "governing": gov["name"], "governing_stage": gov["stage"], "governing_girder": gov["girder"],
                "failures": "; ".join(self.failures()), "best_before": self.best_before,
                "best_after": self.best_after, "runtime_s": round(self.runtime_s, 1)}

    def governing(self) -> dict:
        """The girder check with the highest DCR (any girder, any limit state)."""
        return max((c for c in self.results["girder_checks"] if c.get("dcr") is not None), key=lambda c: c["dcr"])

    def category_dcr(self, category: str) -> float:
        """Worst DCR of one check category (e.g. "Flexure", "Shear"), over all girders."""
        return max((c["dcr"] for c in self.results["girder_checks"]
                    if c.get("category") == category and c.get("dcr") is not None), default=float("nan"))

    def failures(self) -> list[str]:
        """Why the full analysis failed: failing girder checks (worst girder each), geometry and deck."""
        worst: dict[str, dict] = {}
        for c in self.results["girder_checks"]:
            if (c.get("status") == "FAIL" or (c.get("dcr") or 0) >= 1.0) and \
                    (c["name"] not in worst or c["dcr"] > worst[c["name"]]["dcr"]):
                worst[c["name"]] = c
        out = [f"{n} {c['dcr']:.2f} ({c['stage'].split(' (')[0]}, {c['girder']})" for n, c in worst.items()]
        out += [f"{f['id']} {f['name']} ({f.get('girder') or 'bridge'})" for f in self.results["framework_checks"]
                if f["status"] == "FAIL" and f["id"] != "FW-STIFF"]          # FW-STIFF repeats checks 20/21
        deck = self.results.get("deck") or {}
        if (deck.get("verdict") or {}).get("status") not in (None, "PASS"):
            out += [f"deck {d['check']} {d['ur']:.2f}" for d in deck.get("checks", []) if (d["ur"] or 0) >= 1.0] \
                or ["deck verdict FAIL"]
        missing = self.results["verdict"]["completeness"]["missing"]
        return out + ([f"missing checks {missing}"] if missing else [])


@dataclass
class PSORun:
    """Everything a PSO run produced: the optimum (cheapest passing full analysis, or ``None``), every full
    analysis, per-iteration swarm bests, every scored particle, particle trajectories, settings and timing.
    """
    optimum: Design | None
    analysed: list[Design]                    # every full analysis, in order
    history: list[dict]                       # best of each sub-swarm per iteration
    particles: list[dict]                     # every scored particle
    analysis_iterations: list[int]            # iterations after which analyses ran
    iterations_run: int
    stop_reason: str                          # "objective" (change below tol) | "max_iterations"
    runtime_s: float
    trajectories: list[dict] = field(default_factory=list)   # every particle position per iteration
    settings: PSOSettings | None = None
    variables: Stage2Variables | None = None
    candidates: list[str] = field(default_factory=list)
    status: str = "optimised"                 # "optimised" | "repaired" | "not found"
    unresolved: list[str] = field(default_factory=list)   # failing checks when no design passed

    def save(self, out_dir: str | Path) -> Path:
        """Everything needed to re-plot or dig into the run later.

        pso_history.csv       best of each sub-swarm per iteration
        pso_trajectories.csv  position (grid values) and score of every particle per iteration
        pso_particles.csv     every distinct section scored (check ratio, governing check, demand set)
        analyses.csv          every full analysis (variables, quantities, DCRs, failures, demand refresh)
        analyses/A##_*.json   full CLI results of each analysis (every check)
        run.json              settings, variables, candidates, stop reason, timing
        run.pkl               the PSORun object (pickle) for pso_plots() and custom plots
        optimum.yaml          the optimum as a CLI configuration
        """
        out = Path(out_dir)
        (out / "analyses").mkdir(parents=True, exist_ok=True)
        rows = [d.row(k) for k, d in enumerate(self.analysed, 1)]
        for name, data in (("pso_history.csv", self.history), ("pso_trajectories.csv", self.trajectories),
                           ("pso_particles.csv", self.particles), ("analyses.csv", rows)):
            if data:
                cols = list(dict.fromkeys(c for r in data for c in r))
                with open(out / name, "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=cols)
                    w.writeheader()
                    w.writerows(data)
        for k, d in enumerate(self.analysed, 1):
            tag = re.sub(r"[^A-Za-z0-9=.]+", "_", d.candidate)
            (out / "analyses" / f"A{k:02d}_it{d.iteration}_{tag}.json").write_text(json.dumps(d.results), "utf-8")
        o = self.optimum
        meta = {"candidates": self.candidates, "analysis_iterations": self.analysis_iterations,
                "iterations_run": self.iterations_run, "stop_reason": self.stop_reason,
                "runtime_s": round(self.runtime_s, 1), "status": self.status, "unresolved": self.unresolved,
                "settings": asdict(self.settings) if self.settings else None,
                "variables": asdict(self.variables) if self.variables else None,
                "optimum": None if o is None else {"analysis": self.analysed.index(o) + 1, "cost": o.cost,
                                                   "candidate": o.candidate, "iteration": o.iteration,
                                                   "origin": o.origin}}
        (out / "run.json").write_text(json.dumps(meta, indent=2, default=str), "utf-8")
        with open(out / "run.pkl", "wb") as fh:
            pickle.dump(self, fh)
        if o is not None:
            o.case.to_yaml(out / "optimum.yaml")
        return out

    @staticmethod
    def load(out_dir: str | Path) -> "PSORun":
        """Reload a saved run (same code version) for plotting."""
        with open(Path(out_dir) / "run.pkl", "rb") as fh:
            return pickle.load(fh)


class _Bracing:
    """Cross-frame steel of one layout: per frame and bay a top and a bottom chord over the girder
    spacing and two diagonals, with the angle sections given in the input (double angles counted twice)."""

    _ANGLE = re.compile(r"(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)")
    _PREFIX = "member_properties.cross_bracing_details."

    def __init__(self, input_dict: dict, n_girders: int):
        """Read the girder spacing and the chord/diagonal angle sections of the input dictionary."""
        self.s = float(input_dict[KEY_TS_GIRDER_SPACING]) * 1000.0
        self.bays = n_girders - 1
        self.area = {role: self._area(input_dict, role) for role in ("bracing", "top_chord", "bottom_chord")}

    def _area(self, inp: dict, role: str) -> float:
        """Cross-section area (mm²) of the angle section used for ``role`` (equal or unequal angle a × b × t;
        doubled when the section type says double). Zero if the member is switched off or the designation
        cannot be parsed.
        """
        def first(name):
            """Value of the first per-pair key ``<prefix><name>.*`` in the input dictionary."""
            return next((v for k, v in inp.items() if k.startswith(self._PREFIX + name + ".")), None)
        if role != "bracing" and str(first(role)).strip().lower() == "no":
            return 0.0
        m = self._ANGLE.search(str(first(f"{role}_section_designation") or ""))
        if not m:
            return 0.0
        a, b, t = (float(g) for g in m.groups())
        return (a + b - t) * t * (2 if "double" in str(first(f"{role}_section_type")).lower() else 1)

    def tonnes(self, n_frames: int, depth_mm: float) -> float:
        """Steel mass (t) of ``n_frames`` cross-frames in every bay for a girder depth ``depth_mm``."""
        mm3 = (self.area["top_chord"] + self.area["bottom_chord"]) * self.s \
            + 2 * self.area["bracing"] * math.hypot(self.s, depth_mm)
        return n_frames * self.bays * mm3 * STEEL_T_PER_MM3

    def of(self, case: DesignCase) -> float:
        """Cross-frame steel mass (t) of a case (its number of cross-frames and girder depth)."""
        s = case.superstructure
        return self.tonnes(int(s.n_cross_bracings or 0), s.girder.total_depth_mm)


def _key(trial, fixed_cost: float, steel_cost: float, bracing_t: float) -> tuple[int, float]:
    """Deb's rules as a sort key: feasible (by cost) before infeasible (by violation)."""
    return (0, fixed_cost + steel_cost * (trial.steel_t + bracing_t)) if trial.feasible else (1, trial.violation)


def _check_ratio(trial) -> float:
    """Worst girder check ratio of a trial (geometric rules excluded; NaN if screened)."""
    r = [v for k, v in trial.ratios.items() if not k.startswith(("girder:", "exterior:", "input:", "brace:"))]
    return max(r) if r else float("nan")


def _name(n: str) -> str:
    """Short variable name for tables (``girder.web_thickness_mm`` → ``web_thickness_mm``)."""
    return n.split(".", 1)[1] if n.startswith(("girder.", "layout.")) else n


class _Swarm:
    """The sub-swarm of one Stage-I candidate."""

    def __init__(self, label: str, case: DesignCase, fixed_cost: float, variables: Stage2Variables,
                 cfg: PSOSettings, costs: UnitCosts, rng: np.random.Generator):
        """Create the sub-swarm of one Stage-I candidate.

        Particle 0 sits on the Stage-I section; most others in a cloud of ± ``seed_spread`` grid steps
        around it; a share ``random_fraction`` is spread uniformly. Velocities start at zero; personal and
        swarm bests are "unscored" (key ``(2, inf)``) until the first demands are set.
        """
        self.label, self.fixed, self.cfg, self.costs, self.rng = label, fixed_cost, cfg, costs, rng
        self.space = _Space(variables, case)
        self.bracing = _Bracing(case.build().input_dict, int(case.superstructure.n_girders))
        self.top = np.array([len(g) - 1 for g in self.space.grids], float)
        # Velocity limit in grid points: a fraction of each variable's range, at least one grid step.
        self.vmax = np.maximum(cfg.max_velocity * self.top, 1.0)
        x0 = np.array(self.space.index_of(case), float)
        steps = np.array(self.space.initial_steps(), float) * cfg.seed_spread
        n_rand = int(cfg.random_fraction * cfg.particles)
        cloud = x0 + rng.uniform(-1, 1, (cfg.particles - 1 - n_rand, len(x0))) * steps
        uniform = rng.uniform(0, 1, (n_rand, len(x0))) * self.top
        self.x = np.clip(np.vstack([x0, cloud, uniform]), 0, self.top)
        self.v = np.zeros_like(self.x)
        # Key (2, inf) = not scored yet; ranks below any feasible (0, cost) or infeasible (1, violation)
        # key.
        self.p_x, self.p_key = self.x.copy(), [(2, np.inf)] * len(self.x)
        self.g_x, self.g_key = x0.copy(), (2, np.inf)
        self.checker: FrozenDemandChecker | None = None
        self.cache: dict[tuple, tuple] = {}       # grid index -> (key, worst check ratio)
        self.records: list[dict] = []
        self.trajectory: list[dict] = []
        self.demand_set = 0                       # number of demand refreshes so far
        self.analysed_idx: tuple | None = None    # grid index of the last fully analysed best
        self.iteration = 0
        self.active = True

    def _idx(self, x: np.ndarray) -> tuple[int, ...]:
        """Nearest grid point of a real-valued position."""
        return tuple(int(i) for i in np.rint(x))

    def score(self, x: np.ndarray) -> tuple:
        """Deb's-rule key of a position (cached per grid point). A new point is evaluated with the
        frozen-demand checker and recorded (variables, feasibility, cost or violation, governing ratio,
        demand set).
        """
        idx = self._idx(x)
        if idx not in self.cache:
            case = self.space.case(idx)
            t = self.checker.evaluate(case)
            br = self.bracing.of(case)
            key = _key(t, self.fixed, self.costs.steel_per_t, br)
            self.cache[idx] = (key, _check_ratio(t))
            self.records.append({"candidate": self.label, "iteration": self.iteration,
                                 **{_name(n): v for n, v in self.space.values(idx).items()},
                                 "screened": t.steel_t is None, "feasible": t.feasible, "steel_t": t.steel_t,
                                 "bracing_t": round(br, 4), "cost": key[1] if t.feasible else None,
                                 "violation": None if t.feasible else round(t.violation, 4),
                                 "max_ratio": round(max(t.ratios.values()), 4),
                                 "max_check": max(t.ratios, key=t.ratios.get), "demand_set": self.demand_set})
        return self.cache[idx][0]

    def best_values(self) -> dict:
        """Design-variable values of the swarm best."""
        return {_name(n): v for n, v in self.space.values(self._idx(self.g_x)).items()}

    def predicted_ratio(self) -> float | None:
        """Worst check ratio predicted for the swarm best with the current frozen demands (``None`` if not
        scored).
        """
        hit = self.cache.get(self._idx(self.g_x))
        return hit[1] if hit else None

    def best_case(self) -> DesignCase:
        """The design case of the swarm best."""
        return self.space.case(self._idx(self.g_x))

    def needs_analysis(self) -> bool:
        """True if the swarm is active and its best has not been fully analysed yet."""
        return self.active and self._idx(self.g_x) != self.analysed_idx

    def set_demands(self, analysed: DesignCase, analysis: Analysis) -> None:
        """New frozen demands: re-score every personal best and the swarm best."""
        self.checker = FrozenDemandChecker(analysed, analysis, limit=self.cfg.dcr_limit,
                                           rules=Stage1._rules_from_case(analysed),
                                           max_class=int((analysed.extra.get("checks") or {})
                                                         .get("max_section_class") or 3),
                                           construction=True, stiffener_spacing_mm=self.space.spacing_bounds)
        self.cache.clear()
        self.demand_set += 1
        # First demands: score the initial positions; later refreshes re-score the personal bests.
        first = self.p_key[0][0] == 2
        self.p_key = [self.score(x) for x in (self.x if first else self.p_x)]
        if first:
            self._log(self.p_key)
        i = min(range(len(self.p_key)), key=self.p_key.__getitem__)
        self.g_x, self.g_key = self.p_x[i].copy(), self.p_key[i]

    def step(self) -> None:
        """One PSO iteration: v = w·v + c1·r1·(p − x) + c2·r2·(g − x), clamp v to ±vmax, move, clamp to the
        grid (velocity zeroed at a bound), score every particle and update personal and swarm bests.
        """
        c = self.cfg
        self.iteration += 1
        r1, r2 = self.rng.random(self.x.shape), self.rng.random(self.x.shape)
        self.v = c.inertia * self.v + c.cognitive * r1 * (self.p_x - self.x) + c.social * r2 * (self.g_x - self.x)
        self.v = np.clip(self.v, -self.vmax, self.vmax)
        self.x = np.clip(self.x + self.v, 0, self.top)
        self.v[(self.x == 0) | (self.x == self.top)] = 0.0          # stop at the bounds
        keys = []
        for i, x in enumerate(self.x):
            k = self.score(x)
            keys.append(k)
            if k < self.p_key[i]:
                self.p_x[i], self.p_key[i] = x.copy(), k
                if k < self.g_key:
                    self.g_x, self.g_key = x.copy(), k
        self._log(keys)

    def _log(self, keys: list[tuple]) -> None:
        """Record every particle's rounded position and score at this iteration."""
        for i, (x, k) in enumerate(zip(self.x, keys)):
            self.trajectory.append({"iteration": self.iteration, "candidate": self.label, "particle": i,
                                    **{_name(n): v for n, v in self.space.values(self._idx(x)).items()},
                                    "status": ("feasible", "infeasible", "unscored")[k[0]],
                                    "score": round(float(k[1]), 4), "pbest": round(float(self.p_key[i][1]), 4),
                                    "is_swarm_best": bool(np.array_equal(self._idx(x), self._idx(self.g_x)))})

    def feasible_share(self) -> float:
        """Share of particles whose personal best is feasible."""
        return sum(1 for k in self.p_key if k[0] == 0) / len(self.p_key)


class _Progress:
    """One-line progress bar on stderr; time-weighted (analyses take far longer than iterations)."""

    def __init__(self, rounds: int, iterations: int, t_analysis: float, t_iteration: float):
        """Args: number of planned analysis rounds and iterations, and the expected time of each (s)."""
        self.rounds, self.iterations = rounds, iterations
        self.t_a, self.t_it = t_analysis, t_iteration
        self.done_s, self.t0, self.shown = 0.0, time.perf_counter(), 0.0
        self.label = ""
        self._stop = threading.Event()

    def _show(self, extra_s: float = 0.0, current_s: float = 0.0) -> None:
        """Redraw the bar: done time / (done + expected remaining time), never moving backwards."""
        done = self.done_s + min(extra_s, 0.95 * current_s)
        remaining = self.rounds * self.t_a + self.iterations * self.t_it + (current_s - min(extra_s, 0.95 * current_s))
        self.shown = frac = max(self.shown, done / (done + remaining) if done + remaining > 0 else 1.0)
        bar = "#" * int(30 * frac) + "-" * (30 - int(30 * frac))
        el = time.perf_counter() - self.t0
        sys.stderr.write(f"\r  [{bar}] {100 * frac:5.1f}%  {int(el) // 60:02d}:{int(el) % 60:02d}  {self.label:<44}")
        sys.stderr.flush()

    def analysis(self, label: str, fn):
        """Run ``fn`` (an analysis round) while the bar advances by the expected analysis time."""
        self.rounds = max(0, self.rounds - 1)
        self.label = label
        t0 = time.perf_counter()
        expected = self.t_a

        def tick():
            """Background thread: redraw every 0.5 s while the analysis round runs."""
            while not self._stop.wait(0.5):
                self._show(time.perf_counter() - t0, expected)
        th = threading.Thread(target=tick, daemon=True)
        self._stop.clear()
        th.start()
        try:
            out = fn()
        finally:
            self._stop.set()
            th.join()
        dt = time.perf_counter() - t0
        self.done_s += dt
        self.t_a = dt
        self._show()
        return out

    def skip(self) -> None:
        """An analysis round that was not needed: remove it from the remaining time."""
        self.rounds = max(0, self.rounds - 1)

    def iteration(self, label: str, dt: float) -> None:
        """Account for one finished iteration of ``dt`` seconds and redraw."""
        self.iterations -= 1
        self.done_s += dt
        self.t_it = dt
        self.label = label
        self._show()

    def close(self) -> None:
        """Show 100 % and end the line."""
        self.label, self.shown = "done", 1.0
        self._show()
        sys.stderr.write("\n")


class PSO:
    """Stage II: particle swarm optimization of girder plates, intermediate stiffeners and cross-frames."""

    def __init__(self, costs: UnitCosts, variables: Stage2Variables = PSO_VARIABLES,
                 settings: PSOSettings = PSOSettings()):
        """Args:
            costs: unit costs (steel, rebar, concrete).
            variables: design variables and bounds (default :data:`PSO_VARIABLES`).
            settings: PSO settings.
        """
        self.costs, self.variables, self.settings = costs, variables, settings

    def _fixed_cost(self, r: Stage1Result) -> float:
        """Rebar + concrete cost of a Stage-I candidate (fixed in Stage II, the deck does not change)."""
        return self.costs.rebar_per_t * r.rebar_t + self.costs.concrete_per_m3 * r.concrete_m3

    def _design(self, case: DesignCase, a: Analysis, swarm: _Swarm, iteration: int) -> Design:
        """A :class:`Design` from a full analysis: cost = steel (girders, stiffeners, studs and cross-frames) +
        rebar + concrete; passed = extended verdict PASS; predicted DCR from the previous demands.

        The take-off's structural steel already contains the cross-bracing of the package BOQ when the
        bracing members were designed; it is then split off as ``bracing_t``. Only when the BOQ could not
        quantify it is the optimizer's estimate added instead, so the cross-frames are counted once.
        """
        st, rb, cc = _quantities(a.results)
        boq = _boq_bracing_t(a.results)
        st, br = (st - boq, boq) if boq is not None else (st, swarm.bracing.of(case))
        c = self.costs
        worst = max((r["dcr"] for r in a.results["girder_checks"] if r.get("dcr") is not None), default=float("nan"))
        return Design(case, c.steel_per_t * (st + br) + c.rebar_per_t * rb + c.concrete_per_m3 * cc, st, br, rb, cc,
                      worst, a.results["verdict"]["extended_status"] == "PASS", swarm.label, iteration,
                      swarm.predicted_ratio() if swarm.checker else None, a.results, a.runtime_s, analysis=a)

    def run(self, stage1: Stage1Run, candidates: list[Stage1Result] | None = None, *,
            progress: bool = True) -> PSORun:
        """Optimize the given Stage-I candidates (default: the ``settings.candidates`` cheapest).

        One sub-swarm per candidate. Full analyses run at the iterations of ``analyse_at`` and the last
        ``final_window`` iterations (only for swarms whose best changed); each refreshes that swarm's frozen
        demands. Returns a :class:`PSORun`; ``optimum`` is the cheapest analysed design that passed.
        """
        cfg = self.settings
        t_start = time.perf_counter()
        rng = np.random.default_rng(cfg.seed)
        picks = list(candidates) if candidates is not None else stage1.ranked[:cfg.candidates]
        if not picks:
            raise ValueError("no Stage-I candidate to optimize")
        swarms = [_Swarm(f"n={r.n_girders} d={r.deck_thickness_mm:g}", stage1.stage.design_case(r),
                         self._fixed_cost(r), self.variables, cfg, self.costs, rng) for r in picks]
        n_it = cfg.iterations
        # Iterations after which full analyses run: the analyse_at fractions plus the final window.
        planned = sorted({round(f * n_it) for f in cfg.analyse_at}
                         | set(range(max(0, n_it - cfg.final_window), n_it + 1)))
        checks = dict(swarms[0].space.start.extra.get("checks") or {})
        bar = _Progress(len(planned), n_it, 60.0, 0.03 * cfg.particles * len(swarms))
        analysed: list[Design] = []
        done_at: list[int] = []
        history: list[dict] = []
        errors: list[str] = []                   # analyses that did not complete (candidate dropped)

        def best() -> tuple:
            """Best key over the active swarms."""
            return min((s.g_key for s in swarms if s.active), default=(2, np.inf))

        def analyse(it: int, final: bool) -> None:
            """Full analysis round at iteration ``it`` (see the module docstring for what follows each
            analysis).
            """
            todo = [s for s in swarms if s.needs_analysis()]
            if not todo:
                if progress:
                    bar.skip()
                return
            cases = [s.best_case() for s in todo]
            label = f"analysis {len(done_at) + 1} after it {it} ({len(todo)} design(s))"

            def run_round():
                """Run the analyses of this round (in parallel worker processes)."""
                return analyse_many([c.build().input_dict for c in cases], checks, workers=cfg.workers)
            res = bar.analysis(label, run_round) if progress else run_round()
            done_at.append(it)
            for s, case, a in zip(todo, cases, res):
                if a.status != "COMPLETED":
                    s.active = False                     # analysis error: candidate dropped
                    e = a.error or {}
                    errors.append(f"{s.label}, analysis after it {it}: {e.get('type', 'error')}: "
                                  f"{e.get('message', 'no message')}")
                    continue
                d = self._design(case, a, s, it)
                d.best_before = float(s.g_key[1])
                analysed.append(d)
                s.analysed_idx = s._idx(s.g_x)
                if not d.passed and d.results["deck"]["verdict"].get("status") == "FAIL":
                    s.active = False                     # the deck is fixed in Stage II: cannot pass
                    continue
                if not final:
                    s.set_demands(case, a)
                    d.best_after = float(s.g_key[1])
            feasible = [s.g_key[1] for s in swarms if s.active and s.g_key[0] == 0]
            if feasible and 0 < it and not final:
                for s in swarms:
                    if s.active and s.g_key[0] == 0 and s.g_key[1] > (1 + cfg.prune_margin) * min(feasible):
                        s.active = False

        it, stall, ref, stop = 0, 0, None, "max_iterations"
        while True:
            final = it == n_it or stop == "objective"
            if it in planned or final:
                analyse(it, final)
                ref = best()[1] if best()[0] == 0 else None    # demands changed: new reference
                stall = 0                                     # full patience after every refresh
            if final or not any(s.active for s in swarms):
                break
            t0 = time.perf_counter()
            for s in (s for s in swarms if s.active):
                s.step()
                history.append({"iteration": it + 1, "candidate": s.label, "feasible": s.g_key[0] == 0,
                                "best": s.g_key[1], "feasible_share": round(s.feasible_share(), 3),
                                "demand_set": s.demand_set, "elapsed_s": round(time.perf_counter() - t_start, 1),
                                **s.best_values()})
            it += 1
            b = best()
            if b[0] == 0 and (ref is None or b[1] < ref * (1 - cfg.tol)):
                ref, stall = b[1], 0
            else:
                stall += 1
            # Early stop: no improvement > tol for `patience` iterations, after at least one demand refresh.
            if stall >= cfg.patience and len(done_at) >= 2:   # at least one demand refresh before stopping
                stop = "objective"
            if progress:
                bar.iteration(f"iteration {it}/{n_it}  best " + (f"{b[1]:,.0f}" if b[0] == 0 else "infeasible"),
                              time.perf_counter() - t0)
        if progress:
            bar.close()
        # Only designs whose full analysis passed can be the optimum.
        passed = [d for d in analysed if d.passed]
        status, unresolved = "optimised", []
        if not passed:
            repaired = self._repair(analysed, {s.label: s for s in swarms}, checks, it, progress)
            analysed += repaired
            passed = [d for d in repaired if d.passed]
            status = "repaired" if passed else "not found"
            last = repaired[-1] if repaired else (min(analysed, key=self._repair_rank) if analysed else None)
            unresolved = [] if passed else (last.failures() if last is not None else errors)
        return PSORun(min(passed, key=lambda d: d.cost) if passed else None, analysed, history,
                      [r for s in swarms for r in s.records], done_at, it, stop, time.perf_counter() - t_start,
                      [r for s in swarms for r in s.trajectory], cfg, self.variables, [s.label for s in swarms],
                      status, unresolved)

    # ---- repair ---------------------------------------------------------------------------
    @staticmethod
    def _repair_rank(d: Design) -> tuple:
        """Order of the repair start: a passing deck first (the deck cannot change in Stage II), then a worst
        girder DCR ≤ 1.10, then cost.
        """
        deck_ok = (d.results.get("deck", {}).get("verdict") or {}).get("status") in (None, "PASS")
        return (not deck_ok, not d.max_dcr <= 1.10, d.cost)

    def _repair(self, analysed: list[Design], swarms: dict[str, "_Swarm"], checks: dict, it: int,
                progress: bool) -> list[Design]:
        """Repair the closest analysed design when none passed (see the module docstring).

        Each round: frozen-demand checker on the current design's own full analysis (construction stage
        included); per-check bias = full-analysis DCR / predicted DCR (≥ 1); greedy step-up search
        (:meth:`_repair_search`); full analysis of the result. Stops at the first passing design, when the
        search cannot improve, or after ``repair_analyses`` rounds. Returns the repair analyses.
        """
        cfg = self.settings
        start = [d for d in analysed if d.analysis is not None and d.analysis.demands]
        if cfg.repair_analyses <= 0 or not start:
            return []
        d = min(start, key=self._repair_rank)
        if self._repair_rank(d)[0]:
            return []                                  # every analysed deck fails: not repairable here
        out: list[Design] = []
        for k in range(cfg.repair_analyses):
            swarm = swarms[d.candidate]
            checker = FrozenDemandChecker(d.case, d.analysis, limit=cfg.repair_dcr_limit,
                                          rules=Stage1._rules_from_case(d.case),
                                          max_class=int((d.case.extra.get("checks") or {})
                                                        .get("max_section_class") or 3),
                                          construction=True, stiffener_spacing_mm=swarm.space.spacing_bounds)
            case = self._repair_search(swarm, checker, d)
            if case is None:
                break
            if progress:
                sys.stderr.write(f"  repair analysis {k + 1}/{cfg.repair_analyses} ({d.candidate})\n")
            a = analyse_many([case.build().input_dict], checks, workers=1)[0]
            if a.status != "COMPLETED":
                break
            d = self._design(case, a, swarm, it)
            d.origin = "repair"
            out.append(d)
            if d.passed:
                break
        return out

    def _repair_search(self, swarm: "_Swarm", checker: FrozenDemandChecker, d: Design) -> DesignCase | None:
        """Greedy step-up search from the design ``d`` against its own demands.

        Violation = Σ max(0, bias·DCR − limit) over the code checks + Σ max(0, ratio − 0.999) over the geometric
        rules (the framework checks fail at DCR = 1.00). Each step moves one variable one grid point up (all
        variables strengthen the girder when increased: depth, widths, thicknesses, cross-frames N, stiffener
        panels k) and takes the move with the largest violation drop per added cost. Returns the repaired case,
        or ``None`` if no step reduces the violation or the result equals ``d``.
        """
        cfg, space = self.settings, swarm.space
        full = {f"{c['girder']} {c['check_id']} {c['name']}": c["dcr"] for c in d.results["girder_checks"]
                if c.get("dcr") is not None}
        cache: dict[tuple, tuple[float, Trial]] = {}

        def ev(x: tuple) -> tuple[float, Trial]:
            """Violation and trial of a grid point (cached)."""
            if x not in cache:
                t = checker.evaluate(space.case(x))
                v = 0.0
                for key, r in t.ratios.items():
                    if key.startswith(("girder:", "exterior:")):
                        v += max(0.0, r - 0.999)
                    elif key.startswith("brace:"):          # cross-bracing: only more cross-frames help
                        v += max(0.0, r - BRACE_FAIL_LIMIT)
                    elif not key.startswith("input:"):
                        v += max(0.0, r * bias.get(key, 1.0) - cfg.repair_dcr_limit)
                    else:
                        v += 100.0
                cache[x] = (v, t)
            return cache[x]

        def cost(x: tuple, t: Trial) -> float:
            """Steel cost of a point (girders, stiffeners, studs from the take-off + cross-frames)."""
            return self.costs.steel_per_t * ((t.steel_t or 0.0) + swarm.bracing.of(space.case(x)))

        x0 = space.index_of(d.case)
        predicted = checker.evaluate(d.case).ratios
        bias = {key: max(1.0, full[key] / r) for key, r in predicted.items() if key in full and r and r > 0}
        x = x0
        v, t = ev(x)
        while v > 0 and len(cache) < cfg.repair_evals:
            best = None
            for i in range(len(x)):
                if x[i] + 1 >= len(space.grids[i]):
                    continue
                y = x[:i] + (x[i] + 1,) + x[i + 1:]
                vy, ty = ev(y)
                if ty.steel_t is None or vy >= v - 1e-9:
                    continue
                score = (v - vy) / max(cost(y, ty) - cost(x, t), 1.0)
                if best is None or score > best[0]:
                    best = (score, y, vy, ty)
            if best is None:
                break
            _, x, v, t = best
        return None if x == x0 else space.case(x)
