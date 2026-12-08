"""Full OsdagBridge analyses for Stage II, each in a fresh spawned process.

OpenSees holds one global model per process, so every analysis runs in its own
child process (``max_tasks_per_child=1``); several can run in parallel. A child
runs the full existing pipeline through the CLI session (including the osdag_core
cross-bracing member design) and returns

* ``results`` — the CLI's structured results (every check, verdicts, quantities);
* ``demands`` — the per-girder demand envelopes the package's girder checks used, so the
  section can be re-checked against them without a new analysis. With the grillage engine
  (``ospgrillage``) they are re-extracted with the package's own
  ``_extract_demands_from_result_data``; with the ``setu`` engine they are the envelopes the
  engine itself passed to the designer (``bridge.grillage_model.per_girder_demands``), as
  setu provides no grillage ``result_data``.

Nothing is written to disk; the pipeline log goes to a temporary file whose tail is
returned only when the run fails.

Called by: :mod:`.pso` (full analyses of the swarm bests and of the repair).
Calls (in the child process): :func:`osdagbridge_core.cli.plate_girder.session.run_design`,
:func:`osdagbridge_core.cli.plate_girder.results.extract_results`.
Core touchpoints: ``plate_girder.designer`` (``BridgeConfig.from_plate_girder_bridge``,
``_extract_demands_from_result_data``, ``DemandEnvelope``); the package's cross-bracing member design
reaches osdag_core.
"""
from __future__ import annotations

import multiprocessing as mp
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Analysis-engine input of the package's opensees_optimization branch (``utils.common.KEY_ANALYSIS_ENGINE`` /
# ``ENGINE_SETU``); written out so this module also imports on package versions without it.
ANALYSIS_ENGINE_KEY = "analysis.engine"
ENGINE_SETU = "setu"


@dataclass
class Analysis:
    """Outcome of one full analysis: status (COMPLETED / ERROR), wall time, the CLI results dictionary, the
    per-girder demand envelopes and, on failure, the error with the tail of the pipeline log.
    """
    status: str                       # COMPLETED | ERROR
    runtime_s: float
    results: dict | None = None
    demands: dict | None = None       # {girder: DemandEnvelope}
    error: dict | None = field(default=None, repr=False)


def _worker(input_dict: dict, checks_cfg: dict) -> dict:  # pragma: no cover - runs in a child process
    """Child-process body: run the full design via the CLI session, then return a picklable payload with the
    CLI results and the demand envelopes (as dictionaries) or the error. The log lives in a temporary folder
    that is deleted afterwards.
    """
    from osdagbridge_core.cli.plate_girder.results import extract_results
    from osdagbridge_core.cli.plate_girder.session import run_design
    from osdagbridge_core.core.bridge_types.plate_girder.designer import (
        BridgeConfig, _extract_demands_from_result_data)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "run.log"
        try:
            run = run_design(input_dict, log_path=log)
            if not run.completed:
                tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:] if log.exists() else []
                return {"status": "ERROR", "runtime_s": time.perf_counter() - t0,
                        "error": dict(run.error or {}, log_tail=tail)}
            b = run.bridge
            if b.input_dict.get(ANALYSIS_ENGINE_KEY) == ENGINE_SETU:
                # setu hands the designer its own demand envelopes; it has no grillage result_data to re-extract from
                demands = dict(b.grillage_model.per_girder_demands)
            else:
                demands, _ = _extract_demands_from_result_data(BridgeConfig.from_plate_girder_bridge(b),
                                                               b._deflections_cache, b.result_data)
            return {"status": "COMPLETED", "runtime_s": time.perf_counter() - t0,
                    "results": extract_results(run, checks_cfg=checks_cfg),
                    "demands": {g: asdict(e) for g, e in demands.items()}}
        except BaseException as exc:
            return {"status": "ERROR", "runtime_s": time.perf_counter() - t0,
                    "error": {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}}


def analyse_many(input_dicts: list[dict], checks_cfg: dict, *, workers: int = 1) -> list[Analysis]:
    """Analyse several inputs, ``workers`` at a time, each in a fresh process."""
    from osdagbridge_core.core.bridge_types.plate_girder.designer import DemandEnvelope
    if not input_dicts:
        return []
    ctx = mp.get_context("spawn")
    # max_tasks_per_child=1: a fresh process per analysis (one OpenSees model per process). No more workers
    # than inputs.
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(input_dicts))), mp_context=ctx,
                             max_tasks_per_child=1) as pool:
        payloads = list(pool.map(_worker, input_dicts, [checks_cfg] * len(input_dicts)))
    out = []
    for p in payloads:
        dem = {g: DemandEnvelope(**d) for g, d in (p.get("demands") or {}).items()} or None
        out.append(Analysis(p["status"], p["runtime_s"], p.get("results"), dem, p.get("error")))
    return out
