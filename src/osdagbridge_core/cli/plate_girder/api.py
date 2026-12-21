"""Python API: the same workflow the terminal commands run.

Typical use::

    from osdagbridge_core.cli.plate_girder import api
    wf = api.run_all("bridge.yaml")              # design + results + plots + reports
    print(wf.exit_status, wf.run_dir)
    wf.results["verdict"]["extended_status"]

    built = api.validate("bridge.yaml")          # build + validate the input only
    run = api.design_only(built.input_dict)      # DesignRun with the live bridge object

Workflow of :func:`run_all` (one run folder per call)::

    config (YAML/JSON/.osi/dict/DesignCase) --load_config--> LoadedConfig
        --build_input--> BuiltInput (input_dict + provenance + assumptions)
        --run_design / run_design_isolated--> DesignRun (live PlateGirderBridge after design())
        --extract_results--> results dict --> results.json, summary.txt, csv/
        --plots / report--> plots/*.png, report/design_summary.html, report/design_report.pdf
        --> manifest.json (file list with SHA-256)

Called by: :mod:`.app` (terminal commands) and user scripts. The optimizer's full analyses
(``optimizer/analysis.py``) call :func:`.session.run_design` and :func:`.results.extract_results` directly
instead.
Core touchpoints: none directly; all core access goes through :mod:`.session`, :mod:`.results`,
:mod:`~osdagbridge_core.cli.plate_girder.plots` and :mod:`.report`.
"""
from __future__ import annotations

import datetime as _dt
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from . import __version__
from . import plots as plotting
from . import report as reporting
from .config import LoadedConfig, load_config
from .errors import DesignExecutionError, EnvironmentProblem
from .input_builder import BuiltInput, build_input
from .io_utils import read_json, stable_hash, to_jsonable, utc_timestamp, write_csv, write_json
from .results import extract_results, flat_tables, overall_exit_status, summary_text
from .session import DesignRun, osdag_core_available, run_design, run_design_isolated

ConfigSource = str | os.PathLike | Mapping[str, Any] | LoadedConfig   # or a model.DesignCase


@dataclass
class WorkflowResult:
    """Everything one :func:`run_all` call produced.

    Attributes:
        run_dir: output folder of this run.
        exit_status: ``PASS`` | ``FAIL`` | ``INCOMPLETE`` | ``ERROR`` (from
            :func:`.results.overall_exit_status`).
        results: the results dictionary also written to ``results.json``.
        files: ``{label: path}`` of every file written (also listed in ``manifest.json``).
        run: the in-process :class:`.session.DesignRun` (``None`` with ``isolate=True``).
        built: the :class:`.input_builder.BuiltInput` that was analysed.
        messages: non-fatal notes (e.g. a PDF report that could not be produced).
    """
    run_dir: Path
    exit_status: str                       # PASS | FAIL | INCOMPLETE | ERROR
    results: dict
    files: dict[str, str] = field(default_factory=dict)
    run: DesignRun | None = None
    built: BuiltInput | None = None
    messages: list[str] = field(default_factory=list)


def _as_config(source: ConfigSource) -> LoadedConfig:
    """Normalise any accepted configuration source to a :class:`.config.LoadedConfig`.

    A ``LoadedConfig`` is returned unchanged; a :class:`.model.DesignCase` (anything with ``to_config()``)
    is converted to its configuration dictionary first; paths and mappings go through
    :func:`.config.load_config`.
    """
    if isinstance(source, LoadedConfig):
        return source
    if hasattr(source, "to_config"):            # model.DesignCase
        return load_config(source.to_config())
    return load_config(source)


def validate(source: ConfigSource) -> BuiltInput:
    """Load the configuration and build + validate the input dictionary (no analysis)."""
    return build_input(_as_config(source))


def design_only(input_dict: dict, **kwargs) -> DesignRun:
    """Run the existing pipeline on an already built input dictionary."""
    return run_design(input_dict, **kwargs)


def _slug(text: str) -> str:
    """File-system-safe lower-case slug of ``text`` (max 40 characters; ``"bridge"`` if empty)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()[:40] or "bridge"


def resolve_run_dir(cfg: LoadedConfig, override: str | os.PathLike | None) -> Path:
    """Output folder for a run.

    Priority: ``override`` argument (``--out``) > ``output.dir`` in the configuration > the default
    ``osdagbridge_runs/{project_slug}_{timestamp}``. ``{project_slug}`` and ``{timestamp}`` are filled in;
    relative paths are taken from the current working directory. The folder is not created here.
    """
    pattern = str(override or (cfg.data.get("output") or {}).get("dir") or "osdagbridge_runs/{project_slug}_{timestamp}")
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(pattern.format(project_slug=_slug(cfg.project_name), timestamp=stamp))
    if not path.is_absolute():
        base = Path.cwd()
        path = base / path
    return path


def _git_commit(root: Path) -> str | None:
    """Commit hash of the repository at ``root`` (``git rev-parse HEAD``), or ``None`` if git is unavailable."""
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def config_meta(cfg: LoadedConfig, built: BuiltInput) -> dict:
    """Provenance block stored under ``results["config"]``.

    Records project name, source file, configuration kind, hashes of the configuration and of the built
    input dictionary (so two runs can be compared), design mode, CLI/Python/platform versions, the
    repository commit and a UTC timestamp.
    """
    from .integrity import repo_root
    return {
        "project_name": cfg.project_name,
        "source": str(cfg.source) if cfg.source else None,
        "kind": cfg.kind,
        "config_hash": stable_hash(cfg.data),
        "input_hash": stable_hash(built.input_dict),
        "design_mode": built.mode,
        "cli_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "repo_commit": _git_commit(repo_root()),
        "created": utc_timestamp(),
    }


def run_all(source: ConfigSource, *, out_dir: str | os.PathLike | None = None, plots: bool | None = None,
            html: bool | None = None, pdf: bool | None = None, csv: bool | None = None,
            echo: bool = False, isolate: bool = False, progress: Callable[[str], None] | None = None,
            stop_after_results: bool = False) -> WorkflowResult:
    """Build → design → results (→ plots → reports). ``stop_after_results`` = the ``design`` command.

    Steps:
        1. load the configuration and build the input dictionary (:func:`.input_builder.build_input`);
        2. write ``config.normalized.json``, ``input_dict.json`` and ``input_provenance.csv``;
        3. stop early with :class:`.errors.EnvironmentProblem` if osdag_core (cross-bracing and
           end-diaphragm member design) is not importable, instead of failing at the end of the analysis;
        4. run the package pipeline, in this process (:func:`.session.run_design`) or in a child process
           (:func:`.session.run_design_isolated`, ``isolate=True``);
        5. extract results, write ``results.json``, ``summary.txt`` and the CSV tables;
        6. unless ``stop_after_results``: analysis figures (need the live bridge object), results plots,
           ``state.pkl``, HTML summary and the package's PDF report;
        7. write ``manifest.json``.

    Keyword arguments that are ``None`` fall back to the ``output:`` section of the configuration.

    Raises:
        DesignExecutionError: the package pipeline raised (``error.json`` is written in the run folder).
        EnvironmentProblem: osdag_core is not installed.
    """
    cfg = _as_config(source)
    built = build_input(cfg)
    outcfg = cfg.data.get("output") or {}
    run_dir = resolve_run_dir(cfg, out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    meta = config_meta(cfg, built)

    # Inputs first, so a failed design still leaves a reproducible record in the run folder.
    files["config"] = str(write_json(run_dir / "config.normalized.json", cfg.data))
    files["input_dict"] = str(write_json(run_dir / "input_dict.json", built.input_dict))
    files["provenance"] = str(write_csv(run_dir / "input_provenance.csv",
                                        [{**p, "value": to_jsonable(p["value"])} for p in built.provenance],
                                        ["key", "value", "source"]))
    log_path = run_dir / "run.log"
    checks_cfg = cfg.data.get("checks") or {}
    analysis_cfg = cfg.data.get("analysis") or {}
    if not osdag_core_available():
        # fail before a ~1 min analysis instead of at the cross-bracing member design
        raise EnvironmentProblem(
            "osdag_core is not importable; it is required for the cross-bracing and end-diaphragm member design",
            hint="Install Osdag in this environment (conda install -c osdag osdag).")

    # Isolated mode: the design runs in a fresh child process (clean OpenSees state); only the
    # JSON-serialisable results come back, not the bridge object.
    if isolate:
        payload = run_design_isolated(built.input_dict, checks_cfg=checks_cfg, log_path=str(log_path),
                                      dump_json=bool(analysis_cfg.get("dump_json")))
        if payload.get("status") != "COMPLETED":
            err = payload.get("error") or {}
            raise DesignExecutionError(f"Design failed in isolated process: {err.get('type')}: {err.get('message')}",
                                       stage=err.get("stage"), traceback_text=err.get("traceback", ""),
                                       hint=f"see {log_path}")
        results = payload["results"]
        results["config"] = meta
        results["assumptions"] = list(built.assumptions)
        run = None
    else:
        run = run_design(built.input_dict, log_path=log_path, echo=echo, progress=progress,
                         dump_json=bool(analysis_cfg.get("dump_json")))
        files["log"] = str(log_path)
        if not run.completed:
            write_json(run_dir / "error.json", run.error)
            raise DesignExecutionError(
                f"OsdagBridge design pipeline raised {run.error['type']}: {run.error['message']}",
                stage=run.error.get("stage"), traceback_text=run.error.get("traceback", ""),
                details=[f"failed in stage: {run.error.get('stage')}", f"log: {log_path}",
                         f"traceback: {run_dir / 'error.json'}"])
        results = extract_results(run, checks_cfg=checks_cfg, built=built, config_meta=meta)

    status = overall_exit_status(results)
    files["results"] = str(write_json(run_dir / "results.json", results))
    (run_dir / "summary.txt").write_text(summary_text(results), encoding="utf-8")
    files["summary"] = str(run_dir / "summary.txt")
    if csv if csv is not None else outcfg.get("csv", True):
        for name, rows in flat_tables(results).items():
            files[f"csv:{name}"] = str(write_csv(run_dir / "csv" / f"{name}.csv", rows))

    wf = WorkflowResult(run_dir=run_dir, exit_status=status, results=results, files=files, run=run, built=built)
    if stop_after_results:
        _write_manifest(wf)
        return wf

    figures: dict[str, bytes] = {}
    plot_files: dict[str, str] = {}
    if plots if plots is not None else outcfg.get("plots", True):
        if run is not None:
            # Analysis figures (BMD/SFD/deflection/grillage) are produced by the package's plot generator
            # from the live bridge object.
            figures = plotting.capture_analysis_figures(run.bridge)
            plot_files.update({Path(p).name: p for p in plotting.save_figure_bytes(figures, run_dir / "plots").values()})
        else:
            wf.messages.append("analysis plots need an in-process run (not --isolate)")
        plot_files.update(plotting.make_result_plots(results, run_dir / "plots"))
        files.update({f"plot:{k}": v for k, v in plot_files.items()})

    if run is not None and outcfg.get("save_state", True):
        note = reporting.save_state(run.bridge, run_dir / "state.pkl", figures)
        if note:
            wf.messages.append(note)
        else:
            files["state"] = str(run_dir / "state.pkl")

    if html if html is not None else outcfg.get("html_report", True):
        files["html_report"] = str(reporting.html_report(results, plot_files, run_dir / "report" / "design_summary.html",
                                                         built_notes=built.notes))
    if (pdf if pdf is not None else outcfg.get("pdf_report", True)) and run is not None:
        try:
            res = reporting.pdf_report(run.bridge, cfg.data.get("project") or {}, run_dir / "report",
                                       sections=outcfg.get("report_sections"), figures=figures)
            if res.get("pdf"):
                files["pdf_report"] = res["pdf"]
            if res.get("tex"):
                files["tex_report"] = res["tex"]
            if res.get("note"):
                wf.messages.append(res["note"])
        except Exception as exc:  # noqa: BLE001 - report generation must not hide the design result
            wf.messages.append(f"PDF report failed: {type(exc).__name__}: {exc}")
    _write_manifest(wf)
    return wf


def _write_manifest(wf: WorkflowResult) -> None:
    """Write ``manifest.json``: every file of the run with its relative path and SHA-256, plus status and
    messages.
    """
    from .io_utils import file_sha256
    entries = {}
    for k, p in wf.files.items():
        if p and Path(p).is_file():
            entries[k] = {"path": os.path.relpath(p, wf.run_dir), "sha256": file_sha256(p)}
    write_json(wf.run_dir / "manifest.json", {"exit_status": wf.exit_status, "files": entries,
                                              "messages": wf.messages, "created": utc_timestamp()})


# ---------------------------------------------------------------------------
# Working with a saved run directory
# ---------------------------------------------------------------------------


def load_run(run_dir: str | os.PathLike) -> dict:
    """Load ``results.json`` from a run folder (or from the given file path).

    Raises ``FileNotFoundError`` if the folder has no ``results.json`` (the design was never run there).
    """
    p = Path(run_dir)
    if p.is_file():
        return read_json(p)
    if not (p / "results.json").exists():
        raise FileNotFoundError(f"{p} does not contain results.json (run 'design' or 'all' first)")
    return read_json(p / "results.json")


def replot(run_dir: str | os.PathLike) -> dict[str, str]:
    """Re-draw the results plots of a saved run into ``<run_dir>/plots`` (no analysis needed)."""
    run_dir = Path(run_dir)
    return plotting.make_result_plots(load_run(run_dir), run_dir / "plots")


def rereport(run_dir: str | os.PathLike, *, pdf: bool = True, html: bool = True) -> dict[str, Any]:
    """Re-create the HTML summary and/or PDF report of a saved run.

    The HTML summary needs only ``results.json``; the PDF report needs ``state.pkl`` (the pickled bridge
    object, see :func:`.report.save_state`) because the package's report generator reads the bridge object.
    """
    run_dir = Path(run_dir)
    results = load_run(run_dir)
    out: dict[str, Any] = {}
    plots = {p.name: str(p) for p in (run_dir / "plots").glob("*.png")} if (run_dir / "plots").exists() else {}
    if html:
        out["html"] = str(reporting.html_report(results, plots, run_dir / "report" / "design_summary.html"))
    if pdf:
        state = run_dir / "state.pkl"
        if not state.exists():
            out["pdf_note"] = "state.pkl missing — re-run 'all' to produce the PDF report"
        else:
            cfg = read_json(run_dir / "config.normalized.json") if (run_dir / "config.normalized.json").exists() else {}
            out.update(reporting.pdf_report_from_state(state, cfg.get("project") or {}, run_dir / "report",
                                                       sections=(cfg.get("output") or {}).get("report_sections")))
    return out
