"""Headless execution of the existing OsdagBridge design pipeline.

``PlateGirderBridge`` (core) contains no Qt code; the GUI merely calls
``set_input(input_dict)`` and ``design()`` on a worker thread
(``template_page.common_design_func``). This module does the same, adding what
a non-interactive run needs:

* an independent deep copy of the input dictionary (the caller's dictionary is
  never mutated — ``design()`` converts girder dimensions to metres in place);
* per-stage timing and the stage in which an exception occurred (through a thin
  subclass that wraps the package's own ``_run_stage``; no behaviour changes);
* capture of everything the pipeline prints and logs (``bridge_logger``
  callbacks + stdout/stderr) into a log file, with configurable console echo;
* a clear distinction between "the design ran" and "the software failed";
* optional execution in a fresh child process (OpenSees is a process-global
  singleton, so independent runs — e.g. optimizer candidates — must not share
  a process if they could run concurrently).

Called by: :func:`.api.run_all` (step 3: ``run_design`` or ``run_design_isolated``;
``osdag_core_available``), :func:`.api.design_only`, ``cmd_doctor`` in :mod:`.app` (``environment_report``),
and the optimizer (:mod:`osdagbridge_core.optimizer.analysis` calls ``run_design`` inside a spawned worker
process).
Core touchpoints: ``plate_girder.plategirderbridge.PlateGirderBridge`` (subclassed, not modified:
``set_input`` + ``design()`` run the complete package pipeline, including the osdag_core design of the
cross-bracing and end-diaphragm members) and ``core.utils.logger.bridge_logger`` (a callback is added for
the duration of the run and removed afterwards).

Run sequence of :func:`run_design`::

    deep-copy input -> open log (append mode) -> HeadlessPlateGirderBridge()
    -> bridge_logger.add_callback(_on_log)
    -> [stdout/stderr -> _Tee -> log; fd 1/2 -> log]  set_input(copy); design()
    -> status COMPLETED or ERROR {type, message, stage, traceback}
    -> stage timings + log records + safe/unsafe verdict line -> DesignRun
"""
from __future__ import annotations

import contextlib
import copy
import io
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TextIO

from .errors import EnvironmentProblem
from .io_utils import utc_timestamp


@dataclass
class StageRecord:
    """Timing and outcome of one package design stage (from ``HeadlessPlateGirderBridge._run_stage``)."""
    stage: str
    name: str
    seconds: float
    status: str               # "ok" | "error"
    error: str | None = None


@dataclass
class DesignRun:
    """Outcome of one execution of ``PlateGirderBridge.design()``."""

    status: str                                   # "COMPLETED" | "ERROR"
    submitted_input: dict
    bridge: Any = None                            # PlateGirderBridge (None in isolated runs)
    stages: list[StageRecord] = field(default_factory=list)
    runtime_s: float = 0.0
    started_at: str = ""
    log_records: list[dict] = field(default_factory=list)
    log_path: str | None = None
    error: dict | None = None                     # {type, message, stage, traceback}
    is_safe_reported: bool | None = None          # bridge_logger.final_verdict(...) as logged

    @property
    def completed(self) -> bool:
        """True if ``design()`` returned without an exception (says nothing about PASS/FAIL)."""
        return self.status == "COMPLETED"

    def stage_table(self) -> list[dict]:
        """The stage records as a list of plain dictionaries (for JSON and the reports)."""
        return [s.__dict__ for s in self.stages]


class _Tee(io.TextIOBase):
    """Write to a log file and (optionally) to the original stream."""

    def __init__(self, logfile: TextIO | None, echo: TextIO | None):
        """``logfile``: file to write everything to; ``echo``: optional console stream to copy to."""
        self.logfile, self.echo = logfile, echo

    def write(self, s: str) -> int:  # type: ignore[override]
        """Write ``s`` to the log file and, if set, the echo stream (non-encodable characters replaced)."""
        if self.logfile is not None and not self.logfile.closed:
            self.logfile.write(s)
        if self.echo is not None:
            try:
                self.echo.write(s)
            except UnicodeEncodeError:
                self.echo.write(s.encode("ascii", "replace").decode("ascii"))
        return len(s)

    def flush(self) -> None:  # type: ignore[override]
        """Flush both targets."""
        for f in (self.logfile, self.echo):
            if f is not None and not getattr(f, "closed", False):
                f.flush()

    # --- the text-stream API that third-party code expects from sys.stdout ---------------
    @property
    def encoding(self) -> str:  # some libraries query this
        """Always ``"utf-8"`` (queried by some libraries)."""
        return "utf-8"

    @property
    def errors(self) -> str:
        """Always ``"replace"``."""
        return "replace"

    def reconfigure(self, *args, **kwargs) -> None:
        """No-op. ``core/utils/connect.py`` calls ``sys.stdout.reconfigure(encoding="utf-8")`` on
        Windows at import time; the log file is already UTF-8, so nothing needs changing."""

    def isatty(self) -> bool:  # type: ignore[override]
        """``False``: not a terminal (stops libraries from writing colour codes or progress bars)."""
        return False

    def writable(self) -> bool:  # type: ignore[override]
        """``True``."""
        return True

    def fileno(self) -> int:  # type: ignore[override]
        """Descriptor of the log file (or the echo stream); raises ``UnsupportedOperation`` if neither exists."""
        target = self.logfile if self.logfile is not None else self.echo
        if target is None:
            raise io.UnsupportedOperation("fileno")
        return target.fileno()


def _import_backend():
    """Import the backend lazily and translate missing dependencies into a clear error."""
    try:
        from osdagbridge_core.core.bridge_types.plate_girder.plategirderbridge import PlateGirderBridge
        from osdagbridge_core.core.utils.logger import bridge_logger
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on environment
        raise EnvironmentProblem(
            f"Cannot import the OsdagBridge backend: missing module {exc.name!r}",
            hint="Activate the osdagbridge conda environment (environment.yml) — openseespy, xarray, "
                 "ospgrillage dependencies and osdag_core are required for a design run.") from exc
    return PlateGirderBridge, bridge_logger


def _make_headless_class():
    """Create ``HeadlessPlateGirderBridge``, a subclass of the package's ``PlateGirderBridge`` that records
    per-stage timing and the stage of a failure. Built at call time so the
    backend is imported only when a design is actually run. Returns ``(class, bridge_logger)``.
    """
    PlateGirderBridge, bridge_logger = _import_backend()

    class HeadlessPlateGirderBridge(PlateGirderBridge):
        """``PlateGirderBridge`` + stage timing. All engineering behaviour is inherited unchanged."""

        def __init__(self) -> None:
            """Initialise the package bridge plus the CLI's stage records."""
            super().__init__()
            self.cli_stage_records: list[StageRecord] = []
            self.cli_current_stage: str | None = None

        def _run_stage(self, stage_num, func, *args, **kwargs):  # noqa: D401 - wraps base method
            """Wrap the package's ``_run_stage``: note the current stage, time it, and record ``ok`` or
            ``error`` (the exception is re-raised unchanged).
            """
            name = bridge_logger._stage_name(stage_num) if hasattr(bridge_logger, "_stage_name") else str(stage_num)
            self.cli_current_stage = f"{stage_num} {name}"
            t0 = time.perf_counter()
            try:
                result = super()._run_stage(stage_num, func, *args, **kwargs)
            except BaseException as exc:
                self.cli_stage_records.append(StageRecord(str(stage_num), name, time.perf_counter() - t0,
                                                          "error", f"{type(exc).__name__}: {exc}"))
                raise
            self.cli_stage_records.append(StageRecord(str(stage_num), name, time.perf_counter() - t0, "ok"))
            return result

    return HeadlessPlateGirderBridge, bridge_logger


@contextlib.contextmanager
def _native_output_to(logfile):
    """Redirect the process-level stdout/stderr file descriptors (1, 2) to ``logfile``.

    OpenSees (C++) and child processes write to the descriptors directly, bypassing
    ``sys.stdout``; without this their output floods the terminal. Restored on exit.
    Silently does nothing where descriptors cannot be duplicated (e.g. some notebooks).
    """
    saved: list[tuple[int, int]] = []
    try:
        logfile.flush()
        for fd in (1, 2):
            try:
                for stream in (sys.__stdout__, sys.__stderr__):
                    if stream is not None:
                        stream.flush()
                saved.append((fd, os.dup(fd)))
                os.dup2(logfile.fileno(), fd)
            except (OSError, ValueError, AttributeError):
                pass
        yield
    finally:
        for fd, dup in saved:
            try:
                os.dup2(dup, fd)
                os.close(dup)
            except OSError:
                pass


def osdag_core_available() -> bool:
    """True if the ``osdag_core`` package (cross-bracing and end-diaphragm member design) can be imported."""
    import importlib.util
    try:
        return importlib.util.find_spec("osdag_core") is not None
    except (ImportError, ValueError):
        return False


def run_design(input_dict: dict, *, log_path: str | os.PathLike | None = None, echo: bool = False,
               dump_json: bool = False, progress: Callable[[str], None] | None = None,
               capture_native_output: bool = True) -> DesignRun:
    """Run the complete existing design pipeline headlessly (in this process).

    Args:
        input_dict: complete input dictionary (e.g. from :func:`.input_builder.build_input`).
        log_path: file receiving everything the pipeline prints or logs.
        echo: also echo the pipeline's own output to the console (very verbose).
        dump_json: forwarded to ``PlateGirderBridge.dump_json`` (writes ``tools/*.json`` in the repository).
        progress: callback receiving short stage messages. It is called while stdout/stderr (and, with
            ``capture_native_output``, file descriptors 1 and 2) point to the log, so it must write to a
            stream opened *before* the call (the CLI uses a duplicate of the terminal's stderr descriptor).
        capture_native_output: with a log file and ``echo=False``, also redirect descriptors 1 and 2 so
            OpenSees/C++ and subprocess output goes to the log.

    Returns:
        A :class:`DesignRun`; ``status`` is ``COMPLETED`` or ``ERROR`` (with the failed stage and traceback).
    """
    HeadlessBridge, bridge_logger = _make_headless_class()
    submitted = copy.deepcopy(input_dict)
    run = DesignRun(status="ERROR", submitted_input=submitted, started_at=utc_timestamp())

    records: list[dict] = []

    def _on_log(msg: str, level: str) -> None:
        """``bridge_logger`` callback: store the message, write it to the log file and pass stage, verdict,
        warning and error lines to ``progress``. GUI progress-bar ticks are ignored.
        """
        if level == "progress":            # GUI progress-bar ticks ("__progress__N")
            return
        records.append({"t": time.time(), "level": level, "message": str(msg)})
        if logfile is not None and not logfile.closed:
            logfile.write(f"[bridge_logger:{level}] {msg}\n")
        if progress is not None:
            text = str(msg).strip()
            upper = text.upper()
            if "STAGE" in upper or "VERDICT" in upper or level in ("warning", "error"):
                progress(text)

    logfile = None
    if log_path:
        open(log_path, "w", encoding="utf-8").close()          # truncate
        # O_APPEND: Python-level and descriptor-level writers (OpenSees, subprocesses) both
        # append at the end of the file instead of overwriting each other.
        logfile = open(log_path, "a", encoding="utf-8", buffering=1)
    if log_path:
        run.log_path = str(log_path)
    bridge = HeadlessBridge()
    bridge.dump_json = bool(dump_json)
    run.bridge = bridge
    # Removed again in the finally block, so repeated runs in one process do not stack callbacks.
    bridge_logger.add_callback(_on_log)
    t0 = time.perf_counter()
    out_tee = _Tee(logfile, sys.__stdout__ if echo else None)
    err_tee = _Tee(logfile, sys.__stderr__ if echo else None)
    try:
        native = (_native_output_to(logfile) if (logfile is not None and capture_native_output and not echo)
                  else contextlib.nullcontext())
        with native, contextlib.redirect_stdout(out_tee), contextlib.redirect_stderr(err_tee):
            bridge.set_input(copy.deepcopy(submitted))
            bridge.design()
        run.status = "COMPLETED"
    except Exception as exc:  # the pipeline's own errors — classified, never swallowed
        run.error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "stage": getattr(bridge, "cli_current_stage", None),
            "traceback": traceback.format_exc(),
        }
    finally:
        run.runtime_s = time.perf_counter() - t0
        bridge_logger.remove_callback(_on_log)
        run.stages = list(getattr(bridge, "cli_stage_records", []))
        run.log_records = records
        for r in records:
            m = r["message"].upper()
            if "DESIGN COMPLETED SUCCESSFULLY" in m:
                run.is_safe_reported = True
            elif "UNSAFE DESIGN" in m:
                run.is_safe_reported = False
        if logfile is not None:
            logfile.flush()
            logfile.close()
    return run


# ---------------------------------------------------------------------------
# Isolated (child-process) execution
# ---------------------------------------------------------------------------


def _isolated_worker(input_dict: dict, options: dict, queue) -> None:  # pragma: no cover - child process
    """Child-process body of :func:`run_design_isolated`: run the design, extract the results and put ``("ok",
    payload)`` or ``("crash", error)`` on ``queue``.
    """
    try:
        run = run_design(input_dict, log_path=options.get("log_path"), echo=False,
                         dump_json=options.get("dump_json", False))
        payload: dict = {"status": run.status, "runtime_s": run.runtime_s, "error": run.error,
                         "stages": run.stage_table(), "started_at": run.started_at,
                         "log_records": run.log_records, "log_path": run.log_path}
        if run.completed:
            from .results import extract_results
            payload["results"] = extract_results(run, checks_cfg=options.get("checks") or {})
        queue.put(("ok", payload))
    except BaseException as exc:
        queue.put(("crash", {"type": type(exc).__name__, "message": str(exc),
                             "traceback": traceback.format_exc()}))


def run_design_isolated(input_dict: dict, *, checks_cfg: dict | None = None, log_path: str | None = None,
                        timeout_s: float | None = None, dump_json: bool = False) -> dict:
    """Run one design in a fresh *spawned* child process and return extracted results.

    The returned dictionary has keys ``status`` (COMPLETED | ERROR | TIMEOUT | CRASH),
    ``runtime_s``, ``error``, ``stages`` and (when completed) ``results``. The bridge
    object itself cannot cross the process boundary, so plots and the PDF report
    are not available from an isolated run; use :func:`run_design` for those.
    """
    # spawn (not fork): the child starts a fresh interpreter, so it gets its own OpenSees instance.
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_isolated_worker,
                       args=(input_dict, {"checks": checks_cfg or {}, "log_path": log_path,
                                          "dump_json": dump_json}, queue),
                       daemon=False)   # non-daemonic: the pipeline itself starts a process pool
    t0 = time.perf_counter()
    proc.start()
    try:
        kind, payload = queue.get(timeout=timeout_s)
    except Exception:
        proc.terminate()
        proc.join(5)
        return {"status": "TIMEOUT" if timeout_s else "CRASH", "runtime_s": time.perf_counter() - t0,
                "error": {"type": "Timeout" if timeout_s else "NoResult",
                          "message": f"no result within {timeout_s} s" if timeout_s else "child produced no result",
                          "exitcode": proc.exitcode}}
    proc.join(30)
    if kind == "crash":
        return {"status": "CRASH", "runtime_s": time.perf_counter() - t0, "error": payload}
    return payload


def environment_report() -> dict[str, Any]:
    """Which runtime dependencies of a design run are importable (used by ``doctor``)."""
    import importlib
    import shutil

    mods = {}
    for name in ("numpy", "scipy", "pandas", "matplotlib", "xarray", "openseespy.opensees", "opsvis",
                 "ospgrillage", "osdag_core", "yaml", "PIL", "PySide6", "osdag_latex_env"):
        try:
            m = importlib.import_module(name)
            ver = getattr(m, "__version__", "")
            mods[name] = {"ok": True, "version": ver if isinstance(ver, str) else ""}
        except Exception as exc:  # noqa: BLE001 - report everything
            mods[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": sys.platform,
        "modules": mods,
        "pdflatex": shutil.which("pdflatex"),
        "package_path": str(Path(__file__).resolve().parents[2]),
    }
