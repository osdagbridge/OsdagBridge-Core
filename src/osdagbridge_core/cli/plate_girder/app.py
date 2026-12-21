"""Terminal front end: ``python -m osdagbridge_core.cli.plate_girder <command> ...``.

Commands
--------
validate  CONFIG          build + validate the input dictionary, no analysis
design    CONFIG          run the design; write results.json, CSV tables, summary
all       CONFIG          design + plots + HTML/PDF reports
results   RUN_DIR         print / re-export results of a saved run
plot      RUN_DIR         regenerate the results plots of a saved run
report    RUN_DIR         regenerate the HTML/PDF reports of a saved run
template                  write an annotated example configuration
keys      [PATTERN]       search package input keys (for ``overrides:``) or print the config schema
doctor                    check the runtime environment
integrity snapshot|verify prove the original OsdagBridge files are unchanged

Exit codes: 0 pass · 1 design checks fail · 2 invalid input · 3 pipeline error ·
4 environment problem · 5 integrity violation (see ``errors.ExitCode``).

Called by: ``__main__.py`` (``main``). Every ``cmd_*`` function calls one function of :mod:`.api` (or
:mod:`.config`, :mod:`.keys`, :mod:`.integrity`, :mod:`.session` for ``doctor``) and maps its outcome to an
exit code. Core touchpoints: none directly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .errors import CLIError, ExitCode

_STATUS_TO_EXIT = {"PASS": ExitCode.OK, "FAIL": ExitCode.DESIGN_FAILED, "INCOMPLETE": ExitCode.DESIGN_FAILED,
                   "ERROR": ExitCode.EXECUTION_ERROR}


def _err(msg: str) -> None:
    """Print a message to standard error."""
    print(msg, file=sys.stderr)


def _progress_printer(verbosity: int):
    """Return a callback that prints one progress line per pipeline stage, or ``None`` when not verbose.

    The callback writes to a duplicate of the terminal's stderr file descriptor because :mod:`.session`
    redirects the process-level stdout/stderr descriptors into ``run.log`` while the package pipeline runs;
    a duplicate made before the redirection still reaches the terminal.
    """
    if verbosity < 1:
        return None
    try:   # a duplicate of the terminal's stderr survives the run's descriptor redirection
        stream = os.fdopen(os.dup(sys.__stderr__.fileno()), "w", buffering=1, encoding="utf-8", errors="replace")
    except (OSError, ValueError, AttributeError):
        stream = sys.__stderr__

    def _p(text: str) -> None:
        """Write one indented, 160-character-max progress line to the terminal; never raises."""
        try:
            stream.write("  " + text.strip()[:160] + "\n")
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    return _p


# ---------------------------------------------------------------------------
# command implementations
# ---------------------------------------------------------------------------


def cmd_validate(a) -> int:
    """``validate``: build and validate the input dictionary only; print the resolved inputs, warnings and
    assumptions; optionally print (``--show-input``) or save (``--write-input``) the dictionary.

    Calls :func:`.api.validate`.
    """
    from . import api
    from .io_utils import to_jsonable, write_json
    built = api.validate(a.config)
    print("Configuration valid. Resolved input:")
    for line in built.summary_lines():
        print("  " + line)
    for w in built.warnings:
        print(f"  WARNING: {w}")
    for x in built.assumptions:
        print(f"  ASSUMPTION: {x}")
    if a.verbose:
        for n in built.notes:
            print(f"  note: {n}")
    if a.write_input:
        write_json(a.write_input, built.input_dict)
        print(f"Input dictionary written to {a.write_input}")
    if a.show_input:
        print(json.dumps(to_jsonable(built.input_dict), indent=1, sort_keys=True))
    return ExitCode.OK


def _run(a, stop_after_results: bool) -> int:
    """Shared body of ``design`` and ``all``: call :func:`.api.run_all`, print the summary and the written
    files, and map the overall status to an exit code.
    """
    from . import api
    from .results import summary_text
    if a.verbose >= 1:
        _err(f"osdagbridge plate-girder CLI {__version__}: building input from {a.config}")
    wf = api.run_all(a.config, out_dir=a.out, plots=False if getattr(a, "no_plots", False) else None,
                     html=False if getattr(a, "no_html", False) else None,
                     pdf=False if getattr(a, "no_pdf", False) else None,
                     echo=a.verbose >= 2, isolate=a.isolate, progress=_progress_printer(a.verbose),
                     stop_after_results=stop_after_results)
    if not a.quiet:
        print(summary_text(wf.results))
        for m in wf.messages:
            print(f"  note: {m}")
        print(f"Run directory: {wf.run_dir}")
        for k in ("results", "html_report", "pdf_report", "tex_report", "log"):
            if k in wf.files:
                print(f"  {k:<12}: {wf.files[k]}")
    return _STATUS_TO_EXIT.get(wf.exit_status, ExitCode.DESIGN_FAILED)


def cmd_design(a) -> int:
    """``design``: run the design and write the results (no plots or reports)."""
    return _run(a, stop_after_results=True)


def cmd_all(a) -> int:
    """``all``: design, results, plots, HTML summary and PDF report."""
    return _run(a, stop_after_results=False)


def cmd_results(a) -> int:
    """``results``: print or export the results of a saved run.

    Without ``--table`` prints the text summary (or the whole JSON / all CSV tables with ``--format``); with
    ``--table NAME`` prints or writes that one flat table (:func:`.results.flat_tables`).
    """
    from . import api
    from .io_utils import write_csv, write_json
    from .results import flat_tables, overall_exit_status, summary_text
    res = api.load_run(a.run)
    tables = flat_tables(res)
    if a.table:
        rows = tables.get(a.table)
        if rows is None:
            raise CLIError(f"unknown table {a.table!r}; choose from {', '.join(tables)}")
        if a.format == "json":
            print(json.dumps(rows, indent=1))
        else:
            if a.out:
                write_csv(a.out, rows)
            else:
                _print_csv(rows)
    elif a.format == "json":
        if a.out:
            write_json(a.out, res)
            print(f"written {a.out}")
        else:
            print(json.dumps(res, indent=1))
    elif a.format == "csv":
        out = Path(a.out or (Path(a.run) / "csv"))
        for name, rows in tables.items():
            write_csv(out / f"{name}.csv", rows)
        print(f"CSV tables written to {out}")
    else:
        print(summary_text(res))
    return _STATUS_TO_EXIT.get(overall_exit_status(res), ExitCode.DESIGN_FAILED)


def _print_csv(rows) -> None:
    """Write a list of row dictionaries to stdout as CSV (columns from the first row)."""
    import csv
    if not rows:
        return
    cols = list(rows[0])
    w = csv.DictWriter(sys.stdout, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k) for k in cols})


def cmd_plot(a) -> int:
    """``plot``: regenerate the results plots of a saved run (:func:`.api.replot`)."""
    from . import api
    made = api.replot(a.run)
    for k, v in made.items():
        print(f"  {k:<32} {v}")
    return ExitCode.OK


def cmd_report(a) -> int:
    """``report``: regenerate the HTML summary and/or PDF report of a saved run (:func:`.api.rereport`)."""
    from . import api
    out = api.rereport(a.run, pdf=not a.no_pdf, html=not a.no_html)
    for k, v in out.items():
        print(f"  {k:<10} {v}")
    return ExitCode.OK


def cmd_template(a) -> int:
    """``template``: print or write the annotated example configuration (:mod:`.templates`)."""
    from .templates import FULL_TEMPLATE, MINIMAL_TEMPLATE
    text = MINIMAL_TEMPLATE if a.minimal else FULL_TEMPLATE
    if a.output:
        p = Path(a.output)
        if p.exists() and not a.force:
            raise CLIError(f"{p} exists (use --force to overwrite)")
        p.write_text(text, encoding="utf-8")
        print(f"template written to {p}")
    else:
        print(text)
    return ExitCode.OK


def cmd_keys(a) -> int:
    """``keys``: search the package's ``KEY_*`` input constants (:mod:`.keys`), or with ``--schema`` print the
    configuration schema (:func:`.config.describe_schema`).
    """
    if a.schema:
        from .config import describe_schema
        print(describe_schema())
        return ExitCode.OK
    from .keys import search
    rows = search(a.pattern)
    for name, value in rows:
        print(f"{value:<80} {name}")
    print(f"{len(rows)} key(s)")
    return ExitCode.OK


def cmd_doctor(a) -> int:
    """``doctor``: report Python, package path, required/optional modules (incl. openseespy, opensees_analyzer,
    osdag_core), pdflatex and the material database; exit code 4 if a critical item is missing.
    """
    from . import materials
    from .session import environment_report
    rep = environment_report()
    print(f"python      {rep['python']}  ({rep['executable']})")
    print(f"package     {rep['package_path']}")
    critical = ("numpy", "scipy", "pandas", "matplotlib", "xarray", "openseespy.opensees", "opensees_analyzer",
                "osdag_core", "yaml")
    ok = True
    for name, info in rep["modules"].items():
        flag = "ok " if info["ok"] else ("MISSING" if name in critical else "missing (optional)")
        if not info["ok"] and name in critical:
            ok = False
        print(f"  {name:<22} {flag:<20} {info.get('version') or info.get('error', '')}")
    if not rep["modules"].get("osdag_core", {}).get("ok"):
        print("  -> install Osdag (conda install -c osdag osdag): osdag_core designs the cross-bracing members")
    print(f"pdflatex    {rep['pdflatex'] or 'not on PATH (PDF report needs it; osdag_latex_env may provide it)'}")
    db = materials.database_path()
    print(f"material DB {'ok' if db.exists() else 'MISSING'}  {db}")
    major_minor = tuple(int(x) for x in rep["python"].split(".")[:2])
    if not ((3, 11) <= major_minor < (3, 13)):
        print("WARNING: OsdagBridge declares requires-python >=3.11,<3.13")
    return ExitCode.OK if ok and db.exists() else ExitCode.ENVIRONMENT_ERROR


def cmd_integrity(a) -> int:
    """``integrity``: ``snapshot`` hashes every original OsdagBridge file into a manifest; ``verify`` re-hashes
    and lists changed/removed/added files (exit code 5 on any change). See :mod:`.integrity`.
    """
    from . import integrity
    manifest = Path(a.manifest)
    if a.action == "snapshot":
        data = integrity.snapshot(manifest)
        print(f"hashed {data['n_files']} original files -> {manifest}")
        return ExitCode.OK
    res = integrity.verify(manifest)
    print(f"checked {res['checked']} files against manifest of {res['manifest_created']}")
    for k in ("changed", "removed", "added"):
        for f in res[k]:
            print(f"  {k.upper():<8} {f}")
    print("OK: original package files unchanged" if res["ok"] else "INTEGRITY VIOLATION")
    return ExitCode.OK if res["ok"] else ExitCode.INTEGRITY_ERROR


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the ``argparse`` parser with one sub-command per ``cmd_*`` function (``func`` default)."""
    p = argparse.ArgumentParser(prog="python -m osdagbridge_core.cli.plate_girder",
                                description="Headless OsdagBridge composite plate-girder design.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("Commands", 1)[1]
                                if __doc__ else None)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        """Add the options shared by every sub-command (``-v``/``-vv`` verbosity, ``-q`` quiet)."""
        sp.add_argument("-v", "--verbose", action="count", default=0,
                        help="-v: stage progress; -vv: echo the full pipeline output")
        sp.add_argument("-q", "--quiet", action="store_true", help="no summary on stdout")

    sp = sub.add_parser("validate", help="build and validate the input only")
    sp.add_argument("config")
    sp.add_argument("--show-input", action="store_true", help="print the complete input dictionary")
    sp.add_argument("--write-input", metavar="PATH", help="write the input dictionary as JSON")
    common(sp)
    sp.set_defaults(func=cmd_validate)

    for name, func, helptext in (("design", cmd_design, "run the design; write results"),
                                 ("all", cmd_all, "design + plots + reports")):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("config")
        sp.add_argument("-o", "--out", help="run directory (default from output.dir)")
        sp.add_argument("--isolate", action="store_true",
                        help="run the analysis in a fresh child process (no analysis plots / PDF)")
        if name == "all":
            sp.add_argument("--no-plots", action="store_true")
            sp.add_argument("--no-html", action="store_true")
            sp.add_argument("--no-pdf", action="store_true")
        common(sp)
        sp.set_defaults(func=func)

    sp = sub.add_parser("results", help="show / export results of a saved run")
    sp.add_argument("run", help="run directory or results.json")
    sp.add_argument("--format", choices=("summary", "json", "csv"), default="summary")
    sp.add_argument("--table", choices=("girder_checks", "framework_checks", "sections", "deck_checks",
                                        "quantities", "stages"))
    sp.add_argument("-o", "--out")
    sp.set_defaults(func=cmd_results)

    sp = sub.add_parser("plot", help="regenerate results plots of a saved run")
    sp.add_argument("run")
    sp.set_defaults(func=cmd_plot)

    sp = sub.add_parser("report", help="regenerate reports of a saved run")
    sp.add_argument("run")
    sp.add_argument("--no-pdf", action="store_true")
    sp.add_argument("--no-html", action="store_true")
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("template", help="print/write an annotated configuration")
    sp.add_argument("-o", "--output")
    sp.add_argument("--minimal", action="store_true")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_template)

    sp = sub.add_parser("keys", help="search package input keys / show the config schema")
    sp.add_argument("pattern", nargs="?")
    sp.add_argument("--schema", action="store_true")
    sp.set_defaults(func=cmd_keys)

    sp = sub.add_parser("doctor", help="check the runtime environment")
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("integrity", help="hash / verify original package files")
    sp.add_argument("action", choices=("snapshot", "verify"))
    sp.add_argument("--manifest", default="osdagbridge_runs/integrity_manifest.json")
    sp.set_defaults(func=cmd_integrity)
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point: parse ``argv``, run the chosen command and return its exit code.

    Forces the non-interactive matplotlib backend, fills in missing common options and converts
    :class:`.errors.CLIError` (and ``FileNotFoundError`` / Ctrl-C) into a message and exit code instead of a
    traceback (the traceback is shown with ``-v``).
    """
    os.environ.setdefault("MPLBACKEND", "Agg")      # never open a GUI window from the CLI
    args = build_parser().parse_args(argv)
    for attr, default in (("verbose", 0), ("quiet", False), ("isolate", False)):
        if not hasattr(args, attr):
            setattr(args, attr, default)
    try:
        return int(args.func(args))
    except CLIError as exc:
        _err(exc.render())
        tb = getattr(exc, "traceback_text", "")
        if tb and args.verbose:
            _err(tb)
        return exc.exit_code
    except FileNotFoundError as exc:
        _err(f"FileNotFoundError: {exc}")
        return ExitCode.INVALID_INPUT
    except KeyboardInterrupt:
        _err("interrupted")
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
