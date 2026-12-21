"""Exception hierarchy and process exit codes for the plate-girder CLI.

Every failure the CLI can report maps to exactly one exception class and one
exit code, so a calling script (or the future optimizer) can tell an invalid
configuration apart from a design that ran and failed its code checks, and
both apart from a software error inside the existing OsdagBridge pipeline.

Raised by: :mod:`.config`, :mod:`.input_builder`, :mod:`.api`, :mod:`.session`, :mod:`.model`.
Caught by: :func:`.app.main`, which prints :meth:`CLIError.render` and returns ``exit_code``.
Core touchpoints: none.
"""
from __future__ import annotations


class ExitCode:
    """Process exit codes returned by ``python -m osdagbridge_core.cli.plate_girder``."""

    OK = 0                 #: command succeeded; for design runs: every required check passed
    DESIGN_FAILED = 1      #: the design ran to completion but one or more checks FAIL
    INVALID_INPUT = 2      #: configuration / input-dictionary validation rejected the input
    EXECUTION_ERROR = 3    #: an exception was raised inside the OsdagBridge design pipeline
    ENVIRONMENT_ERROR = 4  #: a required dependency or resource is missing
    INTEGRITY_ERROR = 5    #: original package files differ from the integrity manifest
    USAGE_ERROR = 64       #: wrong command-line usage (argparse also exits with 2 by itself)


class CLIError(Exception):
    """Base class for every error raised deliberately by this package."""

    exit_code: int = ExitCode.EXECUTION_ERROR

    def __init__(self, message: str, *, details: list[str] | None = None, hint: str | None = None):
        """Args:
            message: one-line description.
            details: optional list of individual problems (e.g. every invalid configuration field).
            hint: optional suggestion on how to fix it.
        """
        super().__init__(message)
        self.message = message
        self.details = list(details or [])
        self.hint = hint

    def render(self) -> str:
        """Human-readable multi-line description used by the terminal front end."""
        lines = [f"{type(self).__name__}: {self.message}"]
        lines += [f"  - {d}" for d in self.details]
        if self.hint:
            lines.append(f"  hint: {self.hint}")
        return "\n".join(lines)


class ConfigError(CLIError):
    """The configuration file is malformed: wrong structure, unknown keys, wrong types."""

    exit_code = ExitCode.INVALID_INPUT


class InputValidationError(CLIError):
    """The configuration is well formed but describes an invalid / unsupported bridge."""

    exit_code = ExitCode.INVALID_INPUT


class DesignExecutionError(CLIError):
    """An exception escaped from the existing OsdagBridge design pipeline."""

    exit_code = ExitCode.EXECUTION_ERROR

    def __init__(self, message: str, *, stage: str | None = None, traceback_text: str = "",
                 details: list[str] | None = None, hint: str | None = None):
        """Args:
            stage: pipeline stage that raised (from :class:`.session.DesignRun`), if known.
            traceback_text: formatted traceback of the original exception (printed with ``-v``).
        """
        super().__init__(message, details=details, hint=hint)
        self.stage = stage
        self.traceback_text = traceback_text


class EnvironmentProblem(CLIError):
    """A dependency (openseespy, osdag_core, pdflatex, ...) is missing or broken."""

    exit_code = ExitCode.ENVIRONMENT_ERROR


class IntegrityError(CLIError):
    """Original OsdagBridge source files were modified relative to the manifest."""

    exit_code = ExitCode.INTEGRITY_ERROR
