"""Command implementations for the OsdagBridge CLI."""

import csv
import json
from pathlib import Path
from pprint import pformat
from typing import Any

import yaml

from osdagbridge_core.cli.plategirder_cli import PlateGirderCLI
from osdagbridge_core.core.utils.common import (
    KEY_MODULE,
    KEY_MODULE_PLATE_GIRDER,
    KEY_PROJECT_LOCATION,
)
from osdagbridge_core.core.utils.osi_validator import validate_osi_inputs


def load_and_validate_osi_input(path: str | Path) -> dict[str, Any]:
    """Load and validate an OsdagBridge ``.osi`` input dictionary."""
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as input_file:
        data = yaml.safe_load(input_file)

    if not isinstance(data, dict):
        raise ValueError("File does not contain a valid input dictionary.")

    validation = validate_osi_inputs(data)
    if not validation.is_valid:
        raise ValueError(
            "The OSI file contains invalid values:\n"
            f"{validation.error_text()}"
        )

    return data


def select_cli_class(input_dict: dict[str, Any]) -> type[PlateGirderCLI]:
    """Select the CLI class based on the input module."""
    module = input_dict.get(KEY_MODULE)
    if module is None:
        raise ValueError(f"Input is missing the required '{KEY_MODULE}' field.")
    if module == KEY_MODULE_PLATE_GIRDER:
        return PlateGirderCLI
    raise ValueError(f"Unsupported bridge module '{module}'.")


def design_cmd(path: str | Path) -> dict:
    """Load an ``.osi`` file and run the existing bridge design pipeline."""
    input_dict = load_and_validate_osi_input(path)
    cli_class = select_cli_class(input_dict)
    return cli_class(input_dict).design()


def generate_pdf_cmd(input_path: str | Path, output_path: Path) -> None:
    """Run the design and generate a PDF using Core's report generator."""
    from osdagbridge_core.core.reports.report_generator import (
        ReportMetadata,
        ReportOptions,
        ReportRequest,
    )

    input_dict = load_and_validate_osi_input(input_path)
    cli_class = select_cli_class(input_dict)
    cli = cli_class(input_dict)
    # Pass the report destination to Core, which owns report construction and compilation.
    request = ReportRequest(
        metadata=ReportMetadata(
            project_name=Path(input_path).stem,
            project_location=input_dict.get(KEY_PROJECT_LOCATION) or "",
            designer="",
            client="",
            company="",
        ),
        options=ReportOptions(
            sections=["loads", "analysis", "design_checks", "drawings"],
            include_figures=True,
            include_toc=True,
            include_pdf=True,
        ),
        output_dir=str(output_path.parent),
        file_stem=output_path.stem,
    )
    cli.design()
    try:
        report_result = cli.generate_design_report(request)
    except Exception as exc:
        raise RuntimeError(f"Core PDF report generation failed: {exc}") from exc

    if (
        report_result is None
        or not report_result.pdf_path
        or not Path(report_result.pdf_path).is_file()
    ):
        raise RuntimeError("Core report generator did not produce a PDF.")


def resolve_output_path(
    input_path: str | Path,
    output: str | Path | None,
    operation: str,
) -> Path:
    """Determine the output file path for CSV or PDF export."""
    # Determine the output filename and extension.
    extension = f".{operation}"
    if output is None:
        destination = Path.cwd() / f"{Path(input_path).stem}{extension}"
    else:
        destination = Path(output)
        if destination.exists() and destination.is_dir():
            raise ValueError(f"Output path must name a file: {destination}")
        if not destination.suffix:
            destination = destination.with_name(destination.name + extension)
        elif destination.suffix.lower() != extension:
            raise ValueError(
                f"Output file must use the {extension} extension: {destination}"
            )

    return destination.resolve()


def write_results_csv(results: dict[str, Any], output_path: Path) -> None:
    """Write design results to a CSV file."""
    rows = []
    for key, value in results.items():
        # Keep nested result structures in a single readable CSV cell.
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, ensure_ascii=False, default=str)
        rows.append((key, value))

    with output_path.open("x", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(("key", "value"))
        writer.writerows(rows)


def print_results(results: dict) -> None:
    """Print the complete results dictionary in the original CLI format."""
    print("=" * 100)
    print("--Design Results--\n")
    print(pformat(results, sort_dicts=False))
    print("=" * 100)
