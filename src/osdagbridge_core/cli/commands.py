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


def create_design_cli(path: str | Path) -> PlateGirderCLI:
    """Load an input file and create its selected module CLI."""
    input_dict = load_and_validate_osi_input(path)
    cli_class = select_cli_class(input_dict)
    return cli_class(input_dict)


def resolve_output_path(
    input_path: str | Path,
    output_path: str | Path | None,
    extension: str,
) -> Path:
    """Resolve an export path and reject existing destinations."""
    input_file = Path(input_path)
    if output_path is None:
        destination = input_file.with_name(f"{input_file.stem}_result{extension}")
    else:
        destination = Path(output_path)
        if destination.is_dir():
            raise IsADirectoryError(
                f"Output path is an existing directory, not a file: {destination}"
            )
        if destination.suffix != extension:
            destination = destination.with_suffix(extension)

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Output file already exists: {destination}")
    if extension == ".pdf":
        tex_path = destination.with_suffix(".tex")
        if tex_path.exists():
            raise FileExistsError(
                f"PDF report's auxiliary file already exists: {tex_path}"
            )
    return destination


def pdf_cmd(path: str | Path, output_path: str | Path) -> Path:
    """Run design and generate a PDF using the selected module CLI."""
    cli = create_design_cli(path)
    cli.design()
    return cli.generate_pdf(output_path)


def csv_cmd(path: str | Path, output_path: str | Path) -> Path:
    """Run design and write CSV results."""
    results = design_cmd(path)
    return write_results_csv(results, output_path)


def write_results_csv(results: dict[str, Any], output_path: str | Path) -> Path:
    """Write the complete result dictionary as key/value CSV rows."""
    destination = Path(output_path)
    with destination.open("x", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(("key", "value"))
        for key, value in results.items():
            if isinstance(value, (dict, list, tuple)):
                value = json.dumps(value, ensure_ascii=False, default=str)
            writer.writerow((key, value))
    return destination


def get_input_cmd(path: str | Path) -> dict[str, Any]:
    """Load an ``.osi`` file and return its normalized backend inputs."""
    input_dict = load_and_validate_osi_input(path)
    cli_class = select_cli_class(input_dict)
    return cli_class(input_dict).get_input()


def print_input(input_dict: dict[str, Any]) -> None:
    """Print a normalized input dictionary without changing it."""
    print("=" * 100)
    print("--Normalized Input--")
    print(pformat(input_dict, sort_dicts=False))
    print("=" * 100)


def print_results(results: dict) -> None:
    """Print the complete results dictionary in the original CLI format."""
    print("=" * 100)
    print("--Design Results--\n")
    print(pformat(results, sort_dicts=False))
    print("=" * 100)
