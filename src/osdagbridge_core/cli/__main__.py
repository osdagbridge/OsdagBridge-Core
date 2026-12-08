"""Click entrypoint for the OsdagBridge CLI."""

from pathlib import Path

import click
import yaml

from .commands import (
    csv_cmd,
    design_cmd,
    get_input_cmd,
    pdf_cmd,
    print_input,
    print_results,
    resolve_output_path,
)


@click.group()
def cli() -> None:
    """Run OsdagBridge command-line operations."""


@cli.command()
@click.option(
    "-i",
    "--input",
    "input_path",
    required=True,
    type=click.Path(
        exists=True,
        dir_okay=False,
        readable=True,
        path_type=Path,
    ),
    help="Path to the .osi input file.",
)
@click.option(
    "--op",
    type=click.Choice(["print", "csv", "pdf"]),
    default="print",
    show_default=True,
    help="Output format.",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=False,
    help="Output file path for csv or pdf output.",
)
def design(input_path: Path, op: str, output_path: Path | None) -> None:
    """Run a bridge design from an .osi input file."""
    try:
        if op == "print":
            results = design_cmd(input_path)
            print_results(results)
            return

        if op == "csv":
            destination = resolve_output_path(input_path, output_path, ".csv")
            csv_cmd(input_path, destination)
            click.echo(f"Output saved to: {destination}")
            return

        if op == "pdf":
            destination = resolve_output_path(input_path, output_path, ".pdf")
            saved_path = pdf_cmd(input_path, destination)
            click.echo(f"Output saved to: {saved_path.resolve()}")
            return

        raise click.UsageError(f"Unsupported output operation: {op}")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise click.ClickException(str(exc)) from exc
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command("get-input")
@click.option(
    "-i",
    "--input",
    "input_path",
    required=True,
    type=click.Path(
        exists=True,
        dir_okay=False,
        readable=True,
        path_type=Path,
    ),
    help="Path to the .osi input file.",
)
def get_input(input_path: Path) -> None:
    """Display normalized inputs without running bridge design."""
    try:
        normalized_input = get_input_cmd(input_path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise click.ClickException(str(exc)) from exc

    print_input(normalized_input)


main = cli


if __name__ == "__main__":
    cli()
