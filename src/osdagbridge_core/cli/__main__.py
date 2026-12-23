"""Click entrypoint for the OsdagBridge CLI."""

from pathlib import Path

import click
import yaml

from .commands import (
    design_cmd,
    generate_pdf_cmd,
    print_results,
    resolve_output_path,
    write_results_csv,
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
    "operation",
    type=click.Choice(["print", "csv", "pdf"]),
    default="print",
    show_default=True,
    help="Design operation to perform.",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Destination filename or path for CSV/PDF output.",
)
def design(
    input_path: Path,
    operation: str = "print",
    output: Path | None = None,
) -> None:
    """Run a bridge design from an .osi input file."""
    # CASE 1: Print design results to the terminal
    if operation == "print":
        if output is not None:
            raise click.ClickException("--output cannot be used with --op print.")
        try:
            results = design_cmd(input_path)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise click.ClickException(str(exc)) from exc

        print_results(results)
        return

    # CASE 2: Resolve the output path for CSV or PDF
    try:
        output_path = resolve_output_path(input_path, output, operation)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    # Prevent overwriting existing files
    if output_path.exists():
        raise click.ClickException(f"Output file already exists: {output_path}")
    if operation == "pdf":
        tex_path = output_path.with_suffix(".tex")
        # Core generates a .tex source file alongside the PDF.
        # Check both filenames so neither existing file gets overwritten.
        if tex_path.exists():
            raise click.ClickException(f"Output file already exists: {tex_path}")

    # Generate the requested export
    try:
        if operation == "pdf":
            generate_pdf_cmd(input_path, output_path)
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            results = design_cmd(input_path)
            write_results_csv(results, output_path)
    # Convert errors into CLI-friendly messages
    except FileExistsError as exc:
        raise click.ClickException(f"Output file already exists: {output_path}") from exc
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    except ImportError as exc:
        raise click.ClickException(
            f"{operation.upper()} export failed: {exc}"
        ) from exc
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise click.ClickException(str(exc)) from exc

    if operation == "pdf":
        click.echo(f"PDF report written to {output_path}")
    else:
        click.echo(f"CSV results written to {output_path}")


main = cli


if __name__ == "__main__":
    cli()
