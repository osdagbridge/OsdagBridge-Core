"""Plate Girder CLI operations."""

from copy import deepcopy
from pathlib import Path
from typing import Any

from osdagbridge_core.core.reports.report_generator import (
    ReportMetadata,
    ReportOptions,
    ReportRequest,
)
from osdagbridge_core.core.bridge_types.plate_girder.plategirderbridge import (
    PlateGirderBridge,
)
from osdagbridge_core.core.bridge_types.plate_girder.defaults import (
    solve_extend_basic_input_dict,
)


class PlateGirderCLI:
    """Expose CLI operations backed by ``PlateGirderBridge``."""

    def __init__(self, input_dict: dict[str, Any]) -> None:
        solve_extend_basic_input_dict(input_dict)
        self.backend = PlateGirderBridge()
        self.backend.set_input(input_dict)

    def get_input(self) -> dict[str, Any]:
        """Return normalized inputs without running design."""
        return deepcopy(self.backend.input_dict)

    def design(self) -> dict[str, Any]:
        """Run design and return the backend's complete result dictionary."""
        self.backend.design()
        return self.backend.get_results()

    def generate_pdf(self, output_path: str | Path) -> Path:
        """Generate the existing Core PDF report for the completed design."""
        requested_path = Path(output_path).resolve()
        pdf_path = requested_path.with_suffix(".pdf")
        tex_path = pdf_path.with_suffix(".tex")
        if pdf_path.exists():
            raise FileExistsError(f"PDF output already exists: {pdf_path}")
        if tex_path.exists():
            raise FileExistsError(
                f"PDF report's auxiliary file already exists: {tex_path}"
            )
        from osdagbridge_core.cli.report_figures import capture_cli_report_figures

        figure_data = capture_cli_report_figures(self.backend)
        request = ReportRequest(
            metadata=ReportMetadata(
                project_name=requested_path.stem,
                project_location="",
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
            output_dir=str(pdf_path.parent),
            file_stem=pdf_path.stem,
        )
        report_result = self.backend.generate_design_report(
            request, {"figure_data": figure_data}
        )
        if not report_result.pdf_path:
            raise RuntimeError("The PDF report could not be generated.")
        return Path(report_result.pdf_path)
