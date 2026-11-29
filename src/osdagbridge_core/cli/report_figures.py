"""CLI integration for existing Core and Desktop report figures."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from typing import Any

from osdagbridge_core.core.bridge_types.plate_girder.plot_generator import (
    capture_report_figures,
)

logger = logging.getLogger(__name__)
_ANALYSIS_FIGURE_KEYS = ("bm_envelope", "sf_envelope", "defl_ll")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_QT_APP = None


class ReportFigureError(RuntimeError):
    """Raised when existing analysis report figures cannot be captured."""


def capture_cli_report_figures(backend: Any) -> dict[str, bytes]:
    """Use Desktop report capture when available, otherwise reuse Core plots."""
    try:
        figures = _capture_desktop_report_figures(backend)
    except Exception as exc:
        logger.warning(
            "Desktop report capture unavailable; using Core analysis figures only: %s",
            exc,
        )
        return _capture_core_report_figures(backend)

    missing = set(_ANALYSIS_FIGURE_KEYS) - figures.keys()
    if missing:
        logger.warning(
            "Desktop report capture omitted analysis figures %s; using Core "
            "capture for the missing figures.",
            ", ".join(sorted(missing)),
        )
        core_figures = _capture_core_report_figures(backend)
        figures.update({key: core_figures[key] for key in missing})

    return figures


def _capture_desktop_report_figures(backend: Any) -> dict[str, bytes]:
    """Run the existing Desktop collector on hidden, off-screen Qt widgets."""
    global _QT_APP

    from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, Qt
    from PySide6.QtWidgets import QApplication

    from osdagbridge_desktop.ui.cad_3d import CAD3DWindow
    from osdagbridge_desktop.ui.docks.cad_dual_view import BridgeDualCADWidget
    from osdagbridge_desktop.ui.docks.output_dock import OutputDock
    from osdagbridge_desktop.ui.mpl_plot_widget import MplPlotWidget

    app = QApplication.instance()
    if app is None:
        _QT_APP = QApplication(["osdagbridge-cli"])
        app = _QT_APP

    previous_design_completed = backend.design_completed
    backend.design_completed = True
    widgets = []
    cad = None
    try:
        cad = CAD3DWindow()
        widgets.append(cad)
        cad.resize(1400, 900)
        cad.viewer.navcube.setAttribute(Qt.WA_DontShowOnScreen, True)
        cad.viewer._axis_triad.setAttribute(Qt.WA_DontShowOnScreen, True)

        cad_components = BridgeDualCADWidget()
        plots = MplPlotWidget()
        widgets.extend((cad_components, plots))

        deadline = time.monotonic() + 45
        while not cad._is_display_ready() and time.monotonic() < deadline:
            app.processEvents(QEventLoop.AllEvents, 25)
            time.sleep(0.005)
        if not cad._is_display_ready():
            raise RuntimeError("The Desktop OCC display did not initialize.")

        cad_components.update_from_osdag_inputs(backend.input_dict)
        plots.setup(
            backend.get_results_dataset(),
            backend.get_available_loadcases(),
            *backend.get_nodes_members(),
            edge_dist=backend.get_edge_dist(),
            result_data=backend.result_data,
        )
        cad.render_3d_cad(backend.get_3d_cad_parameters())

        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            app.processEvents(QEventLoop.AllEvents, 25)
            time.sleep(0.005)

        host = SimpleNamespace(
            backend=backend,
            cad_3d_widget=cad,
            cad_comp_widget=cad_components,
            plots_widget=plots,
        )
        dock = OutputDock(backend=backend, parent=host)
        widgets.append(dock)
        plots.link_output_dock(dock)
        captured = dock._capture_data()
        if not captured or not isinstance(captured.get("figure_data"), dict):
            raise RuntimeError("The Desktop report collector returned no figures.")
        return captured["figure_data"]
    finally:
        for widget in reversed(widgets):
            if widget is cad:
                try:
                    cad.cleanup()
                except Exception:
                    logger.exception("Could not clean up the Desktop CAD viewer.")
            try:
                widget.deleteLater()
            except Exception:
                logger.exception("Could not delete a Desktop report widget.")
        try:
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            app.processEvents()
        except Exception:
            logger.exception("Could not finish Qt report-widget cleanup.")
        backend.design_completed = previous_design_completed


def _capture_core_report_figures(backend: Any) -> dict[str, bytes]:
    """Capture the three existing Core analysis figures for a Core-only install."""
    try:
        dataset = backend.get_results_dataset()
        if dataset is None:
            raise ReportFigureError("Analysis results are unavailable.")
        nodes, members = backend.get_nodes_members()
        figures = capture_report_figures(
            dataset,
            nodes,
            members,
            edge_dist=backend.get_edge_dist(),
            eng_scale=1.0,
        )
    except ReportFigureError:
        raise
    except Exception as exc:
        raise ReportFigureError(
            f"Could not capture existing analysis report figures: {exc}"
        ) from exc

    missing = set(_ANALYSIS_FIGURE_KEYS) - figures.keys()
    if missing:
        raise ReportFigureError(
            "Existing analysis figure capture omitted: "
            + ", ".join(sorted(missing))
        )

    invalid = [
        key
        for key in _ANALYSIS_FIGURE_KEYS
        if not isinstance(figures[key], bytes)
        or not figures[key].startswith(_PNG_SIGNATURE)
    ]
    if invalid:
        raise ReportFigureError(
            "Existing analysis figures are not valid PNG data: "
            + ", ".join(invalid)
        )

    return {key: figures[key] for key in _ANALYSIS_FIGURE_KEYS}
