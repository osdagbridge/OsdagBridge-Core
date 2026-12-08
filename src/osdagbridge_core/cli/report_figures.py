"""CLI integration for existing Core and Desktop report figures."""

import logging
import time

logger = logging.getLogger(__name__)


class _ReportHost:
    """Provide the attributes required by the existing Desktop report collector."""

    def __init__(self, backend, cad_3d_widget, cad_comp_widget, plots_widget):
        self.backend = backend
        self.cad_3d_widget = cad_3d_widget
        self.cad_comp_widget = cad_comp_widget
        self.plots_widget = plots_widget


def capture_cli_report_figures(backend) -> dict[str, bytes]:
    """Collect report figures through the existing Desktop report collector."""
    try:
        return _capture_desktop_report_figures(backend)
    except Exception as exc:
        logger.warning(
            "Desktop report capture unavailable; report figures will be omitted: %s",
            exc,
        )
        return {}


def _capture_desktop_report_figures(backend) -> dict[str, bytes]:
    """Run the existing Desktop collector on hidden, off-screen Qt widgets."""

    from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, Qt
    from PySide6.QtWidgets import QApplication

    from osdagbridge_desktop.ui.cad_3d import CAD3DWindow
    from osdagbridge_desktop.ui.docks.cad_dual_view import BridgeDualCADWidget
    from osdagbridge_desktop.ui.docks.output_dock import OutputDock
    from osdagbridge_desktop.ui.mpl_plot_widget import MplPlotWidget

    app = QApplication.instance()
    if app is None:
        app = QApplication(["osdagbridge-cli"])

    widgets = []
    try:
        cad_3d_widget = CAD3DWindow()
        widgets.append(cad_3d_widget)
        cad_3d_widget.resize(1400, 900)
        cad_3d_widget.viewer.navcube.setAttribute(Qt.WA_DontShowOnScreen, True)
        cad_3d_widget.viewer._axis_triad.setAttribute(Qt.WA_DontShowOnScreen, True)

        cad_comp_widget = BridgeDualCADWidget()
        widgets.append(cad_comp_widget)

        deadline = time.monotonic() + 45
        while not cad_3d_widget._is_display_ready():
            if time.monotonic() >= deadline:
                raise RuntimeError("The Desktop OCC display did not initialize.")

            app.processEvents(QEventLoop.AllEvents, 25)
            time.sleep(0.005)

        plots_widget = MplPlotWidget()
        widgets.append(plots_widget)
        plots_widget.setVisible(False)
        ds_all = backend.get_results_dataset()
        loadcases = backend.get_available_loadcases()
        nodes, members = backend.get_nodes_members()
        edge_dist = backend.get_edge_dist()
        plots_widget.setup(
            ds_all,
            loadcases,
            nodes,
            members,
            edge_dist=edge_dist,
            result_data=backend.result_data,
        )

        cad_comp_widget.update_from_osdag_inputs(backend.input_dict)
        cad_3d_widget.render_3d_cad(backend.get_3d_cad_parameters())

        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            app.processEvents(QEventLoop.AllEvents, 25)
            time.sleep(0.005)

        host = _ReportHost(backend, cad_3d_widget, cad_comp_widget, plots_widget)
        output_dock = OutputDock(backend=backend, parent=host)
        widgets.append(output_dock)
        captured = output_dock._capture_data()
        if not captured or not isinstance(captured.get("figure_data"), dict):
            raise RuntimeError("The Desktop report collector returned no figures.")
        return captured["figure_data"]
    finally:
        for widget in reversed(widgets):
            if widget is cad_3d_widget:
                try:
                    cad_3d_widget.cleanup()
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
