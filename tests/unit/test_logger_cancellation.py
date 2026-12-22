"""Regression coverage for Core cancellation logging and state cleanup."""

import unittest
from unittest.mock import patch

from osdagbridge_core.core.bridge_types.plate_girder.plategirderbridge import PlateGirderBridge
from osdagbridge_core.core.utils.logger import AnalysisCancelledError, BridgeLogger, bridge_logger


class LoggerCancellationTests(unittest.TestCase):
    def setUp(self):
        bridge_logger.reset_cancel()

    def tearDown(self):
        bridge_logger.reset_cancel()
        bridge_logger._cancel_pollers.clear()

    def test_check_cancel_raises_analysis_cancelled_error_and_resets_flag(self):
        logger = BridgeLogger()
        cancelled = True
        logger.add_cancel_poller(lambda: cancelled)

        with self.assertRaises(AnalysisCancelledError) as ctx:
            logger.check_cancel()

        self.assertIsInstance(ctx.exception, RuntimeError)
        self.assertIn("cancelled", str(ctx.exception).lower())
        self.assertFalse(logger._cancelled)

        # Once the poller clears, subsequent runs proceed normally.
        cancelled = False
        logger.check_cancel()

    def test_analysis_cancelled_emits_warning_banner(self):
        logger = BridgeLogger()
        events = []
        logger.add_callback(lambda msg, level: events.append((msg, level)))
        logger.analysis_start()
        logger.analysis_cancelled("Analysis stopped by user")

        cancelled_lines = [(m, lvl) for m, lvl in events if "ANALYSIS" in m or "CANCELLED" in m]
        self.assertTrue(any("ANALYSIS CANCELLED" in m and lvl == "warning" for m, lvl in cancelled_lines))
        self.assertTrue(any("OsdagBridge [CANCELLED]" in m and lvl == "warning" for m, lvl in cancelled_lines))
        self.assertFalse(any("ANALYSIS FAILED" in m or lvl == "error" for m, lvl in events))

    def test_plategirder_design_logs_cancelled_banner_not_failed(self):
        events = []

        def capture(msg, level):
            events.append((msg, level))

        bridge_logger.add_callback(capture)
        try:
            bridge = PlateGirderBridge()
            bridge.reset = lambda: None
            bridge._resolve_optimized_bounds_to_mm = lambda: None
            bridge._convert_girder_dims_mm_to_m = lambda: None
            bridge._recompute_welded_section_properties = lambda: None

            def cancel_during_validation():
                bridge_logger.cancel()
                bridge_logger.check_cancel()

            with patch.object(bridge, "_validate_inputs", side_effect=cancel_during_validation):
                with self.assertRaises(AnalysisCancelledError):
                    bridge.design()
        finally:
            bridge_logger.remove_callback(capture)

        self.assertTrue(any("ANALYSIS CANCELLED" in m and lvl == "warning" for m, lvl in events))
        self.assertFalse(any("ANALYSIS FAILED" in m for m, _ in events))
        self.assertFalse(any(lvl == "error" for _, lvl in events))
        self.assertFalse(bridge_logger._cancelled)


if __name__ == "__main__":
    unittest.main()
