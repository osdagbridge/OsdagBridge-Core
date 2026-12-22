from osdagbridge_core.core.bridge_types.plate_girder.plategirderbridge import PlateGirderBridge


def test_no_load_cases_before_a_design_has_run():
    # Core #136: the Output Dock asks before any analysis; this used to raise AttributeError
    assert PlateGirderBridge().get_available_loadcases() == []
