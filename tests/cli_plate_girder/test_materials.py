"""Headless material priming must equal what the GUI dialog exports."""
import pytest

from osdagbridge_core.cli.plate_girder import materials


def test_steel_and_deck_values_from_db():
    s = materials.steel_fields("E 350A")
    assert s["material.girder.fy"] == "350.0" and s["material.girder.e"] == "200.0"
    # G = E / (2(1+nu)) rounded to 0.1 GPa, as material_properties.py does
    assert float(s["material.girder.g"]) == pytest.approx(round(200.0 / 2.6, 1))
    d = materials.deck_fields("M40")
    assert d["material.deck.fck"] == "40.0"


def test_member_prefix():
    s = materials.steel_fields("E 250A", "material.cross_bracing")
    assert all(k.startswith("material.cross_bracing.") for k in s)


def test_unknown_grade_rejected():
    from osdagbridge_core.cli.plate_girder.errors import InputValidationError
    with pytest.raises(InputValidationError):
        materials.steel_fields("E 999Z")


def test_parity_with_gui_dialog():
    """Compare with the desktop GUI's MaterialPropertiesDialog (needs PySide6 and the desktop GUI package,
    which OsdagBridge-Core does not include; runs offscreen). Skipped when either is missing."""
    pytest.importorskip("PySide6")
    pytest.importorskip("osdagbridge.desktop.ui.dialogs.material_properties")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841
    from osdagbridge.desktop.ui.dialogs.material_properties import MaterialPropertiesDialog
    from osdagbridge_core.core.utils.common import KEY_DECK_CONCRETE_GRADE_BASIC, KEY_GIRDER
    for grade in ("E 250A", "E 350A", "E 410A"):
        dlg = MaterialPropertiesDialog(read_only=True, selected_material=grade, member=KEY_GIRDER)
        assert dlg.get_export_fields() == materials.steel_fields(grade)
    dlg = MaterialPropertiesDialog(read_only=True, selected_material="M40", member=KEY_DECK_CONCRETE_GRADE_BASIC)
    assert dlg.get_export_fields() == materials.deck_fields("M40")
