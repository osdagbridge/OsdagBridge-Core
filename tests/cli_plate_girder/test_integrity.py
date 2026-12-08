from osdagbridge_core.cli.plate_girder import integrity


def _tree(root):
    (root / "src/osdagbridge_core/core").mkdir(parents=True)
    (root / "src/osdagbridge_core/cli/plate_girder").mkdir(parents=True)
    (root / "src/osdagbridge_core/core/a.py").write_text("x = 1\n")
    (root / "src/osdagbridge_core/cli/plate_girder/new.py").write_text("y = 1\n")
    (root / "pyproject.toml").write_text("[project]\n")


def test_snapshot_verify_and_detect_changes(tmp_path):
    _tree(tmp_path)
    m = tmp_path / "manifest.json"
    data = integrity.snapshot(m, tmp_path)
    assert "src/osdagbridge_core/core/a.py" in data["files"]
    assert not any("cli/plate_girder" in f for f in data["files"]), "new CLI code must be excluded"
    assert integrity.verify(m, tmp_path)["ok"]
    (tmp_path / "src/osdagbridge_core/cli/plate_girder/new.py").write_text("y = 2\n")   # our code may change
    assert integrity.verify(m, tmp_path)["ok"]
    (tmp_path / "src/osdagbridge_core/core/a.py").write_text("x = 2\n")                 # original may not
    res = integrity.verify(m, tmp_path)
    assert not res["ok"] and res["changed"] == ["src/osdagbridge_core/core/a.py"]
