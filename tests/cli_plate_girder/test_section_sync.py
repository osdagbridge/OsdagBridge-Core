from osdagbridge_core.cli.plate_girder.section_sync import GirderDims


def test_geometry_problems():
    assert GirderDims(1000, 300, 20, 300, 20, 10).problems() == []
    assert GirderDims(30, 300, 20, 300, 20, 10).problems()          # web depth <= 0
    assert GirderDims(1000, 300, 20, 300, 20, 0).problems()         # zero web
    assert GirderDims(1000, 300, 20, 300, 20, 10).symmetric
    assert not GirderDims(1000, 300, 20, 350, 20, 10).symmetric
    assert GirderDims(1000, 300, 20, 300, 25, 10).web_depth == 955
