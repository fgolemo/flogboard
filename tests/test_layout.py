import math

import pytest
from shapely.geometry import Point, box

from flogboard.cad.assemble import assemble
from flogboard.cad.holder import HolderError, build_pocket_holder, to_mount_frame
from flogboard.cad.layout import from_mount_frame, mount_layout, pocket_params, selection_from

TOOL = box(80, 40, 140, 160)  # photo frame, mm
MOUNT = {
    "mode": "pocket",
    "selection": {"kind": "rect", "cx": 110, "cy": 70, "w": 90, "h": 60, "rotation_deg": 30.0},
    "depth": 8,
    "floor": 2,
    "clearance": 0.5,
    "recess": False,
    "recess_drop": 3,
    "max_hooks": 2,
}


def test_frames_round_trip():
    g = Point(17, -5).buffer(3)
    back = to_mount_frame(from_mount_frame(g, 110, 70, 30), 110, 70, 30)
    assert back.symmetric_difference(g).area < 1e-6


def test_layout_matches_assembly():
    lay = mount_layout(MOUNT, TOOL)
    asm = assemble(build_pocket_holder(TOOL, selection_from(MOUNT["selection"]), pocket_params(MOUNT)), max_hooks=2)
    used = sorted((round(x, 1), round(y, 1)) for x, y, u in lay["holes"] if u)
    s = MOUNT["selection"]
    expected = []
    for x, y in asm.hook_positions:  # upper and lower hole of each hook
        for dy in (0.0, -25.4):
            px, py = from_mount_frame(Point(x, y + dy), s["cx"], s["cy"], s["rotation_deg"]).coords[0]
            expected.append((round(px, 1), round(py, 1)))
    assert used == sorted(expected)
    assert lay["hook_count"] == asm.hook_count == 2
    bb = asm.holder.bounding_box()
    assert lay["size_mm"][0] == pytest.approx(bb.size.X, abs=0.2)
    assert lay["size_mm"][1] == pytest.approx(bb.size.Y, abs=0.2)
    assert lay["size_mm"][2] == pytest.approx(bb.size.Z, abs=0.2)
    assert lay["pocket"] and not lay["warnings"]


def test_holes_are_one_pitch_apart_along_the_rotated_axes():
    lay = mount_layout(MOUNT, TOOL)
    row = [h for h in lay["holes"]][: len(lay["holes"]) // 2]
    (x0, y0, _), (x1, y1, _) = row[0], row[1]
    assert math.hypot(x1 - x0, y1 - y0) == pytest.approx(25.4, abs=0.02)
    assert math.degrees(math.atan2(y1 - y0, x1 - x0)) == pytest.approx(30, abs=0.1)  # clockwise on screen


def test_warnings_and_shapes_mode():
    away = {**MOUNT, "selection": {**MOUNT["selection"], "cx": 190, "cy": 250}}
    assert mount_layout(away, TOOL)["warnings"]
    inside = {**MOUNT, "selection": {"kind": "circle", "cx": 110, "cy": 100, "r": 10}}
    assert "no walls" in mount_layout(inside, TOOL)["warnings"][0]
    shapes = {
        "mode": "shapes",
        "shapes": [
            {"kind": "circle", "cx": 80, "cy": 70, "r": 6},
            {"kind": "rect", "cx": 130, "cy": 70, "w": 8, "h": 20},
        ],
        "depth": 12,
        "floor": 2,
    }
    lay = mount_layout(shapes, None)
    assert lay["origin"] == [pytest.approx(104), pytest.approx(70)] and lay["outline"]
    with pytest.raises(HolderError):
        mount_layout({**shapes, "shapes": []})


@pytest.mark.parametrize("preset", ["top", "bottom"])
def test_hook_offset_presets_match_assembly(preset):
    dy = mount_layout(MOUNT, TOOL)["hook_presets"][preset]
    m = {**MOUNT, "hook_offset": [3.0, dy]}
    lay = mount_layout(m, TOOL)
    assert not lay["warnings"] and lay["hook_offset"] == [3.0, dy]
    holder = build_pocket_holder(TOOL, selection_from(m["selection"]), pocket_params(m))
    asm = assemble(holder, max_hooks=2, hook_offset=(3.0, dy))  # builds as one solid
    s = m["selection"]
    used = sorted((round(x, 1), round(y, 1)) for x, y, u in lay["holes"] if u)
    expected = sorted(
        (round(p[0], 1), round(p[1], 1))
        for x, y in asm.hook_positions
        for dyy in (0.0, -25.4)
        for p in [from_mount_frame(Point(x, y + dyy), s["cx"], s["cy"], s["rotation_deg"]).coords[0]]
    )
    assert used == expected
    # Flush: the rail edge is on the holder edge, so the outline is no taller than the holder.
    assert lay["size_mm"][1] == pytest.approx(60, abs=0.05)


def test_hook_offset_too_far_warns():
    assert "too far" in mount_layout({**MOUNT, "hook_offset": [0, 60]}, TOOL)["warnings"][0]
