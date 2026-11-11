import json
import zipfile
from pathlib import Path

import build123d as bd
import pytest

from flogboard.cad.assemble import assemble
from flogboard.cad.export import PlateError, PrintPart, arrange, print_parts, write_3mf, write_preview, write_stl_zip
from flogboard.cad.holder import (
    CircleSelection,
    CircleShape,
    PocketParams,
    RectSelection,
    ShapesParams,
    build_pocket_holder,
    build_shapes_holder,
    overhang_report,
)
from flogboard.cad.hooks import hook_x_positions, standoff
from flogboard.cad.mesh import is_watertight, to_mesh
from flogboard.vision.contour import Silhouette

OUTLINE = Path(__file__).parent / "data" / "outlines" / "20261110_130222.json"


def volume(shape) -> float:
    if shape is None:
        return 0.0
    return sum(s.volume for s in (shape.solids() if hasattr(shape, "solids") else shape))


@pytest.fixture(scope="module")
def sil():
    return Silhouette.from_dict(json.loads(OUTLINE.read_text()))


def selections(sil):
    x0, y0, x1, _ = sil.polygon.bounds
    cx = (x0 + x1) / 2
    return {
        "rect": RectSelection(cx, y0 + 35, 87, 70),
        "short_rect": RectSelection(cx, y0 + 20, 87, 14),  # shorter than a rail: rails stick out
        "narrow_rect": RectSelection(cx, y0 + 35, 30, 70),  # one hook
        "circle": CircleSelection(cx, y0 + 35, 45),
    }


@pytest.mark.parametrize("name", ["rect", "short_rect", "narrow_rect", "circle"])
def test_assembly_is_printable_and_fits_hooks(sil, name):
    sel = selections(sil)[name]
    holder = build_pocket_holder(sil.polygon, sel, PocketParams(depth=8))
    asm = assemble(holder)
    assert asm.holder.is_valid and len(asm.holder.solids()) == 1
    assert is_watertight(to_mesh(asm.holder)[1])
    assert overhang_report(asm.holder)["span"] < 10  # only channel-ceiling bridges
    assert asm.holder.bounding_box().min.Z == pytest.approx(0)  # back flat on the bed / against the board
    assert asm.info["thickness"] == pytest.approx(holder.thickness + standoff())
    for hook in asm.hooks:
        assert volume(asm.holder.intersect(hook)) < 1e-6
    x0, _, x1, _ = holder.footprint.bounds
    assert asm.hook_count == len(hook_x_positions(x1 - x0))
    if name == "narrow_rect":
        assert asm.hook_count == 1


def test_holder_slides_on_from_above(sil):
    """Lowering the holder onto mounted hooks from 40 mm above never collides (channels open at the bottom)."""
    asm = assemble(build_pocket_holder(sil.polygon, selections(sil)["rect"], PocketParams(depth=8)))
    for dy in range(40, 0, -4):
        lifted = asm.holder.translate((0, dy, 0))
        assert all(volume(lifted.intersect(h)) < 1e-6 for h in asm.hooks), dy


def test_shapes_assembly():
    shapes = [CircleShape(84, 75, 6), CircleShape(126, 66, 7)]
    asm = assemble(build_shapes_holder(shapes, ShapesParams(peg_length=12)))
    assert asm.holder.is_valid and asm.hook_count >= 2
    assert all(volume(asm.holder.intersect(h)) < 1e-6 for h in asm.hooks)


def test_exports(sil, tmp_path):
    asm = assemble(build_pocket_holder(sil.polygon, selections(sil)["rect"], PocketParams(depth=8, recess=True)))
    parts = arrange(print_parts(asm))
    for p in parts:
        bb = p.solid.bounding_box()
        assert bb.min.Z == pytest.approx(0, abs=1e-6)
        assert 0 <= bb.min.X and bb.max.X <= 256 and 0 <= bb.min.Y and bb.max.Y <= 256
    # No two parts overlap on the plate.
    boxes = [p.solid.bounding_box() for p in parts]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert a.max.X <= b.min.X or b.max.X <= a.min.X or a.max.Y <= b.min.Y or b.max.Y <= a.min.Y

    objects = bd.Mesher().read(str(write_3mf(tmp_path / "m.3mf", parts)))
    assert len(objects) == 1 + asm.hook_count
    assert zipfile.ZipFile(write_stl_zip(tmp_path / "m.zip", parts)).namelist() == ["holder.stl", "hook_x2.stl"]
    assert write_preview(tmp_path / "p.glb", asm).read_bytes()[:4] == b"glTF"
    assert [p.name for p in arrange(print_parts(asm, include_hooks=False))] == ["holder"]


def test_part_too_big_for_plate():
    with pytest.raises(PlateError):
        arrange([PrintPart("huge", bd.Solid.make_box(300, 20, 5))])


def test_no_groove_between_base_and_block():
    """The block's back edge is not chamfered, so it meets the rail base flush (no notch around the holder)."""
    from shapely.geometry import box as sbox

    from flogboard.cad.holder import PocketParams, RectSelection, build_pocket_holder

    holder = build_pocket_holder(sbox(80, 40, 140, 160), RectSelection(110, 70, 90, 60), PocketParams(depth=8))
    asm = assemble(holder)
    so = asm.info["standoff"]
    for z in (so + 0.05, so + 0.3):
        section = asm.holder.intersect(bd.Box(400, 400, 0.02).translate((0, 0, z)))
        assert sum(s.volume for s in section) / 0.02 == pytest.approx(holder.footprint.area, rel=0.005)
