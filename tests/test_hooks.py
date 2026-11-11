import math

import build123d as bd
import pytest

from flogboard.cad.holder import overhang_report
from flogboard.cad.hooks import (
    COUPON_PEG_CLEARANCES,
    JointConfig,
    PegboardConfig,
    coupon,
    depth_behind,
    geometry,
    hook_profile,
    hook_solid,
    hook_x_positions,
    pull_out_blocked,
    rail,
    rail_width,
    removal_check,
)
from flogboard.cad.mesh import is_watertight, to_mesh

BOARDS = {
    "3/16in": PegboardConfig(),
    "1/8in": PegboardConfig(board_t=3.2),
    "1/4in": PegboardConfig(board_t=6.35),
}


def volume(shape) -> float:
    if shape is None:
        return 0.0
    solids = shape.solids() if hasattr(shape, "solids") else shape
    return sum(s.volume for s in solids)


# ---------------------------------------------------------------------------
# Hook geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pb", BOARDS.values(), ids=BOARDS.keys())
def test_peg_cross_section_fits_round_hole(pb):
    # Zero clearance: the corners of the square-ish peg cross-section touch the nominal hole.
    g0 = geometry(pb, JointConfig(peg_clearance=0.0))
    assert math.hypot(g0.width / 2, g0.band / 2) == pytest.approx(pb.hole_d / 2)
    # Default (negative, calibrated for real boards whose holes run large): corners reach a little past the nominal
    # hole, never by more than 0.6 mm in diameter.
    g = geometry(pb)
    assert g.band == pytest.approx(g.slot - 2 * JointConfig().peg_clearance)
    assert pb.hole_d < 2 * math.hypot(g.width / 2, g.band / 2) < pb.hole_d + 0.6


# The calibrated default peg clearance is negative (a slight press fit that the plastic absorbs), so the pure
# kinematics of mounting are checked with a small positive clearance.
LOOSE = JointConfig(peg_clearance=0.05)


@pytest.mark.parametrize("pb", BOARDS.values(), ids=BOARDS.keys())
def test_hook_mounts_by_rotation_about_arc_centre(pb):
    r = removal_check(pb, LOOSE)
    assert r["max_overlap_mm2"] == 0
    assert r["out_at_deg"] is not None and r["out_at_deg"] < 70


@pytest.mark.parametrize("pb", BOARDS.values(), ids=BOARDS.keys())
def test_hook_cannot_be_pulled_straight_out(pb):
    assert pull_out_blocked(pb)


def test_mounting_in_3d_with_round_holes():
    pb = PegboardConfig()
    g = geometry(pb, LOOSE)
    hook = hook_solid(pb, LOOSE, mount=True)
    board = bd.Solid.make_box(60, 80, pb.board_t).translate((-30, -50, -pb.board_t))
    board = board.cut(*[bd.Solid.make_cylinder(pb.hole_d / 2, 20).translate((0, y, -10)) for y in (0, -pb.pitch)])
    zc, yc = g.centre
    assert volume(hook.intersect(board)) == 0
    for a in range(0, 50, 5):
        moved = hook.rotate(bd.Axis((0, yc, zc), (1, 0, 0)), -a)
        assert volume(moved.intersect(board)) < 1e-6, a
    assert hook.rotate(bd.Axis((0, yc, zc), (1, 0, 0)), -48).bounding_box().min.Z > 0


def test_hook_solid_printable():
    h = hook_solid()
    assert h.is_valid
    assert is_watertight(to_mesh(h)[1])
    assert overhang_report(h)["area"] == 0  # a profile extrusion lying on the bed
    assert h.bounding_box().size.Z == pytest.approx(JointConfig().width)


def test_hook_mount_frame():
    pb, jc = PegboardConfig(), JointConfig()
    bb = hook_solid(mount=True).bounding_box()
    assert (bb.min.X, bb.max.X) == pytest.approx((-jc.width / 2, jc.width / 2))
    assert bb.max.Z == pytest.approx(jc.spine)
    assert bb.min.Z < -pb.board_t  # the upper arc reaches behind the board
    assert bb.max.Y == pytest.approx(geometry().tab_top, abs=0.01)


# ---------------------------------------------------------------------------
# Rail
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rail_and_hook():
    r = rail()
    return r.boss.cut(*r.channel), hook_solid(mount=True)


_JC = JointConfig()


@pytest.mark.parametrize(
    "move,captured",
    [
        ((0, 0, 0), False),  # resting position
        ((0, 0, _JC.depth_fit - 0.02), False),  # play below the fit
        ((0, 0, _JC.depth_fit + 0.2), True),  # pulled away from the board: lip hits the tab
        ((_JC.fit + 0.2, 0, 0), True),  # sideways: channel walls
        ((0, 1.0, 0), False),  # lifting is free
        ((0, 9.5, 3.0), False),  # lifted past the tab, it comes off
    ],
)
def test_rail_engagement(rail_and_hook, move, captured):
    holder, hook = rail_and_hook
    overlap = volume(holder.translate(move).intersect(hook))
    assert (overlap > 1e-3) == captured, overlap


def test_rail_printable():
    r = rail()
    part = r.boss.cut(*r.channel)
    assert part.is_valid
    report = overhang_report(part)
    assert report["span"] < 10  # channel ceilings are short bridges
    assert report["span"] == pytest.approx(geometry().width + 2 * JointConfig().fit, abs=0.01)


@pytest.mark.parametrize(
    "width,count",
    [(12, 1), (30, 1), (rail_width() + 25.4, 2), (59, 2), (rail_width() + 2 * 25.4, 3), (120, 5)],
)
def test_hook_layout(width, count):
    xs = hook_x_positions(width, max_hooks=None)
    assert len(xs) == count
    assert sum(xs) == pytest.approx(0)  # centred
    assert all(b - a == pytest.approx(25.4) for a, b in zip(xs, xs[1:], strict=False))


# ---------------------------------------------------------------------------
# Coupon
# ---------------------------------------------------------------------------


def test_coupon():
    block, hooks = coupon()
    assert block.is_valid and len(block.solids()) == 1
    assert is_watertight(to_mesh(block)[1])
    assert overhang_report(block)["span"] < 10
    assert len(hooks) == len(COUPON_PEG_CLEARANCES)
    vols = [h.volume for h in hooks]
    assert vols == sorted(vols)  # smaller (more negative) peg clearance -> thicker pegs
    for h in hooks:
        assert h.is_valid and overhang_report(h)["area"] == 0


@pytest.mark.parametrize("pb", BOARDS.values(), ids=BOARDS.keys())
def test_material_behind_board_stays_clear_of_wall(pb):
    """The board hangs 12 mm in front of the wall; keep at least 2 mm margin, at rest and while mounting."""
    from shapely import affinity

    assert depth_behind(pb) <= 10.0
    g = geometry(pb)
    prof = hook_profile(pb)
    for a in range(0, 60, 2):
        moved = affinity.rotate(prof, a, origin=g.centre)
        assert -(moved.bounds[0] + pb.board_t) <= 10.0, a


def test_too_deep_hook_is_rejected():
    with pytest.raises(ValueError, match="behind the board"):
        geometry(PegboardConfig(), JointConfig(arc_behind=11))


def test_hook_layout_respects_max_hooks():
    assert len(hook_x_positions(120)) == 2  # default limit
    assert hook_x_positions(120, max_hooks=3) == pytest.approx([-25.4, 0, 25.4])
    assert hook_x_positions(120, max_hooks=1) == [0.0]
    assert len(hook_x_positions(30, max_hooks=4)) == 1  # the width still caps it
