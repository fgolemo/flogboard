"""Export an assembly: multi-object 3MF and STL zip for printing, glTF for the browser preview.

Print files contain each part in its print orientation (holder on its back, hooks lying on their side), laid out
on a 256 x 256 mm plate (Bambu Lab P1S). The 3MF is a plain multi-object 3MF, which Bambu Studio opens as separate
objects; it does not use Bambu's own project extensions.
"""

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import build123d as bd

from flogboard.cad.assemble import Assembly
from flogboard.cad.mesh import stl_bytes

PLATE_MM = 256.0
LINEAR_TOL = 0.02  # mm, mesh deviation for print files
ANGULAR_TOL = 0.1  # rad


class PlateError(ValueError):
    pass


@dataclass
class PrintPart:
    name: str
    solid: bd.Solid


def print_parts(asm: Assembly, include_hooks: bool = True) -> list[PrintPart]:
    parts = [PrintPart("holder", asm.holder)]
    if include_hooks:
        parts += [PrintPart(f"hook_{i + 1}", asm.hook_print) for i in range(asm.hook_count)]
    return parts


def arrange(parts: list[PrintPart], plate: float = PLATE_MM, gap: float = 6.0, margin: float = 8.0) -> list[PrintPart]:
    """Shelf packing: biggest part first, rows from the front-left corner. Raises PlateError if it does not fit."""
    order = sorted(parts, key=lambda p: p.solid.bounding_box().size.X * p.solid.bounding_box().size.Y, reverse=True)
    placed, x, y, row_h = [], margin, margin, 0.0
    for p in order:
        bb = p.solid.bounding_box()
        w, h = bb.size.X, bb.size.Y
        if w > plate - 2 * margin or h > plate - 2 * margin:
            raise PlateError(f"{p.name} ({w:.0f} x {h:.0f} mm) does not fit on the {plate:.0f} mm plate")
        if x + w > plate - margin:
            x, y, row_h = margin, y + row_h + gap, 0.0
        if y + h > plate - margin:
            raise PlateError("the parts do not fit on one plate")
        placed.append(PrintPart(p.name, p.solid.translate((x - bb.min.X, y - bb.min.Y, -bb.min.Z))))
        x += w + gap
        row_h = max(row_h, h)
    return sorted(placed, key=lambda p: [q.name for q in parts].index(p.name))


def write_3mf(path: str | Path, parts: list[PrintPart]) -> Path:
    mesher = bd.Mesher()
    for p in parts:
        mesher.add_shape(p.solid, linear_deflection=LINEAR_TOL, angular_deflection=ANGULAR_TOL, part_number=p.name)
    mesher.write(str(path))
    return Path(path)


def write_stl_zip(path: str | Path, parts: list[PrintPart]) -> Path:
    """One STL per part. Identical hooks are written once, with the count in the file name."""
    hooks = [p for p in parts if p.name.startswith("hook")]
    files = [(f"{p.name}.stl", p.solid) for p in parts if not p.name.startswith("hook")]
    if hooks:
        files.append((f"hook_x{len(hooks)}.stl", hooks[0].solid))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, solid in files:
            bb = solid.bounding_box()
            zf.writestr(name, stl_bytes(solid.translate((-bb.min.X, -bb.min.Y, -bb.min.Z)), LINEAR_TOL, ANGULAR_TOL))
    return Path(path)


def write_preview(path: str | Path, asm: Assembly, include_hooks: bool = True) -> Path:
    """Binary glTF of the assembled state in the mount frame (x right, y up, z out of the board; mm).

    glTF is y-up like three.js, so the frame can be used as is. Holder and hooks are separate, coloured nodes.
    """
    holder = asm.holder
    holder.label, holder.color = "holder", bd.Color(0.95, 0.55, 0.15)
    children = [holder]
    if include_hooks:
        for i, h in enumerate(asm.hooks):
            h = h.moved(bd.Location())  # copy, so the cached hook keeps no label/colour
            h.label, h.color = f"hook_{i + 1}", bd.Color(0.6, 0.6, 0.65)
            children.append(h)
    bd.export_gltf(bd.Compound(children=children), str(path), binary=True, linear_deflection=0.05)
    return Path(path)


def stl_zip_bytes(parts: list[PrintPart]) -> bytes:
    buf = io.BytesIO()
    write_stl_zip(buf, parts)
    return buf.getvalue()
