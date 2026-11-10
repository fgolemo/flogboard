"""Fast triangle meshes from build123d shapes.

`Shape.tessellate()` walks faces and vertices in Python and takes seconds on parts with a few hundred faces. Writing
a binary STL with OpenCASCADE's C++ writer and reading it back with numpy is ~20x faster.
"""

import os
import tempfile

import build123d as bd
import numpy as np

_STL_DTYPE = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])


def stl_bytes(shape: bd.Shape, tolerance: float = 0.05, angular_tolerance: float = 0.2) -> bytes:
    """Binary STL of `shape` (mm)."""
    fd, path = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    try:
        if not bd.export_stl(shape, path, tolerance=tolerance, angular_tolerance=angular_tolerance):
            raise RuntimeError("STL export failed")
        with open(path, "rb") as f:
            return f.read()
    finally:
        os.unlink(path)


def parse_stl(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Binary STL -> (vertices (N, 3) float64, faces (M, 3) int) with shared vertices merged."""
    n = int(np.frombuffer(data, "<u4", count=1, offset=80)[0])
    tris = np.frombuffer(data, _STL_DTYPE, count=n, offset=84)["v"].astype(np.float64)
    verts, idx = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
    return verts, idx.reshape(-1, 3)


def to_mesh(shape: bd.Shape, tolerance: float = 0.05, angular_tolerance: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    return parse_stl(stl_bytes(shape, tolerance, angular_tolerance))


def is_watertight(faces: np.ndarray) -> bool:
    """Closed 2-manifold: every edge is shared by exactly two triangles."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool((counts == 2).all())
