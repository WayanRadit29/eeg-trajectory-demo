"""Small MeshData builders for the primitive-geometry scenes.

All geometry is Z-up. Link and arm cylinders keep open ends; joint spheres cover them.
"""

import numpy as np
import pyqtgraph.opengl as gl

_EPS = 1e-12


def unit_box() -> gl.MeshData:
    """Axis-aligned cube spanning [-0.5, 0.5] in every axis."""
    v = np.array(
        [
            [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom
            [4, 5, 6], [4, 6, 7],  # top
            [0, 1, 5], [0, 5, 4],  # -y
            [1, 2, 6], [1, 6, 5],  # +x
            [2, 3, 7], [2, 7, 6],  # +y
            [3, 0, 4], [3, 4, 7],  # -x
        ],
        dtype=np.uint32,
    )
    return gl.MeshData(vertexes=v, faces=f)


def unit_sphere(rows: int = 10, cols: int = 20) -> gl.MeshData:
    """Sphere of radius 1 centered at the origin."""
    return gl.MeshData.sphere(rows=rows, cols=cols, radius=1.0)


def unit_cylinder(cols: int = 12) -> gl.MeshData:
    """Cylinder of radius 1, z from 0 to 1; link ends hide the open caps."""
    return gl.MeshData.cylinder(rows=1, cols=cols, radius=[1.0, 1.0], length=1.0)


def _rotation_to_z(direction: np.ndarray) -> np.ndarray:
    """Rotation matrix taking +Z onto `direction`."""
    direction = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm < _EPS:
        return np.eye(3)
    d = direction / norm
    cross = np.cross([0.0, 0.0, 1.0], d)
    sin = float(np.linalg.norm(cross))
    cos = float(d[2])
    if sin < _EPS:
        return np.eye(3) if cos >= 0 else np.diag([1.0, -1.0, -1.0])
    axis = cross / sin
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + sin * k + (1.0 - cos) * (k @ k)


def transformed(mesh: gl.MeshData, rotation: np.ndarray, scale: np.ndarray, offset: np.ndarray) -> gl.MeshData:
    """Return a copy of `mesh` with v' = R @ (S * v) + offset."""
    verts = mesh.vertexes().astype(np.float64) * np.asarray(scale, np.float64)
    verts = verts @ np.asarray(rotation, np.float64).T + np.asarray(offset, np.float64)
    return gl.MeshData(vertexes=verts.astype(np.float32), faces=mesh.faces())


def cylinder_between(start, end, radius: float, cols: int = 12) -> gl.MeshData:
    """Closed cylinder from `start` to `end`."""
    start = np.asarray(start, np.float64)
    end = np.asarray(end, np.float64)
    delta = end - start
    length = float(np.linalg.norm(delta))
    rotation = _rotation_to_z(delta)
    return transformed(
        unit_cylinder(cols), rotation, np.array([radius, radius, max(length, _EPS)]), start
    )


def box(center, size) -> gl.MeshData:
    """Axis-aligned box with the given center and full size."""
    return transformed(unit_box(), np.eye(3), np.asarray(size, np.float64), np.asarray(center, np.float64))


def sphere(center, radius: float, rows: int = 10, cols: int = 20) -> gl.MeshData:
    """Sphere at `center`."""
    return transformed(
        unit_sphere(rows, cols), np.eye(3), np.array([radius, radius, radius]), np.asarray(center, np.float64)
    )


def merge(*meshes: gl.MeshData) -> gl.MeshData:
    """Concatenate meshes into one vertex/face buffer."""
    verts = np.vstack([mesh.vertexes() for mesh in meshes]).astype(np.float32)
    faces = []
    offset = 0
    for mesh in meshes:
        faces.append(mesh.faces().astype(np.uint32) + offset)
        offset += len(mesh.vertexes())
    return gl.MeshData(vertexes=verts, faces=np.vstack(faces))
