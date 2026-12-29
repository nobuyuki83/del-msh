import numpy as np

from .. import PolyLoop, _CapsuleAsDLPack


def area2(vtx2xy: np.ndarray) -> float:
    """Return the signed area of an (N, 2) float32 or float64 loop."""
    return PolyLoop.area2(np.ascontiguousarray(vtx2xy).__dlpack__())


def tesselation2d(
    vtx2xy: np.ndarray, resolution_edge: float = -1.0, resolution_face: float = -1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate a counterclockwise (N, 2) float32 loop without a repeated endpoint.

    Positive edge and face resolutions refine the boundary and interior, respectively.
    Returns triangle indices (uint32) and vertex positions (float32).
    Raises ValueError if the loop is clockwise, or intersects or touches itself.
    """
    triangles, points = PolyLoop.tesselation2d(
        np.ascontiguousarray(vtx2xy).__dlpack__(), resolution_edge, resolution_face
    )
    tri2vtx = np.from_dlpack(_CapsuleAsDLPack(triangles)).copy()
    return tri2vtx, np.from_dlpack(_CapsuleAsDLPack(points)).copy()


def tube_mesh_avoid_intersection3(
    vtx2xyz: np.ndarray, step: float, num_iter: int
) -> tuple[np.ndarray, np.ndarray]:
    """Tube mesh around a closed 3D loop. Triangle indices are uint32.

    Around each loop vertex, eight points first move by `step` perpendicular to
    the loop, then `num_iter` more steps away from the loop, so the tube does not
    cross the loop. The computation is done in float64.

    Args:
        vtx2xyz: (num_vtx, 3) float32 or float64 - loop vertices without a repeated endpoint
        step: length of each step
        num_iter: number of steps after the first one
    Returns:
        tri2vtx: (num_vtx * 16, 3) - triangles of the tube
        vtx2xyz: (num_vtx * 8, 3) - vertices of the tube, same dtype as the input
    """
    tri2vtx, tube2xyz = PolyLoop.tube_mesh_avoid_intersection3(
        np.ascontiguousarray(vtx2xyz).__dlpack__(), step, num_iter
    )
    return (
        np.from_dlpack(_CapsuleAsDLPack(tri2vtx)).copy(),
        np.from_dlpack(_CapsuleAsDLPack(tube2xyz)).copy(),
    )
