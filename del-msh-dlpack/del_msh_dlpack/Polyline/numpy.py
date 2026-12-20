import numpy as np

from .. import Polyline, _CapsuleAsDLPack


def _array(cap) -> np.ndarray:
    return np.from_dlpack(_CapsuleAsDLPack(cap)).copy()


def vtx2xyz_from_helix(
    num_vtx: int, elen: float, rad: float, pitch: float
) -> np.ndarray:
    """Generate (num_vtx, 3) float32 points on a helix with edge length elen."""
    return _array(Polyline.vtx2xyz_from_helix(num_vtx, elen, rad, pitch))


def vtx2framex_from_vtx2xyz(vtx2xyz: np.ndarray) -> np.ndarray:
    """Transport a frame axis along an (N, 3) float32 polyline."""
    return _array(
        Polyline.vtx2framex_from_vtx2xyz(np.ascontiguousarray(vtx2xyz).__dlpack__())
    )


def vtx2vtx_rods(hair2root: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return adjacency offsets and neighbors for consecutive three-vertex rods.

    hair2root contains strand offsets from zero through the total vertex count.
    Both arrays preserve the input index type (uint32 or uintp).
    """
    offsets, neighbors = Polyline.vtx2vtx_rods(
        np.ascontiguousarray(hair2root).__dlpack__()
    )
    return _array(offsets), _array(neighbors)


def save_wavefront_obj(vtx2xyz: np.ndarray, path: str) -> None:
    """Write an (N, 3) float32 polyline as an open chain of OBJ line segments."""
    Polyline.save_wavefront_obj(np.ascontiguousarray(vtx2xyz).__dlpack__(), path)
