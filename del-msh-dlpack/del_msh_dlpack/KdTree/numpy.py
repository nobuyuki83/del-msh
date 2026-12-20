import numpy as np

from .. import KdTree, _CapsuleAsDLPack


def build_topology(vtx2xy: np.ndarray) -> np.ndarray:
    """Build an (N, 3) uintp tree from (N, 2) float64 points.

    Rows contain the point index and left and right child indices.
    Missing children use the maximum uintp value.
    """
    cap = KdTree.build_topology(np.ascontiguousarray(vtx2xy).__dlpack__())
    return np.from_dlpack(_CapsuleAsDLPack(cap)).copy()


def build_edge(
    tree: np.ndarray, vtx2xy: np.ndarray, vmin=None, vmax=None
) -> np.ndarray:
    """Return (N + 4, 2, 2) float64 split segments and bounding box edges.

    The box defaults to the point bounds. Supply two XY pairs to override it.
    """
    cap = KdTree.build_edge(
        np.ascontiguousarray(tree).__dlpack__(),
        np.ascontiguousarray(vtx2xy).__dlpack__(),
        vmin,
        vmax,
    )
    return np.from_dlpack(_CapsuleAsDLPack(cap)).copy()
