import numpy as np
from .. import _CapsuleAsDLPack


def subdivide(tri2vtx: np.ndarray, vtx2xyz: np.ndarray):
    """Split each triangle into four by inserting a vertex at every edge midpoint.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 2 or 3) float32 - vertex positions
    Returns:
        tri2vtx: (num_tri * 4, 3) uint32
        vtx2xyz: (num_vtx + num_edge, 2 or 3) float32 - original vertices first,
            then one midpoint per edge
    """
    assert tri2vtx.dtype == np.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert vtx2xyz.dtype == np.float32 and vtx2xyz.ndim == 2
    assert vtx2xyz.shape[1] in (2, 3)

    from .. import TriMesh

    cap_tri2vtx, cap_vtx2xyz = TriMesh.subdivide(
        np.ascontiguousarray(tri2vtx).__dlpack__(),
        np.ascontiguousarray(vtx2xyz).__dlpack__(),
    )
    tri2vtx = np.from_dlpack(_CapsuleAsDLPack(cap_tri2vtx)).copy()
    vtx2xyz = np.from_dlpack(_CapsuleAsDLPack(cap_vtx2xyz)).copy()
    return tri2vtx, vtx2xyz
