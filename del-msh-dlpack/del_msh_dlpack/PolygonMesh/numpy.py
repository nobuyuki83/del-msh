import numpy as np
import numpy.typing as npt

from .. import PolygonMesh, _CapsuleAsDLPack
from ..util_numpy import assert_shape_dtype


def _check(elem2idx_offset: npt.NDArray, idx2vtx: npt.NDArray):
    assert_shape_dtype(elem2idx_offset, (elem2idx_offset.shape[0],), np.uint32)
    assert_shape_dtype(idx2vtx, (idx2vtx.shape[0],), np.uint32)


def tri2vtx(
    elem2idx_offset: npt.NDArray, idx2vtx: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """Split each polygon into triangles as a fan from its first vertex.

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices of the polygons
    Returns:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        tri2elem: (num_tri,) uint32 - polygon each triangle comes from
    """
    _check(elem2idx_offset, idx2vtx)
    cap_tri2vtx, cap_tri2elem = PolygonMesh.tri2vtx(
        np.ascontiguousarray(elem2idx_offset).__dlpack__(),
        np.ascontiguousarray(idx2vtx).__dlpack__(),
    )
    return (
        np.from_dlpack(_CapsuleAsDLPack(cap_tri2vtx)).copy(),
        np.from_dlpack(_CapsuleAsDLPack(cap_tri2elem)).copy(),
    )


def edge2vtx(
    elem2idx_offset: npt.NDArray, idx2vtx: npt.NDArray, num_vtx: int
) -> npt.NDArray:
    """Unique edges of the polygons.

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices of the polygons
        num_vtx: number of vertices
    Returns:
        edge2vtx: (num_edge, 2) uint32 - each edge as (i_vtx0, i_vtx1), i_vtx0 < i_vtx1
    """
    _check(elem2idx_offset, idx2vtx)
    cap = PolygonMesh.edge2vtx(
        np.ascontiguousarray(elem2idx_offset).__dlpack__(),
        np.ascontiguousarray(idx2vtx).__dlpack__(),
        num_vtx,
    )
    return np.from_dlpack(_CapsuleAsDLPack(cap)).copy()


def unify_two_indices(
    elem2idx_offset: npt.NDArray, idx2vtxa: npt.NDArray, idx2vtxb: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Unify two kinds of vertex indices into one, e.g., position and normal indices of an OBJ.

    Each unified vertex is a unique pair (vtxa, vtxb) used by the polygons.

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtxa: (num_idx,) uint32 - first kind of vertex indices of the polygons
        idx2vtxb: (num_idx,) uint32 - second kind of vertex indices of the polygons
    Returns:
        idx2uni: (num_idx,) uint32 - unified vertex indices of the polygons
        uni2vtxa: (num_uni,) uint32 - first kind of vertex for each unified vertex
        uni2vtxb: (num_uni,) uint32 - second kind of vertex for each unified vertex
    """
    _check(elem2idx_offset, idx2vtxa)
    assert_shape_dtype(idx2vtxb, idx2vtxa.shape, np.uint32)
    caps = PolygonMesh.unify_two_indices(
        np.ascontiguousarray(elem2idx_offset).__dlpack__(),
        np.ascontiguousarray(idx2vtxa).__dlpack__(),
        np.ascontiguousarray(idx2vtxb).__dlpack__(),
    )
    return tuple(np.from_dlpack(_CapsuleAsDLPack(c)).copy() for c in caps)


def extract_flagged(
    elem2idx_offset: npt.NDArray, idx2vtx: npt.NDArray, elem2flag: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """Extract the polygons whose flag is True. Vertex indices are kept as they are.

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices of the polygons
        elem2flag: (num_elem,) bool - polygons to extract
    Returns:
        felem2jdx_offset: (num_felem+1,) uint32 - CSR offset array of the extracted polygons
        jdx2vtx: (num_jdx,) uint32 - their vertex indices
    """
    _check(elem2idx_offset, idx2vtx)
    assert elem2flag.shape == (elem2idx_offset.shape[0] - 1,)
    caps = PolygonMesh.extract_flagged(
        np.ascontiguousarray(elem2idx_offset).__dlpack__(),
        np.ascontiguousarray(idx2vtx).__dlpack__(),
        np.ascontiguousarray(elem2flag, dtype=np.uint8).__dlpack__(),
    )
    return tuple(np.from_dlpack(_CapsuleAsDLPack(c)).copy() for c in caps)
