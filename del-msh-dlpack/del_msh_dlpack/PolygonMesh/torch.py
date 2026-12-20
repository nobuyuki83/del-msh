import torch

from .. import PolygonMesh, _CapsuleAsDLPack, util_torch


def _check(elem2idx_offset: torch.Tensor, idx2vtx: torch.Tensor):
    device = torch.device("cpu")
    util_torch.assert_shape_dtype_device(
        elem2idx_offset, (elem2idx_offset.shape[0],), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(
        idx2vtx, (idx2vtx.shape[0],), torch.uint32, device
    )


def tri2vtx(
    elem2idx_offset: torch.Tensor, idx2vtx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split each polygon into triangles as a fan from its first vertex (CPU only).

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices of the polygons
    Returns:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        tri2elem: (num_tri,) uint32 - polygon each triangle comes from
    """
    _check(elem2idx_offset, idx2vtx)
    cap_tri2vtx, cap_tri2elem = PolygonMesh.tri2vtx(
        elem2idx_offset.contiguous().__dlpack__(), idx2vtx.contiguous().__dlpack__()
    )
    return (
        torch.from_dlpack(_CapsuleAsDLPack(cap_tri2vtx)),
        torch.from_dlpack(_CapsuleAsDLPack(cap_tri2elem)),
    )


def edge2vtx(
    elem2idx_offset: torch.Tensor, idx2vtx: torch.Tensor, num_vtx: int
) -> torch.Tensor:
    """Unique edges of the polygons (CPU only).

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices of the polygons
        num_vtx: number of vertices
    Returns:
        edge2vtx: (num_edge, 2) uint32 - each edge as (i_vtx0, i_vtx1), i_vtx0 < i_vtx1
    """
    _check(elem2idx_offset, idx2vtx)
    cap = PolygonMesh.edge2vtx(
        elem2idx_offset.contiguous().__dlpack__(),
        idx2vtx.contiguous().__dlpack__(),
        num_vtx,
    )
    return torch.from_dlpack(_CapsuleAsDLPack(cap))


def unify_two_indices(
    elem2idx_offset: torch.Tensor, idx2vtxa: torch.Tensor, idx2vtxb: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unify two kinds of vertex indices into one, e.g., position and normal indices of an OBJ.

    Each unified vertex is a unique pair (vtxa, vtxb) used by the polygons. CPU only.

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
    util_torch.assert_shape_dtype_device(
        idx2vtxb, idx2vtxa.shape, torch.uint32, torch.device("cpu")
    )
    caps = PolygonMesh.unify_two_indices(
        elem2idx_offset.contiguous().__dlpack__(),
        idx2vtxa.contiguous().__dlpack__(),
        idx2vtxb.contiguous().__dlpack__(),
    )
    return tuple(torch.from_dlpack(_CapsuleAsDLPack(c)) for c in caps)


def extract_flagged(
    elem2idx_offset: torch.Tensor, idx2vtx: torch.Tensor, elem2flag: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract the polygons whose flag is True (CPU only). Vertex indices are kept.

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices of the polygons
        elem2flag: (num_elem,) bool - polygons to extract
    Returns:
        felem2jdx_offset: (num_felem+1,) uint32 - CSR offset array of the extracted polygons
        jdx2vtx: (num_jdx,) uint32 - their vertex indices
    """
    _check(elem2idx_offset, idx2vtx)
    assert elem2flag.device.type == "cpu"
    assert elem2flag.shape == (elem2idx_offset.shape[0] - 1,)
    caps = PolygonMesh.extract_flagged(
        elem2idx_offset.contiguous().__dlpack__(),
        idx2vtx.contiguous().__dlpack__(),
        elem2flag.to(torch.uint8).contiguous().__dlpack__(),
    )
    return tuple(torch.from_dlpack(_CapsuleAsDLPack(c)) for c in caps)
