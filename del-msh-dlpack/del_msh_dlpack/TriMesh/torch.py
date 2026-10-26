import torch
from .. import _CapsuleAsDLPack


def subdivide(tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor):
    """Split each triangle into four by inserting a vertex at every edge midpoint.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity (CPU only)
        vtx2xyz: (num_vtx, 2 or 3) float32 - vertex positions (CPU only)
    Returns:
        tri2vtx: (num_tri * 4, 3) uint32
        vtx2xyz: (num_vtx + num_edge, 2 or 3) float32 - original vertices first,
            then one midpoint per edge
    """
    assert tri2vtx.device.type == "cpu" and vtx2xyz.device.type == "cpu"
    assert tri2vtx.dtype == torch.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert vtx2xyz.dtype == torch.float32 and vtx2xyz.ndim == 2
    assert vtx2xyz.shape[1] in (2, 3)

    from .. import TriMesh

    cap_tri2vtx, cap_vtx2xyz = TriMesh.subdivide(
        tri2vtx.contiguous().__dlpack__(),
        vtx2xyz.detach().contiguous().__dlpack__(),
    )
    tri2vtx = torch.from_dlpack(_CapsuleAsDLPack(cap_tri2vtx))
    vtx2xyz = torch.from_dlpack(_CapsuleAsDLPack(cap_vtx2xyz))
    return tri2vtx, vtx2xyz
