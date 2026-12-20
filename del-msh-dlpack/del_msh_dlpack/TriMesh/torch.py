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


def vtx2vtx(tri2vtx: torch.Tensor, num_vtx: int, is_self: bool = False):
    """Vertices connected to each vertex by a triangle edge, in the CSR format.

    Works on CPU and CUDA.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        num_vtx: number of vertices
        is_self: if True, each vertex also lists itself
    Returns:
        vtx2idx: (num_vtx+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - neighboring vertices
    """
    assert tri2vtx.dtype == torch.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    from ..Vtx2Vtx.torch import from_uniform_mesh

    return from_uniform_mesh(tri2vtx.contiguous(), num_vtx, is_self)


def tri2distance(idx_tri: int, tri2tri: torch.Tensor) -> torch.Tensor:
    """Topological distance from one triangle, counted in steps across shared edges.

    Args:
        idx_tri: index of the triangle where the distance is zero
        tri2tri: (num_tri, 3) uint32 - adjacent triangles, uint32 max on a boundary edge
            (CPU only)
    Returns:
        tri2dist: (num_tri,) uint32 - distance, uint32 max if unreachable
    """
    assert tri2tri.device.type == "cpu"
    assert tri2tri.dtype == torch.uint32 and tri2tri.ndim == 2 and tri2tri.shape[1] == 3
    from .. import TriMesh

    cap = TriMesh.tri2distance(idx_tri, tri2tri.contiguous().__dlpack__())
    return torch.from_dlpack(_CapsuleAsDLPack(cap))


def tri2tri(tri2vtx: torch.Tensor, num_vtx: int) -> torch.Tensor:
    """Adjacent triangle across each edge (CPU only).

    The i-th edge of a triangle joins its i-th and (i+1)%3-th vertices.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        num_vtx: number of vertices
    Returns:
        tri2tri: (num_tri, 3) uint32 - adjacent triangle, uint32 max on a boundary edge
    """
    assert tri2vtx.device.type == "cpu"
    assert tri2vtx.dtype == torch.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    from .. import TriMesh

    cap = TriMesh.tri2tri(tri2vtx.contiguous().__dlpack__(), num_vtx)
    return torch.from_dlpack(_CapsuleAsDLPack(cap))


def tri2area(tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor) -> torch.Tensor:
    """Area of each triangle of a 2D or 3D mesh (CPU only, not differentiable).

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 2 or 3) float32 - vertex positions
    Returns:
        tri2area: (num_tri,) float32 - area per triangle. In 2D it is signed,
            positive for a counterclockwise triangle; in 3D it is non-negative.
    """
    assert tri2vtx.device.type == "cpu" and vtx2xyz.device.type == "cpu"
    assert tri2vtx.dtype == torch.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert vtx2xyz.dtype == torch.float32 and vtx2xyz.ndim == 2
    assert vtx2xyz.shape[1] in (2, 3)
    from .. import TriMesh

    cap = TriMesh.tri2area(
        tri2vtx.contiguous().__dlpack__(), vtx2xyz.detach().contiguous().__dlpack__()
    )
    return torch.from_dlpack(_CapsuleAsDLPack(cap))


def unify_two_indices(tri2vtxa: torch.Tensor, tri2vtxb: torch.Tensor):
    """Merge two index sets of the same triangles (e.g., xyz and uv) into one (CPU only).

    Each new vertex corresponds to one pair (vtxa, vtxb).

    Args:
        tri2vtxa: (num_tri, 3) uint32 - triangles indexing the first vertex set
        tri2vtxb: (num_tri, 3) uint32 - the same triangles indexing the second set
    Returns:
        tri2uni: (num_tri, 3) uint32 - triangles indexing the new vertices
        uni2vtxa: (num_uni,) uint32 - first-set index of each new vertex
        uni2vtxb: (num_uni,) uint32 - second-set index of each new vertex
    """
    for t in (tri2vtxa, tri2vtxb):
        assert t.device.type == "cpu"
        assert t.dtype == torch.uint32 and t.ndim == 2 and t.shape[1] == 3
    assert tri2vtxa.shape == tri2vtxb.shape
    from .. import TriMesh

    caps = TriMesh.unify_two_indices(
        tri2vtxa.contiguous().__dlpack__(), tri2vtxb.contiguous().__dlpack__()
    )
    return tuple(torch.from_dlpack(_CapsuleAsDLPack(c)) for c in caps)


def unindexing(tri2vtx: torch.Tensor, vtx2val: torch.Tensor) -> torch.Tensor:
    """Copy the vertex attribute to each corner of the triangles (CPU only).

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2val: (num_vtx, num_dim) float32 - vertex attribute, 1 <= num_dim <= 4
    Returns:
        tri2node2val: (num_tri, 3, num_dim) float32 - attribute of each corner
    """
    assert tri2vtx.device.type == "cpu" and vtx2val.device.type == "cpu"
    assert tri2vtx.dtype == torch.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert vtx2val.dtype == torch.float32 and vtx2val.ndim == 2
    from .. import TriMesh

    cap = TriMesh.unindexing(
        tri2vtx.contiguous().__dlpack__(), vtx2val.detach().contiguous().__dlpack__()
    )
    return torch.from_dlpack(_CapsuleAsDLPack(cap))


def boundaryedge2vtx(tri2vtx: torch.Tensor, num_vtx: int):
    """Boundary edges, and the triangle adjacency that refers to them (CPU only).

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        num_vtx: number of vertices
    Returns:
        bedge2vtx: (num_bedge, 2) uint32 - boundary edges, oriented as in their triangle
        tri2tri: (num_tri, 3) uint32 - entry i is across the edge opposite to vertex i:
            a triangle if it is < num_tri, otherwise boundary edge (entry - num_tri)
    """
    assert tri2vtx.device.type == "cpu"
    assert tri2vtx.dtype == torch.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    from .. import TriMesh

    caps = TriMesh.boundaryedge2vtx(tri2vtx.contiguous().__dlpack__(), num_vtx)
    return tuple(torch.from_dlpack(_CapsuleAsDLPack(c)) for c in caps)


def tri2circumcenter(tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor) -> torch.Tensor:
    """Circumcenter of each triangle of a 2D or 3D mesh (CPU only, not differentiable).

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 2 or 3) float32 - vertex positions
    Returns:
        tri2cc: (num_tri, 2 or 3) float32 - circumcenters
    """
    assert tri2vtx.device.type == "cpu" and vtx2xyz.device.type == "cpu"
    assert tri2vtx.dtype == torch.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert vtx2xyz.dtype == torch.float32 and vtx2xyz.ndim == 2
    assert vtx2xyz.shape[1] in (2, 3)
    from .. import TriMesh

    cap = TriMesh.tri2circumcenter(
        tri2vtx.contiguous().__dlpack__(), vtx2xyz.detach().contiguous().__dlpack__()
    )
    return torch.from_dlpack(_CapsuleAsDLPack(cap))


def sample_uniformly(cumsum_tri2area: torch.Tensor, smpl2val01: torch.Tensor):
    """Sample points uniformly on a triangle mesh, one point per pair of random numbers.

    CPU only. The point of sample i is r0 * p0 + r1 * p1 + (1 - r0 - r1) * p2, where
    (p0, p1, p2) are the vertices of triangle smpl2tri[i] and (r0, r1) = smpl2r01[i].

    Args:
        cumsum_tri2area: (num_tri+1,) float32 - cumulative sum of the triangle areas
            starting at 0
        smpl2val01: (num_sample, 2) float32 - random numbers in [0, 1]
    Returns:
        smpl2tri: (num_sample,) uint32 - triangle of each sample
        smpl2r01: (num_sample, 2) float32 - barycentric coordinates (r0, r1) of each sample
    """
    for t in (cumsum_tri2area, smpl2val01):
        assert t.device.type == "cpu" and t.dtype == torch.float32
    assert cumsum_tri2area.ndim == 1
    assert smpl2val01.ndim == 2 and smpl2val01.shape[1] == 2
    from .. import TriMesh

    caps = TriMesh.sample_uniformly(
        cumsum_tri2area.detach().contiguous().__dlpack__(),
        smpl2val01.detach().contiguous().__dlpack__(),
    )
    return tuple(torch.from_dlpack(_CapsuleAsDLPack(c)) for c in caps)


def extract(
    tri2vtx: torch.Tensor, num_vtx: int, tri2trinew: torch.Tensor, num_tri_new: int
):
    """Extract some triangles as a new mesh with renumbered vertices (CPU only).

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        num_vtx: number of vertices
        tri2trinew: (num_tri,) uint32 - new index of each triangle, or uint32 max to drop
            it; every index in 0..num_tri_new must be used exactly once
        num_tri_new: number of triangles of the new mesh
    Returns:
        trinew2vtxnew: (num_tri_new, 3) uint32 - triangles of the new mesh
        num_vtx_new: number of vertices of the new mesh
        vtx2vtxnew: (num_vtx,) uint32 - new index of each vertex, uint32 max if unused.
            Use it to carry vertex attributes over to the new mesh.
    """
    assert tri2vtx.device.type == "cpu" and tri2trinew.device.type == "cpu"
    assert tri2vtx.dtype == torch.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert tri2trinew.dtype == torch.uint32 and tri2trinew.shape == (tri2vtx.shape[0],)
    from .. import TriMesh

    cap_tri, num_vtx_new, cap_vtx = TriMesh.extract(
        tri2vtx.contiguous().__dlpack__(),
        num_vtx,
        tri2trinew.contiguous().__dlpack__(),
        num_tri_new,
    )
    return (
        torch.from_dlpack(_CapsuleAsDLPack(cap_tri)),
        num_vtx_new,
        torch.from_dlpack(_CapsuleAsDLPack(cap_vtx)),
    )
