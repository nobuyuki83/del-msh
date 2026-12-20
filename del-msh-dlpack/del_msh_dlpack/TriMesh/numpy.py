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


def vtx2vtx(tri2vtx: np.ndarray, num_vtx: int, is_self: bool = False):
    """Vertices connected to each vertex by a triangle edge, in the CSR format.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        num_vtx: number of vertices
        is_self: if True, each vertex also lists itself
    Returns:
        vtx2idx: (num_vtx+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - neighboring vertices
    """
    assert tri2vtx.dtype == np.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    from ..Vtx2Vtx.numpy import from_uniform_mesh

    return from_uniform_mesh(np.ascontiguousarray(tri2vtx), num_vtx, is_self)


def tri2distance(idx_tri: int, tri2tri: np.ndarray) -> np.ndarray:
    """Topological distance from one triangle, counted in steps across shared edges.

    Args:
        idx_tri: index of the triangle where the distance is zero
        tri2tri: (num_tri, 3) uint32 - adjacent triangles, uint32 max on a boundary edge
    Returns:
        tri2dist: (num_tri,) uint32 - distance, uint32 max if unreachable
    """
    assert tri2tri.dtype == np.uint32 and tri2tri.ndim == 2 and tri2tri.shape[1] == 3
    from .. import TriMesh

    cap = TriMesh.tri2distance(idx_tri, np.ascontiguousarray(tri2tri).__dlpack__())
    return np.from_dlpack(_CapsuleAsDLPack(cap)).copy()


def tri2tri(tri2vtx: np.ndarray, num_vtx: int) -> np.ndarray:
    """Adjacent triangle across each edge.

    The i-th edge of a triangle joins its i-th and (i+1)%3-th vertices.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        num_vtx: number of vertices
    Returns:
        tri2tri: (num_tri, 3) uint32 - adjacent triangle, uint32 max on a boundary edge
    """
    assert tri2vtx.dtype == np.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    from .. import TriMesh

    cap = TriMesh.tri2tri(np.ascontiguousarray(tri2vtx).__dlpack__(), num_vtx)
    return np.from_dlpack(_CapsuleAsDLPack(cap)).copy()


def tri2area(tri2vtx: np.ndarray, vtx2xyz: np.ndarray) -> np.ndarray:
    """Area of each triangle of a 2D or 3D mesh.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 2 or 3) float32 - vertex positions
    Returns:
        tri2area: (num_tri,) float32 - area per triangle. In 2D it is signed,
            positive for a counterclockwise triangle; in 3D it is non-negative.
    """
    assert tri2vtx.dtype == np.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert vtx2xyz.dtype == np.float32 and vtx2xyz.ndim == 2
    assert vtx2xyz.shape[1] in (2, 3)
    from .. import TriMesh

    cap = TriMesh.tri2area(
        np.ascontiguousarray(tri2vtx).__dlpack__(),
        np.ascontiguousarray(vtx2xyz).__dlpack__(),
    )
    return np.from_dlpack(_CapsuleAsDLPack(cap)).copy()


def unify_two_indices(tri2vtxa: np.ndarray, tri2vtxb: np.ndarray):
    """Merge two index sets of the same triangles (e.g., xyz and uv) into one.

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
        assert t.dtype == np.uint32 and t.ndim == 2 and t.shape[1] == 3
    assert tri2vtxa.shape == tri2vtxb.shape
    from .. import TriMesh

    caps = TriMesh.unify_two_indices(
        np.ascontiguousarray(tri2vtxa).__dlpack__(),
        np.ascontiguousarray(tri2vtxb).__dlpack__(),
    )
    return tuple(np.from_dlpack(_CapsuleAsDLPack(c)).copy() for c in caps)


def unindexing(tri2vtx: np.ndarray, vtx2val: np.ndarray) -> np.ndarray:
    """Copy the vertex attribute to each corner of the triangles.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2val: (num_vtx, num_dim) float32 - vertex attribute, 1 <= num_dim <= 4
    Returns:
        tri2node2val: (num_tri, 3, num_dim) float32 - attribute of each corner
    """
    assert tri2vtx.dtype == np.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert vtx2val.dtype == np.float32 and vtx2val.ndim == 2
    from .. import TriMesh

    cap = TriMesh.unindexing(
        np.ascontiguousarray(tri2vtx).__dlpack__(),
        np.ascontiguousarray(vtx2val).__dlpack__(),
    )
    return np.from_dlpack(_CapsuleAsDLPack(cap)).copy()


def boundaryedge2vtx(tri2vtx: np.ndarray, num_vtx: int):
    """Boundary edges, and the triangle adjacency that refers to them.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        num_vtx: number of vertices
    Returns:
        bedge2vtx: (num_bedge, 2) uint32 - boundary edges, oriented as in their triangle
        tri2tri: (num_tri, 3) uint32 - entry i is across the edge opposite to vertex i:
            a triangle if it is < num_tri, otherwise boundary edge (entry - num_tri)
    """
    assert tri2vtx.dtype == np.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    from .. import TriMesh

    caps = TriMesh.boundaryedge2vtx(np.ascontiguousarray(tri2vtx).__dlpack__(), num_vtx)
    return tuple(np.from_dlpack(_CapsuleAsDLPack(c)).copy() for c in caps)


def tri2circumcenter(tri2vtx: np.ndarray, vtx2xyz: np.ndarray) -> np.ndarray:
    """Circumcenter of each triangle of a 2D or 3D mesh.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 2 or 3) float32 - vertex positions
    Returns:
        tri2cc: (num_tri, 2 or 3) float32 - circumcenters
    """
    assert tri2vtx.dtype == np.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert vtx2xyz.dtype == np.float32 and vtx2xyz.ndim == 2
    assert vtx2xyz.shape[1] in (2, 3)
    from .. import TriMesh

    cap = TriMesh.tri2circumcenter(
        np.ascontiguousarray(tri2vtx).__dlpack__(),
        np.ascontiguousarray(vtx2xyz).__dlpack__(),
    )
    return np.from_dlpack(_CapsuleAsDLPack(cap)).copy()


def sample_uniformly(cumsum_tri2area: np.ndarray, smpl2val01: np.ndarray):
    """Sample points uniformly on a triangle mesh, one point per pair of random numbers.

    The point of sample i is r0 * p0 + r1 * p1 + (1 - r0 - r1) * p2, where
    (p0, p1, p2) are the vertices of triangle smpl2tri[i] and (r0, r1) = smpl2r01[i].

    Args:
        cumsum_tri2area: (num_tri+1,) float32 - cumulative sum of the triangle areas
            starting at 0, e.g., np.concatenate([[0], np.cumsum(tri2area)])
        smpl2val01: (num_sample, 2) float32 - random numbers in [0, 1]
    Returns:
        smpl2tri: (num_sample,) uint32 - triangle of each sample
        smpl2r01: (num_sample, 2) float32 - barycentric coordinates (r0, r1) of each sample
    """
    assert cumsum_tri2area.dtype == np.float32 and cumsum_tri2area.ndim == 1
    assert smpl2val01.dtype == np.float32 and smpl2val01.ndim == 2
    assert smpl2val01.shape[1] == 2
    from .. import TriMesh

    caps = TriMesh.sample_uniformly(
        np.ascontiguousarray(cumsum_tri2area).__dlpack__(),
        np.ascontiguousarray(smpl2val01).__dlpack__(),
    )
    return tuple(np.from_dlpack(_CapsuleAsDLPack(c)).copy() for c in caps)


def extract(
    tri2vtx: np.ndarray, num_vtx: int, tri2trinew: np.ndarray, num_tri_new: int
):
    """Extract some triangles as a new mesh with renumbered vertices.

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
    assert tri2vtx.dtype == np.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert tri2trinew.dtype == np.uint32 and tri2trinew.shape == (tri2vtx.shape[0],)
    from .. import TriMesh

    cap_tri, num_vtx_new, cap_vtx = TriMesh.extract(
        np.ascontiguousarray(tri2vtx).__dlpack__(),
        num_vtx,
        np.ascontiguousarray(tri2trinew).__dlpack__(),
        num_tri_new,
    )
    return (
        np.from_dlpack(_CapsuleAsDLPack(cap_tri)).copy(),
        num_vtx_new,
        np.from_dlpack(_CapsuleAsDLPack(cap_vtx)).copy(),
    )
