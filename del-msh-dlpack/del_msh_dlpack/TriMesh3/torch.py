import torch

#
from .. import util_torch
from .. import _CapsuleAsDLPack


def make_tri2centroid(tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor) -> torch.Tensor:
    """compute centroids of triangles

    Args:b
        tri2vtx: (num_tri, 3) uint32
        vtx2xyz: (num_vtx, 3) float32
    Returns:
        tri2centroid: (num_tri, 3) float32
    """
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    device = tri2vtx.device
    #
    util_torch.assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    idx = tri2vtx.long()
    return (vtx2xyz[idx[:, 0]] + vtx2xyz[idx[:, 1]] + vtx2xyz[idx[:, 2]]) / 3.0


def make_tri2normal(tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor):
    """Compute the unit normal vector of each triangle.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    Returns:
        tri2nrm: (num_tri, 3) float32 - unit normal per triangle
    """
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    device = tri2vtx.device
    #
    util_torch.assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        # print(device, stream_ptr)
    #
    tri2nrm = torch.empty(size=(num_tri, 3), dtype=torch.float32, device=device)
    from .. import TriMesh3

    TriMesh3.tri2normal(
        util_torch.to_dlpack_safe(tri2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(tri2nrm, stream_ptr),
        stream_ptr=stream_ptr,
    )
    return tri2nrm


def bwd_tri2normal(
    tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor, dw_tri2nrm: torch.Tensor
):
    """Backward pass of make_tri2normal: propagate loss gradient to vertex positions.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
        dw_tri2nrm: (num_tri, 3) float32 - loss gradient w.r.t. triangle normals
    Returns:
        dw_vtx2xyz: (num_vtx, 3) float32 - loss gradient w.r.t. vertex positions
    """
    num_vtx = vtx2xyz.shape[0]
    num_tri = tri2vtx.shape[0]
    device = tri2vtx.device
    #
    util_torch.assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    util_torch.assert_shape_dtype_device(
        dw_tri2nrm, (num_tri, 3), torch.float32, device
    )
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    dw_vtx2xyz = torch.empty(size=(num_vtx, 3), dtype=torch.float32, device=device)
    from .. import TriMesh3

    TriMesh3.bwd_tri2normal(
        util_torch.to_dlpack_safe(tri2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(dw_tri2nrm, stream_ptr),
        util_torch.to_dlpack_safe(dw_vtx2xyz, stream_ptr),
        stream_ptr=stream_ptr,
    )
    return dw_vtx2xyz


class Tri2Normal(torch.autograd.Function):
    """Differentiable triangle normal computation as a torch.autograd.Function."""

    @staticmethod
    def forward(ctx, tri2vtx, vtx2xyz):
        ctx.save_for_backward(tri2vtx, vtx2xyz)
        return make_tri2normal(tri2vtx.detach(), vtx2xyz.detach())

    @staticmethod
    def backward(ctx, dw_tri2nrm):
        tri2vtx, vtx2xyz = ctx.saved_tensors
        # the gradient may be not contiguous, e.g., when the loss is the sum of the output
        dw_vtx2xyz = bwd_tri2normal(
            tri2vtx.detach(), vtx2xyz.detach(), dw_tri2nrm.contiguous()
        )
        return None, dw_vtx2xyz


def make_vtx2normal(
    tri2vtx: torch.Tensor,  # [Nt, 3]
    vtx2xyz: torch.Tensor,  # [Nv, 3]
    eps: float = 1.0e-12,
) -> torch.Tensor:
    p0 = vtx2xyz[tri2vtx[:, 0]]
    p1 = vtx2xyz[tri2vtx[:, 1]]
    p2 = vtx2xyz[tri2vtx[:, 2]]

    # Twice the area times the unit normal.
    # Keeping this unnormalized gives area-weighted vertex normals.
    face_normals = torch.cross(
        p1 - p0,
        p2 - p0,
        dim=-1,
    )  # [Nt, 3]

    vertex_normals = torch.zeros_like(vtx2xyz)

    vertex_normals.index_add_(
        0,
        tri2vtx[:, 0],
        face_normals,
    )
    vertex_normals.index_add_(
        0,
        tri2vtx[:, 1],
        face_normals,
    )
    vertex_normals.index_add_(
        0,
        tri2vtx[:, 2],
        face_normals,
    )

    return torch.nn.functional.normalize(
        vertex_normals,
        dim=-1,
        eps=eps,
    )


def load_nastran(path_file: str):
    """Load a triangle mesh from a Nastran file.

    Args:
        path_file: path to the Nastran file
    Returns:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    """
    from .. import TriMesh3

    cap_tri2vtx, cap_vtx2xyz = TriMesh3.load_nastran(path_file)
    tri2vtx = torch.from_dlpack(_CapsuleAsDLPack(cap_tri2vtx))
    vtx2xyz = torch.from_dlpack(_CapsuleAsDLPack(cap_vtx2xyz))
    return tri2vtx, vtx2xyz


def save_wavefront_obj(tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor, path_file: str):
    """Save a triangle mesh to a Wavefront OBJ file.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity (CPU only)
        vtx2xyz: (num_vtx, 3) float32 - vertex positions (CPU only)
        path_file: output file path
    """
    from del_msh_dlpack.IoWavefrontObj.torch import save_trimesh3

    save_trimesh3(tri2vtx, vtx2xyz, path_file)


def torus(major_raidus: float, minor_radius: float, ndiv_major: int, ndiv_minor: int):
    """Generate a torus triangle mesh.

    Args:
        major_raidus: radius from the center of the tube to the center of the torus
        minor_radius: radius of the tube
        ndiv_major: number of divisions around the major axis
        ndiv_minor: number of divisions around the tube
    Returns:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    """
    from .. import TriMesh3

    cap_tri2vtx, cap_vtx2xyz = TriMesh3.torus(
        major_raidus, minor_radius, ndiv_major, ndiv_minor
    )
    tri2vtx = torch.from_dlpack(_CapsuleAsDLPack(cap_tri2vtx)).clone()
    vtx2xyz = torch.from_dlpack(_CapsuleAsDLPack(cap_vtx2xyz)).clone()
    return tri2vtx, vtx2xyz


def sphere(raidus: float, ndiv_latitude: int, ndiv_longitude: int):
    """Generate a sphere triangle mesh.

    Args:
        raidus: radius of the sphere
        ndiv_latitude: number of divisions from pole to pole (>= 2)
        ndiv_longitude: number of divisions around the y axis (>= 3)
    Returns:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    """
    from .. import TriMesh3

    cap_tri2vtx, cap_vtx2xyz = TriMesh3.sphere(raidus, ndiv_latitude, ndiv_longitude)
    tri2vtx = torch.from_dlpack(_CapsuleAsDLPack(cap_tri2vtx)).clone()
    vtx2xyz = torch.from_dlpack(_CapsuleAsDLPack(cap_vtx2xyz)).clone()
    return tri2vtx, vtx2xyz


def make_bvhnodes_bvhnode2aabb(tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor):
    """Build a BVH (Bounding Volume Hierarchy) for a triangle mesh.

    Constructs BVH nodes and their AABBs using Morton-code sorting of triangle centroids.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    Returns:
        node2tri_btree: (2*num_tri-1, 3) uint32 - BVH node data (parent, left, right)
        node2aabb: (2*num_tri-1, 6) float32 - axis-aligned bounding box per node
    """
    from ..Mat44.torch import from_fit_vtx2xyz_into_unit_cube
    from ..Mortons.torch import make_vtx2morton_from_vtx2co
    from ..Array1D.torch import argsort
    from ..Mortons.torch import make_bvhnodes_from_sorted_mortons

    #
    vtx2xyz = vtx2xyz.detach()
    #
    num_vtx = vtx2xyz.shape[0]
    num_tri = tri2vtx.shape[0]
    device = tri2vtx.device
    #
    util_torch.assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    #
    tri2centroid = make_tri2centroid(tri2vtx, vtx2xyz)
    transform_co2unit = from_fit_vtx2xyz_into_unit_cube(tri2centroid)
    tri2morton = make_vtx2morton_from_vtx2co(tri2centroid, transform_co2unit)
    idx2tri, idx2morton = argsort(tri2morton)
    node2tri_btree = make_bvhnodes_from_sorted_mortons(idx2tri, idx2morton)
    num_node = node2tri_btree.shape[0]
    #
    node2aabb = torch.empty((num_node, 6), dtype=torch.float32, device=device)
    vtx2xyz1 = torch.zeros((0, 3), dtype=torch.float32, device=device)
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import TriMesh3

    TriMesh3.make_bvhnode2aabb_from_bvhnodes(
        util_torch.to_dlpack_safe(tri2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz1, stream_ptr),
        util_torch.to_dlpack_safe(node2tri_btree, stream_ptr),
        util_torch.to_dlpack_safe(node2aabb, stream_ptr),
        stream_ptr=stream_ptr,
    )
    return node2tri_btree, node2aabb


def make_edge2vtx(tri2vtx: torch.Tensor, num_vtx: int):
    assert tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert tri2vtx.is_contiguous()
    assert tri2vtx.dtype == torch.uint32
    #
    from del_msh_dlpack.Vtx2Vtx.torch import from_uniform_mesh

    vtx2idx_offset, idx2vtx = from_uniform_mesh(tri2vtx, num_vtx, False)
    edge2vtx = torch.empty(
        (idx2vtx.shape[0], 2), dtype=torch.uint32, device=tri2vtx.device
    )
    from del_msh_dlpack.Edge2Vtx.torch import from_vtx2vtx

    from_vtx2vtx(vtx2idx_offset, idx2vtx, edge2vtx)
    return edge2vtx


def make_edge2tri(tri2vtx: torch.Tensor, num_vtx: int, edge2vtx: torch.Tensor):
    assert tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert tri2vtx.is_contiguous()
    assert tri2vtx.dtype == torch.uint32
    assert edge2vtx.ndim == 2 and edge2vtx.shape[1] == 2
    assert edge2vtx.is_contiguous()
    assert edge2vtx.dtype == torch.uint32
    assert tri2vtx.device == edge2vtx.device
    #
    from del_msh_dlpack.Vtx2Elem.torch import from_uniform_mesh

    vtx2jdx_offset, jdx2tri = from_uniform_mesh(tri2vtx, num_vtx)
    edge2tri = torch.empty(
        (edge2vtx.shape[0], 2), dtype=torch.uint32, device=tri2vtx.device
    )
    from del_msh_dlpack.Edge2Elem.torch import from_edge2vtx_of_tri2vtx_with_vtx2vtx

    from_edge2vtx_of_tri2vtx_with_vtx2vtx(
        edge2vtx, tri2vtx, vtx2jdx_offset, jdx2tri, edge2tri
    )
    return edge2tri


def make_tri2area(tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor) -> torch.Tensor:
    """Compute the area of each triangle.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    Returns:
        tri2area: (num_tri,) float32 - area per triangle
    """
    vtx2xyz = vtx2xyz.detach()
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    device = tri2vtx.device
    util_torch.assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    idx = tri2vtx.long()
    p0 = vtx2xyz[idx[:, 0]]
    p1 = vtx2xyz[idx[:, 1]]
    p2 = vtx2xyz[idx[:, 2]]
    return 0.5 * torch.linalg.cross(p1 - p0, p2 - p0).norm(dim=-1)


def make_vtx2area(tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor) -> torch.Tensor:
    """Compute the area associated with each vertex.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    Returns:
        vtx2area: (num_vtx,) float32 - area associated with each vertex
    """
    num_vtx = vtx2xyz.shape[0]
    tri2area = make_tri2area(tri2vtx, vtx2xyz)
    idx = tri2vtx.long()
    vtx2area = torch.zeros((num_vtx,), dtype=torch.float32, device=tri2vtx.device)
    vtx2area.index_add_(0, idx[:, 0], tri2area / 3.0)
    vtx2area.index_add_(0, idx[:, 1], tri2area / 3.0)
    vtx2area.index_add_(0, idx[:, 2], tri2area / 3.0)
    return vtx2area


def make_cotangent_laplacian(tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor):
    """Cotangent Laplacian of a triangle mesh as a sparse matrix.

    Off-diagonal entries are -(cot a + cot b) / 2 for each edge, where a and b are
    the angles opposite the edge. The diagonal is minus the row sum, so each row sums to zero.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity (CPU only)
        vtx2xyz: (num_vtx, 3) float32 - vertex positions (CPU only)
    Returns:
        SparseSquare.torch.Matrix of size num_vtx x num_vtx with scalar entries
    """
    assert tri2vtx.device.type == "cpu" and vtx2xyz.device.type == "cpu"
    assert tri2vtx.dtype == torch.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert (
        vtx2xyz.dtype == torch.float32 and vtx2xyz.ndim == 2 and vtx2xyz.shape[1] == 3
    )

    from .. import TriMesh3

    caps = TriMesh3.cotangent_laplacian(
        tri2vtx.contiguous().__dlpack__(),
        vtx2xyz.detach().contiguous().__dlpack__(),
    )
    from ..SparseSquare.torch import Matrix

    return Matrix(*(torch.from_dlpack(_CapsuleAsDLPack(cap)) for cap in caps))


def capsule(
    radius: float = 1.0,
    length: float = 1.0,
    ndiv_circumference: int = 32,
    ndiv_latitude: int = 32,
    ndiv_length: int = 32,
):
    """Generate a capsule along the y axis, centered at the origin.

    Args:
        radius: radius of the cylinder and of the hemispherical caps
        length: length of the cylindrical part
        ndiv_circumference: number of divisions around the y axis (>= 3)
        ndiv_latitude: number of divisions of each cap from its pole to the cylinder (>= 1)
        ndiv_length: number of divisions along the cylindrical part (>= 1)
    Returns:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    """
    from .. import TriMesh3

    caps = TriMesh3.capsule(
        radius, length, ndiv_circumference, ndiv_latitude, ndiv_length
    )
    return tuple(torch.from_dlpack(_CapsuleAsDLPack(c)) for c in caps)


def cylinder(
    radius: float = 1.0,
    length: float = 1.0,
    ndiv_circumference: int = 32,
    ndiv_length: int = 8,
    is_closed_end: bool = True,
    is_center: bool = True,
):
    """Generate a cylinder along the y axis.

    Args:
        radius: radius of the cylinder
        length: length of the cylinder
        ndiv_circumference: number of divisions around the y axis (>= 3)
        ndiv_length: number of divisions along the y axis (>= 1)
        is_closed_end: if True, both ends are capped
        is_center: if True, centered at the origin; otherwise it spans 0 <= y <= length
    Returns:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    """
    from .. import TriMesh3

    caps = TriMesh3.cylinder(
        radius, length, ndiv_circumference, ndiv_length, is_closed_end, is_center
    )
    return tuple(torch.from_dlpack(_CapsuleAsDLPack(c)) for c in caps)


def hemisphere(
    radius: float = 1.0, ndiv_latitude: int = 32, ndiv_longitude: int = 32
):
    """Generate the upper hemisphere (z >= 0) centered at the origin, without the bottom disk.

    Args:
        radius: radius of the hemisphere
        ndiv_latitude: number of divisions from the pole to the equator (>= 1)
        ndiv_longitude: number of divisions around the z axis (>= 3)
    Returns:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    """
    from .. import TriMesh3

    caps = TriMesh3.hemisphere(radius, ndiv_latitude, ndiv_longitude)
    return tuple(torch.from_dlpack(_CapsuleAsDLPack(c)) for c in caps)


def extend_avoid_intersection(
    tri2vtx: torch.Tensor, vtx2xyz: torch.Tensor, step: float, num_iter: int
) -> torch.Tensor:
    """Move every vertex away from the mesh (CPU only, not differentiable).

    Each vertex first moves by `step` along its normal. Subsequent steps follow
    the averaged distance gradient using a shared Barnes-Hut tree (theta=0.2).
    The calculation uses float64 and leaves the input mesh unchanged.

    Args:
        tri2vtx: (num_tri, 3) uint32 - triangle connectivity
        vtx2xyz: (num_vtx, 3) float32 or float64 - vertex positions
        step: length of each step
        num_iter: number of steps (>= 1)
    Returns:
        vtx2xyz: (num_vtx, 3) - moved vertex positions, same dtype as the input
    """
    assert tri2vtx.device.type == "cpu" and vtx2xyz.device.type == "cpu"
    assert tri2vtx.dtype == torch.uint32 and tri2vtx.ndim == 2 and tri2vtx.shape[1] == 3
    assert vtx2xyz.dtype in (torch.float32, torch.float64)
    assert vtx2xyz.ndim == 2 and vtx2xyz.shape[1] == 3
    from .. import TriMesh3

    cap = TriMesh3.extend_avoid_intersection(
        tri2vtx.contiguous().__dlpack__(),
        vtx2xyz.detach().contiguous().__dlpack__(),
        step,
        num_iter,
    )
    return torch.from_dlpack(_CapsuleAsDLPack(cap))
