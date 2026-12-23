import torch
from .. import util_torch
from .. import _CapsuleAsDLPack


def make_elem2volume(
    elem2idx_offset: torch.Tensor, idx2vtx: torch.Tensor, vtx2xyz: torch.Tensor
):
    """Compute the volume of each polyhedral element.

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - offset array into idx2vtx per element
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices for all elements
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    Returns:
        elem2volume: (num_elem,) float32 - volume of each element
    """
    #
    num_elem = elem2idx_offset.shape[0] - 1
    num_idx = idx2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    device = elem2idx_offset.device
    #
    util_torch.assert_shape_dtype_device(
        elem2idx_offset, (num_elem + 1,), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(idx2vtx, (num_idx,), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    #
    elem2volume = torch.empty(num_elem, dtype=torch.float32, device=device)
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import PolyhedronMesh

    PolyhedronMesh.elem2volume(
        util_torch.to_dlpack_safe(elem2idx_offset, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(elem2volume, stream_ptr),
        stream_ptr,
    )
    return elem2volume


def make_elem2centroid(
    elem2idx_offset: torch.Tensor, idx2vtx: torch.Tensor, vtx2xyz: torch.Tensor
) -> torch.Tensor:
    """Compute the center of each polyhedral element.

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - offset array into idx2vtx per element
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices for all elements
        vtx2xyz: (num_vtx, num_dim) float32 - vertex positions
    Returns:
        elem2center: (num_elem, num_dim) float32 - center of each element
    """
    #
    num_elem = elem2idx_offset.shape[0] - 1
    num_idx = idx2vtx.shape[0]
    num_vtx, num_dim = vtx2xyz.shape
    device = elem2idx_offset.device
    #
    util_torch.assert_shape_dtype_device(
        elem2idx_offset, (num_elem + 1,), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(idx2vtx, (num_idx,), torch.uint32, device)
    util_torch.assert_shape_dtype_device(
        vtx2xyz, (num_vtx, num_dim), torch.float32, device
    )
    #
    elem2center = torch.empty((num_elem, num_dim), dtype=torch.float32, device=device)
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import PolyhedronMesh

    PolyhedronMesh.elem2center(
        util_torch.to_dlpack_safe(elem2idx_offset, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(elem2center, stream_ptr),
        stream_ptr,
    )
    return elem2center


def make_bvhnodes_bvhnode2aabb(
    elem2idx_offset: torch.Tensor, idx2vtx: torch.Tensor, vtx2xyz: torch.Tensor
):
    """Build a BVH for a CSR polygon surface or polyhedral volume.

    Return (parent, left, right) nodes and their (min_xyz, max_xyz) boxes.
    The root is node 0. A leaf stores the element index in left and uint32
    max in right. An empty mesh returns zero nodes and zero boxes.
    """
    num_vtx = vtx2xyz.shape[0]
    num_elem = elem2idx_offset.shape[0] - 1
    num_idx = idx2vtx.shape[0]
    device = elem2idx_offset.device
    vtx2xyz = vtx2xyz.detach()
    #
    util_torch.assert_shape_dtype_device(
        elem2idx_offset, (num_elem + 1,), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(idx2vtx, (num_idx,), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    # Empty meshes and single leaves need no Morton tree construction.
    if num_elem == 0:
        return elem2idx_offset.new_empty((0, 3)), vtx2xyz.new_empty((0, 6))
    if num_elem == 1:
        sentinel = torch.iinfo(torch.uint32).max
        nodes = elem2idx_offset.new_tensor([[sentinel, 0, sentinel]])
        points = vtx2xyz[idx2vtx.long()]
        return nodes, torch.cat((points.amin(dim=0), points.amax(dim=0))).reshape(1, 6)

    elem2centroid = make_elem2centroid(elem2idx_offset, idx2vtx, vtx2xyz)
    from ..Mat44.torch import from_fit_vtx2xyz_into_unit_cube

    transform_co2unit = from_fit_vtx2xyz_into_unit_cube(elem2centroid)
    #
    from ..Mortons.torch import make_vtx2morton_from_vtx2co

    elem2morton = make_vtx2morton_from_vtx2co(elem2centroid, transform_co2unit)
    # 3D Morton codes use 30 bits. Sort as int32 on the current CUDA stream
    # and preserve face order for duplicate keys on both devices.
    idx2morton, idx2elem = torch.sort(elem2morton.view(torch.int32), stable=True)
    from ..Mortons.torch import make_bvhnodes_from_sorted_mortons

    node2elem_btree = make_bvhnodes_from_sorted_mortons(
        idx2elem.to(torch.uint32), idx2morton.view(torch.uint32)
    )
    num_node = node2elem_btree.shape[0]
    #
    node2aabb = torch.empty((num_node, 6), dtype=torch.float32, device=device)
    from .. import PolyhedronMesh

    PolyhedronMesh.bvhnode2aabb_from_bvhnodes(
        util_torch.to_dlpack_safe(elem2idx_offset, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(node2elem_btree, stream_ptr),
        util_torch.to_dlpack_safe(node2aabb, stream_ptr),
        stream_ptr,
    )
    return node2elem_btree, node2aabb


def search_elem_contain_points(
    elem2idx_offset: torch.Tensor,
    idx2vtx: torch.Tensor,
    vtx2xyz: torch.Tensor,
    node2elem_btree: torch.Tensor,
    node2aabb: torch.Tensor,
    wtx2xyz: torch.Tensor,
):
    """Find the containing polyhedron and local coordinates for each query point.

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices for all elements
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
        node2elem_btree: (num_node, 3) uint32 - BVH node data
        node2aabb: (num_node, 6) float32 - AABB per BVH node
        wtx2xyz: (num_wtx, 3) float32 - query points
    Returns:
        wtx2elem: (num_wtx,) uint32 - containing element index or uint32 max if outside
        wtx2param: (num_wtx, 3) float32 - local coordinates within the containing element:
                   tet: (r0,r1,r2) with r3=1-r0-r1-r2 implicit;
                   pyramid: (r,s,t) with r,s in [0,1], t in [0,1];
                   prism: (r,s,t) with r,s>=0, r+s<=1, t in [0,1]
    """
    num_wtx = wtx2xyz.shape[0]
    device = wtx2xyz.device
    #
    util_torch.assert_shape_dtype_device(wtx2xyz, (num_wtx, 3), torch.float32, device)
    #
    wtx2elem = torch.empty(num_wtx, dtype=torch.uint32, device=device)
    wtx2param = torch.empty((num_wtx, 3), dtype=torch.float32, device=device)
    if num_wtx == 0:
        return wtx2elem, wtx2param
    if elem2idx_offset.numel() == 1:
        return wtx2elem.fill_(torch.iinfo(torch.uint32).max), wtx2param.zero_()
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import PolyhedronMesh

    PolyhedronMesh.search_elem_contain_points(
        util_torch.to_dlpack_safe(node2elem_btree, stream_ptr),
        util_torch.to_dlpack_safe(node2aabb, stream_ptr),
        util_torch.to_dlpack_safe(elem2idx_offset, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(wtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(wtx2elem, stream_ptr),
        util_torch.to_dlpack_safe(wtx2param, stream_ptr),
        stream_ptr,
    )
    return wtx2elem, wtx2param


def search_elem_nearest(
    elem2idx_offset: torch.Tensor,
    idx2vtx: torch.Tensor,
    vtx2xyz: torch.Tensor,
    node2elem_btree: torch.Tensor,
    node2aabb: torch.Tensor,
    wtx2xyz: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find the containing element or project an outside point onto the nearest boundary.

    Takes the same inputs as search_elem_contain_points, including the volume BVH.
    Returns element indices (N,) uint32 and local coordinates (N, 3) float32 in
    query order. Outside points use the element owning the nearest boundary face
    and the local coordinates of the projection in that element. A boundary
    BVH is built only when there are outside points. An empty mesh returns
    uint32 max and zero coordinates for every query.
    """
    wtx2elem, wtx2param = search_elem_contain_points(
        elem2idx_offset, idx2vtx, vtx2xyz, node2elem_btree, node2aabb, wtx2xyz
    )
    if elem2idx_offset.numel() == 1 or wtx2elem.numel() == 0:
        return wtx2elem, wtx2param
    outside = torch.nonzero(wtx2elem == torch.iinfo(torch.uint32).max).flatten()
    if outside.numel() == 0:
        return wtx2elem, wtx2param

    from ..PolygonMesh3.torch import find_nearest_with_bvh

    face2jdx_offset, jdx2vtx, face2elem = extract_boundary(
        elem2idx_offset, idx2vtx, vtx2xyz.shape[0]
    )
    face_nodes, face_aabbs = make_bvhnodes_bvhnode2aabb(
        face2jdx_offset, jdx2vtx, vtx2xyz
    )
    face, uv = find_nearest_with_bvh(
        face2jdx_offset, jdx2vtx, vtx2xyz, face_nodes, face_aabbs, wtx2xyz[outside]
    )
    elem, param = face_uv_to_elem_param(
        elem2idx_offset, idx2vtx, face2jdx_offset, jdx2vtx, face2elem, face, uv
    )
    # CUDA does not support indexed assignment on uint32 tensors.
    wtx2elem.view(torch.int32)[outside] = elem.view(torch.int32)
    wtx2param[outside] = param
    return wtx2elem, wtx2param


def _index_uint32(values, indices):
    # CUDA cannot index uint32 directly. Convert only the selected entries to long.
    return values.view(torch.int32)[indices].view(torch.uint32).long()


def _gather_vertices(offsets, vertices, rows, width):
    """Gather selected CSR rows, padding unused local vertices with -1."""
    start = _index_uint32(offsets, rows)
    end = _index_uint32(offsets, rows + 1)
    indices = start[:, None] + torch.arange(width, device=rows.device)
    padding = indices >= end[:, None]
    result = _index_uint32(vertices, indices.masked_fill(padding, 0))
    return result.masked_fill_(padding, -1), end - start


def face_uv_to_elem_param(
    elem2idx_offset: torch.Tensor,
    idx2vtx: torch.Tensor,
    face2jdx_offset: torch.Tensor,
    jdx2vtx: torch.Tensor,
    face2elem: torch.Tensor,
    wtx2face: torch.Tensor,
    wtx2uv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map boundary points to their owning elements and 3D local coordinates.

    Pass the volume connectivity, the three arrays from extract_boundary, and
    the face indices and UVs from PolygonMesh3.find_nearest_with_bvh or
    PolygonMesh3.find_nearest_bruteforce.
    Returns uint32 element indices and (num_wtx, 3) float32 coordinates for
    interpolate_values_at_points. Missing faces give uint32 max and zero coordinates.
    """
    device = elem2idx_offset.device
    num_face = face2elem.numel()
    num_wtx = wtx2face.numel()
    for array in (elem2idx_offset, idx2vtx, jdx2vtx, face2elem, wtx2face):
        util_torch.assert_shape_dtype_device(
            array, (array.numel(),), torch.uint32, device
        )
    util_torch.assert_shape_dtype_device(
        face2jdx_offset, (num_face + 1,), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(wtx2uv, (num_wtx, 2), torch.float32, device)

    invalid = torch.iinfo(torch.uint32).max
    if num_face == 0 or num_wtx == 0:
        return torch.full_like(wtx2face, invalid), wtx2uv.new_zeros((num_wtx, 3))

    face = wtx2face.long()
    missing = face >= num_face
    face = face.masked_fill(missing, 0)
    elem = _index_uint32(face2elem, face)
    face_vtx, num_corner = _gather_vertices(face2jdx_offset, jdx2vtx, face, 4)
    elem_vtx, num_node = _gather_vertices(elem2idx_offset, idx2vtx, elem, 8)

    # Transfer face weights to the corresponding local nodes, respecting winding.
    u, v = wtx2uv.unbind(dim=1)
    # On pyramid sides v is the apex weight. Subtract it first to preserve
    # the small remaining base weight when v is close to one.
    tri = torch.stack([(1 - v - u).clamp_min(0), u, v, torch.zeros_like(u)], dim=1)
    quad = torch.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], dim=1)
    face_weights = torch.where((num_corner == 3)[:, None], tri, quad)
    matches = elem_vtx[:, :, None] == face_vtx[:, None, :]
    weights = (matches * face_weights[:, None, :]).sum(dim=2)
    w0, w1, w2, w3, w4, w5, w6, w7 = weights.unbind(dim=1)

    # Invert the element shape functions on the boundary. Pyramid base weights
    # include a factor of (1 - t). At the apex choose (r, s) = (0, 0).
    base = w0 + w1 + w2 + w3
    base = base.masked_fill(base == 0, 1)
    pyramid = torch.stack([(w1 + w2) / base, (w2 + w3) / base, w4], dim=1)
    prism = torch.stack([w1 + w4, w2 + w5, w3 + w4 + w5], dim=1)
    hex_unit = torch.stack(
        [w1 + w2 + w5 + w6, w2 + w3 + w6 + w7, w4 + w5 + w6 + w7], dim=1
    )
    param = torch.where((num_node == 4)[:, None], weights[:, :3], pyramid)
    param = torch.where((num_node == 6)[:, None], prism, param)
    param = torch.where((num_node == 8)[:, None], 2 * hex_unit - 1, param)
    # Summing the weights of a whole face can overshoot one by roundoff.
    param.clamp_max_(1).masked_fill_(missing[:, None], 0)
    return elem.masked_fill_(missing, invalid).to(torch.uint32), param


def interpolate_values_at_points(
    elem2idx_offset: torch.Tensor,
    idx2vtx: torch.Tensor,
    vtx2value: torch.Tensor,
    wtx2elem: torch.Tensor,
    wtx2param: torch.Tensor,
) -> torch.Tensor:
    """Interpolate per-vertex values at query points using pre-computed element membership.

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices
        vtx2value: (num_vtx, num_value_dim) float32 - per-vertex values to interpolate
        wtx2elem: (num_wtx,) uint32 - element index per query (u32::MAX if outside mesh)
        wtx2param: (num_wtx, 3) float32 - local coordinates from search_elem_contain_points
                   or search_elem_nearest or face_uv_to_elem_param
    Returns:
        wtx2value: (num_wtx, num_value_dim) float32 - interpolated values (0 for outside points)
    """
    num_elem = elem2idx_offset.shape[0] - 1
    num_idx = idx2vtx.shape[0]
    num_vtx, num_value_dim = vtx2value.shape
    num_wtx = wtx2elem.shape[0]
    device = elem2idx_offset.device
    #
    util_torch.assert_shape_dtype_device(
        elem2idx_offset, (num_elem + 1,), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(idx2vtx, (num_idx,), torch.uint32, device)
    util_torch.assert_shape_dtype_device(
        vtx2value, (num_vtx, num_value_dim), torch.float32, device
    )
    util_torch.assert_shape_dtype_device(wtx2elem, (num_wtx,), torch.uint32, device)
    util_torch.assert_shape_dtype_device(wtx2param, (num_wtx, 3), torch.float32, device)
    #
    wtx2value_out = torch.zeros(
        (num_wtx, num_value_dim), dtype=torch.float32, device=device
    )
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import PolyhedronMesh

    PolyhedronMesh.interpolate_values_at_points(
        util_torch.to_dlpack_safe(elem2idx_offset, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2value, stream_ptr),
        util_torch.to_dlpack_safe(wtx2elem, stream_ptr),
        util_torch.to_dlpack_safe(wtx2param, stream_ptr),
        util_torch.to_dlpack_safe(wtx2value_out, stream_ptr),
        stream_ptr,
    )
    return wtx2value_out


def subdivide(
    elem2idx_offset: torch.Tensor, idx2vtx: torch.Tensor, vtx2xyz: torch.Tensor
):
    """Subdivide a mixed polyhedron mesh once.

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices for all elements
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
    Returns:
        elem2idx_offset: (num_new_elem+1,) uint32
        idx2vtx: (num_new_idx,) uint32
        vtx2xyz: (num_new_vtx, 3) float32
    """
    num_elem = elem2idx_offset.shape[0] - 1
    num_idx = idx2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    device = elem2idx_offset.device
    #
    util_torch.assert_shape_dtype_device(
        elem2idx_offset, (num_elem + 1,), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(idx2vtx, (num_idx,), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import PolyhedronMesh

    cap0, cap1, cap2 = PolyhedronMesh.subdivide(
        util_torch.to_dlpack_safe(elem2idx_offset, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        stream_ptr,
    )
    return (
        torch.from_dlpack(_CapsuleAsDLPack(cap0)),
        torch.from_dlpack(_CapsuleAsDLPack(cap1)),
        torch.from_dlpack(_CapsuleAsDLPack(cap2)),
    )


def _extract_boundary_cuda(elem2idx_offset: torch.Tensor, idx2vtx: torch.Tensor):
    from ..del_msh_dlpack import _polyhedron_face_nodes

    offsets = elem2idx_offset.long()
    table = torch.tensor(_polyhedron_face_nodes, device=offsets.device)
    local = table[offsets.diff()]
    # Discard unused face slots, retaining element order and local winding.
    elem, face = torch.where(local[:, :, 0] >= 0)
    corners = local[elem, face]
    indices = offsets[elem, None] + corners.clamp_min(0)
    faces = idx2vtx.long()[indices].masked_fill_(corners < 0, -1)

    # A sorted copy identifies shared faces regardless of winding.
    _, inverse, counts = torch.unique(
        faces.sort(dim=1).values, dim=0, return_inverse=True, return_counts=True
    )
    is_boundary = counts[inverse] == 1
    boundary = faces[is_boundary]
    face2elem = elem[is_boundary].to(torch.uint32)
    valid = boundary >= 0
    face_offsets = torch.cat([offsets.new_zeros(1), valid.sum(dim=1).cumsum(0)])
    return face_offsets.to(torch.uint32), boundary[valid].to(torch.uint32), face2elem


def extract_boundary(
    elem2idx_offset: torch.Tensor, idx2vtx: torch.Tensor, num_vtx: int
):
    """Extract the boundary surface of a mixed polyhedron mesh as a polygon mesh.

    A face of an element is on the boundary if no other element shares it.
    The polygons are triangles or quads, in the node order of the element's face.

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices for all elements
        num_vtx: number of vertices
    Returns:
        face2idx_offset: (num_face+1,) uint32 - CSR offset array of the surface polygons
        idx2vtx: (num_face_idx,) uint32 - concatenated vertex indices of the surface polygons
        face2elem: (num_face,) uint32 - zero-based input element index for each face
    """
    num_elem = elem2idx_offset.shape[0] - 1
    num_idx = idx2vtx.shape[0]
    device = elem2idx_offset.device
    #
    util_torch.assert_shape_dtype_device(
        elem2idx_offset, (num_elem + 1,), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(idx2vtx, (num_idx,), torch.uint32, device)
    if device.type == "cuda":
        return _extract_boundary_cuda(elem2idx_offset, idx2vtx)
    from .. import PolyhedronMesh

    cap0, cap1, cap2 = PolyhedronMesh.extract_boundary(
        util_torch.to_dlpack_safe(elem2idx_offset, 0),
        util_torch.to_dlpack_safe(idx2vtx, 0),
        num_vtx,
        0,
    )
    return (
        torch.from_dlpack(_CapsuleAsDLPack(cap0)),
        torch.from_dlpack(_CapsuleAsDLPack(cap1)),
        torch.from_dlpack(_CapsuleAsDLPack(cap2)),
    )
