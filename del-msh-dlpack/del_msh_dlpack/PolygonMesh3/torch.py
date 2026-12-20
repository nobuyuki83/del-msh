import torch

from .. import util_torch


def find_nearest_bruteforce(
    elem2idx_offset: torch.Tensor,
    idx2vtx: torch.Tensor,
    vtx2xyz: torch.Tensor,
    wtx2xyz: torch.Tensor,
):
    """For each query point, find the nearest polygon and its local parameter (brute force).

    The polygons are triangles or quads. The local parameter (u, v) is
      triangle (p0, p1, p2): p = (1 - u - v) p0 + u p1 + v p2
      quad (p0, p1, p2, p3): p = (1-u)(1-v) p0 + u(1-v) p1 + u v p2 + (1-u) v p3

    Args:
        elem2idx_offset: (num_elem+1,) uint32 - CSR offset array
        idx2vtx: (num_idx,) uint32 - concatenated vertex indices of the polygons
        vtx2xyz: (num_vtx, 3) float32 - vertex positions
        wtx2xyz: (num_wtx, 3) float32 - query points
    Returns:
        wtx2elem: (num_wtx,) uint32 - nearest polygon (u32::MAX if the mesh is empty)
        wtx2uv: (num_wtx, 2) float32 - local parameter on the nearest polygon
    """
    num_elem = elem2idx_offset.shape[0] - 1
    num_idx = idx2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    num_wtx = wtx2xyz.shape[0]
    device = elem2idx_offset.device
    #
    util_torch.assert_shape_dtype_device(
        elem2idx_offset, (num_elem + 1,), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(idx2vtx, (num_idx,), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    util_torch.assert_shape_dtype_device(wtx2xyz, (num_wtx, 3), torch.float32, device)
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    wtx2elem = torch.empty((num_wtx,), dtype=torch.uint32, device=device)
    wtx2uv = torch.empty((num_wtx, 2), dtype=torch.float32, device=device)
    from .. import PolygonMesh3

    PolygonMesh3.find_nearest_bruteforce(
        util_torch.to_dlpack_safe(elem2idx_offset, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz.detach(), stream_ptr),
        util_torch.to_dlpack_safe(wtx2xyz.detach(), stream_ptr),
        util_torch.to_dlpack_safe(wtx2elem, stream_ptr),
        util_torch.to_dlpack_safe(wtx2uv, stream_ptr),
        stream_ptr,
    )
    return wtx2elem, wtx2uv


def interpolate_values_at_points(
    elem2idx_offset: torch.Tensor,
    idx2vtx: torch.Tensor,
    vtx2value: torch.Tensor,
    wtx2elem: torch.Tensor,
    wtx2uv: torch.Tensor,
) -> torch.Tensor:
    """Interpolate vertex values on triangles and quads using the local (u, v)
    coordinates from find_nearest_bruteforce.

    elem2idx_offset and idx2vtx are the uint32 CSR arrays of the surface.
    wtx2elem is a uint32 face index per query and wtx2uv is (num_wtx, 2) float32.
    For (num_vtx, dim) float32 values, return (num_wtx, dim) float32 values.
    Missing faces (uint32 max) give zero. All tensors must be on the same device.
    """
    from .. import PolygonMesh3

    device = elem2idx_offset.device
    num_wtx = wtx2elem.shape[0]
    num_vtx, dim = vtx2value.shape
    util_torch.assert_shape_dtype_device(
        elem2idx_offset, (elem2idx_offset.numel(),), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(
        idx2vtx, (idx2vtx.numel(),), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(
        vtx2value, (num_vtx, dim), torch.float32, device
    )
    util_torch.assert_shape_dtype_device(wtx2elem, (num_wtx,), torch.uint32, device)
    util_torch.assert_shape_dtype_device(wtx2uv, (num_wtx, 2), torch.float32, device)

    wtx2value = vtx2value.new_empty((num_wtx, dim))
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream

    PolygonMesh3.interpolate_values_at_points(
        util_torch.to_dlpack_safe(elem2idx_offset, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2value, stream_ptr),
        util_torch.to_dlpack_safe(wtx2elem, stream_ptr),
        util_torch.to_dlpack_safe(wtx2uv, stream_ptr),
        util_torch.to_dlpack_safe(wtx2value, stream_ptr),
        stream_ptr,
    )
    return wtx2value
