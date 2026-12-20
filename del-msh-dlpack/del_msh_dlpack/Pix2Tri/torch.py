import torch

#
from .. import util_torch
from typing import Tuple


def by_raycasting(
    tri2vtx: torch.Tensor,
    vtx2xyz: torch.Tensor,
    node2tri_btree: torch.Tensor,
    node2aabb: torch.Tensor,
    transform_ndc2world: torch.Tensor,
    img_shape: Tuple[int, int],
) -> torch.Tensor:
    vtx2xyz = vtx2xyz.detach()
    transform_ndc2world = transform_ndc2world.contiguous()
    #
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    num_node = node2tri_btree.shape[0]
    device = tri2vtx.device
    #
    assert num_node == num_tri * 2 - 1
    util_torch.assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    util_torch.assert_shape_dtype_device(
        node2tri_btree, (num_node, 3), torch.uint32, device
    )
    util_torch.assert_shape_dtype_device(
        node2aabb, (num_node, 6), torch.float32, device
    )
    util_torch.assert_shape_dtype_device(
        transform_ndc2world, (4, 4), torch.float32, device
    )
    #
    pix2tri = torch.full(
        (img_shape[1], img_shape[0]),
        torch.iinfo(torch.uint32).max,
        dtype=torch.uint32,
        device=device,
    )
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream

    from ..Pix2Tri import update_pix2tri

    update_pix2tri(
        util_torch.to_dlpack_safe(tri2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(node2tri_btree, stream_ptr),
        util_torch.to_dlpack_safe(node2aabb, stream_ptr),
        util_torch.to_dlpack_safe(transform_ndc2world.T.contiguous(), stream_ptr),
        util_torch.to_dlpack_safe(pix2tri, stream_ptr),
        stream_ptr=stream_ptr,
    )

    return pix2tri


def by_rasterization(
    tri2vtx: torch.Tensor,
    vtx2xyz: torch.Tensor,
    transform_world2ndc: torch.Tensor,
    img_shape: Tuple[int, int],
) -> torch.Tensor:
    vtx2xyz = vtx2xyz.detach()
    transform_world2ndc = transform_world2ndc.contiguous()
    #
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    device = tri2vtx.device
    #
    util_torch.assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    util_torch.assert_shape_dtype_device(
        transform_world2ndc, (4, 4), torch.float32, device
    )
    #
    img_h, img_w = img_shape[1], img_shape[0]
    pix2tri = torch.full(
        (img_h, img_w),
        torch.iinfo(torch.uint32).max,
        dtype=torch.uint32,
        device=device,
    )
    pix2depth = torch.full(
        (img_h, img_w),
        float("-inf"),
        dtype=torch.float32,
        device=device,
    )
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream

    from ..Pix2Tri import rasterize

    rasterize(
        util_torch.to_dlpack_safe(pix2tri, stream_ptr),
        util_torch.to_dlpack_safe(pix2depth, stream_ptr),
        util_torch.to_dlpack_safe(tri2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(transform_world2ndc.T.contiguous(), stream_ptr),
        stream_ptr=stream_ptr,
    )

    return pix2tri


def interpolate_fwd(
    pix2tri: torch.Tensor,
    tri2vtx: torch.Tensor,
    vtx2xyz: torch.Tensor,
    vtx2val: torch.Tensor,
    transform_ndc2world: torch.Tensor,
):
    vtx2xyz = vtx2xyz.detach()
    vtx2val = vtx2val.detach()
    transform_ndc2world = transform_ndc2world.contiguous()
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    num_vdim = vtx2val.shape[1]
    img_h = pix2tri.shape[0]
    img_w = pix2tri.shape[1]
    device = tri2vtx.device
    #
    util_torch.assert_shape_dtype_device(pix2tri, (img_h, img_w), torch.uint32, device)
    util_torch.assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    util_torch.assert_shape_dtype_device(
        vtx2val, (num_vtx, num_vdim), torch.float32, device
    )
    util_torch.assert_shape_dtype_device(
        transform_ndc2world, (4, 4), torch.float32, device
    )
    #
    pix2val = torch.zeros((img_h, img_w, num_vdim), dtype=torch.float32, device=device)
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from ..Pix2Tri import interpolate

    interpolate(
        util_torch.to_dlpack_safe(pix2tri, stream_ptr),
        util_torch.to_dlpack_safe(tri2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(vtx2val, stream_ptr),
        util_torch.to_dlpack_safe(transform_ndc2world.T.contiguous(), stream_ptr),
        util_torch.to_dlpack_safe(pix2val, stream_ptr),
        stream_ptr=stream_ptr,
    )

    return pix2val


def interpolate_bwd(
    pix2tri: torch.Tensor,
    tri2vtx: torch.Tensor,
    vtx2xyz: torch.Tensor,
    vtx2val: torch.Tensor,
    transform_ndc2world: torch.Tensor,
    dldw_pix2val: torch.Tensor,
    dldw_vtx2xyz: torch.Tensor,
    dldw_vtx2val: torch.Tensor,
):
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    num_vdim = vtx2val.shape[1]
    img_h = pix2tri.shape[0]
    img_w = pix2tri.shape[1]
    device = tri2vtx.device
    #
    util_torch.assert_shape_dtype_device(pix2tri, (img_h, img_w), torch.uint32, device)
    util_torch.assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    util_torch.assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    util_torch.assert_shape_dtype_device(
        vtx2val, (num_vtx, num_vdim), torch.float32, device
    )
    util_torch.assert_shape_dtype_device(
        transform_ndc2world, (4, 4), torch.float32, device
    )
    util_torch.assert_shape_dtype_device(
        dldw_pix2val, (img_h, img_w, num_vdim), torch.float32, device
    )
    util_torch.assert_shape_dtype_device(
        dldw_vtx2xyz, (num_vtx, 3), torch.float32, device
    )
    util_torch.assert_shape_dtype_device(
        dldw_vtx2val, (num_vtx, num_vdim), torch.float32, device
    )
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from ..Pix2Tri import interpolate_bwd

    interpolate_bwd(
        util_torch.to_dlpack_safe(pix2tri, stream_ptr),
        util_torch.to_dlpack_safe(tri2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz.detach(), stream_ptr),
        util_torch.to_dlpack_safe(vtx2val.detach(), stream_ptr),
        util_torch.to_dlpack_safe(transform_ndc2world.T.contiguous(), stream_ptr),
        util_torch.to_dlpack_safe(dldw_pix2val.contiguous(), stream_ptr),
        util_torch.to_dlpack_safe(dldw_vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(dldw_vtx2val, stream_ptr),
        stream_ptr=stream_ptr,
    )


class AutogradInterpolate(torch.autograd.Function):
    """Differentiable depth rendering as a torch.autograd.Function."""

    @staticmethod
    def forward(ctx, pix2tri, tri2vtx, vtx2xyz, vtx2val, transform_ndc2world):
        ctx.save_for_backward(pix2tri, tri2vtx, vtx2xyz, vtx2val, transform_ndc2world)
        pix2val = interpolate_fwd(
            pix2tri, tri2vtx, vtx2xyz, vtx2val, transform_ndc2world
        )
        return pix2val

    @staticmethod
    def backward(ctx, dldw_pix2val):
        pix2tri, tri2vtx, vtx2xyz, vtx2val, transform_ndc2world = ctx.saved_tensors
        dldw_vtx2xyz = torch.zeros_like(vtx2xyz)
        dldw_vtx2val = torch.zeros_like(vtx2val)
        interpolate_bwd(
            pix2tri,
            tri2vtx,
            vtx2xyz.detach(),
            vtx2val.detach(),
            transform_ndc2world,
            dldw_pix2val.contiguous(),
            dldw_vtx2xyz,
            dldw_vtx2val,
        )
        return None, None, dldw_vtx2xyz, dldw_vtx2val, None


def interpolate(pix2tri, tri2vtx, vtx2xyz, vtx2val, transform_ndc2world):
    return AutogradInterpolate.apply(
        pix2tri, tri2vtx, vtx2xyz, vtx2val, transform_ndc2world
    )
