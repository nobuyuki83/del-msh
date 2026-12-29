import torch

from ..util_torch import assert_shape_dtype_device, to_dlpack_safe

import del_msh_dlpack.Vtx2Xyz.torch as Vtx2Xyz


def edge_gradient_and_type(
    tri2vtx: torch.Tensor,
    vtx2xyz: torch.Tensor,
    transform_world2pix: torch.Tensor,
    pix2tri: torch.Tensor,
    pix2val: torch.Tensor,
    dldw_pix2val: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-edge gradient and type for the rasterized image.

    Args:
        tri2vtx: (num_tri, 3) uint32
        vtx2xyz: (num_vtx, 3) float32
        transform_world2pix: (4, 4) float32 - world-to-pixel transform
        pix2tri: (H, W) uint32 - triangle index per pixel
        pix2val:  - value at the pixel
        dldw_pix2val: (H, W) float32 - loss gradient w.r.t. pixel values
    Returns:
        hedge2type: (H-1, W) uint8  - horizontal edge types
        hedge2dldr: (H-1, W) float32 - horizontal edge loss gradients
        vedge2type: (H, W-1) uint8  - vertical edge types
        vedge2dldr: (H, W-1) float32 - vertical edge loss gradients
    """
    vtx2xyz = vtx2xyz.detach()
    pix2val = pix2val.detach()
    #
    assert len(tri2vtx.shape) == 2
    assert len(vtx2xyz.shape) == 2
    assert len(dldw_pix2val.shape) == 3
    #
    img_h, img_w = pix2tri.shape
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    num_vdim = dldw_pix2val.shape[2]
    device = tri2vtx.device
    #
    assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    assert_shape_dtype_device(transform_world2pix, (4, 4), torch.float32, device)
    assert_shape_dtype_device(pix2tri, (img_h, img_w), torch.uint32, device)
    assert_shape_dtype_device(pix2val, (img_h, img_w, num_vdim), torch.float32, device)
    assert_shape_dtype_device(
        dldw_pix2val, (img_h, img_w, num_vdim), torch.float32, device
    )
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    hedge2type = torch.zeros((img_h - 1, img_w), dtype=torch.uint8, device=device)
    hedge2dldr = torch.zeros((img_h - 1, img_w), dtype=torch.float32, device=device)
    vedge2type = torch.zeros((img_h, img_w - 1), dtype=torch.uint8, device=device)
    vedge2dldr = torch.zeros((img_h, img_w - 1), dtype=torch.float32, device=device)
    #
    from .. import EdgeGrad

    EdgeGrad.edge_gradient_and_type(
        to_dlpack_safe(tri2vtx, stream_ptr),
        to_dlpack_safe(vtx2xyz, stream_ptr),
        to_dlpack_safe(transform_world2pix.T.contiguous().flatten(), stream_ptr),
        to_dlpack_safe(pix2tri, stream_ptr),
        to_dlpack_safe(pix2val, stream_ptr),
        to_dlpack_safe(dldw_pix2val, stream_ptr),
        to_dlpack_safe(hedge2type, stream_ptr),
        to_dlpack_safe(hedge2dldr, stream_ptr),
        to_dlpack_safe(vedge2type, stream_ptr),
        to_dlpack_safe(vedge2dldr, stream_ptr),
        stream_ptr,
    )
    return hedge2type, hedge2dldr, vedge2type, vedge2dldr


def bwd(
    tri2vtx: torch.Tensor,
    vtx2xyz: torch.Tensor,
    transform_world2pix: torch.Tensor,
    pix2tri: torch.Tensor,
    pix2val: torch.Tensor,
    dldw_pix2val: torch.Tensor,
) -> torch.Tensor:
    """Compute gradient of rasterized edge w.r.t. vertex positions.

    Args:
        :param tri2vtx: (num_tri, 3) uint32
        :param vtx2xyz: (num_vtx, 3) float32
        :param transform_world2pix: (4, 4) float32 - world-to-pixel transform
        :param pix2tri: (H, W) uint32 - triangle index per pixel
        :param dldw_pix2val:
        :param pix2val:

    Returns:
        dldw_vtx2xyz: (num_vtx, 3) float32 - loss gradient w.r.t. each vertex position

    """
    num_tri = tri2vtx.shape[0]
    num_vtx = vtx2xyz.shape[0]
    assert pix2val.ndim == 3
    img_w = pix2val.shape[1]
    img_h = pix2val.shape[0]
    num_vdim = pix2val.shape[2]
    device = tri2vtx.device
    #
    assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
    assert_shape_dtype_device(vtx2xyz, (num_vtx, 3), torch.float32, device)
    assert_shape_dtype_device(pix2tri, (img_h, img_w), torch.uint32, device)
    assert_shape_dtype_device(pix2val, (img_h, img_w, num_vdim), torch.float32, device)
    assert_shape_dtype_device(
        dldw_pix2val, (img_h, img_w, num_vdim), torch.float32, device
    )
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import EdgeGrad, util_torch

    dldw_vtx2xyz = torch.zeros_like(vtx2xyz)
    EdgeGrad.bwd(
        util_torch.to_dlpack_safe(tri2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(dldw_vtx2xyz, stream_ptr),
        util_torch.to_dlpack_safe(
            transform_world2pix.T.contiguous().flatten(), stream_ptr
        ),
        util_torch.to_dlpack_safe(pix2tri, stream_ptr),
        util_torch.to_dlpack_safe(pix2val, stream_ptr),
        util_torch.to_dlpack_safe(dldw_pix2val, stream_ptr),
        stream_ptr,
    )
    return dldw_vtx2xyz


class Autograd(torch.autograd.Function):
    """rasterized edge gradient as a torch.autograd.Function."""

    @staticmethod
    def forward(ctx, tri2vtx, vtx2xyz, transform_world2pix, pix2tri, pix2vin):
        device = tri2vtx.device
        assert tri2vtx.ndim == 2
        num_tri = tri2vtx.shape[0]
        assert_shape_dtype_device(tri2vtx, (num_tri, 3), torch.uint32, device)
        assert pix2vin.ndim == 3
        ctx.save_for_backward(tri2vtx, vtx2xyz, transform_world2pix, pix2tri, pix2vin)
        return pix2vin

    @staticmethod
    def backward(ctx, dldw_pix2vout):
        tri2vtx, vtx2xyz, transform_world2pix, pix2tri, pix2vin = ctx.saved_tensors
        # the gradient may be not contiguous, e.g., when the loss is the sum of the output
        dldw_pix2vout = dldw_pix2vout.contiguous()
        dldw_vtx2xyz = bwd(
            tri2vtx,
            vtx2xyz.detach(),
            transform_world2pix,
            pix2tri,
            pix2vin.detach(),
            dldw_pix2vout,
        )
        dldw_pix2vin = dldw_pix2vout.clone()
        return None, dldw_vtx2xyz, None, None, dldw_pix2vin
