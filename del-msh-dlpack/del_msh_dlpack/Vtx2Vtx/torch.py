import torch
from .. import _CapsuleAsDLPack
from .. import util_torch


def from_uniform_mesh(elem2vtx: torch.Tensor, num_vtx: int, is_self: bool):
    """make vertex surrounding vertex data from uniform mesh"""
    device = elem2vtx.device
    assert len(elem2vtx.shape) == 2
    assert elem2vtx.dtype == torch.uint32
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    from .. import Vtx2Vtx

    cap_vtx2idx, cap_idx2vtx = Vtx2Vtx.from_uniform_mesh(
        util_torch.to_dlpack_safe(elem2vtx, stream_ptr), num_vtx, is_self, stream_ptr
    )
    vtx2idx = torch.from_dlpack(_CapsuleAsDLPack(cap_vtx2idx))
    idx2vtx = torch.from_dlpack(_CapsuleAsDLPack(cap_idx2vtx))
    return vtx2idx, idx2vtx


def graph_screened_poisson(
    vtx2idx: torch.Tensor,
    idx2vtx: torch.Tensor,
    lambda0: float,
    vtx2lhs: torch.Tensor,
    vtx2rhs: torch.Tensor,
    num_iter: int,
    vtx2lhstmp: torch.Tensor | None,
):
    """Solve the linear system from screened Poisson equation using Jacobi method:
    [I + lambda * L] {vtx2lhs} = {vtx2rhs}
    where L = [ .., -1, .., valence, ..,-1, .. ]

    The values are smoothed independently for each component, so they can have any shape
    for each vertex, e.g., (num_vtx, 2) for UV coordinates or (num_vtx, 3, 4) for affine
    matrices.

    Args:
        vtx2idx: (num_vtx + 1,) uint32 - offsets of the adjacent vertices
        idx2vtx: (num_idx,) uint32 - adjacent vertices
        lambda0: strength of the smoothing
        vtx2lhs: (num_vtx, ...) float32 - initial guess, overwritten by the solution
        vtx2rhs: (num_vtx, ...) float32 - same shape as vtx2lhs
        num_iter: number of iterations, each of which updates vtx2lhs twice
        vtx2lhstmp: working array with the same shape as vtx2lhs, or None
    """
    device = vtx2idx.device
    num_vtx = vtx2idx.shape[0] - 1
    if vtx2lhstmp is None:
        vtx2lhstmp = torch.zeros_like(vtx2lhs)
    #
    shape = (num_vtx, *vtx2rhs.shape[1:])
    util_torch.assert_shape_dtype_device(vtx2idx, (num_vtx + 1,), torch.uint32, device)
    util_torch.assert_shape_dtype_device(
        idx2vtx, (idx2vtx.shape[0],), torch.uint32, device
    )
    for vtx2val in (vtx2lhs, vtx2rhs, vtx2lhstmp):
        util_torch.assert_shape_dtype_device(vtx2val, shape, torch.float32, device)
    assert num_iter >= 0
    # these share the memory with the original tensors
    vtx2lhs, vtx2rhs, vtx2lhstmp = (
        v.view(num_vtx, -1) for v in (vtx2lhs, vtx2rhs, vtx2lhstmp)
    )
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import Vtx2Vtx

    Vtx2Vtx.graph_screened_poisson(
        util_torch.to_dlpack_safe(vtx2idx, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        lambda0,
        util_torch.to_dlpack_safe(vtx2lhs, stream_ptr),
        util_torch.to_dlpack_safe(vtx2rhs, stream_ptr),
        num_iter,
        util_torch.to_dlpack_safe(vtx2lhstmp, stream_ptr),
        stream_ptr,
    )


def laplacian_smoothing(
    vtx2idx: torch.Tensor,
    idx2vtx: torch.Tensor,
    lambda0: float,
    vtx2val: torch.Tensor,
    vtx2ave: torch.Tensor,
    num_iter: int,
):
    """Smooth the values on vertices by repeatedly averaging the neighbours:
    ave_i = (lambda * ave_i + sum_j val_j) / (lambda + valence_i), then val = ave
    where j is the neighbour of i. A larger lambda keeps more of the original value.

    Args:
        vtx2val: input values. This is overwritten with the result.
        vtx2ave: output values. Initialize this with a copy of vtx2val, because it
            is used in the first iteration (unless lambda is zero).
    """
    device = vtx2idx.device
    num_vtx = vtx2idx.shape[0] - 1
    num_idx = idx2vtx.shape[0]
    num_vdim = vtx2val.shape[1]
    #
    util_torch.assert_shape_dtype_device(vtx2idx, (num_vtx + 1,), torch.uint32, device)
    util_torch.assert_shape_dtype_device(idx2vtx, (num_idx,), torch.uint32, device)
    util_torch.assert_shape_dtype_device(
        vtx2val, (num_vtx, num_vdim), torch.float32, device
    )
    util_torch.assert_shape_dtype_device(
        vtx2ave, (num_vtx, num_vdim), torch.float32, device
    )
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import Vtx2Vtx

    Vtx2Vtx.laplacian_smoothing(
        util_torch.to_dlpack_safe(vtx2idx, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        lambda0,
        util_torch.to_dlpack_safe(vtx2val, stream_ptr),
        util_torch.to_dlpack_safe(vtx2ave, stream_ptr),
        num_iter,
        stream_ptr,
    )


def multiply_graph_laplacian(
    vtx2idx: torch.Tensor, idx2vtx: torch.Tensor, vtx2rhs: torch.Tensor
) -> torch.Tensor:
    num_vtx = vtx2idx.shape[0] - 1
    num_idx = idx2vtx.shape[0]
    device = vtx2idx.device
    num_vdim = vtx2rhs.shape[1]
    #
    assert vtx2idx.shape == (num_vtx + 1,) and vtx2idx.dtype == torch.uint32
    assert (
        idx2vtx.shape == (num_idx,)
        and idx2vtx.dtype == torch.uint32
        and idx2vtx.device == device
    )
    assert (
        vtx2rhs.shape == (num_vtx, num_vdim)
        and vtx2rhs.dtype == torch.float32
        and vtx2rhs.device == device
    )
    #
    vtx2lhs = torch.zeros_like(vtx2rhs)
    #
    stream_ptr = 0
    if device.type == "cuda":
        torch.cuda.set_device(device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
    #
    from .. import Vtx2Vtx

    Vtx2Vtx.multiply_graph_laplacian(
        util_torch.to_dlpack_safe(vtx2idx, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        util_torch.to_dlpack_safe(vtx2rhs, stream_ptr),
        util_torch.to_dlpack_safe(vtx2lhs, stream_ptr),
        stream_ptr,
    )
    return vtx2lhs


class GraphLaplacian(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vtx2idx, idx2vtx, x):
        ctx.save_for_backward(vtx2idx, idx2vtx)
        return multiply_graph_laplacian(vtx2idx.detach(), idx2vtx.detach(), x.detach())

    @staticmethod
    def backward(ctx, dw_lx):
        vtx2idx, idx2vtx = ctx.saved_tensors
        # the gradient may be not contiguous, e.g., when the loss is the sum of the output
        dw_vtx2xyz = multiply_graph_laplacian(
            vtx2idx.detach(), idx2vtx.detach(), dw_lx.detach().contiguous()
        )
        return None, None, dw_vtx2xyz


class SmoothGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vtx2idx, idx2vtx, x, num_iter: int):
        ctx.save_for_backward(vtx2idx, idx2vtx)
        ctx.num_iter = num_iter
        return x

    @staticmethod
    def backward(ctx, dldw_x):
        vtx2idx, idx2vtx = ctx.saved_tensors
        # the gradient may be not contiguous, e.g., when the loss is the sum of the output
        dldw_x = dldw_x.detach().contiguous()
        tmp = dldw_x.clone()
        # clone the gradient because `laplacian_smoothing` overwrites the input
        laplacian_smoothing(
            vtx2idx.detach(),
            idx2vtx.detach(),
            1.0,
            dldw_x.clone(),
            tmp,
            ctx.num_iter,
        )
        return None, None, tmp, None
