import torch
from .. import _CapsuleAsDLPack
from .. import util_torch


def _stream_ptr(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    torch.cuda.set_device(device)
    return torch.cuda.current_stream(device).cuda_stream


def from_vtx2vtx(vtx2idx: torch.Tensor, idx2vtx: torch.Tensor, seed: int = 0):
    """Color the vertices of a graph such that adjacent vertices have different colors.
    The adjacency needs to be symmetric.
    The result is the same on CPU and GPU for the same seed.

    Returns: (num_color, vtx2color)
    """
    device = vtx2idx.device
    assert len(vtx2idx.shape) == 1
    assert len(idx2vtx.shape) == 1
    assert vtx2idx.dtype == torch.uint32
    assert idx2vtx.dtype == torch.uint32
    assert idx2vtx.device == device, "idx2vtx should be on the same device as vtx2idx"
    #
    stream_ptr = _stream_ptr(device)
    from .. import Vtx2Color

    num_color, cap_vtx2color = Vtx2Color.from_vtx2vtx(
        util_torch.to_dlpack_safe(vtx2idx, stream_ptr),
        util_torch.to_dlpack_safe(idx2vtx, stream_ptr),
        seed,
        stream_ptr,
    )
    return num_color, torch.from_dlpack(_CapsuleAsDLPack(cap_vtx2color))


def from_uniform_mesh(elem2vtx: torch.Tensor, num_vtx: int, seed: int = 0):
    """Color the vertices such that vertices sharing an element have different colors.
    The result is the same on CPU and GPU for the same seed.

    Returns: (num_color, vtx2color)
    """
    device = elem2vtx.device
    assert len(elem2vtx.shape) == 2
    assert elem2vtx.dtype == torch.uint32
    #
    stream_ptr = _stream_ptr(device)
    from .. import Vtx2Color

    num_color, cap_vtx2color = Vtx2Color.from_uniform_mesh(
        util_torch.to_dlpack_safe(elem2vtx, stream_ptr), num_vtx, seed, stream_ptr
    )
    return num_color, torch.from_dlpack(_CapsuleAsDLPack(cap_vtx2color))


def color2vtx(vtx2color: torch.Tensor, num_color: int):
    """List the vertices of each color in ascending order.
    The vertices of i_color are idx2vtx[color2idx_offset[i_color]:color2idx_offset[i_color+1]]

    Returns: (color2idx_offset, idx2vtx)
    """
    device = vtx2color.device
    assert len(vtx2color.shape) == 1
    assert vtx2color.dtype == torch.uint32
    #
    stream_ptr = _stream_ptr(device)
    from .. import Vtx2Color

    cap_color2idx_offset, cap_idx2vtx = Vtx2Color.color2vtx(
        util_torch.to_dlpack_safe(vtx2color, stream_ptr), num_color, stream_ptr
    )
    color2idx_offset = torch.from_dlpack(_CapsuleAsDLPack(cap_color2idx_offset))
    idx2vtx = torch.from_dlpack(_CapsuleAsDLPack(cap_idx2vtx))
    return color2idx_offset, idx2vtx
