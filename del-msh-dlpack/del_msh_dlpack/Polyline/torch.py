import torch

from .. import Polyline, _CapsuleAsDLPack


def _tensor(cap) -> torch.Tensor:
    return torch.from_dlpack(_CapsuleAsDLPack(cap))


def vtx2xyz_from_helix(
    num_vtx: int, elen: float, rad: float, pitch: float
) -> torch.Tensor:
    """Generate (num_vtx, 3) float32 CPU points on a helix with edge length elen."""
    return _tensor(Polyline.vtx2xyz_from_helix(num_vtx, elen, rad, pitch))


def vtx2framex_from_vtx2xyz(vtx2xyz: torch.Tensor) -> torch.Tensor:
    """Transport a frame axis along an (N, 3) float32 CPU polyline."""
    return _tensor(
        Polyline.vtx2framex_from_vtx2xyz(vtx2xyz.detach().contiguous().__dlpack__())
    )


def vtx2vtx_rods(hair2root: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return adjacency offsets and neighbors for consecutive three-vertex rods.

    hair2root is a uint32 CPU tensor of strand offsets from zero through the
    total vertex count.
    """
    offsets, neighbors = Polyline.vtx2vtx_rods(hair2root.contiguous().__dlpack__())
    return _tensor(offsets), _tensor(neighbors)


def save_wavefront_obj(vtx2xyz: torch.Tensor, path: str) -> None:
    """Write an (N, 3) float32 CPU polyline as an open chain of OBJ line segments."""
    Polyline.save_wavefront_obj(vtx2xyz.detach().contiguous().__dlpack__(), path)
