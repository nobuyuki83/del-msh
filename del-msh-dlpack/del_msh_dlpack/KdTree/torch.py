import torch

from .. import KdTree, _CapsuleAsDLPack


def build_topology(vtx2xy: torch.Tensor) -> torch.Tensor:
    """Build an (N, 3) tree from (N, 2) float64 CPU points.

    Rows contain the point index and left and right child indices.
    Indices are native-width unsigned integers with the maximum value for missing children.
    """
    cap = KdTree.build_topology(vtx2xy.detach().contiguous().__dlpack__())
    return torch.from_dlpack(_CapsuleAsDLPack(cap))


def build_edge(
    tree: torch.Tensor, vtx2xy: torch.Tensor, vmin=None, vmax=None
) -> torch.Tensor:
    """Return (N + 4, 2, 2) float64 CPU split segments and bounding box edges.

    The box defaults to the point bounds. Supply two XY pairs to override it.
    """
    cap = KdTree.build_edge(
        tree.contiguous().__dlpack__(),
        vtx2xy.detach().contiguous().__dlpack__(),
        vmin,
        vmax,
    )
    return torch.from_dlpack(_CapsuleAsDLPack(cap))
