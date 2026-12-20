import torch

from .. import UniformMesh, _CapsuleAsDLPack


def _call(fn, elem2vtx: torch.Tensor, num_vtx: int) -> torch.Tensor:
    assert elem2vtx.device.type == "cpu"
    assert elem2vtx.dtype == torch.uint32 and elem2vtx.ndim == 2
    cap = fn(elem2vtx.contiguous().__dlpack__(), num_vtx)
    return torch.from_dlpack(_CapsuleAsDLPack(cap))


def elem2elem_polygon_indexing(elem2vtx: torch.Tensor, num_vtx: int) -> torch.Tensor:
    """Element adjacency of a triangle or quad mesh. CPU only.

    Face i of an element is its edge from node i to node (i + 1) % num_node.

    Args:
        elem2vtx: (num_elem, 3 or 4) uint32 - vertex indices of the elements
        num_vtx: number of vertices
    Returns:
        elem2elem: (num_elem, num_node) uint32 - element adjacent across each face,
            uint32 max where there is none
    """
    return _call(UniformMesh.elem2elem_polygon_indexing, elem2vtx, num_vtx)


def elem2elem_simplex_indexing(elem2vtx: torch.Tensor, num_vtx: int) -> torch.Tensor:
    """Element adjacency of a line, triangle, or tetrahedron mesh. CPU only.

    Face i of an element is the face opposite to node i.

    Args:
        elem2vtx: (num_elem, 2, 3, or 4) uint32 - vertex indices of the elements
        num_vtx: number of vertices
    Returns:
        elem2elem: (num_elem, num_node) uint32 - element adjacent across each face,
            uint32 max where there is none
    """
    return _call(UniformMesh.elem2elem_simplex_indexing, elem2vtx, num_vtx)


def elem2group(elem2elem: torch.Tensor) -> tuple[int, torch.Tensor]:
    """Group the elements into connected components. CPU only.

    Args:
        elem2elem: (num_elem, 2, 3, or 4) uint32 - adjacency from elem2elem_*_indexing,
            uint32 max where there is no adjacent element
    Returns:
        num_group: number of connected components
        elem2group: (num_elem,) uint32 - component of each element
    """
    assert elem2elem.device.type == "cpu"
    assert elem2elem.dtype == torch.uint32 and elem2elem.ndim == 2
    num_group, cap = UniformMesh.elem2group(elem2elem.contiguous().__dlpack__())
    return num_group, torch.from_dlpack(_CapsuleAsDLPack(cap))
