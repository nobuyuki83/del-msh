import numpy as np
import numpy.typing as npt

from .. import UniformMesh, _CapsuleAsDLPack


def _call(fn, elem2vtx: npt.NDArray, num_vtx: int) -> npt.NDArray:
    assert elem2vtx.dtype == np.uint32 and elem2vtx.ndim == 2
    cap = fn(np.ascontiguousarray(elem2vtx).__dlpack__(), num_vtx)
    return np.from_dlpack(_CapsuleAsDLPack(cap)).copy()


def elem2elem_polygon_indexing(elem2vtx: npt.NDArray, num_vtx: int) -> npt.NDArray:
    """Element adjacency of a triangle or quad mesh.

    Face i of an element is its edge from node i to node (i + 1) % num_node.

    Args:
        elem2vtx: (num_elem, 3 or 4) uint32 - vertex indices of the elements
        num_vtx: number of vertices
    Returns:
        elem2elem: (num_elem, num_node) uint32 - element adjacent across each face,
            uint32 max where there is none
    """
    return _call(UniformMesh.elem2elem_polygon_indexing, elem2vtx, num_vtx)


def elem2elem_simplex_indexing(elem2vtx: npt.NDArray, num_vtx: int) -> npt.NDArray:
    """Element adjacency of a line, triangle, or tetrahedron mesh.

    Face i of an element is the face opposite to node i.

    Args:
        elem2vtx: (num_elem, 2, 3, or 4) uint32 - vertex indices of the elements
        num_vtx: number of vertices
    Returns:
        elem2elem: (num_elem, num_node) uint32 - element adjacent across each face,
            uint32 max where there is none
    """
    return _call(UniformMesh.elem2elem_simplex_indexing, elem2vtx, num_vtx)


def elem2group(elem2elem: npt.NDArray) -> tuple[int, npt.NDArray]:
    """Group the elements into connected components.

    Args:
        elem2elem: (num_elem, 2, 3, or 4) uint32 - adjacency from elem2elem_*_indexing,
            uint32 max where there is no adjacent element
    Returns:
        num_group: number of connected components
        elem2group: (num_elem,) uint32 - component of each element
    """
    assert elem2elem.dtype == np.uint32 and elem2elem.ndim == 2
    num_group, cap = UniformMesh.elem2group(np.ascontiguousarray(elem2elem).__dlpack__())
    return num_group, np.from_dlpack(_CapsuleAsDLPack(cap)).copy()
