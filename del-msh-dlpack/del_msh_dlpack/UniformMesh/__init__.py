"""Topology of uniform meshes, passed as CPU DLPack capsules.

A uniform mesh consists of elements that all have the same number of nodes
(e.g., line segments, triangles, quads, or tetrahedra). It is stored as
elem2vtx (num_elem, num_node), uint32.
"""


def elem2elem_polygon_indexing(elem2vtx, num_vtx: int):
    from ..del_msh_dlpack import uniform_mesh_elem2elem_polygon_indexing

    return uniform_mesh_elem2elem_polygon_indexing(elem2vtx, num_vtx)


def elem2elem_simplex_indexing(elem2vtx, num_vtx: int):
    from ..del_msh_dlpack import uniform_mesh_elem2elem_simplex_indexing

    return uniform_mesh_elem2elem_simplex_indexing(elem2vtx, num_vtx)


def elem2group(elem2elem):
    from ..del_msh_dlpack import uniform_mesh_elem2group

    return uniform_mesh_elem2group(elem2elem)
