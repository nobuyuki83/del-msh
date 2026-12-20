"""Topology of polygon meshes in any dimension, passed as CPU DLPack capsules.

A polygon mesh is stored in the CSR format: elem2idx_offset (num_elem + 1,)
and idx2vtx (num_idx,), both uint32. Operations that depend on vertex
positions in 3D are in PolygonMesh3.
"""


def tri2vtx(elem2idx_offset, idx2vtx):
    from ..del_msh_dlpack import polygon_mesh_tri2vtx

    return polygon_mesh_tri2vtx(elem2idx_offset, idx2vtx)


def edge2vtx(elem2idx_offset, idx2vtx, num_vtx: int):
    from ..del_msh_dlpack import polygon_mesh_edge2vtx

    return polygon_mesh_edge2vtx(elem2idx_offset, idx2vtx, num_vtx)


def unify_two_indices(elem2idx_offset, idx2vtxa, idx2vtxb):
    from ..del_msh_dlpack import polygon_mesh_unify_two_indices

    return polygon_mesh_unify_two_indices(elem2idx_offset, idx2vtxa, idx2vtxb)


def extract_flagged(elem2idx_offset, idx2vtx, elem2flag):
    from ..del_msh_dlpack import polygon_mesh_extract_flagged

    return polygon_mesh_extract_flagged(elem2idx_offset, idx2vtx, elem2flag)
