def subdivide(tri2vtx, vtx2xyz):
    from ..del_msh_dlpack import trimesh_subdivide

    return trimesh_subdivide(tri2vtx, vtx2xyz)
