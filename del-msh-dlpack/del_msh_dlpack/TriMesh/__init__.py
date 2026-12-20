def subdivide(tri2vtx, vtx2xyz):
    from ..del_msh_dlpack import trimesh_subdivide

    return trimesh_subdivide(tri2vtx, vtx2xyz)


def vtx2vtx(tri2vtx, num_vtx: int, is_self: bool = False, stream_ptr=0):
    from .. import Vtx2Vtx

    return Vtx2Vtx.from_uniform_mesh(tri2vtx, num_vtx, is_self, stream_ptr)


def tri2distance(idx_tri: int, tri2tri):
    from ..del_msh_dlpack import trimesh_tri2distance

    return trimesh_tri2distance(idx_tri, tri2tri)


def tri2tri(tri2vtx, num_vtx: int):
    from ..del_msh_dlpack import trimesh_tri2tri

    return trimesh_tri2tri(tri2vtx, num_vtx)


def tri2area(tri2vtx, vtx2xyz):
    from ..del_msh_dlpack import trimesh_tri2area

    return trimesh_tri2area(tri2vtx, vtx2xyz)


def unify_two_indices(tri2vtxa, tri2vtxb):
    from ..del_msh_dlpack import trimesh_unify_two_indices

    return trimesh_unify_two_indices(tri2vtxa, tri2vtxb)


def unindexing(tri2vtx, vtx2val):
    from ..del_msh_dlpack import trimesh_unindexing

    return trimesh_unindexing(tri2vtx, vtx2val)


def boundaryedge2vtx(tri2vtx, num_vtx: int):
    from ..del_msh_dlpack import trimesh_boundaryedge2vtx

    return trimesh_boundaryedge2vtx(tri2vtx, num_vtx)


def tri2circumcenter(tri2vtx, vtx2xyz):
    from ..del_msh_dlpack import trimesh_tri2circumcenter

    return trimesh_tri2circumcenter(tri2vtx, vtx2xyz)


def sample_uniformly(cumsum_tri2area, smpl2val01):
    from ..del_msh_dlpack import trimesh_sample_uniformly

    return trimesh_sample_uniformly(cumsum_tri2area, smpl2val01)


def extract(tri2vtx, num_vtx: int, tri2trinew, num_tri_new: int):
    from ..del_msh_dlpack import trimesh_extract

    return trimesh_extract(tri2vtx, num_vtx, tri2trinew, num_tri_new)
