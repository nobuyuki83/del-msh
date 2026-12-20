"""CPU operations on closed 2D loops passed as DLPack capsules."""


def area2(vtx2xy) -> float:
    from ..del_msh_dlpack import polyloop2_area

    return polyloop2_area(vtx2xy)


def tesselation2d(vtx2xy, resolution_edge: float = -1.0, resolution_face: float = -1.0):
    from ..del_msh_dlpack import polyloop2_tesselation2d

    return polyloop2_tesselation2d(vtx2xy, resolution_edge, resolution_face)


def tube_mesh_avoid_intersection3(vtx2xyz, step: float, num_iter: int):
    from ..del_msh_dlpack import polyloop3_tube_mesh_avoid_intersection

    return polyloop3_tube_mesh_avoid_intersection(vtx2xyz, step, num_iter)
