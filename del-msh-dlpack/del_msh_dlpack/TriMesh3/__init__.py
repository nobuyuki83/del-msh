def tri2normal(tri2vtx, vtx2xyz, tri2normal, stream_ptr=0):
    from ..del_msh_dlpack import trimesh3_tri2normal

    trimesh3_tri2normal(tri2vtx, vtx2xyz, tri2normal, stream_ptr)


def bwd_tri2normal(tri2vtx, vtx2xyz, dw_tri2normal, dw_vtx2xyz, stream_ptr=0):
    from ..del_msh_dlpack import trimesh3_bwd_tri2normal

    trimesh3_bwd_tri2normal(tri2vtx, vtx2xyz, dw_tri2normal, dw_vtx2xyz, stream_ptr)


def load_nastran(path_file: str):
    from ..del_msh_dlpack import io_nastran_load_tri_mesh

    return io_nastran_load_tri_mesh(path_file)


def torus(major_raidus: float, minor_radius: float, ndiv_major: int, ndiv_minor: int):
    from ..del_msh_dlpack import trimesh3_primitive_torus_zup

    return trimesh3_primitive_torus_zup(
        major_raidus, minor_radius, ndiv_major, ndiv_minor
    )


def sphere(raidus: float, ndiv_longtitude: int, ndiv_latitude: int):
    from ..del_msh_dlpack import trimesh3_primitive_sphere_yup

    return trimesh3_primitive_sphere_yup(raidus, ndiv_longtitude, ndiv_latitude)


def capsule(
    radius: float,
    length: float,
    ndiv_circumference: int,
    ndiv_longtitude: int,
    ndiv_length: int,
):
    from ..del_msh_dlpack import trimesh3_primitive_capsule_yup

    return trimesh3_primitive_capsule_yup(
        radius, length, ndiv_circumference, ndiv_longtitude, ndiv_length
    )


def cylinder(
    radius: float,
    length: float,
    ndiv_circumference: int,
    ndiv_length: int,
    is_closed_end: bool = True,
    is_center: bool = True,
):
    from ..del_msh_dlpack import trimesh3_primitive_cylinder_yup

    return trimesh3_primitive_cylinder_yup(
        radius, length, ndiv_circumference, ndiv_length, is_closed_end, is_center
    )


def hemisphere(radius: float, ndiv_longtitude: int, ndiv_latitude: int):
    from ..del_msh_dlpack import trimesh3_primitive_hemisphere_zup

    return trimesh3_primitive_hemisphere_zup(radius, ndiv_longtitude, ndiv_latitude)


def make_bvhnode2aabb_from_bvhnodes(
    tri2vtx, vtx2xyz0, vtx2xyz1, node2tri_btree, node2aabb, stream_ptr=0
):
    from ..del_msh_dlpack import bvhnode2aabb_update_aabb

    bvhnode2aabb_update_aabb(
        node2aabb, 0, node2tri_btree, tri2vtx, vtx2xyz0, vtx2xyz1, stream_ptr
    )


def cotangent_laplacian(tri2vtx, vtx2xyz):
    from ..del_msh_dlpack import trimesh3_cotangent_laplacian

    return trimesh3_cotangent_laplacian(tri2vtx, vtx2xyz)


def extend_avoid_intersection(tri2vtx, vtx2xyz, step: float, num_iter: int):
    from ..del_msh_dlpack import trimesh3_extend_avoid_intersection

    return trimesh3_extend_avoid_intersection(tri2vtx, vtx2xyz, step, num_iter)
