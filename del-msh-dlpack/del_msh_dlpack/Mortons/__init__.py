def make_vtx2morton_from_vtx2co(vtx2co, transform_co2unit, vtx2morton, stream_ptr=0):
    from ..del_msh_dlpack import mortons_vtx2morton_from_vtx2co

    vtx2morton = mortons_vtx2morton_from_vtx2co(
        vtx2co, transform_co2unit, vtx2morton, stream_ptr
    )
    return vtx2morton


def make_bvhnodes_from_sorted_mortons(
    idx2obj, idx2morton, node2obj_btree, stream_ptr=0
):
    from ..del_msh_dlpack import mortons_make_bvhnodes_from_sorted_mortons

    mortons_make_bvhnodes_from_sorted_mortons(
        idx2obj, idx2morton, node2obj_btree, stream_ptr
    )
