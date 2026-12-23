def find_nearest_bruteforce(
    elem2idx_offset, idx2vtx, vtx2xyz, wtx2xyz, wtx2elem, wtx2uv, stream_ptr=0
):
    from ..del_msh_dlpack import polygon_mesh3_find_nearest_bruteforce

    polygon_mesh3_find_nearest_bruteforce(
        elem2idx_offset, idx2vtx, vtx2xyz, wtx2xyz, wtx2elem, wtx2uv, stream_ptr
    )


def find_nearest_with_bvh(
    elem2idx_offset,
    idx2vtx,
    vtx2xyz,
    node2elem_btree,
    node2aabb,
    wtx2xyz,
    wtx2elem,
    wtx2uv,
    stream_ptr=0,
):
    from ..del_msh_dlpack import polygon_mesh3_find_nearest_with_bvh

    polygon_mesh3_find_nearest_with_bvh(
        elem2idx_offset,
        idx2vtx,
        vtx2xyz,
        node2elem_btree,
        node2aabb,
        wtx2xyz,
        wtx2elem,
        wtx2uv,
        stream_ptr,
    )


def interpolate_values_at_points(
    elem2idx_offset, idx2vtx, vtx2value, wtx2elem, wtx2uv, wtx2value, stream_ptr=0
):
    from ..del_msh_dlpack import polygon_mesh3_interpolate_values_at_points

    polygon_mesh3_interpolate_values_at_points(
        elem2idx_offset, idx2vtx, vtx2value, wtx2elem, wtx2uv, wtx2value, stream_ptr
    )
