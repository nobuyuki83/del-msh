def from_vtx2vtx(vtx2idx, idx2vtx, seed: int, stream_ptr=0):
    from ..del_msh_dlpack import vtx2color_pbd_from_vtx2vtx

    num_color, cap_vtx2color = vtx2color_pbd_from_vtx2vtx(
        vtx2idx, idx2vtx, seed, stream_ptr
    )
    return num_color, cap_vtx2color


def from_uniform_mesh(elem2vtx, num_vtx: int, seed: int, stream_ptr=0):
    from ..del_msh_dlpack import vtx2color_pbd_from_uniform_mesh

    num_color, cap_vtx2color = vtx2color_pbd_from_uniform_mesh(
        elem2vtx, num_vtx, seed, stream_ptr
    )
    return num_color, cap_vtx2color


def color2vtx(vtx2color, num_color: int, stream_ptr=0):
    from ..del_msh_dlpack import vtx2color_pbd_color2vtx

    cap_color2idx_offset, cap_idx2vtx = vtx2color_pbd_color2vtx(vtx2color, num_color, stream_ptr)
    return cap_color2idx_offset, cap_idx2vtx
