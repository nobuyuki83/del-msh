from pathlib import Path

from .. import _CapsuleAsDLPack


def load(path_file: str | Path):
    """Load an OBJ without triangulating faces or merging separate indices.

    Returns (vtx2xyz, vtx2uv, vtx2nrm, elem2idx, idx2vtx_xyz, idx2vtx_uv,
    idx2vtx_nrm, elem2group, group2name, elem2mtl, mtl2name, mtl_file_name).
    Numeric fields are CPU DLPack capsules. Names and the material filename
    are Python lists of strings and a string, respectively.
    """
    from ..del_msh_dlpack import io_wavefront_obj_load

    return io_wavefront_obj_load(path_file)


def _load_arrays(path_file, from_dlpack):
    *arrays, group2name, elem2mtl, mtl2name, mtl_file_name = load(path_file)
    return (
        *(from_dlpack(_CapsuleAsDLPack(cap)) for cap in arrays),
        group2name,
        from_dlpack(_CapsuleAsDLPack(elem2mtl)),
        mtl2name,
        mtl_file_name,
    )


def save_trimesh3(tri2vtx, vtx2xyz, path_file):
    from ..del_msh_dlpack import io_wavefront_obj_save_tri_mesh

    io_wavefront_obj_save_tri_mesh(tri2vtx, vtx2xyz, path_file)
