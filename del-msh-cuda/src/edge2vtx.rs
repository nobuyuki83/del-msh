use crate::launch::{inverse_mat4, launch};
use del_cudarc::{cu, CuVec, CuVecMut};

/// CUDA version of `del_msh_cpu::edge2vtx::from_vtx2vtx`
pub fn from_vtx2vtx(
    stream: cu::CUstream,
    vtx2idx_offset: &CuVec<u32>,
    idx2vtx: &CuVec<u32>,
    edge2vtx: &CuVecMut<[u32; 2]>,
) -> Result<(), String> {
    assert_eq!(edge2vtx.n, idx2vtx.n);
    let num_vtx = vtx2idx_offset.n - 1;
    launch(
        stream,
        "del_msh::edge2vtx",
        "edge2vtx_from_vtx2vtx",
        num_vtx,
        |b| {
            b.arg_u32(num_vtx as u32);
            b.arg_dptr(vtx2idx_offset.dptr);
            b.arg_dptr(idx2vtx.dptr);
            b.arg_dptr(edge2vtx.dptr);
        },
    )
}

/// CUDA version of `del_msh_cpu::edge2vtx::contour_for_triangle_mesh`
pub fn contour_for_triangle_mesh(
    stream: cu::CUstream,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    transform_world2ndc: &CuVec<f32>,
    edge2vtx: &CuVec<[u32; 2]>,
    edge2tri: &CuVec<[u32; 2]>,
) -> Result<CuVecMut<[u32; 2]>, String> {
    let num_edge = edge2vtx.n;
    assert_eq!(edge2tri.n, num_edge);
    let transform_ndc2world = inverse_mat4(transform_world2ndc)?;
    // one additional element at the end for the prefix sum
    let edge2flag = CuVecMut::<u32>::alloc_zeros(num_edge + 1, stream)?;
    launch(
        stream,
        "del_msh::edge2vtx",
        "edge2vtx_contour_set_flag",
        num_edge,
        |b| {
            b.arg_u32(num_edge as u32);
            b.arg_dptr(edge2flag.dptr);
            b.arg_dptr(edge2vtx.dptr);
            b.arg_dptr(edge2tri.dptr);
            b.arg_dptr(tri2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(transform_world2ndc.dptr);
            b.arg_dptr(transform_ndc2world.dptr);
        },
    )?;
    let edge2vtx = CuVec::<u32>::from_dptr(edge2vtx.dptr, num_edge * 2);
    let mut cedge2vtx: CuVec<u32> =
        del_cudarc::array1d::compaction_u32(stream, &edge2flag, 2, &edge2vtx).into();
    // hand over the ownership of the memory to the array of the pairs
    let is_free_at_drop = std::mem::replace(&mut cedge2vtx.is_free_at_drop, false);
    Ok(CuVecMut::new(
        cedge2vtx.dptr,
        cedge2vtx.n / 2,
        is_free_at_drop,
    ))
}

#[test]
fn test_from_vtx2vtx() {
    use crate::test_util::*;
    let s = Scene::new();
    let (vtx2idx_offset, idx2vtx) =
        del_msh_cpu::vtx2vtx::from_uniform_mesh(&s.tri2vtx, s.vtx2xyz.len(), false);
    let mut edge2vtx = vec![[0u32; 2]; idx2vtx.len()];
    del_msh_cpu::edge2vtx::from_vtx2vtx(&vtx2idx_offset, &idx2vtx, &mut edge2vtx);
    with_stream(|stream| {
        let d_edge2vtx = CuVecMut::with_capacity(edge2vtx.len()).unwrap();
        from_vtx2vtx(stream, &gpu(&vtx2idx_offset), &gpu(&idx2vtx), &d_edge2vtx).unwrap();
        assert_eq!(cpu(&d_edge2vtx), edge2vtx);
    });
}

#[test]
fn test_contour_for_triangle_mesh() {
    use crate::test_util::*;
    let s = Scene::new();
    let (edge2vtx, edge2tri) = s.edges();
    let expected = s.contour();
    assert!(!expected.is_empty());
    with_stream(|stream| {
        let cedge2vtx = contour_for_triangle_mesh(
            stream,
            &gpu(&s.tri2vtx),
            &gpu(&s.vtx2xyz),
            &gpu(&s.world2ndc),
            &gpu(&edge2vtx),
            &gpu(&edge2tri),
        )
        .unwrap();
        assert!(cedge2vtx.is_free_at_drop);
        assert_eq!(cpu(&cedge2vtx), expected);
    });
}
