use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

/// CUDA version of `del_msh_cpu::edge2elem::from_edge2vtx_of_tri2vtx_with_vtx2vtx`
pub fn from_edge2vtx_of_tri2vtx_with_vtx2vtx(
    stream: cu::CUstream,
    edge2vtx: &CuVec<[u32; 2]>,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2idx_offset: &CuVec<u32>,
    idx2tri: &CuVec<u32>,
    edge2tri: &CuVecMut<[u32; 2]>,
) -> Result<(), String> {
    let num_edge = edge2vtx.n;
    assert_eq!(edge2tri.n, num_edge);
    launch(
        stream,
        "del_msh::edge2elem",
        "edge2elem_from_edge2vtx_of_tri2vtx",
        num_edge,
        |b| {
            b.arg_u32(num_edge as u32);
            b.arg_dptr(edge2vtx.dptr);
            b.arg_dptr(tri2vtx.dptr);
            b.arg_dptr(vtx2idx_offset.dptr);
            b.arg_dptr(idx2tri.dptr);
            b.arg_dptr(edge2tri.dptr);
        },
    )
}

#[test]
fn test_from_edge2vtx_of_tri2vtx_with_vtx2vtx() {
    use crate::test_util::*;
    let s = Scene::new();
    let (edge2vtx, edge2tri) = s.edges();
    let (vtx2idx_offset, idx2tri) =
        del_msh_cpu::vtx2elem::from_uniform_mesh(&s.tri2vtx, s.vtx2xyz.len());
    with_stream(|stream| {
        let d_edge2tri = CuVecMut::with_capacity(edge2tri.len()).unwrap();
        from_edge2vtx_of_tri2vtx_with_vtx2vtx(
            stream,
            &gpu(&edge2vtx),
            &gpu(&s.tri2vtx),
            &gpu(&vtx2idx_offset),
            &gpu(&idx2tri),
            &d_edge2tri,
        )
        .unwrap();
        assert_eq!(cpu(&d_edge2tri), edge2tri);
    });
}
