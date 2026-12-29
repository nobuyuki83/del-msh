use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

/// Unnormalized normal of each triangle (the length is twice the area).
/// CUDA version of `del_msh_cpu::trimesh3::tri2normal`
pub fn tri2normal(
    stream: cu::CUstream,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    tri2normal: &CuVecMut<[f32; 3]>,
) -> Result<(), String> {
    assert_eq!(tri2vtx.n, tri2normal.n);
    launch(stream, "del_msh::trimesh3", "tri2normal", tri2vtx.n, |b| {
        b.arg_u32(tri2vtx.n as u32);
        b.arg_dptr(tri2vtx.dptr);
        b.arg_dptr(vtx2xyz.dptr);
        b.arg_dptr(tri2normal.dptr);
    })
}

/// CUDA version of `del_msh_cpu::trimesh3::bwd_tri2normal`
pub fn bwd_tri2normal(
    stream: cu::CUstream,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    dw_tri2nrm: &CuVec<[f32; 3]>,
    dw_vtx2xyz: &CuVecMut<[f32; 3]>,
) -> Result<(), String> {
    assert_eq!(tri2vtx.n, dw_tri2nrm.n);
    assert_eq!(vtx2xyz.n, dw_vtx2xyz.n);
    dw_vtx2xyz.set_zeros(stream)?;
    launch(
        stream,
        "del_msh::trimesh3",
        "bwd_tri2normal",
        tri2vtx.n,
        |b| {
            b.arg_u32(tri2vtx.n as u32);
            b.arg_dptr(tri2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(dw_tri2nrm.dptr);
            b.arg_dptr(dw_vtx2xyz.dptr);
        },
    )
}

#[test]
fn test_tri2normal() {
    use crate::test_util::*;
    let s = Scene::new();
    let mut expected = vec![[0f32; 3]; s.tri2vtx.len()];
    del_msh_cpu::trimesh3::tri2normal(&s.tri2vtx, &s.vtx2xyz, &mut expected);
    let dw_tri2nrm = random3(s.tri2vtx.len(), 0);
    let mut dw_vtx2xyz = vec![[0f32; 3]; s.vtx2xyz.len()];
    del_msh_cpu::trimesh3::bwd_tri2normal(&s.tri2vtx, &s.vtx2xyz, &dw_tri2nrm, &mut dw_vtx2xyz);
    with_stream(|stream| {
        let (tri2vtx, vtx2xyz) = (gpu(&s.tri2vtx), gpu(&s.vtx2xyz));
        let d_tri2normal = CuVecMut::with_capacity(tri2vtx.n).unwrap();
        tri2normal(stream, &tri2vtx, &vtx2xyz, &d_tri2normal).unwrap();
        assert_close(
            cpu(&d_tri2normal).as_flattened(),
            expected.as_flattened(),
            1.0e-5,
        );
        let d_dw_vtx2xyz = CuVecMut::with_capacity(vtx2xyz.n).unwrap();
        bwd_tri2normal(stream, &tri2vtx, &vtx2xyz, &gpu(&dw_tri2nrm), &d_dw_vtx2xyz).unwrap();
        assert_close(
            cpu(&d_dw_vtx2xyz).as_flattened(),
            dw_vtx2xyz.as_flattened(),
            1.0e-5,
        );
    });
}
