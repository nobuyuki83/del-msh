use crate::launch::{inverse_mat4, launch};
use del_cudarc::{cu, CuVec, CuVecMut};

/// CUDA version of `del_msh_cpu::pix2depth::pix2depth_from_pix2tri`
/// * `img_shape` - (width, height)
pub fn pix2depth_from_pix2tri(
    stream: cu::CUstream,
    pix2depth: &CuVecMut<f32>,
    pix2tri: &CuVec<u32>,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    img_shape: (usize, usize),
    transform_ndc2world: &CuVec<f32>,
) -> Result<(), String> {
    let num_pix = img_shape.0 * img_shape.1;
    assert_eq!(pix2depth.n, num_pix);
    assert_eq!(pix2tri.n, num_pix);
    let transform_world2ndc = inverse_mat4(transform_ndc2world)?;
    launch(stream, "del_msh::pix2depth", "fwd", num_pix, |b| {
        b.arg_dptr(pix2depth.dptr);
        b.arg_dptr(pix2tri.dptr);
        b.arg_u32(tri2vtx.n as u32);
        b.arg_dptr(tri2vtx.dptr);
        b.arg_dptr(vtx2xyz.dptr);
        b.arg_u32(img_shape.0 as u32);
        b.arg_u32(img_shape.1 as u32);
        b.arg_dptr(transform_ndc2world.dptr);
        b.arg_dptr(transform_world2ndc.dptr);
    })
}

/// CUDA version of `del_msh_cpu::trimesh3_raycast::bwd_continuous` for `del_msh_cpu::pix2depth::Depth`
/// * `img_shape` - (width, height)
#[allow(clippy::too_many_arguments)]
pub fn bwd_wrt_vtx2xyz(
    stream: cu::CUstream,
    pix2tri: &CuVec<u32>,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    dldw_pix2depth: &CuVec<f32>,
    transform_ndc2world: &CuVec<f32>,
    img_shape: (usize, usize),
    dldw_vtx2xyz: &CuVecMut<[f32; 3]>,
) -> Result<(), String> {
    let num_pix = img_shape.0 * img_shape.1;
    assert_eq!(pix2tri.n, num_pix);
    assert_eq!(dldw_pix2depth.n, num_pix);
    assert_eq!(vtx2xyz.n, dldw_vtx2xyz.n);
    let transform_world2ndc = inverse_mat4(transform_ndc2world)?;
    launch(
        stream,
        "del_msh::pix2depth",
        "bwd_wrt_vtx2xyz",
        num_pix,
        |b| {
            b.arg_dptr(dldw_vtx2xyz.dptr);
            b.arg_dptr(pix2tri.dptr);
            b.arg_dptr(tri2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(dldw_pix2depth.dptr);
            b.arg_u32(img_shape.0 as u32);
            b.arg_u32(img_shape.1 as u32);
            b.arg_dptr(transform_ndc2world.dptr);
            b.arg_dptr(transform_world2ndc.dptr);
        },
    )
}

#[test]
fn test_pix2depth() {
    use crate::test_util::*;
    let s = Scene::new();
    let mut pix2depth = vec![0f32; s.num_pix()];
    del_msh_cpu::pix2depth::pix2depth_from_pix2tri(
        &mut pix2depth,
        &s.pix2tri,
        &s.tri2vtx,
        &s.vtx2xyz,
        s.img_shape,
        &s.ndc2world,
    );
    let dldw_pix2depth = random(s.num_pix(), 0);
    let mut dldw_vtx2xyz = vec![[0f32; 3]; s.vtx2xyz.len()];
    del_msh_cpu::trimesh3_raycast::bwd_continuous(
        &s.pix2tri,
        &s.tri2vtx,
        &s.vtx2xyz,
        &dldw_pix2depth,
        &s.ndc2world,
        s.img_shape,
        &mut dldw_vtx2xyz,
        &del_msh_cpu::pix2depth::Depth,
    );
    with_stream(|stream| {
        let (tri2vtx, vtx2xyz) = (gpu(&s.tri2vtx), gpu(&s.vtx2xyz));
        let (pix2tri, ndc2world) = (gpu(&s.pix2tri), gpu(&s.ndc2world));
        let d_pix2depth = CuVecMut::alloc_zeros(s.num_pix(), stream).unwrap();
        pix2depth_from_pix2tri(
            stream,
            &d_pix2depth,
            &pix2tri,
            &tri2vtx,
            &vtx2xyz,
            s.img_shape,
            &ndc2world,
        )
        .unwrap();
        assert_close(&cpu(&d_pix2depth), &pix2depth, 1.0e-5);
        let d_dldw_vtx2xyz = CuVecMut::alloc_zeros(vtx2xyz.n, stream).unwrap();
        bwd_wrt_vtx2xyz(
            stream,
            &pix2tri,
            &tri2vtx,
            &vtx2xyz,
            &gpu(&dldw_pix2depth),
            &ndc2world,
            s.img_shape,
            &d_dldw_vtx2xyz,
        )
        .unwrap();
        assert_close(
            cpu(&d_dldw_vtx2xyz).as_flattened(),
            dldw_vtx2xyz.as_flattened(),
            1.0e-3,
        );
    });
}
