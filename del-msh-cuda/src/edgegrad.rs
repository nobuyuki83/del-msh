use crate::launch::launch_with_config;
use del_cudarc::{cu, CuVec, CuVecMut};

const BLOCK: u32 = 16;

fn num_block(num_edge_w: usize, num_edge_h: usize) -> (u32, u32, u32) {
    (
        (num_edge_w as u32).div_ceil(BLOCK),
        (num_edge_h as u32).div_ceil(BLOCK),
        1,
    )
}

/// CUDA version of `del_msh_cpu::edgegrad::bwd`
#[allow(clippy::too_many_arguments)]
pub fn bwd(
    stream: cu::CUstream,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    dldw_vtx2xyz: &CuVecMut<[f32; 3]>,
    transform_world2pix: &CuVec<f32>,
    (img_w, img_h): (usize, usize),
    pix2tri: &CuVec<u32>,
    num_vdim: usize,
    pix2val: &CuVec<f32>,
    dldw_pix2val: &CuVec<f32>,
) -> Result<(), String> {
    assert_eq!(vtx2xyz.n, dldw_vtx2xyz.n);
    assert_eq!(transform_world2pix.n, 16);
    assert_eq!(pix2tri.n, img_w * img_h);
    assert_eq!(pix2val.n, img_w * img_h * num_vdim);
    assert_eq!(dldw_pix2val.n, img_w * img_h * num_vdim);
    for (kernel, grid_dim) in [
        ("bwd_hedge", num_block(img_w, img_h - 1)),
        ("bwd_vedge", num_block(img_w - 1, img_h)),
    ] {
        launch_with_config(
            stream,
            "del_msh::edgegrad",
            kernel,
            grid_dim,
            (BLOCK, BLOCK, 1),
            |b| {
                b.arg_dptr(tri2vtx.dptr);
                b.arg_dptr(vtx2xyz.dptr);
                b.arg_dptr(dldw_vtx2xyz.dptr);
                b.arg_dptr(transform_world2pix.dptr);
                b.arg_u32(img_w as u32);
                b.arg_u32(img_h as u32);
                b.arg_dptr(pix2tri.dptr);
                b.arg_u32(num_vdim as u32);
                b.arg_dptr(pix2val.dptr);
                b.arg_dptr(dldw_pix2val.dptr);
            },
        )?;
    }
    Ok(())
}

/// CUDA version of `del_msh_cpu::edgegrad::edge_gradient_and_type`
#[allow(clippy::too_many_arguments)]
pub fn edge_gradient_and_type(
    stream: cu::CUstream,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    transform_world2pix: &CuVec<f32>,
    (img_w, img_h): (usize, usize),
    pix2tri: &CuVec<u32>,
    num_vdim: usize,
    pix2val: &CuVec<f32>,
    dldw_pix2val: &CuVec<f32>,
    hedge2type: &CuVecMut<u8>,
    hedge2dldr: &CuVecMut<f32>,
    vedge2type: &CuVecMut<u8>,
    vedge2dldr: &CuVecMut<f32>,
) -> Result<(), String> {
    assert_eq!(transform_world2pix.n, 16);
    assert_eq!(pix2tri.n, img_w * img_h);
    assert_eq!(pix2val.n, img_w * img_h * num_vdim);
    assert_eq!(dldw_pix2val.n, img_w * img_h * num_vdim);
    assert_eq!(hedge2type.n, img_w * (img_h - 1));
    assert_eq!(hedge2dldr.n, img_w * (img_h - 1));
    assert_eq!(vedge2type.n, (img_w - 1) * img_h);
    assert_eq!(vedge2dldr.n, (img_w - 1) * img_h);
    for (kernel, grid_dim, edge2type, edge2dldr) in [
        (
            "hedge_gradient_and_type",
            num_block(img_w, img_h - 1),
            hedge2type,
            hedge2dldr,
        ),
        (
            "vedge_gradient_and_type",
            num_block(img_w - 1, img_h),
            vedge2type,
            vedge2dldr,
        ),
    ] {
        launch_with_config(
            stream,
            "del_msh::edgegrad",
            kernel,
            grid_dim,
            (BLOCK, BLOCK, 1),
            |b| {
                b.arg_dptr(tri2vtx.dptr);
                b.arg_dptr(vtx2xyz.dptr);
                b.arg_dptr(transform_world2pix.dptr);
                b.arg_u32(img_w as u32);
                b.arg_u32(img_h as u32);
                b.arg_dptr(pix2tri.dptr);
                b.arg_u32(num_vdim as u32);
                b.arg_dptr(pix2val.dptr);
                b.arg_dptr(dldw_pix2val.dptr);
                b.arg_dptr(edge2type.dptr);
                b.arg_dptr(edge2dldr.dptr);
            },
        )?;
    }
    Ok(())
}

#[test]
fn test_edgegrad() {
    use crate::test_util::*;
    let s = Scene::new();
    let (img_w, img_h) = s.img_shape;
    let num_vdim = 2;
    let occ = s.occupancy();
    let pix2val: Vec<f32> = occ.iter().flat_map(|&v| [v, 2. * v]).collect();
    let dldw_pix2val = random(pix2val.len(), 0);
    let mut dldw_vtx2xyz = vec![[0f32; 3]; s.vtx2xyz.len()];
    del_msh_cpu::edgegrad::bwd(
        &s.tri2vtx,
        &s.vtx2xyz,
        &mut dldw_vtx2xyz,
        &s.world2pix,
        s.img_shape,
        &s.pix2tri,
        num_vdim,
        &pix2val,
        &dldw_pix2val,
    );
    let (num_hedge, num_vedge) = (img_w * (img_h - 1), (img_w - 1) * img_h);
    let (mut hedge2type, mut hedge2dldr) = (vec![0u8; num_hedge], vec![0f32; num_hedge]);
    let (mut vedge2type, mut vedge2dldr) = (vec![0u8; num_vedge], vec![0f32; num_vedge]);
    del_msh_cpu::edgegrad::edge_gradient_and_type(
        &s.tri2vtx,
        &s.vtx2xyz,
        &s.world2pix,
        s.img_shape,
        &s.pix2tri,
        num_vdim,
        &pix2val,
        &dldw_pix2val,
        &mut hedge2type,
        &mut hedge2dldr,
        &mut vedge2type,
        &mut vedge2dldr,
    );
    with_stream(|stream| {
        let (tri2vtx, vtx2xyz) = (gpu(&s.tri2vtx), gpu(&s.vtx2xyz));
        let (world2pix, pix2tri) = (gpu(&s.world2pix), gpu(&s.pix2tri));
        let (pix2val, dldw_pix2val) = (gpu(&pix2val), gpu(&dldw_pix2val));
        let d_dldw_vtx2xyz = CuVecMut::alloc_zeros(vtx2xyz.n, stream).unwrap();
        bwd(
            stream,
            &tri2vtx,
            &vtx2xyz,
            &d_dldw_vtx2xyz,
            &world2pix,
            s.img_shape,
            &pix2tri,
            num_vdim,
            &pix2val,
            &dldw_pix2val,
        )
        .unwrap();
        assert_close(
            cpu(&d_dldw_vtx2xyz).as_flattened(),
            dldw_vtx2xyz.as_flattened(),
            1.0e-4,
        );
        let d_hedge2type = CuVecMut::alloc_zeros(num_hedge, stream).unwrap();
        let d_hedge2dldr = CuVecMut::alloc_zeros(num_hedge, stream).unwrap();
        let d_vedge2type = CuVecMut::alloc_zeros(num_vedge, stream).unwrap();
        let d_vedge2dldr = CuVecMut::alloc_zeros(num_vedge, stream).unwrap();
        edge_gradient_and_type(
            stream,
            &tri2vtx,
            &vtx2xyz,
            &world2pix,
            s.img_shape,
            &pix2tri,
            num_vdim,
            &pix2val,
            &dldw_pix2val,
            &d_hedge2type,
            &d_hedge2dldr,
            &d_vedge2type,
            &d_vedge2dldr,
        )
        .unwrap();
        assert_eq!(cpu(&d_hedge2type), hedge2type);
        assert_eq!(cpu(&d_vedge2type), vedge2type);
        assert_close(&cpu(&d_hedge2dldr), &hedge2dldr, 1.0e-4);
        assert_close(&cpu(&d_vedge2dldr), &vedge2dldr, 1.0e-4);
    });
}
