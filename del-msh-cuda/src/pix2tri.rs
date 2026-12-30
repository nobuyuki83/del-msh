use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

const MODULE: &str = "del_msh::pix2tri";

/// CUDA version of `del_msh_cpu::pix2tri::pix2tri_by_raycast`
/// * `img_shape` - (width, height)
#[allow(clippy::too_many_arguments)]
pub fn pix2tri_by_raycast(
    stream: cu::CUstream,
    pix2tri: &CuVecMut<u32>,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    node2tri_btree: &CuVec<[u32; 3]>,
    node2aabb: &CuVec<[f32; 6]>,
    img_shape: (usize, usize),
    transform_ndc2world: &CuVec<f32>,
) -> Result<(), String> {
    let num_pix = img_shape.0 * img_shape.1;
    assert_eq!(pix2tri.n, num_pix);
    assert_eq!(node2tri_btree.n, node2aabb.n);
    assert_eq!(transform_ndc2world.n, 16);
    launch(stream, MODULE, "pix2tri_from_raycast", num_pix, |b| {
        b.arg_dptr(pix2tri.dptr);
        b.arg_u32(tri2vtx.n as u32);
        b.arg_dptr(tri2vtx.dptr);
        b.arg_dptr(vtx2xyz.dptr);
        b.arg_u32(img_shape.0 as u32);
        b.arg_u32(img_shape.1 as u32);
        b.arg_dptr(transform_ndc2world.dptr);
        b.arg_dptr(node2tri_btree.dptr);
        b.arg_dptr(node2aabb.dptr);
    })
}

/// CUDA version of `del_msh_cpu::pix2tri::pix2tri_by_rasterization`
/// * `img_shape` - (width, height)
pub fn pix2tri_by_rasterization(
    stream: cu::CUstream,
    pix2tri: &CuVecMut<u32>,
    pix2depth: &CuVecMut<f32>,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    img_shape: (usize, usize),
    transform_world2ndc: &CuVec<f32>,
) -> Result<(), String> {
    let num_pix = img_shape.0 * img_shape.1;
    assert_eq!(pix2tri.n, num_pix);
    assert_eq!(pix2depth.n, num_pix);
    assert_eq!(transform_world2ndc.n, 16);
    // depth in the upper 32 bits and triangle index in the lower 32 bits
    let pix2packed = CuVecMut::<u64>::with_capacity(num_pix)?;
    // fill with the background
    launch(stream, MODULE, "pix2packed_init", num_pix, |b| {
        b.arg_dptr(pix2packed.dptr);
        b.arg_u32(num_pix as u32);
    })?;
    // rasterize the triangles using atomicMax
    launch(
        stream,
        MODULE,
        "pix2tri_from_rasterization",
        tri2vtx.n,
        |b| {
            b.arg_dptr(pix2packed.dptr);
            b.arg_u32(tri2vtx.n as u32);
            b.arg_dptr(tri2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_u32(img_shape.0 as u32);
            b.arg_u32(img_shape.1 as u32);
            b.arg_dptr(transform_world2ndc.dptr);
        },
    )?;
    launch(stream, MODULE, "pix2tri_unpack", num_pix, |b| {
        b.arg_dptr(pix2tri.dptr);
        b.arg_dptr(pix2depth.dptr);
        b.arg_dptr(pix2packed.dptr);
        b.arg_u32(num_pix as u32);
    })
}

/// CUDA version of `del_msh_cpu::pix2tri::interpolate`
#[allow(clippy::too_many_arguments)]
pub fn interpolate(
    stream: cu::CUstream,
    (img_w, img_h): (usize, usize),
    pix2tri: &CuVec<u32>,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    num_vdim: usize,
    vtx2val: &CuVec<f32>,
    transform_ndc2world: &CuVec<f32>,
    pix2val: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_pix = img_w * img_h;
    assert_eq!(pix2tri.n, num_pix);
    assert_eq!(vtx2val.n, vtx2xyz.n * num_vdim);
    assert_eq!(transform_ndc2world.n, 16);
    assert_eq!(pix2val.n, num_pix * num_vdim);
    launch(stream, MODULE, "interpolate", num_pix, |b| {
        b.arg_dptr(pix2tri.dptr);
        b.arg_dptr(tri2vtx.dptr);
        b.arg_dptr(vtx2xyz.dptr);
        b.arg_dptr(vtx2val.dptr);
        b.arg_u32(num_vdim as u32);
        b.arg_dptr(transform_ndc2world.dptr);
        b.arg_u32(img_w as u32);
        b.arg_u32(img_h as u32);
        b.arg_dptr(pix2val.dptr);
    })
}

/// CUDA version of `del_msh_cpu::pix2tri::interpolate_bwd`
#[allow(clippy::too_many_arguments)]
pub fn interpolate_bwd(
    stream: cu::CUstream,
    (img_w, img_h): (usize, usize),
    pix2tri: &CuVec<u32>,
    tri2vtx: &CuVec<[u32; 3]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    num_vdim: usize,
    vtx2val: &CuVec<f32>,
    transform_ndc2world: &CuVec<f32>,
    dldw_pix2val: &CuVec<f32>,
    dldw_vtx2xyz: &CuVecMut<[f32; 3]>,
    dldw_vtx2val: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_pix = img_w * img_h;
    assert_eq!(pix2tri.n, num_pix);
    assert_eq!(vtx2val.n, vtx2xyz.n * num_vdim);
    assert_eq!(transform_ndc2world.n, 16);
    assert_eq!(dldw_pix2val.n, num_pix * num_vdim);
    assert_eq!(dldw_vtx2xyz.n, vtx2xyz.n);
    assert_eq!(dldw_vtx2val.n, vtx2val.n);
    launch(stream, MODULE, "interpolate_bwd", num_pix, |b| {
        b.arg_dptr(pix2tri.dptr);
        b.arg_dptr(tri2vtx.dptr);
        b.arg_dptr(vtx2xyz.dptr);
        b.arg_dptr(vtx2val.dptr);
        b.arg_u32(num_vdim as u32);
        b.arg_dptr(transform_ndc2world.dptr);
        b.arg_dptr(dldw_pix2val.dptr);
        b.arg_u32(img_w as u32);
        b.arg_u32(img_h as u32);
        b.arg_dptr(dldw_vtx2xyz.dptr);
        b.arg_dptr(dldw_vtx2val.dptr);
    })
}

#[test]
fn test_pix2tri() {
    use crate::test_util::*;
    let s = Scene::new();
    let mut pix2tri_raster = vec![u32::MAX; s.num_pix()];
    let mut pix2depth = vec![f32::NEG_INFINITY; s.num_pix()];
    del_msh_cpu::pix2tri::pix2tri_by_rasterization(
        &mut pix2tri_raster,
        &mut pix2depth,
        &s.tri2vtx,
        &s.vtx2xyz,
        s.img_shape,
        &s.world2ndc,
    );
    with_stream(|stream| {
        let (tri2vtx, vtx2xyz) = (gpu(&s.tri2vtx), gpu(&s.vtx2xyz));
        let pix2tri = CuVecMut::with_capacity(s.num_pix()).unwrap();
        pix2tri_by_raycast(
            stream,
            &pix2tri,
            &tri2vtx,
            &vtx2xyz,
            &gpu(&s.node2tri_btree),
            &gpu(&s.node2aabb),
            s.img_shape,
            &gpu(&s.ndc2world),
        )
        .unwrap();
        assert_eq!(cpu(&pix2tri), s.pix2tri);
        let d_pix2depth = CuVecMut::with_capacity(s.num_pix()).unwrap();
        pix2tri_by_rasterization(
            stream,
            &pix2tri,
            &d_pix2depth,
            &tri2vtx,
            &vtx2xyz,
            s.img_shape,
            &gpu(&s.world2ndc),
        )
        .unwrap();
        assert_eq!(cpu(&pix2tri), pix2tri_raster);
        let foreground = |pix2depth: &[f32]| -> Vec<f32> {
            pix2depth
                .iter()
                .zip(&pix2tri_raster)
                .filter(|(_, &i_tri)| i_tri != u32::MAX)
                .map(|(&d, _)| d)
                .collect()
        };
        assert_close(
            &foreground(&cpu(&d_pix2depth)),
            &foreground(&pix2depth),
            1.0e-5,
        );
    });
}

#[test]
fn test_pix2tri_by_rasterization_rotated_camera() {
    use crate::test_util::*;
    use del_geo_core::mat4_col_major;
    let s = Scene::new();
    with_stream(|stream| {
        let (tri2vtx, vtx2xyz) = (gpu(&s.tri2vtx), gpu(&s.vtx2xyz));
        // the near plane cuts the sphere in the second case
        for (dist, near) in [(2.5, 0.3), (1.0, 0.5)] {
            for i_azimuth in 0..12 {
                let theta = i_azimuth as f32 * std::f32::consts::PI / 6.;
                let (c, s_) = (theta.cos(), theta.sin());
                #[rustfmt::skip]
                let rot_y = [
                    c, 0., -s_, 0.,
                    0., 1., 0., 0.,
                    s_, 0., c, 0.,
                    0., 0., 0., 1.,
                ];
                let projection =
                    mat4_col_major::camera_perspective_blender(4. / 3., 24., near, 10., true);
                let translation = mat4_col_major::from_translate(&[0., 0., -dist]);
                let view = mat4_col_major::mult_mat_col_major(&translation, &rot_y);
                let world2ndc = mat4_col_major::mult_mat_col_major(&projection, &view);
                let mut pix2tri = vec![u32::MAX; s.num_pix()];
                let mut pix2depth = vec![f32::NEG_INFINITY; s.num_pix()];
                del_msh_cpu::pix2tri::pix2tri_by_rasterization(
                    &mut pix2tri,
                    &mut pix2depth,
                    &s.tri2vtx,
                    &s.vtx2xyz,
                    s.img_shape,
                    &world2ndc,
                );
                assert!(pix2tri.iter().any(|&i_tri| i_tri != u32::MAX));
                let d_pix2tri = CuVecMut::with_capacity(s.num_pix()).unwrap();
                let d_pix2depth = CuVecMut::with_capacity(s.num_pix()).unwrap();
                pix2tri_by_rasterization(
                    stream,
                    &d_pix2tri,
                    &d_pix2depth,
                    &tri2vtx,
                    &vtx2xyz,
                    s.img_shape,
                    &gpu(&world2ndc),
                )
                .unwrap();
                let num_mismatch = cpu(&d_pix2tri)
                    .iter()
                    .zip(&pix2tri)
                    .filter(|(a, b)| a != b)
                    .count();
                // the order of the triangles matters on their shared edges
                assert!(
                    num_mismatch <= 2,
                    "dist: {dist}, azimuth: {}, mismatch: {num_mismatch}",
                    i_azimuth * 30
                );
            }
        }
    });
}

#[test]
fn test_interpolate() {
    use crate::test_util::*;
    let s = Scene::new();
    let num_vdim = 4;
    let vtx2val = random(s.vtx2xyz.len() * num_vdim, 0);
    let dldw_pix2val = random(s.num_pix() * num_vdim, 1);
    let mut pix2val = vec![0f32; s.num_pix() * num_vdim];
    del_msh_cpu::pix2tri::interpolate(
        s.img_shape,
        &s.pix2tri,
        &s.tri2vtx,
        &s.vtx2xyz,
        num_vdim,
        &vtx2val,
        &s.ndc2world,
        &mut pix2val,
    );
    let mut dldw_vtx2xyz = vec![[0f32; 3]; s.vtx2xyz.len()];
    let mut dldw_vtx2val = vec![0f32; vtx2val.len()];
    del_msh_cpu::pix2tri::interpolate_bwd(
        s.img_shape,
        &s.pix2tri,
        &s.tri2vtx,
        &s.vtx2xyz,
        num_vdim,
        &vtx2val,
        &s.ndc2world,
        &dldw_pix2val,
        &mut dldw_vtx2xyz,
        &mut dldw_vtx2val,
    );
    with_stream(|stream| {
        let (tri2vtx, vtx2xyz) = (gpu(&s.tri2vtx), gpu(&s.vtx2xyz));
        let (pix2tri, ndc2world) = (gpu(&s.pix2tri), gpu(&s.ndc2world));
        let vtx2val = gpu(&vtx2val);
        let d_pix2val = CuVecMut::alloc_zeros(pix2val.len(), stream).unwrap();
        interpolate(
            stream,
            s.img_shape,
            &pix2tri,
            &tri2vtx,
            &vtx2xyz,
            num_vdim,
            &vtx2val,
            &ndc2world,
            &d_pix2val,
        )
        .unwrap();
        assert_close(&cpu(&d_pix2val), &pix2val, 1.0e-3);
        let d_dldw_vtx2xyz = CuVecMut::alloc_zeros(vtx2xyz.n, stream).unwrap();
        let d_dldw_vtx2val = CuVecMut::alloc_zeros(vtx2val.n, stream).unwrap();
        interpolate_bwd(
            stream,
            s.img_shape,
            &pix2tri,
            &tri2vtx,
            &vtx2xyz,
            num_vdim,
            &vtx2val,
            &ndc2world,
            &gpu(&dldw_pix2val),
            &d_dldw_vtx2xyz,
            &d_dldw_vtx2val,
        )
        .unwrap();
        assert_close(
            cpu(&d_dldw_vtx2xyz).as_flattened(),
            dldw_vtx2xyz.as_flattened(),
            1.0e-3,
        );
        assert_close(&cpu(&d_dldw_vtx2val), &dldw_vtx2val, 1.0e-3);
    });
}
