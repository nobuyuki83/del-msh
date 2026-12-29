use crate::launch::{launch, launch_with_config, to_u32};
use del_cudarc::{cu, CuVec, CuVecMut};

const NUM_THREAD_PER_BLOCK: u32 = 128;

/// Index of the edge plus one that writes to each pixel, or zero if there is no such edge
fn pix2edge(
    stream: cu::CUstream,
    cedge2vtx: &CuVec<[u32; 2]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    transform_world2pix: &CuVec<f32>,
    img_shape: (usize, usize),
    pix2tri: &CuVec<u32>,
) -> Result<CuVecMut<u32>, String> {
    let pix2edge = CuVecMut::<u32>::alloc_zeros(pix2tri.n, stream)?;
    let num_cedge = to_u32(cedge2vtx.n)?;
    launch_with_config(
        stream,
        "del_msh::differentiable_rasterizer",
        "antialias_pix2edge",
        (num_cedge.div_ceil(NUM_THREAD_PER_BLOCK), 1, 1),
        (NUM_THREAD_PER_BLOCK, 1, 1),
        |b| {
            b.arg_u32(num_cedge);
            b.arg_dptr(cedge2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(transform_world2pix.dptr);
            b.arg_u32(img_shape.0 as u32);
            b.arg_u32(img_shape.1 as u32);
            b.arg_dptr(pix2tri.dptr);
            b.arg_dptr(pix2edge.dptr);
        },
    )?;
    Ok(pix2edge)
}

/// The blending that is effective for each pixel
/// # Returns
/// (`pix2edge`, `pix2jpix`, `pix2ratio`) - see [`pix2edge`] for the first one.
/// The others are the pixel to blend with and the ratio, valid only if the first one is not zero.
#[allow(clippy::type_complexity)]
fn pix2blend(
    stream: cu::CUstream,
    cedge2vtx: &CuVec<[u32; 2]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    transform_world2pix: &CuVec<f32>,
    img_shape: (usize, usize),
    pix2tri: &CuVec<u32>,
) -> Result<(CuVecMut<u32>, CuVecMut<u32>, CuVecMut<f32>), String> {
    let num_cedge = to_u32(cedge2vtx.n)?;
    let pix2jpix = CuVecMut::<u32>::with_capacity(pix2tri.n)?;
    let pix2ratio = CuVecMut::<f32>::with_capacity(pix2tri.n)?;
    if num_cedge == 0 {
        let pix2edge = CuVecMut::<u32>::alloc_zeros(pix2tri.n, stream)?;
        return Ok((pix2edge, pix2jpix, pix2ratio));
    }
    let pix2edge = pix2edge(
        stream,
        cedge2vtx,
        vtx2xyz,
        transform_world2pix,
        img_shape,
        pix2tri,
    )?;
    launch_with_config(
        stream,
        "del_msh::differentiable_rasterizer",
        "antialias_pix2blend",
        (num_cedge.div_ceil(NUM_THREAD_PER_BLOCK), 1, 1),
        (NUM_THREAD_PER_BLOCK, 1, 1),
        |b| {
            b.arg_u32(num_cedge);
            b.arg_dptr(cedge2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(transform_world2pix.dptr);
            b.arg_u32(img_shape.0 as u32);
            b.arg_u32(img_shape.1 as u32);
            b.arg_dptr(pix2tri.dptr);
            b.arg_dptr(pix2edge.dptr);
            b.arg_dptr(pix2jpix.dptr);
            b.arg_dptr(pix2ratio.dptr);
        },
    )?;
    Ok((pix2edge, pix2jpix, pix2ratio))
}

/// CUDA version of `del_msh_cpu::antialias::antialias`
/// * `img_shape` - (width, height)
#[allow(clippy::too_many_arguments)]
pub fn antialias(
    stream: cu::CUstream,
    cedge2vtx: &CuVec<[u32; 2]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    transform_world2pix: &CuVec<f32>,
    img_shape: (usize, usize),
    pix2tri: &CuVec<u32>,
    pix2vin: &CuVec<f32>,
    pix2vout: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_pix = img_shape.0 * img_shape.1;
    assert_eq!(transform_world2pix.n, 16);
    assert_eq!(pix2tri.n, num_pix);
    assert_eq!(pix2vin.n, num_pix);
    assert_eq!(pix2vout.n, num_pix);
    let num_cedge = to_u32(cedge2vtx.n)?;
    if num_cedge == 0 {
        return Ok(());
    }
    let pix2edge = pix2edge(
        stream,
        cedge2vtx,
        vtx2xyz,
        transform_world2pix,
        img_shape,
        pix2tri,
    )?;
    launch_with_config(
        stream,
        "del_msh::differentiable_rasterizer",
        "antialias_fwd",
        (num_cedge.div_ceil(NUM_THREAD_PER_BLOCK), 1, 1),
        (NUM_THREAD_PER_BLOCK, 1, 1),
        |b| {
            b.arg_u32(num_cedge);
            b.arg_dptr(cedge2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(transform_world2pix.dptr);
            b.arg_u32(img_shape.0 as u32);
            b.arg_u32(img_shape.1 as u32);
            b.arg_dptr(pix2tri.dptr);
            b.arg_dptr(pix2edge.dptr);
            b.arg_dptr(pix2vin.dptr);
            b.arg_dptr(pix2vout.dptr);
        },
    )
}

/// CUDA version of `del_msh_cpu::antialias::bwd_antialias`
/// * `img_shape` - (width, height)
#[allow(clippy::too_many_arguments)]
pub fn bwd_antialias(
    stream: cu::CUstream,
    cedge2vtx: &CuVec<[u32; 2]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    dldw_vtx2xyz: &CuVecMut<[f32; 3]>,
    transform_world2pix: &CuVec<f32>,
    img_shape: (usize, usize),
    pix2val: &CuVec<f32>,
    dldw_pix2val: &CuVec<f32>,
    pix2tri: &CuVec<u32>,
) -> Result<(), String> {
    let num_pix = img_shape.0 * img_shape.1;
    assert_eq!(vtx2xyz.n, dldw_vtx2xyz.n);
    assert_eq!(transform_world2pix.n, 16);
    assert_eq!(pix2val.n, num_pix);
    assert_eq!(dldw_pix2val.n, num_pix);
    assert_eq!(pix2tri.n, num_pix);
    let num_cedge = to_u32(cedge2vtx.n)?;
    if num_cedge == 0 {
        return Ok(());
    }
    let (pix2edge, pix2jpix, _pix2ratio) = pix2blend(
        stream,
        cedge2vtx,
        vtx2xyz,
        transform_world2pix,
        img_shape,
        pix2tri,
    )?;
    launch_with_config(
        stream,
        "del_msh::differentiable_rasterizer",
        "antialias_bwd",
        (num_cedge.div_ceil(NUM_THREAD_PER_BLOCK), 1, 1),
        (NUM_THREAD_PER_BLOCK, 1, 1),
        |b| {
            b.arg_u32(num_cedge);
            b.arg_dptr(cedge2vtx.dptr);
            b.arg_dptr(vtx2xyz.dptr);
            b.arg_dptr(dldw_vtx2xyz.dptr);
            b.arg_dptr(transform_world2pix.dptr);
            b.arg_u32(img_shape.0 as u32);
            b.arg_u32(img_shape.1 as u32);
            b.arg_dptr(pix2val.dptr);
            b.arg_dptr(dldw_pix2val.dptr);
            b.arg_dptr(pix2tri.dptr);
            b.arg_dptr(pix2edge.dptr);
            b.arg_dptr(pix2jpix.dptr);
        },
    )
}

/// CUDA version of `del_msh_cpu::antialias::bwd_antialias_pix2vin`
/// * `img_shape` - (width, height)
/// * `dldw_pix2vin` - the gradient is added to this array
#[allow(clippy::too_many_arguments)]
pub fn bwd_antialias_pix2vin(
    stream: cu::CUstream,
    cedge2vtx: &CuVec<[u32; 2]>,
    vtx2xyz: &CuVec<[f32; 3]>,
    transform_world2pix: &CuVec<f32>,
    img_shape: (usize, usize),
    pix2tri: &CuVec<u32>,
    dldw_pix2vout: &CuVec<f32>,
    dldw_pix2vin: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_pix = img_shape.0 * img_shape.1;
    assert_eq!(transform_world2pix.n, 16);
    assert_eq!(pix2tri.n, num_pix);
    assert_eq!(dldw_pix2vout.n, num_pix);
    assert_eq!(dldw_pix2vin.n, num_pix);
    let (pix2edge, pix2jpix, pix2ratio) = pix2blend(
        stream,
        cedge2vtx,
        vtx2xyz,
        transform_world2pix,
        img_shape,
        pix2tri,
    )?;
    launch(
        stream,
        "del_msh::differentiable_rasterizer",
        "antialias_bwd_pix2vin",
        num_pix,
        |b| {
            b.arg_u32(num_pix as u32);
            b.arg_dptr(pix2edge.dptr);
            b.arg_dptr(pix2jpix.dptr);
            b.arg_dptr(pix2ratio.dptr);
            b.arg_dptr(dldw_pix2vout.dptr);
            b.arg_dptr(dldw_pix2vin.dptr);
        },
    )
}

/// Compare the forward and the backward with the CPU version
#[cfg(test)]
fn compare_with_cpu(
    cedge2vtx: &[[u32; 2]],
    vtx2xyz: &[[f32; 3]],
    world2pix: &[f32; 16],
    img_shape: (usize, usize),
    pix2tri: &[u32],
) -> usize {
    use crate::test_util::*;
    let pix2vin: Vec<f32> = pix2tri
        .iter()
        .map(|&i| if i == u32::MAX { 0. } else { 1. })
        .collect();
    // When several edges write to the same pixel, the value of one of them remains.
    // It is the last edge both on the CPU and the GPU, but the pixels that an edge crosses
    // may differ by rounding. Hence, compare with the values written by each edge.
    let edge2pix2vout: Vec<Vec<f32>> = cedge2vtx
        .chunks(1)
        .map(|cedge2vtx| {
            let mut pix2vout = pix2vin.clone();
            del_msh_cpu::antialias::antialias(
                cedge2vtx,
                vtx2xyz,
                world2pix,
                img_shape,
                pix2tri,
                &pix2vin,
                &mut pix2vout,
            );
            pix2vout
        })
        .collect();
    let dldw_pix2val = random(pix2tri.len(), 0);
    let mut dldw_vtx2xyz = vec![[0f32; 3]; vtx2xyz.len()];
    del_msh_cpu::antialias::bwd_antialias(
        cedge2vtx,
        vtx2xyz,
        &mut dldw_vtx2xyz,
        world2pix,
        img_shape,
        &pix2vin,
        &dldw_pix2val,
        pix2tri,
    );
    let mut num_changed = 0;
    with_stream(|stream| {
        let (cedge2vtx, vtx2xyz) = (gpu(cedge2vtx), gpu(vtx2xyz));
        let (world2pix, pix2tri) = (gpu(world2pix), gpu(pix2tri));
        let pix2val = gpu(&pix2vin);
        let d_pix2vout = gpu(&pix2vin);
        antialias(
            stream,
            &cedge2vtx,
            &vtx2xyz,
            &world2pix,
            img_shape,
            &pix2tri,
            &pix2val,
            &d_pix2vout,
        )
        .unwrap();
        for (i_pix, &vout) in cpu(&d_pix2vout).iter().enumerate() {
            let vin = pix2vin[i_pix];
            let mut candidates = edge2pix2vout
                .iter()
                .map(|pix2vout| pix2vout[i_pix])
                .filter(|&v| v != vin)
                .peekable();
            if candidates.peek().is_none() {
                assert!((vout - vin).abs() < 1.0e-4, "{i_pix}: {vout} {vin}");
            } else {
                num_changed += 1;
                assert!(
                    candidates.any(|v| (vout - v).abs() < 1.0e-4),
                    "{i_pix}: {vout}"
                );
            }
        }
        let d_dldw_vtx2xyz = CuVecMut::alloc_zeros(vtx2xyz.n, stream).unwrap();
        bwd_antialias(
            stream,
            &cedge2vtx,
            &vtx2xyz,
            &d_dldw_vtx2xyz,
            &world2pix,
            img_shape,
            &pix2val,
            &gpu(&dldw_pix2val),
            &pix2tri,
        )
        .unwrap();
        // the gradient may be zero if the shape is outside the image
        let grad = cpu(&d_dldw_vtx2xyz);
        let scale = 1f32.max(
            dldw_vtx2xyz
                .as_flattened()
                .iter()
                .fold(0., |m, v| m.max(v.abs())),
        );
        for (a, b) in grad.as_flattened().iter().zip(dldw_vtx2xyz.as_flattened()) {
            assert!((a - b).abs() < 1.0e-4 * scale, "{a} {b}");
        }
    });
    check_bwd_pix2vin(cedge2vtx, vtx2xyz, world2pix, img_shape, pix2tri);
    num_changed
}

/// The antialiasing is linear for the input image `v`. Hence, `w.(A v) = (A^T w).v`
#[cfg(test)]
fn check_bwd_pix2vin(
    cedge2vtx: &[[u32; 2]],
    vtx2xyz: &[[f32; 3]],
    world2pix: &[f32; 16],
    img_shape: (usize, usize),
    pix2tri: &[u32],
) {
    use crate::test_util::*;
    let pix2vin = random(pix2tri.len(), 1);
    let weight = random(pix2tri.len(), 2);
    with_stream(|stream| {
        let (cedge2vtx, vtx2xyz) = (gpu(cedge2vtx), gpu(vtx2xyz));
        let (world2pix, pix2tri) = (gpu(world2pix), gpu(pix2tri));
        let d_pix2vout = gpu(&pix2vin);
        antialias(
            stream,
            &cedge2vtx,
            &vtx2xyz,
            &world2pix,
            img_shape,
            &pix2tri,
            &gpu(&pix2vin),
            &d_pix2vout,
        )
        .unwrap();
        let d_grad = CuVecMut::alloc_zeros(pix2vin.len(), stream).unwrap();
        bwd_antialias_pix2vin(
            stream,
            &cedge2vtx,
            &vtx2xyz,
            &world2pix,
            img_shape,
            &pix2tri,
            &gpu(&weight),
            &d_grad,
        )
        .unwrap();
        let dot = |a: &[f32], b: &[f32]| -> f64 {
            let f = |(&a, &b): (&f32, &f32)| f64::from(a) * f64::from(b);
            a.iter().zip(b).map(f).sum()
        };
        let fwd = dot(&weight, &cpu(&d_pix2vout));
        let bwd = dot(&cpu(&d_grad), &pix2vin);
        assert!((fwd - bwd).abs() < 1.0e-4, "{fwd} {bwd}");
    });
}

#[test]
fn test_antialias() {
    let s = crate::test_util::Scene::new();
    let num_changed = compare_with_cpu(
        &s.contour(),
        &s.vtx2xyz,
        &s.world2pix,
        s.img_shape,
        &s.pix2tri,
    );
    assert!(num_changed > 0);
}

/// Rotated rectangle in the pixel coordinates, which is a loop of four edges.
/// Returns `vtx2xyz` and `pix2tri`, which is zero inside the rectangle.
#[cfg(test)]
fn rectangle(
    center: [f32; 2],
    half_size: [f32; 2],
    angle: f32,
    (img_w, img_h): (usize, usize),
) -> (Vec<[f32; 3]>, Vec<u32>) {
    let (s, c) = angle.sin_cos();
    let vtx2xyz = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]
        .map(|[x, y]: [f32; 2]| [x * half_size[0], y * half_size[1]])
        .map(|[x, y]| [center[0] + c * x - s * y, center[1] + s * x + c * y, 0.])
        .to_vec();
    let pix2tri = (0..img_w * img_h)
        .map(|i_pix| {
            let x = (i_pix % img_w) as f32 + 0.5 - center[0];
            let y = (i_pix / img_w) as f32 + 0.5 - center[1];
            let is_inside =
                (c * x + s * y).abs() < half_size[0] && (c * y - s * x).abs() < half_size[1];
            if is_inside {
                0
            } else {
                u32::MAX
            }
        })
        .collect();
    (vtx2xyz, pix2tri)
}

#[test]
fn test_antialias_at_image_border() {
    let img_shape = (24, 17);
    let world2pix = del_geo_core::mat4_col_major::from_identity::<f32>();
    let v = crate::test_util::random(5 * 100, 0);
    let mut num_changed = 0;
    for (i_case, v) in v.chunks(5).enumerate() {
        let center = [12. + 12. * v[0], 8.5 + 8.5 * v[1]];
        let half_size = [13. + 12. * v[2], 9.5 + 8.5 * v[3]];
        // include the rectangles whose edges are parallel to the border
        let angle = if i_case % 4 == 0 { 0. } else { 1.5 * v[4] };
        let (vtx2xyz, pix2tri) = rectangle(center, half_size, angle, img_shape);
        num_changed += compare_with_cpu(
            &[[0, 1], [1, 2], [2, 3], [3, 0]],
            &vtx2xyz,
            &world2pix,
            img_shape,
            &pix2tri,
        );
    }
    assert!(num_changed > 0);
}
