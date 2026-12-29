use crate::launch::launch;
use del_cudarc::{cu, CuVec, CuVecMut};

const MODULE: &str = "del_msh::grid2_partially_fixed";

/// CUDA version of `del_msh_cpu::grid2_partially_fixed::nearest_to_fixed_cell`.
/// This uses the jump flooding algorithm and always starts from `cell2isfixed`.
pub fn nearest_to_fixed_cell(
    stream: cu::CUstream,
    (w, h): (usize, usize),
    cell2isfixed: &CuVec<u8>,
    cell2nearest: &CuVecMut<u32>,
    cell2distance: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_cell = w * h;
    assert_eq!(cell2isfixed.n, num_cell);
    assert_eq!(cell2nearest.n, num_cell);
    assert_eq!(cell2distance.n, num_cell);
    launch(
        stream,
        MODULE,
        "nearest_to_fixed_cell_initialize",
        num_cell,
        |b| {
            b.arg_u32(w as u32);
            b.arg_u32(h as u32);
            b.arg_dptr(cell2isfixed.dptr);
            b.arg_dptr(cell2nearest.dptr);
        },
    )?;
    // ping-pong between `cell2nearest` and the temporary buffer
    let tmp = CuVecMut::<u32>::with_capacity(num_cell)?;
    let (mut src, mut dst) = (cell2nearest.dptr, tmp.dptr);
    // start from the largest power of 2 smaller than max(w, h), and halve it until zero
    let mut step = (w.max(h) as u32).next_power_of_two();
    if step > 1 {
        step >>= 1;
    }
    while step >= 1 {
        launch(
            stream,
            MODULE,
            "nearest_to_fixed_cell_jump_flood",
            num_cell,
            |b| {
                b.arg_u32(w as u32);
                b.arg_u32(h as u32);
                b.arg_dptr(src);
                b.arg_dptr(dst);
                b.arg_u32(step);
            },
        )?;
        std::mem::swap(&mut src, &mut dst);
        step >>= 1;
    }
    if src != cell2nearest.dptr {
        del_cudarc::memcpy_d2d_32(cell2nearest.dptr, src, num_cell, stream)?;
    }
    launch(
        stream,
        MODULE,
        "nearest_to_fixed_cell_compute_distance",
        num_cell,
        |b| {
            b.arg_u32(w as u32);
            b.arg_u32(h as u32);
            b.arg_dptr(cell2nearest.dptr);
            b.arg_dptr(cell2distance.dptr);
        },
    )
}

/// CUDA version of `num_iter` calls of `del_msh_cpu::grid2_partially_fixed::smooth_gauss_seidel`.
/// The result differs from the CPU version before the convergence,
/// because the cells are updated in the red-black order.
pub fn smooth_gauss_seidel(
    stream: cu::CUstream,
    (w, h): (usize, usize),
    cell2isfix: &CuVec<u8>,
    num_vdim: usize,
    cell2val: &CuVecMut<f32>,
    num_iter: usize,
) -> Result<(), String> {
    let num_cell = w * h;
    assert_eq!(cell2isfix.n, num_cell);
    assert_eq!(cell2val.n, num_cell * num_vdim);
    for i_pass in 0..num_iter * 2 {
        launch(
            stream,
            MODULE,
            "smooth_red_black_gauss_seidel",
            num_cell,
            |b| {
                b.arg_u32(w as u32);
                b.arg_u32(h as u32);
                b.arg_dptr(cell2isfix.dptr);
                b.arg_u32(num_vdim as u32);
                b.arg_dptr(cell2val.dptr);
                b.arg_u32((i_pass % 2) as u32); // color
            },
        )?;
    }
    Ok(())
}

/// CUDA version of `del_msh_cpu::grid2_partially_fixed::smooth_gauss_seidel_with_radius`.
/// The result differs from the CPU version, because this is one step of the Jacobi method.
#[allow(clippy::too_many_arguments)]
pub fn smooth_gauss_seidel_with_radius(
    stream: cu::CUstream,
    (w, h): (usize, usize),
    cell2isfixed: &CuVec<u8>,
    cell2dist: &CuVec<f32>,
    ratio: f32,
    num_vdim: usize,
    cell2val: &CuVecMut<f32>,
) -> Result<(), String> {
    let num_cell = w * h;
    assert_eq!(cell2isfixed.n, num_cell);
    assert_eq!(cell2dist.n, num_cell);
    assert_eq!(cell2val.n, num_cell * num_vdim);
    let cell2val_new = CuVecMut::<f32>::with_capacity(cell2val.n)?;
    launch(
        stream,
        MODULE,
        "smooth_gauss_seidel_with_radius",
        num_cell,
        |b| {
            b.arg_u32(w as u32);
            b.arg_u32(h as u32);
            b.arg_dptr(cell2isfixed.dptr);
            b.arg_dptr(cell2dist.dptr);
            b.arg_f32(ratio);
            b.arg_u32(num_vdim as u32);
            b.arg_dptr(cell2val.dptr);
            b.arg_dptr(cell2val_new.dptr);
        },
    )?;
    del_cudarc::memcpy_d2d_32(cell2val.dptr, cell2val_new.dptr, cell2val.n, stream)
}

#[test]
fn test_nearest_to_fixed_cell() {
    use crate::test_util::*;
    let (w, h) = (50, 37);
    let fixed = [(3, 4), (40, 30), (20, 18), (45, 2)];
    let mut cell2isfixed = vec![0u8; w * h];
    fixed.iter().for_each(|&(x, y)| cell2isfixed[y * w + x] = 1);
    with_stream(|stream| {
        let cell2nearest = CuVecMut::with_capacity(w * h).unwrap();
        let cell2distance = CuVecMut::with_capacity(w * h).unwrap();
        nearest_to_fixed_cell(
            stream,
            (w, h),
            &gpu(&cell2isfixed),
            &cell2nearest,
            &cell2distance,
        )
        .unwrap();
        let (cell2nearest, cell2distance) = (cpu(&cell2nearest), cpu(&cell2distance));
        let dist = |i: usize, (x, y): (usize, usize)| {
            ((i % w) as f32 - x as f32).hypot((i / w) as f32 - y as f32)
        };
        // The jump flooding is approximate. A few cells may have a slightly farther fixed cell.
        let mut num_inexact = 0;
        for i_cell in 0..w * h {
            let i_near = cell2nearest[i_cell] as usize;
            assert_eq!(cell2isfixed[i_near], 1);
            let expected = fixed
                .iter()
                .map(|&p| dist(i_cell, p))
                .fold(f32::MAX, f32::min);
            let actual = dist(i_cell, (i_near % w, i_near / w));
            assert!((cell2distance[i_cell] - actual).abs() < 1.0e-4);
            assert!(actual - expected < 2.0);
            num_inexact += usize::from(actual - expected > 1.0e-4);
        }
        assert!(num_inexact * 100 < w * h, "{num_inexact}");
    });
}

#[test]
fn test_smooth_gauss_seidel() {
    use crate::test_util::*;
    let (w, h, num_vdim) = (12, 9, 2);
    let mut cell2isfix = vec![0u8; w * h];
    [0, 30, 70, w * h - 1]
        .iter()
        .for_each(|&i| cell2isfix[i] = 1);
    let cell2val = random(w * h * num_vdim, 0);
    // the CPU and GPU versions have the same solution after the convergence
    let mut expected = cell2val.clone();
    for _ in 0..1000 {
        del_msh_cpu::grid2_partially_fixed::smooth_gauss_seidel(
            (w, h),
            &cell2isfix,
            num_vdim,
            &mut expected,
        );
    }
    with_stream(|stream| {
        let cell2val = gpu(&cell2val);
        smooth_gauss_seidel(stream, (w, h), &gpu(&cell2isfix), num_vdim, &cell2val, 1000).unwrap();
        assert_close(&cpu(&cell2val), &expected, 1.0e-5);
    });
}

#[test]
fn test_smooth_gauss_seidel_with_radius() {
    use crate::test_util::*;
    let (w, h) = (12, 9);
    let ratio = 0.5;
    // Only one cell is free. Then, the Jacobi method and the Gauss-Seidel method are the same.
    let i_free = 4 * w + 5;
    let mut cell2isfixed = vec![1u8; w * h];
    cell2isfixed[i_free] = 0;
    let cell2dist = vec![5f32; w * h];
    let cell2val = random(w * h * 2, 0);
    let mut expected = cell2val.clone();
    del_msh_cpu::grid2_partially_fixed::smooth_gauss_seidel_with_radius(
        (w, h),
        &cell2isfixed,
        &cell2dist,
        ratio,
        2,
        &mut expected,
    );
    assert_ne!(cell2val, expected);
    with_stream(|stream| {
        let cell2val = gpu(&cell2val);
        smooth_gauss_seidel_with_radius(
            stream,
            (w, h),
            &gpu(&cell2isfixed),
            &gpu(&cell2dist),
            ratio,
            2,
            &cell2val,
        )
        .unwrap();
        assert_close(&cpu(&cell2val), &expected, 1.0e-6);
    });
}
