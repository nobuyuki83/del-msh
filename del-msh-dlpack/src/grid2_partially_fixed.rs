use crate::error::{unsupported_device, OrPyErr};
use del_dlpack::{
    check_2d_tensor as chk2, check_3d_tensor as chk3, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(grid2_nearest_to_fixed_cell, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(grid2_smooth_gauss_seidel, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        grid2_smooth_gauss_seidel_with_radius,
        m
    )?)?;
    Ok(())
}

// cell2isfixed: (h, w) u8; cell2nearest: (h, w) u32; cell2distance: (h, w) f32
// img shape is derived from cell2isfixed; GPU path uses Jump Flooding Algorithm
#[pyo3::pyfunction]
pub fn grid2_nearest_to_fixed_cell(
    _py: Python<'_>,
    cell2isfixed: &Bound<'_, PyAny>,
    cell2nearest: &Bound<'_, PyAny>,
    cell2distance: &Bound<'_, PyAny>,
    is_initial: bool,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let cell2isfixed = get_tensor(cell2isfixed)?;
    let cell2nearest = get_tensor(cell2nearest)?;
    let cell2distance = get_tensor(cell2distance)?;
    //
    let device = cell2isfixed.ctx.device_type;
    let img_w = shape(cell2isfixed, 1).or_value_err("cell2isfixed")?;
    let img_h = shape(cell2isfixed, 0).or_value_err("cell2isfixed")?;
    //
    chk2::<u8>(cell2isfixed, img_h, img_w, device).or_value_err("cell2isfixed")?;
    chk2::<u32>(cell2nearest, img_h, img_w, device).or_value_err("cell2nearest")?;
    chk2::<f32>(cell2distance, img_h, img_w, device).or_value_err("cell2distance")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::grid2_partially_fixed::nearest_to_fixed_cell(
                (img_w as usize, img_h as usize),
                slice!(cell2isfixed, u8).or_value_err("cell2isfixed")?,
                slice_mut!(cell2nearest, u32).or_value_err("cell2nearest")?,
                slice_mut!(cell2distance, f32).or_value_err("cell2distance")?,
                is_initial,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::grid2_partially_fixed::nearest_to_fixed_cell(
                stream(stream_ptr)?,
                (img_w as usize, img_h as usize),
                &cuvec(cell2isfixed)?,
                &cuvec_mut(cell2nearest)?,
                &cuvec_mut(cell2distance)?,
            )
            .or_runtime_err()?;
        }
        _ => {
            return Err(unsupported_device(device));
        }
    }
    Ok(())
}

// cell2isfix: (h, w) u8; cell2val: (h, w, num_vdim) f32
// One full iteration = two red-black passes on GPU.
#[pyo3::pyfunction]
pub fn grid2_smooth_gauss_seidel(
    _py: Python<'_>,
    cell2isfix: &Bound<'_, PyAny>,
    cell2val: &Bound<'_, PyAny>,
    num_iter: usize,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let cell2isfix = get_tensor(cell2isfix)?;
    let cell2val = get_tensor(cell2val)?;
    //
    let device = cell2isfix.ctx.device_type;
    let img_h = shape(cell2isfix, 0).or_value_err("cell2isfix")?;
    let img_w = shape(cell2isfix, 1).or_value_err("cell2isfix")?;
    let num_vdim = shape(cell2val, 2).or_value_err("cell2val")?;
    //
    chk2::<u8>(cell2isfix, img_h, img_w, device).or_value_err("cell2isfix")?;
    chk3::<f32>(cell2val, img_h, img_w, num_vdim, device).or_value_err("cell2val")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            for _iter in 0..num_iter {
                del_msh_cpu::grid2_partially_fixed::smooth_gauss_seidel(
                    (img_w as usize, img_h as usize),
                    slice!(cell2isfix, u8).or_value_err("cell2isfix")?,
                    num_vdim as usize,
                    slice_mut!(cell2val, f32).or_value_err("cell2val")?,
                );
            }
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::grid2_partially_fixed::smooth_gauss_seidel(
                stream(stream_ptr)?,
                (img_w as usize, img_h as usize),
                &cuvec(cell2isfix)?,
                num_vdim as usize,
                &cuvec_mut(cell2val)?,
                num_iter,
            )
            .or_runtime_err()?;
        }
        _ => {
            return Err(unsupported_device(device));
        }
    }
    Ok(())
}

// cell2isfixed: (h, w) u8; cell2dist: (h, w) f32; cell2val: (h, w, num_vdim) f32
// GPU path: one Jacobi step with a temp buffer (ping-pong), result copied back to cell2val.
#[pyo3::pyfunction]
pub fn grid2_smooth_gauss_seidel_with_radius(
    _py: Python<'_>,
    cell2isfixed: &Bound<'_, PyAny>,
    cell2dist: &Bound<'_, PyAny>,
    ratio: f32,
    cell2val: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let cell2isfixed = get_tensor(cell2isfixed)?;
    let cell2dist = get_tensor(cell2dist)?;
    let cell2val = get_tensor(cell2val)?;
    //
    let device = cell2isfixed.ctx.device_type;
    let img_h = shape(cell2isfixed, 0).or_value_err("cell2isfixed")?;
    let img_w = shape(cell2isfixed, 1).or_value_err("cell2isfixed")?;
    let num_vdim = shape(cell2val, 2).or_value_err("cell2val")?;
    //
    chk2::<u8>(cell2isfixed, img_h, img_w, device).or_value_err("cell2isfixed")?;
    chk2::<f32>(cell2dist, img_h, img_w, device).or_value_err("cell2dist")?;
    chk3::<f32>(cell2val, img_h, img_w, num_vdim, device).or_value_err("cell2val")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::grid2_partially_fixed::smooth_gauss_seidel_with_radius(
                (img_w as usize, img_h as usize),
                slice!(cell2isfixed, u8).or_value_err("cell2isfixed")?,
                slice!(cell2dist, f32).or_value_err("cell2dist")?,
                ratio,
                num_vdim as usize,
                slice_mut!(cell2val, f32).or_value_err("cell2val")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::grid2_partially_fixed::smooth_gauss_seidel_with_radius(
                stream(stream_ptr)?,
                (img_w as usize, img_h as usize),
                &cuvec(cell2isfixed)?,
                &cuvec(cell2dist)?,
                ratio,
                num_vdim as usize,
                &cuvec_mut(cell2val)?,
            )
            .or_runtime_err()?;
        }
        _ => {
            return Err(unsupported_device(device));
        }
    }
    Ok(())
}
