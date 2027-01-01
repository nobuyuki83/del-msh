use crate::error::{unsupported_device, value_err, OrPyErr};
use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape,
    make_capsule_from_vec as capsule, pyo3, slice, slice_mut,
};
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(vtx2vtx_laplacian_smoothing, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(vtx2vtx_graph_screened_poisson, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(vtx2vtx_multiply_graph_laplacian, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(vtx2vtx_from_uniform_mesh, m)?)?;
    Ok(())
}

/// Solve the linear system from screened Poisson equation using Jacobi method:
///
/// \[I + lambda * L\] {vtx2lhs} = {vtx2rhs}
/// where L = \[ .., -1, .., valence, ..,-1, .. \]
#[pyo3::pyfunction]
#[allow(clippy::too_many_arguments)]
#[allow(unused_variables)]
fn vtx2vtx_graph_screened_poisson(
    _py: Python,
    vtx2idx: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    lambda: f32,
    vtx2lhs: &Bound<'_, PyAny>,
    vtx2rhs: &Bound<'_, PyAny>,
    num_iter: usize,
    vtx2lhstmp: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let vtx2idx_offset = get_tensor(vtx2idx)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2rhs = get_tensor(vtx2rhs)?;
    let vtx2lhs = get_tensor(vtx2lhs)?;
    let vtx2lhstmp = get_tensor(vtx2lhstmp)?;
    //
    let num_vtx = shape(vtx2idx_offset, 0).or_value_err("vtx2idx_offset")? - 1;
    let num_dim = shape(vtx2rhs, 1).or_value_err("vtx2rhs")?;
    let device_type = vtx2idx_offset.ctx.device_type;
    //
    chk1::<u32>(vtx2idx_offset, num_vtx + 1, device_type).or_value_err("vtx2idx_offset")?;
    chk1::<u32>(idx2vtx, -1, device_type).or_value_err("idx2vtx")?;
    chk2::<f32>(vtx2rhs, num_vtx, num_dim, device_type).or_value_err("vtx2rhs")?;
    chk2::<f32>(vtx2lhs, num_vtx, num_dim, device_type).or_value_err("vtx2lhs")?;
    chk2::<f32>(vtx2lhstmp, num_vtx, num_dim, device_type).or_value_err("vtx2lhstmp")?;
    //
    match device_type {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::vtx2vtx::graph_screened_poisson::<u32>(
                slice!(vtx2idx_offset, u32).or_value_err("vtx2idx_offset")?,
                slice!(idx2vtx, u32).or_value_err("idx2vtx")?,
                lambda,
                num_dim as usize,
                slice_mut!(vtx2lhs, f32).or_value_err("vtx2lhs")?,
                slice!(vtx2rhs, f32).or_value_err("vtx2rhs")?,
                num_iter,
                slice_mut!(vtx2lhstmp, f32).or_value_err("vtx2lhstmp")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::vtx2vtx::graph_screened_poisson(
                stream(stream_ptr)?,
                &cuvec(vtx2idx_offset)?,
                &cuvec(idx2vtx)?,
                lambda,
                num_dim as usize,
                &cuvec_mut(vtx2lhs)?,
                &cuvec(vtx2rhs)?,
                num_iter,
                &cuvec_mut(vtx2lhstmp)?,
            )
            .or_runtime_err()?;
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        dlpack::device_type_codes::METAL => {
            use crate::metal::{mtlvec, mtlvec_mut, queue};
            del_msh_metal::vtx2vtx::graph_screened_poisson(
                queue()?,
                &mtlvec(vtx2idx_offset)?,
                &mtlvec(idx2vtx)?,
                lambda,
                num_dim as usize,
                &mtlvec_mut(vtx2lhs)?,
                &mtlvec(vtx2rhs)?,
                num_iter,
                &mtlvec_mut(vtx2lhstmp)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device_type)),
    }
    Ok(())
}

#[pyo3::pyfunction]
#[allow(clippy::too_many_arguments)]
#[allow(unused_variables)]
fn vtx2vtx_laplacian_smoothing(
    _py: Python,
    vtx2idx: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    lambda: f32,
    vtx2val: &Bound<'_, PyAny>,
    vtx2ave: &Bound<'_, PyAny>,
    num_iter: usize,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let vtx2idx_offset = get_tensor(vtx2idx)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2val = get_tensor(vtx2val)?;
    let vtx2ave = get_tensor(vtx2ave)?;
    //
    let num_vtx = shape(vtx2idx_offset, 0).or_value_err("vtx2idx_offset")? - 1;
    let num_vdim = shape(vtx2val, 1).or_value_err("vtx2val")?;
    let device_type = vtx2idx_offset.ctx.device_type;
    //
    chk1::<u32>(vtx2idx_offset, num_vtx + 1, device_type).or_value_err("vtx2idx_offset")?;
    chk1::<u32>(idx2vtx, -1, device_type).or_value_err("idx2vtx")?;
    chk2::<f32>(vtx2val, num_vtx, num_vdim, device_type).or_value_err("vtx2val")?;
    chk2::<f32>(vtx2ave, num_vtx, num_vdim, device_type).or_value_err("vtx2ave")?;
    //
    match device_type {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::vtx2vtx::laplacian_smoothing::<u32>(
                slice!(vtx2idx_offset, u32).or_value_err("vtx2idx_offset")?,
                slice!(idx2vtx, u32).or_value_err("idx2vtx")?,
                lambda,
                num_vdim as usize,
                slice_mut!(vtx2val, f32).or_value_err("vtx2val")?,
                slice_mut!(vtx2ave, f32).or_value_err("vtx2ave")?,
                num_iter,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::vtx2vtx::laplacian_smoothing(
                stream(stream_ptr)?,
                &cuvec(vtx2idx_offset)?,
                &cuvec(idx2vtx)?,
                lambda,
                num_vdim as usize,
                &cuvec_mut(vtx2val)?,
                &cuvec_mut(vtx2ave)?,
                num_iter,
            )
            .or_runtime_err()?;
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        dlpack::device_type_codes::METAL => {
            use crate::metal::{mtlvec, mtlvec_mut, queue};
            del_msh_metal::vtx2vtx::laplacian_smoothing(
                queue()?,
                &mtlvec(vtx2idx_offset)?,
                &mtlvec(idx2vtx)?,
                lambda,
                num_vdim as usize,
                &mtlvec_mut(vtx2val)?,
                &mtlvec_mut(vtx2ave)?,
                num_iter,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device_type)),
    }
    Ok(())
}

/// Solve the linear system from screened Poisson equation using Jacobi method:
///
/// {vtx2lhs} = L * {vtx2rhs}
/// where L = \[ .., -1, .., valence, ..,-1, .. \]
#[pyo3::pyfunction]
fn vtx2vtx_multiply_graph_laplacian(
    _py: Python,
    vtx2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    vtx2rhs: &Bound<'_, PyAny>,
    vtx2lhs: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let vtx2idx = get_tensor(vtx2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2rhs = get_tensor(vtx2rhs)?;
    let vtx2lhs = get_tensor(vtx2lhs)?;
    //
    let num_vtx = shape(vtx2idx, 0).or_value_err("vtx2idx")? - 1;
    let num_vdim = shape(vtx2lhs, 1).or_value_err("vtx2lhs")?;
    let num_idx = shape(idx2vtx, 0).or_value_err("idx2vtx")?;
    let device = vtx2idx.ctx.device_type;
    //
    chk1::<u32>(vtx2idx, num_vtx + 1, device).or_value_err("vtx2idx")?;
    chk1::<u32>(idx2vtx, num_idx, device).or_value_err("idx2vtx")?;
    chk2::<f32>(vtx2rhs, num_vtx, num_vdim, device).or_value_err("vtx2rhs")?;
    chk2::<f32>(vtx2lhs, num_vtx, num_vdim, device).or_value_err("vtx2lhs")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::vtx2vtx::multiply_graph_laplacian::<u32>(
                slice!(vtx2idx, u32).or_value_err("vtx2idx")?,
                slice!(idx2vtx, u32).or_value_err("idx2vtx")?,
                num_vdim as usize,
                slice!(vtx2rhs, f32).or_value_err("vtx2rhs")?,
                slice_mut!(vtx2lhs, f32).or_value_err("vtx2lhs")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::vtx2vtx::multiply_graph_laplacian(
                stream(stream_ptr)?,
                &cuvec(vtx2idx)?,
                &cuvec(idx2vtx)?,
                num_vdim as usize,
                &cuvec(vtx2rhs)?,
                &cuvec_mut(vtx2lhs)?,
            )
            .or_runtime_err()?;
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        dlpack::device_type_codes::METAL => {
            use crate::metal::{mtlvec, mtlvec_mut, queue};
            del_msh_metal::vtx2vtx::multiply_graph_laplacian(
                queue()?,
                &mtlvec(vtx2idx)?,
                &mtlvec(idx2vtx)?,
                num_vdim as usize,
                &mtlvec(vtx2rhs)?,
                &mtlvec_mut(vtx2lhs)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}

#[del_dlpack::pyo3::pyfunction]
fn vtx2vtx_from_uniform_mesh(
    py: Python<'_>,
    elem2vtx: &Bound<'_, PyAny>,
    num_vtx: usize,
    is_self: bool,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<(pyo3::Py<PyAny>, pyo3::Py<PyAny>)> {
    let elem2vtx = get_tensor(elem2vtx)?;
    //
    let num_elem = shape(elem2vtx, 0).or_value_err("elem2vtx")?;
    let num_node = shape(elem2vtx, 1).or_value_err("elem2vtx")?;
    let device = elem2vtx.ctx.device_type;
    chk2::<u32>(elem2vtx, num_elem, num_node, device).or_value_err("elem2vtx")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let s = slice!(elem2vtx, u32).or_value_err("elem2vtx")?;
            let (vtx2idx, idx2vtx) = match num_node as usize {
                2 => {
                    del_msh_cpu::vtx2vtx::from_uniform_mesh(s.as_chunks::<2>().0, num_vtx, is_self)
                }
                3 => {
                    del_msh_cpu::vtx2vtx::from_uniform_mesh(s.as_chunks::<3>().0, num_vtx, is_self)
                }
                4 => {
                    del_msh_cpu::vtx2vtx::from_uniform_mesh(s.as_chunks::<4>().0, num_vtx, is_self)
                }
                _ => return Err(value_err(format!("unsupported num_node: {num_node}"))),
            };
            Ok((
                capsule(py, vec![vtx2idx.len() as i64], vtx2idx),
                capsule(py, vec![idx2vtx.len() as i64], idx2vtx),
            ))
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, stream};
            let (vtx2idx, idx2vtx) = del_msh_cuda::vtx2vtx::from_uniform_mesh(
                stream(stream_ptr)?,
                &cuvec(elem2vtx)?,
                num_elem as usize,
                num_vtx,
                is_self,
            )
            .or_runtime_err()?;
            Ok((
                del_dlpack::make_capsule_from_cuvec(py, 0, vec![vtx2idx.n as i64], vtx2idx.into()),
                del_dlpack::make_capsule_from_cuvec(py, 0, vec![idx2vtx.n as i64], idx2vtx.into()),
            ))
        }
        _ => Err(unsupported_device(device)),
    }
}
