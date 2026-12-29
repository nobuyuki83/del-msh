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
    let num_vtx = shape(vtx2idx_offset, 0).unwrap() - 1;
    let num_dim = shape(vtx2rhs, 1).unwrap();
    let device_type = vtx2idx_offset.ctx.device_type;
    //
    chk1::<u32>(vtx2idx_offset, num_vtx + 1, device_type).unwrap();
    chk1::<u32>(idx2vtx, -1, device_type).unwrap();
    chk2::<f32>(vtx2rhs, num_vtx, num_dim, device_type).unwrap();
    chk2::<f32>(vtx2lhs, num_vtx, num_dim, device_type).unwrap();
    chk2::<f32>(vtx2lhstmp, num_vtx, num_dim, device_type).unwrap();
    //
    match device_type {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::vtx2vtx::graph_screend_poisson::<u32>(
                slice!(vtx2idx_offset, u32).unwrap(),
                slice!(idx2vtx, u32).unwrap(),
                lambda,
                num_dim as usize,
                slice_mut!(vtx2lhs, f32).unwrap(),
                slice!(vtx2rhs, f32).unwrap(),
                num_iter,
                slice_mut!(vtx2lhstmp, f32).unwrap(),
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::vtx2vtx::graph_screened_poisson(
                stream(stream_ptr),
                &cuvec(vtx2idx_offset),
                &cuvec(idx2vtx),
                lambda,
                num_dim as usize,
                &cuvec_mut(vtx2lhs),
                &cuvec(vtx2rhs),
                num_iter,
                &cuvec_mut(vtx2lhstmp),
            )
            .unwrap();
        }
        _ => println!("Unknown device type {}", vtx2idx_offset.ctx.device_type),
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
    let num_vtx = shape(vtx2idx_offset, 0).unwrap() - 1;
    let num_vdim = shape(vtx2val, 1).unwrap();
    let device_type = vtx2idx_offset.ctx.device_type;
    //
    chk1::<u32>(vtx2idx_offset, num_vtx + 1, device_type).unwrap();
    chk1::<u32>(idx2vtx, -1, device_type).unwrap();
    chk2::<f32>(vtx2val, num_vtx, num_vdim, device_type).unwrap();
    chk2::<f32>(vtx2ave, num_vtx, num_vdim, device_type).unwrap();
    //
    match device_type {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::vtx2vtx::laplacian_smoothing::<u32>(
                slice!(vtx2idx_offset, u32).unwrap(),
                slice!(idx2vtx, u32).unwrap(),
                lambda,
                num_vdim as usize,
                slice_mut!(vtx2val, f32).unwrap(),
                slice_mut!(vtx2ave, f32).unwrap(),
                num_iter,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::vtx2vtx::laplacian_smoothing(
                stream(stream_ptr),
                &cuvec(vtx2idx_offset),
                &cuvec(idx2vtx),
                lambda,
                num_vdim as usize,
                &cuvec_mut(vtx2val),
                &cuvec_mut(vtx2ave),
                num_iter,
            )
            .unwrap();
        }
        _ => println!("Unknown device type {}", vtx2idx_offset.ctx.device_type),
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
    let num_vtx = shape(vtx2idx, 0).unwrap() - 1;
    let num_vdim = shape(vtx2lhs, 1).unwrap();
    let num_idx = shape(idx2vtx, 0).unwrap();
    let device = vtx2idx.ctx.device_type;
    //
    chk1::<u32>(vtx2idx, num_vtx + 1, device).unwrap();
    chk1::<u32>(idx2vtx, num_idx, device).unwrap();
    chk2::<f32>(vtx2rhs, num_vtx, num_vdim, device).unwrap();
    chk2::<f32>(vtx2lhs, num_vtx, num_vdim, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::vtx2vtx::multiply_graph_laplacian::<u32>(
                slice!(vtx2idx, u32).unwrap(),
                slice!(idx2vtx, u32).unwrap(),
                num_vdim as usize,
                slice!(vtx2rhs, f32).unwrap(),
                slice_mut!(vtx2lhs, f32).unwrap(),
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::vtx2vtx::multiply_graph_laplacian(
                stream(stream_ptr),
                &cuvec(vtx2idx),
                &cuvec(idx2vtx),
                num_vdim as usize,
                &cuvec(vtx2rhs),
                &cuvec_mut(vtx2lhs),
            )
            .unwrap();
        }
        _ => {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "GPU not supported (compile with --features cuda)",
            ))
        }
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
    let num_elem = shape(elem2vtx, 0).unwrap();
    let num_node = shape(elem2vtx, 1).unwrap();
    let device = elem2vtx.ctx.device_type;
    chk2::<u32>(elem2vtx, num_elem, num_node, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let s = slice!(elem2vtx, u32).unwrap();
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
                _ => panic!("unsupported num_node: {num_node}"),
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
                stream(stream_ptr),
                &cuvec(elem2vtx),
                num_elem as usize,
                num_vtx,
                is_self,
            )
            .unwrap();
            Ok((
                del_dlpack::make_capsule_from_cuvec(py, 0, vec![vtx2idx.n as i64], vtx2idx.into()),
                del_dlpack::make_capsule_from_cuvec(py, 0, vec![idx2vtx.n as i64], idx2vtx.into()),
            ))
        }
        _ => Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "GPU not supported (compile with --features cuda)",
        )),
    }
}
