use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape,
    make_capsule_from_vec as capsule, pyo3, slice,
};
use pyo3::{
    exceptions::{PyNotImplementedError, PyValueError},
    pyfunction, Bound, Py, PyAny, PyResult, Python,
};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(vtx2color_from_vtx2vtx, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(vtx2color_from_uniform_mesh, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(vtx2color_color2vtx, m)?)?;
    Ok(())
}

fn unsupported_device() -> pyo3::PyErr {
    PyNotImplementedError::new_err("GPU not supported (compile with --features cuda)")
}

/// Color the vertices of a graph such that adjacent vertices have different colors
///
/// Returns `(num_color, vtx2color)`
#[pyfunction]
fn vtx2color_from_vtx2vtx(
    py: Python<'_>,
    vtx2idx: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    seed: u32,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<(usize, Py<PyAny>)> {
    let vtx2idx = get_tensor(vtx2idx)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let device = vtx2idx.ctx.device_type;
    chk1::<u32>(vtx2idx, -1, device).unwrap();
    chk1::<u32>(idx2vtx, -1, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let (num_color, vtx2color) = del_msh_cpu::vtx2color::from_vtx2vtx(
                slice!(vtx2idx, u32).unwrap(),
                slice!(idx2vtx, u32).unwrap(),
                seed,
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((
                num_color,
                capsule(py, vec![vtx2color.len() as i64], vtx2color),
            ))
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, stream};
            let (num_color, vtx2color) = del_msh_cuda::vtx2color::from_vtx2vtx(
                stream(stream_ptr),
                &cuvec(vtx2idx),
                &cuvec(idx2vtx),
                seed,
            )
            .map_err(PyValueError::new_err)?;
            Ok((
                num_color,
                del_dlpack::make_capsule_from_cuvec(
                    py,
                    0,
                    vec![vtx2color.n as i64],
                    vtx2color.into(),
                ),
            ))
        }
        _ => Err(unsupported_device()),
    }
}

/// Color the vertices of a uniform mesh such that vertices sharing an element have different colors
///
/// Returns `(num_color, vtx2color)`
#[pyfunction]
fn vtx2color_from_uniform_mesh(
    py: Python<'_>,
    elem2vtx: &Bound<'_, PyAny>,
    num_vtx: usize,
    seed: u32,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<(usize, Py<PyAny>)> {
    let elem2vtx = get_tensor(elem2vtx)?;
    let num_elem = shape(elem2vtx, 0).unwrap();
    let num_node = shape(elem2vtx, 1).unwrap();
    let device = elem2vtx.ctx.device_type;
    chk2::<u32>(elem2vtx, num_elem, num_node, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            use del_msh_cpu::vtx2color::from_uniform_mesh;
            let s = slice!(elem2vtx, u32).unwrap();
            let (num_color, vtx2color) = match num_node {
                2 => from_uniform_mesh(s.as_chunks::<2>().0, num_vtx, seed),
                3 => from_uniform_mesh(s.as_chunks::<3>().0, num_vtx, seed),
                4 => from_uniform_mesh(s.as_chunks::<4>().0, num_vtx, seed),
                8 => from_uniform_mesh(s.as_chunks::<8>().0, num_vtx, seed),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported num_node: {num_node}"
                    )))
                }
            }
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((
                num_color,
                capsule(py, vec![vtx2color.len() as i64], vtx2color),
            ))
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, stream};
            let (num_color, vtx2color) = del_msh_cuda::vtx2color::from_uniform_mesh(
                stream(stream_ptr),
                &cuvec(elem2vtx),
                num_elem as usize,
                num_vtx,
                seed,
            )
            .map_err(PyValueError::new_err)?;
            Ok((
                num_color,
                del_dlpack::make_capsule_from_cuvec(
                    py,
                    0,
                    vec![vtx2color.n as i64],
                    vtx2color.into(),
                ),
            ))
        }
        _ => Err(unsupported_device()),
    }
}

/// List the vertices of each color in ascending order
///
/// Returns `(color2idx, idx2vtx)`
#[pyfunction]
fn vtx2color_color2vtx(
    py: Python<'_>,
    vtx2color: &Bound<'_, PyAny>,
    num_color: usize,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let vtx2color = get_tensor(vtx2color)?;
    let device = vtx2color.ctx.device_type;
    chk1::<u32>(vtx2color, -1, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let (color2idx, idx2vtx) =
                del_msh_cpu::vtx2color::color2vtx(slice!(vtx2color, u32).unwrap(), num_color);
            Ok((
                capsule(py, vec![color2idx.len() as i64], color2idx),
                capsule(py, vec![idx2vtx.len() as i64], idx2vtx),
            ))
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, stream};
            let (color2idx, idx2vtx) = del_msh_cuda::vtx2color::color2vtx(
                stream(stream_ptr),
                &cuvec(vtx2color),
                num_color,
            )
            .unwrap();
            Ok((
                del_dlpack::make_capsule_from_cuvec(
                    py,
                    0,
                    vec![color2idx.n as i64],
                    color2idx.into(),
                ),
                del_dlpack::make_capsule_from_cuvec(py, 0, vec![idx2vtx.n as i64], idx2vtx.into()),
            ))
        }
        _ => Err(unsupported_device()),
    }
}
