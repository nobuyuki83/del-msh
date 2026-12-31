use crate::error::{unsupported_device, value_err, OrPyErr};
use del_dlpack::{
    check_2d_tensor as chk2, dlpack, get_managed_tensor_from_pyany as get_tensor,
    get_shape_tensor as shape, make_capsule_from_vec as capsule, pyo3, slice,
};
use pyo3::{pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(vtx2elem_from_uniform_mesh, m)?)?;
    Ok(())
}

#[pyfunction]
fn vtx2elem_from_uniform_mesh(
    py: Python<'_>,
    elem2vtx: &Bound<'_, PyAny>,
    num_vtx: usize,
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
            let (vtx2idx, idx2elem) = match num_node as usize {
                2 => del_msh_cpu::vtx2elem::from_uniform_mesh(s.as_chunks::<2>().0, num_vtx),
                3 => del_msh_cpu::vtx2elem::from_uniform_mesh(s.as_chunks::<3>().0, num_vtx),
                4 => del_msh_cpu::vtx2elem::from_uniform_mesh(s.as_chunks::<4>().0, num_vtx),
                _ => return Err(value_err(format!("unsupported num_node: {num_node}"))),
            };
            Ok((
                capsule(py, vec![vtx2idx.len() as i64], vtx2idx),
                capsule(py, vec![idx2elem.len() as i64], idx2elem),
            ))
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, stream};
            let (vtx2idx, idx2elem) = del_msh_cuda::vtx2elem::from_uniform_mesh(
                stream(stream_ptr)?,
                &cuvec(elem2vtx)?,
                num_elem as usize,
                num_vtx,
            )
            .or_runtime_err()?;
            Ok((
                del_dlpack::make_capsule_from_cuvec(py, 0, vec![vtx2idx.n as i64], vtx2idx.into()),
                del_dlpack::make_capsule_from_cuvec(
                    py,
                    0,
                    vec![idx2elem.n as i64],
                    idx2elem.into(),
                ),
            ))
        }
        _ => Err(unsupported_device(device)),
    }
}
