use crate::error::{unsupported_device, OrPyErr};
use del_dlpack::dlpack;
use pyo3::{pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(offset_array_aggregate, m)?)?;
    Ok(())
}

#[pyfunction]
fn offset_array_aggregate(
    _py: Python<'_>,
    idx2jdx_offset: &Bound<'_, PyAny>,
    jdx2kdx: &Bound<'_, PyAny>,
    kdx2val: &Bound<'_, PyAny>,
    idx2aggval: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let idx2jdx_offset = del_dlpack::get_managed_tensor_from_pyany(idx2jdx_offset)?;
    let jdx2kdx = del_dlpack::get_managed_tensor_from_pyany(jdx2kdx)?;
    let kdx2val = del_dlpack::get_managed_tensor_from_pyany(kdx2val)?;
    let idx2aggval = del_dlpack::get_managed_tensor_from_pyany(idx2aggval)?;
    //
    let num_idx =
        del_dlpack::get_shape_tensor(idx2jdx_offset, 0).or_value_err("idx2jdx_offset")? - 1;
    let num_jdx = del_dlpack::get_shape_tensor(jdx2kdx, 0).or_value_err("jdx2kdx")?;
    let num_dim = del_dlpack::get_shape_tensor(idx2aggval, 1).or_value_err("idx2aggval")?;
    let device = idx2jdx_offset.ctx.device_type;
    //
    del_dlpack::check_1d_tensor::<u32>(idx2jdx_offset, num_idx + 1, device)
        .or_value_err("idx2jdx_offset")?;
    del_dlpack::check_1d_tensor::<u32>(jdx2kdx, num_jdx, device).or_value_err("jdx2kdx")?;
    del_dlpack::check_2d_tensor::<f32>(kdx2val, num_jdx, num_dim, device)
        .or_value_err("kdx2val")?;
    del_dlpack::check_2d_tensor::<f32>(idx2aggval, num_idx, num_dim, device)
        .or_value_err("idx2aggval")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let idx2jdx_offset = unsafe { del_dlpack::slice_from_tensor::<u32>(idx2jdx_offset) }
                .or_value_err("idx2jdx_offset")?;
            let jdx2kdx =
                unsafe { del_dlpack::slice_from_tensor::<u32>(jdx2kdx) }.or_value_err("jdx2kdx")?;
            let kdx2val =
                unsafe { del_dlpack::slice_from_tensor::<f32>(kdx2val) }.or_value_err("kdx2val")?;
            let idx2aggval = unsafe { del_dlpack::slice_from_tensor_mut::<f32>(idx2aggval) }
                .or_value_err("idx2aggval")?;
            let num_dim = num_dim as usize;
            for idx in 0..num_idx as usize {
                for jdx in idx2jdx_offset[idx]..idx2jdx_offset[idx + 1] {
                    let kdx = jdx2kdx[jdx as usize] as usize;
                    for i_dim in 0..num_dim {
                        idx2aggval[idx * num_dim + i_dim] += kdx2val[kdx * num_dim + i_dim];
                    }
                }
            }
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, stream};
            del_dlpack::del_cudarc::offset_array::aggregate(
                stream(stream_ptr)?,
                &cuvec(idx2jdx_offset)?,
                &cuvec(jdx2kdx)?,
                num_dim as usize,
                &cuvec(kdx2val)?,
                &cuvec(idx2aggval)?,
            );
        }
        _ => return Err(unsupported_device(device)),
    };
    Ok(())
}
