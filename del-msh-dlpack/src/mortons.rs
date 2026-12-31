use crate::error::{unsupported_device, value_err, OrPyErr};
use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(mortons_vtx2morton_from_vtx2co, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        mortons_make_bvhnodes_from_sorted_mortons,
        m
    )?)?;
    Ok(())
}

#[pyfunction]
fn mortons_vtx2morton_from_vtx2co(
    _py: Python<'_>,
    vtx2co: &Bound<'_, PyAny>,
    transform_co2unit: &Bound<'_, PyAny>,
    vtx2morton: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let vtx2co = get_tensor(vtx2co)?;
    let transform_co2unit = get_tensor(transform_co2unit)?;
    let vtx2morton = get_tensor(vtx2morton)?;
    //
    let num_vtx = shape(vtx2co, 0).or_value_err("vtx2co")?;
    let num_dim = shape(vtx2co, 1).or_value_err("vtx2co")?;
    if num_dim != 2 && num_dim != 3 {
        return Err(value_err(format!("unsupported num_dim: {num_dim}")));
    }
    let device = vtx2co.ctx.device_type;
    chk2::<f32>(vtx2co, num_vtx, num_dim, device).or_value_err("vtx2co")?;
    chk2::<f32>(transform_co2unit, num_dim + 1, num_dim + 1, device)
        .or_value_err("transform_co2unit")?;
    chk1::<u32>(vtx2morton, num_vtx, device).or_value_err("vtx2morton")?;
    //
    match device {
        dlpack::device_type_codes::CPU => match num_dim {
            2 => del_msh_cpu::mortons::vtx2morton_from_vtx2co::<2>(
                slice!(vtx2co, f32)
                    .or_value_err("vtx2co")?
                    .as_chunks::<2>()
                    .0,
                slice!(transform_co2unit, f32).or_value_err("transform_co2unit")?,
                slice_mut!(vtx2morton, u32).or_value_err("vtx2morton")?,
            ),
            3 => del_msh_cpu::mortons::vtx2morton_from_vtx2co::<3>(
                slice!(vtx2co, f32)
                    .or_value_err("vtx2co")?
                    .as_chunks::<3>()
                    .0,
                slice!(transform_co2unit, f32).or_value_err("transform_co2unit")?,
                slice_mut!(vtx2morton, u32).or_value_err("vtx2morton")?,
            ),
            _ => return Err(value_err(format!("unsupported num_dim: {num_dim}"))),
        },
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::mortons::vtx2morton_from_vtx2co(
                stream(stream_ptr)?,
                num_dim as usize,
                &cuvec(vtx2co)?,
                &cuvec(transform_co2unit)?,
                &cuvec_mut(vtx2morton)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}

#[pyfunction]
fn mortons_make_bvhnodes_from_sorted_mortons(
    _py: Python<'_>,
    idx2obj: &Bound<'_, PyAny>,
    idx2morton: &Bound<'_, PyAny>,
    node2obj_btree: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let idx2obj = get_tensor(idx2obj)?;
    let idx2morton = get_tensor(idx2morton)?;
    let node2obj_btree = get_tensor(node2obj_btree)?;
    //
    let n = shape(idx2obj, 0).or_value_err("idx2obj")?;
    let device = idx2obj.ctx.device_type;
    //
    chk1::<u32>(idx2obj, n, device).or_value_err("idx2obj")?;
    chk1::<u32>(idx2morton, n, device).or_value_err("idx2morton")?;
    chk2::<u32>(node2obj_btree, 2 * n - 1, 3, device).or_value_err("node2obj_btree")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::bvhnodes_morton::update_bvhnodes(
                slice_mut!(node2obj_btree, u32)
                    .or_value_err("node2obj_btree")?
                    .as_chunks_mut::<3>()
                    .0,
                slice!(idx2obj, u32).or_value_err("idx2obj")?,
                slice!(idx2morton, u32).or_value_err("idx2morton")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::bvhnodes_morton::update_bvhnodes(
                stream(stream_ptr)?,
                &cuvec_mut(node2obj_btree)?,
                &cuvec(idx2obj)?,
                &cuvec(idx2morton)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}
