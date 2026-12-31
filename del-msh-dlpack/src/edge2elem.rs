use crate::error::{unsupported_device, value_err, OrPyErr};
use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(
        edge2elem_from_edge2vtx_of_tri2vtx_with_vtx2vtx,
        m
    )?)?;
    Ok(())
}

#[pyo3::pyfunction]
pub fn edge2elem_from_edge2vtx_of_tri2vtx_with_vtx2vtx(
    _py: Python<'_>,
    edge2vtx: &Bound<'_, PyAny>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    edge2tri: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let edge2vtx = get_tensor(edge2vtx)?;
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2idx_offset = get_tensor(vtx2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let edge2tri = get_tensor(edge2tri)?;
    //
    let device = edge2vtx.ctx.device_type;
    let num_edge = shape(edge2vtx, 0).or_value_err("edge2vtx")?;
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2idx_offset, 0).or_value_err("vtx2idx_offset")? - 1;
    let num_idx = shape(idx2vtx, 0).or_value_err("idx2vtx")?;
    //
    if num_edge != num_idx {
        return Err(value_err(format!(
            "the number of edges {num_edge} is different from the size of idx2vtx {num_idx}"
        )));
    }
    chk2::<u32>(edge2vtx, num_edge, 2, device).or_value_err("edge2vtx")?;
    chk2::<u32>(tri2vtx, num_tri, 3, device).or_value_err("tri2vtx")?;
    chk1::<u32>(vtx2idx_offset, num_vtx + 1, device).or_value_err("vtx2idx_offset")?;
    chk1::<u32>(idx2vtx, num_idx, device).or_value_err("idx2vtx")?;
    chk2::<u32>(edge2tri, num_edge, 2, device).or_value_err("edge2tri")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::edge2elem::from_edge2vtx_of_tri2vtx_with_vtx2vtx(
                slice!(edge2vtx, u32)
                    .or_value_err("edge2vtx")?
                    .as_chunks::<2>()
                    .0,
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2idx_offset, u32).or_value_err("vtx2idx_offset")?,
                slice!(idx2vtx, u32).or_value_err("idx2vtx")?,
                slice_mut!(edge2tri, u32)
                    .or_value_err("edge2tri")?
                    .as_chunks_mut::<2>()
                    .0,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::edge2elem::from_edge2vtx_of_tri2vtx_with_vtx2vtx(
                stream(stream_ptr)?,
                &cuvec(edge2vtx)?,
                &cuvec(tri2vtx)?,
                &cuvec(vtx2idx_offset)?,
                &cuvec(idx2vtx)?,
                &cuvec_mut(edge2tri)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}
