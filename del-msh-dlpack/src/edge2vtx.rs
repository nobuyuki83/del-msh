use crate::error::{unsupported_device, value_err, OrPyErr};
use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape,
    make_capsule_from_vec as capsule, slice, slice_mut,
};
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(
        edge2vtx_contour_for_triangle_mesh,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(edge2vtx_from_vtx2vtx, m)?)?;
    Ok(())
}

#[pyo3::pyfunction]
pub fn edge2vtx_contour_for_triangle_mesh(
    py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    transform_world2ndc: &Bound<'_, PyAny>,
    edge2vtx: &Bound<'_, PyAny>,
    edge2tri: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<pyo3::Py<PyAny>> {
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let transform_world2ndc = get_tensor(transform_world2ndc)?;
    let edge2vtx = get_tensor(edge2vtx)?;
    let edge2tri = get_tensor(edge2tri)?;
    //
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    let num_edge = shape(edge2vtx, 0).or_value_err("edge2vtx")?;
    let device = tri2vtx.ctx.device_type;
    //
    chk2::<f32>(transform_world2ndc, 4, 4, device).or_value_err("transform_world2ndc")?;
    chk2::<u32>(tri2vtx, num_tri, 3, device).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).or_value_err("vtx2xyz")?;
    chk2::<u32>(edge2vtx, num_edge, 2, device).or_value_err("edge2vtx")?;
    chk2::<u32>(edge2tri, num_edge, 2, device).or_value_err("edge2tri")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let edge2vtx_contour = del_msh_cpu::edge2vtx::contour_for_triangle_mesh::<u32>(
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2xyz, f32)
                    .or_value_err("vtx2xyz")?
                    .as_chunks::<3>()
                    .0,
                slice!(transform_world2ndc, f32)
                    .or_value_err("transform_world2ndc")?
                    .try_into()
                    .or_value_err("transform_world2ndc")?,
                slice!(edge2vtx, u32)
                    .or_value_err("edge2vtx")?
                    .as_chunks::<2>()
                    .0,
                slice!(edge2tri, u32)
                    .or_value_err("edge2tri")?
                    .as_chunks::<2>()
                    .0,
            );
            let num_contour = edge2vtx_contour.len() as i64;
            Ok(capsule(
                py,
                vec![num_contour, 2],
                edge2vtx_contour.into_flattened(),
            ))
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, stream};
            let mut cedge2vtx: del_dlpack::del_cudarc::CuVec<_> =
                del_msh_cuda::edge2vtx::contour_for_triangle_mesh(
                    stream(stream_ptr)?,
                    &cuvec(tri2vtx)?,
                    &cuvec(vtx2xyz)?,
                    &cuvec(transform_world2ndc)?,
                    &cuvec(edge2vtx)?,
                    &cuvec(edge2tri)?,
                )
                .or_runtime_err()?
                .into();
            let num_cedge = cedge2vtx.n;
            // the capsule takes over the ownership of the memory
            let is_free_at_drop = std::mem::replace(&mut cedge2vtx.is_free_at_drop, false);
            let cedge2vtx = del_dlpack::del_cudarc::CuVec::<u32>::new(
                cedge2vtx.dptr,
                num_cedge * 2,
                is_free_at_drop,
            );
            Ok(del_dlpack::make_capsule_from_cuvec(
                py,
                0,
                vec![num_cedge as i64, 2],
                cedge2vtx,
            ))
        }
        _ => Err(unsupported_device(device)),
    }
}

#[pyo3::pyfunction]
pub fn edge2vtx_from_vtx2vtx(
    _py: Python<'_>,
    vtx2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    edge2vtx: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let vtx2idx_offset = get_tensor(vtx2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let edge2vtx = get_tensor(edge2vtx)?;
    //
    let num_vtx = shape(vtx2idx_offset, 0).or_value_err("vtx2idx_offset")? - 1;
    let num_idx = shape(idx2vtx, 0).or_value_err("idx2vtx")?;
    let num_edge = shape(edge2vtx, 0).or_value_err("edge2vtx")?;
    let device = vtx2idx_offset.ctx.device_type;
    //
    if num_edge != num_idx {
        return Err(value_err(format!(
            "the number of edges {num_edge} is different from the size of idx2vtx {num_idx}"
        )));
    }
    chk1::<u32>(vtx2idx_offset, num_vtx + 1, device).or_value_err("vtx2idx_offset")?;
    chk1::<u32>(idx2vtx, num_idx, device).or_value_err("idx2vtx")?;
    chk2::<u32>(edge2vtx, num_edge, 2, device).or_value_err("edge2vtx")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::edge2vtx::from_vtx2vtx(
                slice!(vtx2idx_offset, u32).or_value_err("vtx2idx_offset")?,
                slice!(idx2vtx, u32).or_value_err("idx2vtx")?,
                slice_mut!(edge2vtx, u32)
                    .or_value_err("edge2vtx")?
                    .as_chunks_mut::<2>()
                    .0,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::edge2vtx::from_vtx2vtx(
                stream(stream_ptr)?,
                &cuvec(vtx2idx_offset)?,
                &cuvec(idx2vtx)?,
                &cuvec_mut(edge2vtx)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}
