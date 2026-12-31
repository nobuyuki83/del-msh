use crate::error::{unsupported_device, OrPyErr};
use del_dlpack::{
    check_2d_tensor as chk2, dlpack, get_managed_tensor_from_pyany as get_tensor,
    get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(pix2depth_update, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(pix2depth_bwd_wrt_vtx2xyz, m)?)?;
    Ok(())
}

#[pyo3::pyfunction]
pub fn pix2depth_update(
    _py: Python<'_>,
    pix2depth: &Bound<'_, PyAny>,
    pix2tri: &Bound<'_, PyAny>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    transform_ndc2world: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let pix2depth = get_tensor(pix2depth)?;
    let pix2tri = get_tensor(pix2tri)?;
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let transform_ndc2world = get_tensor(transform_ndc2world)?;
    //
    let device = pix2depth.ctx.device_type;
    let img_shape = [
        shape(pix2depth, 1).or_value_err("pix2depth")?,
        shape(pix2depth, 0).or_value_err("pix2depth")?,
    ];
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    //
    chk2::<f32>(pix2depth, img_shape[1], img_shape[0], device).or_value_err("pix2depth")?;
    chk2::<u32>(pix2tri, img_shape[1], img_shape[0], device).or_value_err("pix2tri")?;
    chk2::<u32>(tri2vtx, num_tri, 3, device).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).or_value_err("vtx2xyz")?;
    chk2::<f32>(transform_ndc2world, 4, 4, device).or_value_err("transform_ndc2world")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::pix2depth::pix2depth_from_pix2tri(
                slice_mut!(pix2depth, f32).or_value_err("pix2depth")?,
                slice!(pix2tri, u32).or_value_err("pix2tri")?,
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2xyz, f32)
                    .or_value_err("vtx2xyz")?
                    .as_chunks::<3>()
                    .0,
                (img_shape[0] as usize, img_shape[1] as usize),
                arrayref::array_ref![
                    slice!(transform_ndc2world, f32).or_value_err("transform_ndc2world")?,
                    0,
                    16
                ],
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::pix2depth::pix2depth_from_pix2tri(
                stream(stream_ptr)?,
                &cuvec_mut(pix2depth)?,
                &cuvec(pix2tri)?,
                &cuvec(tri2vtx)?,
                &cuvec(vtx2xyz)?,
                (img_shape[0] as usize, img_shape[1] as usize),
                &cuvec(transform_ndc2world)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[pyo3::pyfunction]
pub fn pix2depth_bwd_wrt_vtx2xyz(
    _py: Python<'_>,
    dldw_vtx2xyz: &Bound<'_, PyAny>,
    pix2tri: &Bound<'_, PyAny>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    dldw_pix2depth: &Bound<'_, PyAny>,
    transform_ndc2world: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let dldw_vtx2xyz = get_tensor(dldw_vtx2xyz)?;
    let pix2tri = get_tensor(pix2tri)?;
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let dldw_pix2depth = get_tensor(dldw_pix2depth)?;
    let transform_ndc2world = get_tensor(transform_ndc2world)?;
    //
    let device = dldw_vtx2xyz.ctx.device_type;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let img_shape = [
        shape(pix2tri, 1).or_value_err("pix2tri")?,
        shape(pix2tri, 0).or_value_err("pix2tri")?,
    ];
    //
    chk2::<f32>(dldw_vtx2xyz, num_vtx, 3, device).or_value_err("dldw_vtx2xyz")?;
    chk2::<u32>(pix2tri, img_shape[1], img_shape[0], device).or_value_err("pix2tri")?;
    chk2::<u32>(tri2vtx, num_tri, 3, device).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).or_value_err("vtx2xyz")?;
    chk2::<f32>(dldw_pix2depth, img_shape[1], img_shape[0], device)
        .or_value_err("dldw_pix2depth")?;
    chk2::<f32>(transform_ndc2world, 4, 4, device).or_value_err("transform_ndc2world")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::trimesh3_raycast::bwd_continuous(
                slice!(pix2tri, u32).or_value_err("pix2tri")?,
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2xyz, f32)
                    .or_value_err("vtx2xyz")?
                    .as_chunks::<3>()
                    .0,
                slice!(dldw_pix2depth, f32).or_value_err("dldw_pix2depth")?,
                arrayref::array_ref![
                    slice!(transform_ndc2world, f32).or_value_err("transform_ndc2world")?,
                    0,
                    16
                ],
                (img_shape[0] as usize, img_shape[1] as usize),
                slice_mut!(dldw_vtx2xyz, f32)
                    .or_value_err("dldw_vtx2xyz")?
                    .as_chunks_mut::<3>()
                    .0,
                &del_msh_cpu::pix2depth::Depth,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::pix2depth::bwd_wrt_vtx2xyz(
                stream(stream_ptr)?,
                &cuvec(pix2tri)?,
                &cuvec(tri2vtx)?,
                &cuvec(vtx2xyz)?,
                &cuvec(dldw_pix2depth)?,
                &cuvec(transform_ndc2world)?,
                (img_shape[0] as usize, img_shape[1] as usize),
                &cuvec_mut(dldw_vtx2xyz)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}
