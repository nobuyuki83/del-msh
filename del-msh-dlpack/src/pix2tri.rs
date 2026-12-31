use crate::error::{unsupported_device, OrPyErr};
use del_dlpack::{
    check_2d_tensor as chk2, check_3d_tensor as chk3, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(pix2tri_by_raycast, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(pix2tri_by_rasterization, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(pix2tri_interpolate, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(pix2tri_interpolate_bwd, m)?)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[pyo3::pyfunction]
pub fn pix2tri_by_raycast(
    _py: Python<'_>,
    pix2tri: &Bound<'_, PyAny>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    node2tri_btree: &Bound<'_, PyAny>,
    node2aabb: &Bound<'_, PyAny>,
    transform_ndc2world: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let pix2tri = get_tensor(pix2tri)?;
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let node2tri_btree = get_tensor(node2tri_btree)?;
    let node2aabb = get_tensor(node2aabb)?;
    let transform_ndc2world = get_tensor(transform_ndc2world)?;
    //
    let device = pix2tri.ctx.device_type;
    let img_shape = [
        shape(pix2tri, 1).or_value_err("pix2tri")?,
        shape(pix2tri, 0).or_value_err("pix2tri")?,
    ];
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    let num_node = shape(node2tri_btree, 0).or_value_err("node2tri_btree")?;
    //
    chk2::<u32>(pix2tri, img_shape[1], img_shape[0], device).or_value_err("pix2tri")?;
    chk2::<u32>(tri2vtx, num_tri, 3, device).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).or_value_err("vtx2xyz")?;
    chk2::<u32>(node2tri_btree, num_node, 3, device).or_value_err("node2tri_btree")?;
    chk2::<f32>(node2aabb, num_node, 6, device).or_value_err("node2aabb")?;
    chk2::<f32>(transform_ndc2world, 4, 4, device).or_value_err("transform_ndc2world")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::pix2tri::pix2tri_by_raycast(
                slice_mut!(pix2tri, u32).or_value_err("pix2tri")?,
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2xyz, f32)
                    .or_value_err("vtx2xyz")?
                    .as_chunks::<3>()
                    .0,
                slice!(node2tri_btree, u32)
                    .or_value_err("node2tri_btree")?
                    .as_chunks::<3>()
                    .0,
                slice!(node2aabb, f32)
                    .or_value_err("node2aabb")?
                    .as_chunks::<6>()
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
            del_msh_cuda::pix2tri::pix2tri_by_raycast(
                stream(stream_ptr)?,
                &cuvec_mut(pix2tri)?,
                &cuvec(tri2vtx)?,
                &cuvec(vtx2xyz)?,
                &cuvec(node2tri_btree)?,
                &cuvec(node2aabb)?,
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
pub fn pix2tri_by_rasterization(
    _py: Python<'_>,
    pix2tri: &Bound<'_, PyAny>,
    pix2depth: &Bound<'_, PyAny>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    transform_world2ndc: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let pix2tri = get_tensor(pix2tri)?;
    let pix2depth = get_tensor(pix2depth)?;
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let transform_world2ndc = get_tensor(transform_world2ndc)?;
    //
    let device = pix2tri.ctx.device_type;
    let img_h = shape(pix2tri, 0).or_value_err("pix2tri")?;
    let img_w = shape(pix2tri, 1).or_value_err("pix2tri")?;
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    //
    chk2::<u32>(pix2tri, img_h, img_w, device).or_value_err("pix2tri")?;
    chk2::<f32>(pix2depth, img_h, img_w, device).or_value_err("pix2depth")?;
    chk2::<u32>(tri2vtx, num_tri, 3, device).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).or_value_err("vtx2xyz")?;
    chk2::<f32>(transform_world2ndc, 4, 4, device).or_value_err("transform_world2ndc")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::pix2tri::pix2tri_by_rasterization(
                slice_mut!(pix2tri, u32).or_value_err("pix2tri")?,
                slice_mut!(pix2depth, f32).or_value_err("pix2depth")?,
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2xyz, f32)
                    .or_value_err("vtx2xyz")?
                    .as_chunks::<3>()
                    .0,
                (img_w as usize, img_h as usize),
                arrayref::array_ref![
                    slice!(transform_world2ndc, f32).or_value_err("transform_world2ndc")?,
                    0,
                    16
                ],
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::pix2tri::pix2tri_by_rasterization(
                stream(stream_ptr)?,
                &cuvec_mut(pix2tri)?,
                &cuvec_mut(pix2depth)?,
                &cuvec(tri2vtx)?,
                &cuvec(vtx2xyz)?,
                (img_w as usize, img_h as usize),
                &cuvec(transform_world2ndc)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}

#[pyo3::pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn pix2tri_interpolate(
    _py: Python<'_>,
    pix2tri: &Bound<'_, PyAny>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    vtx2val: &Bound<'_, PyAny>,
    transform_ndc2world: &Bound<'_, PyAny>,
    pix2val: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let pix2tri = get_tensor(pix2tri)?;
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let vtx2val = get_tensor(vtx2val)?;
    let transform_ndc2world = get_tensor(transform_ndc2world)?;
    let pix2val = get_tensor(pix2val)?;
    //
    let img_h = shape(pix2tri, 0).or_value_err("pix2tri")?;
    let img_w = shape(pix2tri, 1).or_value_err("pix2tri")?;
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    let num_vdim = shape(vtx2val, 1).or_value_err("vtx2val")?;
    let device = pix2tri.ctx.device_type;
    //
    chk2::<u32>(pix2tri, img_h, img_w, device).or_value_err("pix2tri")?;
    chk2::<u32>(tri2vtx, num_tri, 3, device).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).or_value_err("vtx2xyz")?;
    chk2::<f32>(vtx2val, num_vtx, num_vdim, device).or_value_err("vtx2val")?;
    chk2::<f32>(transform_ndc2world, 4, 4, device).or_value_err("transform_ndc2world")?;
    chk3::<f32>(pix2val, img_h, img_w, num_vdim, device).or_value_err("pix2val")?;

    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::pix2tri::interpolate(
                (img_w as usize, img_h as usize),
                slice!(pix2tri, u32).or_value_err("pix2tri")?,
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2xyz, f32)
                    .or_value_err("vtx2xyz")?
                    .as_chunks::<3>()
                    .0,
                num_vdim as usize,
                slice!(vtx2val, f32).or_value_err("vtx2val")?,
                arrayref::array_ref![
                    slice!(transform_ndc2world, f32).or_value_err("transform_ndc2world")?,
                    0,
                    16
                ],
                slice_mut!(pix2val, f32).or_value_err("pix2val")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::pix2tri::interpolate(
                stream(stream_ptr)?,
                (img_w as usize, img_h as usize),
                &cuvec(pix2tri)?,
                &cuvec(tri2vtx)?,
                &cuvec(vtx2xyz)?,
                num_vdim as usize,
                &cuvec(vtx2val)?,
                &cuvec(transform_ndc2world)?,
                &cuvec_mut(pix2val)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[pyo3::pyfunction]
pub fn pix2tri_interpolate_bwd(
    _py: Python<'_>,
    pix2tri: &Bound<'_, PyAny>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    vtx2val: &Bound<'_, PyAny>,
    transform_ndc2world: &Bound<'_, PyAny>,
    dldw_pix2val: &Bound<'_, PyAny>,
    dldw_vtx2xyz: &Bound<'_, PyAny>,
    dldw_vtx2val: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let pix2tri = get_tensor(pix2tri)?;
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let vtx2val = get_tensor(vtx2val)?;
    let transform_ndc2world = get_tensor(transform_ndc2world)?;
    let dldw_pix2val = get_tensor(dldw_pix2val)?;
    let dldw_vtx2xyz = get_tensor(dldw_vtx2xyz)?;
    let dldw_vtx2val = get_tensor(dldw_vtx2val)?;
    //
    let img_h = shape(pix2tri, 0).or_value_err("pix2tri")?;
    let img_w = shape(pix2tri, 1).or_value_err("pix2tri")?;
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    let num_vdim = shape(vtx2val, 1).or_value_err("vtx2val")?;
    let device = pix2tri.ctx.device_type;
    //
    chk2::<u32>(pix2tri, img_h, img_w, device).or_value_err("pix2tri")?;
    chk2::<u32>(tri2vtx, num_tri, 3, device).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).or_value_err("vtx2xyz")?;
    chk2::<f32>(vtx2val, num_vtx, num_vdim, device).or_value_err("vtx2val")?;
    chk2::<f32>(transform_ndc2world, 4, 4, device).or_value_err("transform_ndc2world")?;
    chk3::<f32>(dldw_pix2val, img_h, img_w, num_vdim, device).or_value_err("dldw_pix2val")?;
    chk2::<f32>(dldw_vtx2xyz, num_vtx, 3, device).or_value_err("dldw_vtx2xyz")?;
    chk2::<f32>(dldw_vtx2val, num_vtx, num_vdim, device).or_value_err("dldw_vtx2val")?;

    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::pix2tri::interpolate_bwd(
                (img_w as usize, img_h as usize),
                slice!(pix2tri, u32).or_value_err("pix2tri")?,
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2xyz, f32)
                    .or_value_err("vtx2xyz")?
                    .as_chunks::<3>()
                    .0,
                num_vdim as usize,
                slice!(vtx2val, f32).or_value_err("vtx2val")?,
                arrayref::array_ref![
                    slice!(transform_ndc2world, f32).or_value_err("transform_ndc2world")?,
                    0,
                    16
                ],
                slice!(dldw_pix2val, f32).or_value_err("dldw_pix2val")?,
                slice_mut!(dldw_vtx2xyz, f32)
                    .or_value_err("dldw_vtx2xyz")?
                    .as_chunks_mut::<3>()
                    .0,
                slice_mut!(dldw_vtx2val, f32).or_value_err("dldw_vtx2val")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::pix2tri::interpolate_bwd(
                stream(stream_ptr)?,
                (img_w as usize, img_h as usize),
                &cuvec(pix2tri)?,
                &cuvec(tri2vtx)?,
                &cuvec(vtx2xyz)?,
                num_vdim as usize,
                &cuvec(vtx2val)?,
                &cuvec(transform_ndc2world)?,
                &cuvec(dldw_pix2val)?,
                &cuvec_mut(dldw_vtx2xyz)?,
                &cuvec_mut(dldw_vtx2val)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}
