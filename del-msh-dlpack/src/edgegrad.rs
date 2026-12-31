use crate::error::{unsupported_device, OrPyErr};
use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, check_3d_tensor as chk3, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(edgegrad_bwd, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(edgegrad_edge_gradient_and_type, m)?)?;
    Ok(())
}

#[pyo3::pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn edgegrad_bwd(
    _py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    dldw_vtx2xyz: &Bound<'_, PyAny>,
    transform_world2pix: &Bound<'_, PyAny>,
    pix2tri: &Bound<'_, PyAny>,
    pix2val: &Bound<'_, PyAny>,
    dldw_pix2val: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let dldw_vtx2xyz = get_tensor(dldw_vtx2xyz)?;
    let transform_world2pix = get_tensor(transform_world2pix)?;
    let pix2tri = get_tensor(pix2tri)?;
    let pix2val = get_tensor(pix2val)?;
    let dldw_pix2val = get_tensor(dldw_pix2val)?;
    //
    let device = tri2vtx.ctx.device_type;
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    let img_h = shape(pix2tri, 0).or_value_err("pix2tri")?;
    let img_w = shape(pix2tri, 1).or_value_err("pix2tri")?;
    let num_vdim = shape(pix2val, 2).or_value_err("pix2val")?;
    //
    chk2::<u32>(tri2vtx, num_tri, 3, device).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).or_value_err("vtx2xyz")?;
    chk2::<f32>(dldw_vtx2xyz, num_vtx, 3, device).or_value_err("dldw_vtx2xyz")?;
    chk1::<f32>(transform_world2pix, 16, device).or_value_err("transform_world2pix")?;
    chk2::<u32>(pix2tri, img_h, img_w, device).or_value_err("pix2tri")?;
    chk3::<f32>(pix2val, img_h, img_w, num_vdim, device).or_value_err("pix2val")?;
    chk3::<f32>(dldw_pix2val, img_h, img_w, num_vdim, device).or_value_err("dldw_pix2val")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::edgegrad::bwd(
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2xyz, f32)
                    .or_value_err("vtx2xyz")?
                    .as_chunks::<3>()
                    .0,
                slice_mut!(dldw_vtx2xyz, f32)
                    .or_value_err("dldw_vtx2xyz")?
                    .as_chunks_mut::<3>()
                    .0,
                arrayref::array_ref![
                    slice!(transform_world2pix, f32).or_value_err("transform_world2pix")?,
                    0,
                    16
                ],
                (img_w as usize, img_h as usize),
                slice!(pix2tri, u32).or_value_err("pix2tri")?,
                num_vdim as usize,
                slice!(pix2val, f32).or_value_err("pix2val")?,
                slice!(dldw_pix2val, f32).or_value_err("dldw_pix2val")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::edgegrad::bwd(
                stream(stream_ptr)?,
                &cuvec(tri2vtx)?,
                &cuvec(vtx2xyz)?,
                &cuvec_mut(dldw_vtx2xyz)?,
                &cuvec(transform_world2pix)?,
                (img_w as usize, img_h as usize),
                &cuvec(pix2tri)?,
                num_vdim as usize,
                &cuvec(pix2val)?,
                &cuvec(dldw_pix2val)?,
            )
            .or_runtime_err()?;
        }
        _ => {
            return Err(unsupported_device(device));
        }
    }
    Ok(())
}

#[pyo3::pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn edgegrad_edge_gradient_and_type(
    _py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    transform_world2pix: &Bound<'_, PyAny>,
    pix2tri: &Bound<'_, PyAny>,
    pix2val: &Bound<'_, PyAny>,
    dldw_pixval: &Bound<'_, PyAny>,
    hedge2type: &Bound<'_, PyAny>,
    hedge2dldr: &Bound<'_, PyAny>,
    vedge2type: &Bound<'_, PyAny>,
    vedge2dldr: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let transform_world2pix = get_tensor(transform_world2pix)?;
    let pix2tri = get_tensor(pix2tri)?;
    let pix2val = get_tensor(pix2val)?;
    let dldw_pixval = get_tensor(dldw_pixval)?;
    let hedge2type = get_tensor(hedge2type)?;
    let hedge2dldr = get_tensor(hedge2dldr)?;
    let vedge2type = get_tensor(vedge2type)?;
    let vedge2dldr = get_tensor(vedge2dldr)?;
    //
    let device = tri2vtx.ctx.device_type;
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    let num_vdim = shape(dldw_pixval, 2).or_value_err("dldw_pixval")?;
    let img_h = shape(pix2tri, 0).or_value_err("pix2tri")?;
    let img_w = shape(pix2tri, 1).or_value_err("pix2tri")?;
    //
    chk2::<u32>(tri2vtx, num_tri, 3, device).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).or_value_err("vtx2xyz")?;
    chk1::<f32>(transform_world2pix, 16, device).or_value_err("transform_world2pix")?;
    chk2::<u32>(pix2tri, img_h, img_w, device).or_value_err("pix2tri")?;
    chk3::<f32>(pix2val, img_h, img_w, num_vdim, device).or_value_err("pix2val")?;
    chk3::<f32>(dldw_pixval, img_h, img_w, num_vdim, device).or_value_err("dldw_pixval")?;
    chk2::<u8>(hedge2type, img_h - 1, img_w, device).or_value_err("hedge2type")?;
    chk2::<f32>(hedge2dldr, img_h - 1, img_w, device).or_value_err("hedge2dldr")?;
    chk2::<u8>(vedge2type, img_h, img_w - 1, device).or_value_err("vedge2type")?;
    chk2::<f32>(vedge2dldr, img_h, img_w - 1, device).or_value_err("vedge2dldr")?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::edgegrad::edge_gradient_and_type(
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2xyz, f32)
                    .or_value_err("vtx2xyz")?
                    .as_chunks::<3>()
                    .0,
                arrayref::array_ref![
                    slice!(transform_world2pix, f32).or_value_err("transform_world2pix")?,
                    0,
                    16
                ],
                (img_w as usize, img_h as usize),
                slice!(pix2tri, u32).or_value_err("pix2tri")?,
                num_vdim as usize,
                slice!(pix2val, f32).or_value_err("pix2val")?,
                slice!(dldw_pixval, f32).or_value_err("dldw_pixval")?,
                slice_mut!(hedge2type, u8).or_value_err("hedge2type")?,
                slice_mut!(hedge2dldr, f32).or_value_err("hedge2dldr")?,
                slice_mut!(vedge2type, u8).or_value_err("vedge2type")?,
                slice_mut!(vedge2dldr, f32).or_value_err("vedge2dldr")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::edgegrad::edge_gradient_and_type(
                stream(stream_ptr)?,
                &cuvec(tri2vtx)?,
                &cuvec(vtx2xyz)?,
                &cuvec(transform_world2pix)?,
                (img_w as usize, img_h as usize),
                &cuvec(pix2tri)?,
                num_vdim as usize,
                &cuvec(pix2val)?,
                &cuvec(dldw_pixval)?,
                &cuvec_mut(hedge2type)?,
                &cuvec_mut(hedge2dldr)?,
                &cuvec_mut(vedge2type)?,
                &cuvec_mut(vedge2dldr)?,
            )
            .or_runtime_err()?;
        }
        _ => {
            return Err(unsupported_device(device));
        }
    }
    Ok(())
}
