use del_dlpack::{
    check_2d_tensor as chk2, dlpack, get_managed_tensor_from_pyany as get_tensor,
    get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(differentiable_antialias_fwd, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(differentiable_antialias_bwd, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        differentiable_antialias_bwd_pix2vin,
        m
    )?)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[pyo3::pyfunction]
pub fn differentiable_antialias_bwd(
    _py: Python<'_>,
    cedge2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    dldw_vtx2xyz: &Bound<'_, PyAny>,
    transform_world2pix: &Bound<'_, PyAny>,
    pix2val: &Bound<'_, PyAny>,
    dldw_pixval: &Bound<'_, PyAny>,
    pix2tri: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let cedge2vtx = get_tensor(cedge2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let dldw_vtx2xyz = get_tensor(dldw_vtx2xyz)?;
    let transform_world2pix = get_tensor(transform_world2pix)?;
    let pix2val = get_tensor(pix2val)?;
    let dldw_pix2val = get_tensor(dldw_pixval)?;
    let pix2tri = get_tensor(pix2tri)?;
    //
    let num_cedge = shape(cedge2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    let img_h = shape(dldw_pix2val, 0).unwrap();
    let img_w = shape(dldw_pix2val, 1).unwrap();
    let device = cedge2vtx.ctx.device_type;
    //
    chk2::<u32>(cedge2vtx, num_cedge, 2, device).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).unwrap();
    chk2::<f32>(dldw_vtx2xyz, num_vtx, 3, device).unwrap();
    chk2::<f32>(dldw_pix2val, img_h, img_w, device).unwrap();
    chk2::<u32>(pix2tri, img_h, img_w, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::antialias::bwd_antialias(
                slice!(cedge2vtx, u32).unwrap().as_chunks::<2>().0,
                slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
                slice_mut!(dldw_vtx2xyz, f32)
                    .unwrap()
                    .as_chunks_mut::<3>()
                    .0,
                arrayref::array_ref![slice!(transform_world2pix, f32).unwrap(), 0, 16],
                (img_w as usize, img_h as usize),
                slice!(pix2val, f32).unwrap(),
                slice!(dldw_pix2val, f32).unwrap(),
                slice!(pix2tri, u32).unwrap(),
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::antialias::bwd_antialias(
                stream(stream_ptr),
                &cuvec(cedge2vtx),
                &cuvec(vtx2xyz),
                &cuvec_mut(dldw_vtx2xyz),
                &cuvec(transform_world2pix),
                (img_w as usize, img_h as usize),
                &cuvec(pix2val),
                &cuvec(dldw_pix2val),
                &cuvec(pix2tri),
            )
            .unwrap();
        }
        _ => {
            todo!()
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[pyo3::pyfunction]
pub fn differentiable_antialias_bwd_pix2vin(
    _py: Python<'_>,
    cedge2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    transform_world2pix: &Bound<'_, PyAny>,
    pix2tri: &Bound<'_, PyAny>,
    dldw_pix2vout: &Bound<'_, PyAny>,
    dldw_pix2vin: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let cedge2vtx = get_tensor(cedge2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let transform_world2pix = get_tensor(transform_world2pix)?;
    let pix2tri = get_tensor(pix2tri)?;
    let dldw_pix2vout = get_tensor(dldw_pix2vout)?;
    let dldw_pix2vin = get_tensor(dldw_pix2vin)?;
    //
    let num_cedge = shape(cedge2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    let img_h = shape(pix2tri, 0).unwrap();
    let img_w = shape(pix2tri, 1).unwrap();
    let device = cedge2vtx.ctx.device_type;
    //
    chk2::<u32>(cedge2vtx, num_cedge, 2, device).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).unwrap();
    chk2::<u32>(pix2tri, img_h, img_w, device).unwrap();
    chk2::<f32>(dldw_pix2vout, img_h, img_w, device).unwrap();
    chk2::<f32>(dldw_pix2vin, img_h, img_w, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::antialias::bwd_antialias_pix2vin(
                slice!(cedge2vtx, u32).unwrap().as_chunks::<2>().0,
                slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
                arrayref::array_ref![slice!(transform_world2pix, f32).unwrap(), 0, 16],
                (img_w as usize, img_h as usize),
                slice!(pix2tri, u32).unwrap(),
                slice!(dldw_pix2vout, f32).unwrap(),
                slice_mut!(dldw_pix2vin, f32).unwrap(),
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::antialias::bwd_antialias_pix2vin(
                stream(stream_ptr),
                &cuvec(cedge2vtx),
                &cuvec(vtx2xyz),
                &cuvec(transform_world2pix),
                (img_w as usize, img_h as usize),
                &cuvec(pix2tri),
                &cuvec(dldw_pix2vout),
                &cuvec_mut(dldw_pix2vin),
            )
            .unwrap();
        }
        _ => {
            todo!()
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[pyo3::pyfunction]
pub fn differentiable_antialias_fwd(
    _py: Python<'_>,
    cedge2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    transform_world2pix: &Bound<'_, PyAny>,
    pix2tri: &Bound<'_, PyAny>,
    pic2vin: &Bound<'_, PyAny>,
    pic2vout: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let cedge2vtx = get_tensor(cedge2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let transform_world2pix = get_tensor(transform_world2pix)?;
    let pix2tri = get_tensor(pix2tri)?;
    let pix2vin = get_tensor(pic2vin)?;
    let pix2vout = get_tensor(pic2vout)?;
    //
    let num_cedge = shape(cedge2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    let img_h = shape(pix2vin, 0).unwrap();
    let img_w = shape(pix2vin, 1).unwrap();
    let device = cedge2vtx.ctx.device_type;
    //
    chk2::<u32>(cedge2vtx, num_cedge, 2, device).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).unwrap();
    chk2::<u32>(pix2tri, img_h, img_w, device).unwrap();
    chk2::<f32>(pix2vin, img_h, img_w, device).unwrap();
    chk2::<f32>(pix2vout, img_h, img_w, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::antialias::antialias(
                slice!(cedge2vtx, u32).unwrap().as_chunks::<2>().0,
                slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
                arrayref::array_ref![slice!(transform_world2pix, f32).unwrap(), 0, 16],
                (img_w as usize, img_h as usize),
                slice!(pix2tri, u32).unwrap(),
                slice!(pix2vin, f32).unwrap(),
                slice_mut!(pix2vout, f32).unwrap(),
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::antialias::antialias(
                stream(stream_ptr),
                &cuvec(cedge2vtx),
                &cuvec(vtx2xyz),
                &cuvec(transform_world2pix),
                (img_w as usize, img_h as usize),
                &cuvec(pix2tri),
                &cuvec(pix2vin),
                &cuvec_mut(pix2vout),
            )
            .unwrap();
        }
        _ => {
            todo!()
        }
    }
    Ok(())
}
