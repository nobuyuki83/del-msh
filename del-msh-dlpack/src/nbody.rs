use crate::error::{unsupported_device, OrPyErr};
use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape, slice, slice_mut,
};
use del_msh_cpu::nbody::{NBodyModel, Radius};
use pyo3::{pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(nbody_bruteforce_spoisson, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(nbody_bruteforce_elastic, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(nbody_acceleration_spoisson, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(nbody_acceleration_elastic, m)?)?;
    Ok(())
}

/// Kernel distribution radius as given from Python:
/// a number (shared by all the source points) or a DLPack capsule (one value per source point)
#[derive(Clone, Copy)]
enum PyRadius<'a> {
    Fixed(f32),
    PerVertex(&'a dlpack::Tensor),
}

impl<'a> PyRadius<'a> {
    fn to_cpu(self) -> PyResult<Radius<'a>> {
        Ok(match self {
            PyRadius::Fixed(rad) => Radius::Fixed(rad),
            PyRadius::PerVertex(vtx2rad) => {
                Radius::PerVertex(slice!(vtx2rad, f32).or_value_err("vtx2rad")?)
            }
        })
    }

    #[cfg(feature = "cuda")]
    fn to_cuda(self) -> PyResult<CudaRadius> {
        Ok(match self {
            PyRadius::Fixed(rad) => CudaRadius::Fixed(rad),
            PyRadius::PerVertex(vtx2rad) => CudaRadius::PerVertex(crate::cuda::cuvec(vtx2rad)?),
        })
    }
}

/// `PyRadius` on the device
#[cfg(feature = "cuda")]
enum CudaRadius {
    Fixed(f32),
    PerVertex(del_dlpack::del_cudarc::CuVec<f32>),
}

#[cfg(feature = "cuda")]
impl CudaRadius {
    fn as_radius(&self) -> del_msh_cuda::nbody::Radius<'_> {
        match self {
            CudaRadius::Fixed(rad) => del_msh_cuda::nbody::Radius::Fixed(*rad),
            CudaRadius::PerVertex(vtx2rad) => del_msh_cuda::nbody::Radius::PerVertex(vtx2rad),
        }
    }
}

fn get_radius<'a>(
    radius: &'a Bound<'a, PyAny>,
    num_vtx: i64,
    device: dlpack::DeviceTypeCode,
) -> PyResult<PyRadius<'a>> {
    use pyo3::types::PyAnyMethods;
    if let Ok(rad) = radius.extract::<f32>() {
        return Ok(PyRadius::Fixed(rad));
    }
    let vtx2rad = get_tensor(radius)?;
    chk1::<f32>(vtx2rad, num_vtx, device).or_value_err("vtx2rad")?;
    Ok(PyRadius::PerVertex(vtx2rad))
}

#[allow(clippy::too_many_arguments)]
fn filter_bruteforce(
    model: NBodyModel,
    vtx2co: &Bound<'_, PyAny>,
    vtx2rhs: &Bound<'_, PyAny>,
    wtx2co: &Bound<'_, PyAny>,
    wtx2lhs: &Bound<'_, PyAny>,
    radius: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let vtx2co = get_tensor(vtx2co)?;
    let vtx2rhs = get_tensor(vtx2rhs)?;
    let wtx2co = get_tensor(wtx2co)?;
    let wtx2lhs = get_tensor(wtx2lhs)?;
    //
    let num_vtx = shape(vtx2co, 0).or_value_err("vtx2co")?;
    let num_wtx = shape(wtx2co, 0).or_value_err("wtx2co")?;
    let num_dim = shape(vtx2co, 1).or_value_err("vtx2co")?;
    let num_vdim = shape(vtx2rhs, 1).or_value_err("vtx2rhs")?;
    let device = vtx2co.ctx.device_type;
    //
    chk2::<f32>(vtx2co, num_vtx, num_dim, device).or_value_err("vtx2co")?;
    chk2::<f32>(vtx2rhs, num_vtx, num_vdim, device).or_value_err("vtx2rhs")?;
    chk2::<f32>(wtx2co, num_wtx, num_dim, device).or_value_err("wtx2co")?;
    chk2::<f32>(wtx2lhs, num_wtx, num_vdim, device).or_value_err("wtx2lhs")?;
    let radius = get_radius(radius, num_vtx, device)?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::nbody::filter_bruteforce(
                &model,
                slice!(wtx2co, f32)
                    .or_value_err("wtx2co")?
                    .as_chunks::<3>()
                    .0,
                slice_mut!(wtx2lhs, f32)
                    .or_value_err("wtx2lhs")?
                    .as_chunks_mut::<3>()
                    .0,
                slice!(vtx2co, f32)
                    .or_value_err("vtx2co")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2rhs, f32)
                    .or_value_err("vtx2rhs")?
                    .as_chunks::<3>()
                    .0,
                radius.to_cpu()?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            let radius = radius.to_cuda()?;
            del_msh_cuda::nbody::filter_bruteforce(
                stream(stream_ptr)?,
                &model,
                &cuvec(wtx2co)?,
                &cuvec_mut(wtx2lhs)?,
                &cuvec(vtx2co)?,
                &cuvec(vtx2rhs)?,
                radius.as_radius(),
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}

/// Brute-force screened Poisson N-body filter.
/// `radius` is a number (shared by all the source points) or a per-source-point array.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn nbody_bruteforce_spoisson(
    _py: Python<'_>,
    vtx2co: &Bound<'_, PyAny>,
    vtx2rhs: &Bound<'_, PyAny>,
    wtx2co: &Bound<'_, PyAny>,
    wtx2lhs: &Bound<'_, PyAny>,
    lambda: f32,
    radius: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let model = NBodyModel::screened_poisson(lambda);
    filter_bruteforce(model, vtx2co, vtx2rhs, wtx2co, wtx2lhs, radius, stream_ptr)
}

/// Brute-force elastic N-body filter.
/// `radius` is a number (shared by all the source points) or a per-source-point array.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn nbody_bruteforce_elastic(
    _py: Python<'_>,
    vtx2co: &Bound<'_, PyAny>,
    vtx2rhs: &Bound<'_, PyAny>,
    wtx2co: &Bound<'_, PyAny>,
    wtx2lhs: &Bound<'_, PyAny>,
    nu: f32,
    radius: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let model = NBodyModel::elastic(nu);
    filter_bruteforce(model, vtx2co, vtx2rhs, wtx2co, wtx2lhs, radius, stream_ptr)
}

// ----------------------------------

#[allow(clippy::too_many_arguments)]
fn filter_acceleration(
    model: NBodyModel,
    vtx2co: &Bound<'_, PyAny>,
    vtx2rhs: &Bound<'_, PyAny>,
    wtx2co: &Bound<'_, PyAny>,
    wtx2lhs: &Bound<'_, PyAny>,
    radius: &Bound<'_, PyAny>,
    transform_world2unit: &Bound<'_, PyAny>,
    idx2jdx_offset: &Bound<'_, PyAny>,
    jdx2vtx: &Bound<'_, PyAny>,
    onode2idx_tree: &Bound<'_, PyAny>,
    onode2center: &Bound<'_, PyAny>,
    onode2depth: &Bound<'_, PyAny>,
    onode2gcunit: &Bound<'_, PyAny>,
    onode2rhs: &Bound<'_, PyAny>,
    theta: f32,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let vtx2co = get_tensor(vtx2co)?;
    let vtx2rhs = get_tensor(vtx2rhs)?;
    let wtx2co = get_tensor(wtx2co)?;
    let wtx2lhs = get_tensor(wtx2lhs)?;
    let transform_world2unit = get_tensor(transform_world2unit)?;
    let idx2jdx_offset = get_tensor(idx2jdx_offset)?;
    let jdx2vtx = get_tensor(jdx2vtx)?;
    let onode2idx_tree = get_tensor(onode2idx_tree)?;
    let onode2center = get_tensor(onode2center)?;
    let onode2depth = get_tensor(onode2depth)?;
    let onode2gcunit = get_tensor(onode2gcunit)?;
    let onode2rhs = get_tensor(onode2rhs)?;
    //
    let num_vtx = shape(vtx2co, 0).or_value_err("vtx2co")?;
    let num_wtx = shape(wtx2co, 0).or_value_err("wtx2co")?;
    let num_dim = shape(vtx2co, 1).or_value_err("vtx2co")?;
    let num_vdim = shape(vtx2rhs, 1).or_value_err("vtx2rhs")?;
    let num_onode = shape(onode2idx_tree, 0).or_value_err("onode2idx_tree")?;
    let num_idx = shape(idx2jdx_offset, 0).or_value_err("idx2jdx_offset")? - 1;
    let device = vtx2co.ctx.device_type;
    //
    chk2::<f32>(vtx2co, num_vtx, num_dim, device).or_value_err("vtx2co")?;
    chk2::<f32>(vtx2rhs, num_vtx, num_vdim, device).or_value_err("vtx2rhs")?;
    chk2::<f32>(wtx2co, num_wtx, num_dim, device).or_value_err("wtx2co")?;
    chk2::<f32>(wtx2lhs, num_wtx, num_vdim, device).or_value_err("wtx2lhs")?;
    chk1::<f32>(transform_world2unit, 16, device).or_value_err("transform_world2unit")?;
    chk1::<u32>(idx2jdx_offset, num_idx + 1, device).or_value_err("idx2jdx_offset")?;
    chk1::<u32>(jdx2vtx, num_vtx, device).or_value_err("jdx2vtx")?;
    chk2::<u32>(onode2idx_tree, num_onode, 9, device).or_value_err("onode2idx_tree")?;
    chk2::<f32>(onode2center, num_onode, 3, device).or_value_err("onode2center")?;
    chk1::<u32>(onode2depth, num_onode, device).or_value_err("onode2depth")?;
    chk2::<f32>(onode2gcunit, num_onode, 3, device).or_value_err("onode2gcunit")?;
    chk2::<f32>(onode2rhs, num_onode, 3, device).or_value_err("onode2rhs")?;
    let radius = get_radius(radius, num_vtx, device)?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            use slice_of_array::SliceNestExt;
            del_msh_cpu::nbody::filter_acceleration(
                &model,
                slice!(vtx2co, f32)
                    .or_value_err("vtx2co")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2rhs, f32)
                    .or_value_err("vtx2rhs")?
                    .as_chunks::<3>()
                    .0,
                slice!(wtx2co, f32)
                    .or_value_err("wtx2co")?
                    .as_chunks::<3>()
                    .0,
                slice_mut!(wtx2lhs, f32)
                    .or_value_err("wtx2lhs")?
                    .as_chunks_mut::<3>()
                    .0,
                arrayref::array_ref![
                    slice!(transform_world2unit, f32).or_value_err("transform_world2unit")?,
                    0,
                    16
                ],
                del_msh_cpu::nbody::Octree {
                    onodes: slice!(onode2idx_tree, u32)
                        .or_value_err("onode2idx_tree")?
                        .as_chunks::<9>()
                        .0,
                    onode2center: slice!(onode2center, f32)
                        .or_value_err("onode2center")?
                        .as_chunks::<3>()
                        .0,
                    onode2depth: slice!(onode2depth, u32).or_value_err("onode2depth")?,
                },
                slice!(idx2jdx_offset, u32).or_value_err("idx2jdx_offset")?,
                slice!(jdx2vtx, u32).or_value_err("jdx2vtx")?,
                slice!(onode2gcunit, f32)
                    .or_value_err("onode2gcunit")?
                    .nest(),
                slice!(onode2rhs, f32)
                    .or_value_err("onode2rhs")?
                    .as_chunks::<3>()
                    .0,
                theta,
                radius.to_cpu()?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            let radius = radius.to_cuda()?;
            del_msh_cuda::nbody::filter_acceleration(
                stream(stream_ptr)?,
                &model,
                &cuvec(vtx2co)?,
                &cuvec(vtx2rhs)?,
                &cuvec(wtx2co)?,
                &cuvec_mut(wtx2lhs)?,
                &cuvec(transform_world2unit)?,
                del_msh_cuda::nbody::Octree {
                    onodes: &cuvec(onode2idx_tree)?,
                    onode2center: &cuvec(onode2center)?,
                    onode2depth: &cuvec(onode2depth)?,
                },
                &cuvec(idx2jdx_offset)?,
                &cuvec(jdx2vtx)?,
                &cuvec(onode2gcunit)?,
                &cuvec(onode2rhs)?,
                theta,
                radius.as_radius(),
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}

/// Tree-accelerated screened Poisson N-body filter.
/// `radius` is a number (shared by all the source points) or a per-source-point array.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn nbody_acceleration_spoisson(
    _py: Python<'_>,
    vtx2co: &Bound<'_, PyAny>,
    vtx2rhs: &Bound<'_, PyAny>,
    wtx2co: &Bound<'_, PyAny>,
    wtx2lhs: &Bound<'_, PyAny>,
    lambda: f32,
    radius: &Bound<'_, PyAny>,
    transform_world2unit: &Bound<'_, PyAny>,
    idx2jdx_offset: &Bound<'_, PyAny>,
    jdx2vtx: &Bound<'_, PyAny>,
    onode2idx_tree: &Bound<'_, PyAny>,
    onode2center: &Bound<'_, PyAny>,
    onode2depth: &Bound<'_, PyAny>,
    onode2gcunit: &Bound<'_, PyAny>,
    onode2rhs: &Bound<'_, PyAny>,
    theta: f32,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let model = NBodyModel::screened_poisson(lambda);
    filter_acceleration(
        model,
        vtx2co,
        vtx2rhs,
        wtx2co,
        wtx2lhs,
        radius,
        transform_world2unit,
        idx2jdx_offset,
        jdx2vtx,
        onode2idx_tree,
        onode2center,
        onode2depth,
        onode2gcunit,
        onode2rhs,
        theta,
        stream_ptr,
    )
}

/// Tree-accelerated elastic N-body filter.
/// `radius` is a number (shared by all the source points) or a per-source-point array.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn nbody_acceleration_elastic(
    _py: Python<'_>,
    vtx2co: &Bound<'_, PyAny>,
    vtx2rhs: &Bound<'_, PyAny>,
    wtx2co: &Bound<'_, PyAny>,
    wtx2lhs: &Bound<'_, PyAny>,
    nu: f32,
    radius: &Bound<'_, PyAny>,
    transform_world2unit: &Bound<'_, PyAny>,
    idx2jdx_offset: &Bound<'_, PyAny>,
    jdx2vtx: &Bound<'_, PyAny>,
    onode2idx_tree: &Bound<'_, PyAny>,
    onode2center: &Bound<'_, PyAny>,
    onode2depth: &Bound<'_, PyAny>,
    onode2gcunit: &Bound<'_, PyAny>,
    onode2rhs: &Bound<'_, PyAny>,
    theta: f32,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let model = NBodyModel::elastic(nu);
    filter_acceleration(
        model,
        vtx2co,
        vtx2rhs,
        wtx2co,
        wtx2lhs,
        radius,
        transform_world2unit,
        idx2jdx_offset,
        jdx2vtx,
        onode2idx_tree,
        onode2center,
        onode2depth,
        onode2gcunit,
        onode2rhs,
        theta,
        stream_ptr,
    )
}
