#[cfg(feature = "cuda")]
use del_cudarc_sys::{cu::CUdeviceptr, CuVec};
#[cfg(feature = "cuda")]
use del_dlpack::del_cudarc_sys;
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
    fn to_cpu(self) -> Radius<'a> {
        match self {
            PyRadius::Fixed(rad) => Radius::Fixed(rad),
            PyRadius::PerVertex(vtx2rad) => Radius::PerVertex(slice!(vtx2rad, f32).unwrap()),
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
    chk1::<f32>(vtx2rad, num_vtx, device).unwrap();
    Ok(PyRadius::PerVertex(vtx2rad))
}

/// CUDA kernel (in `nbody.cu`) and its model parameter for the given combination
#[cfg(feature = "cuda")]
fn cuda_kernel(model: &NBodyModel, radius: PyRadius, is_acceleration: bool) -> (&'static str, f32) {
    let is_fixed = matches!(radius, PyRadius::Fixed(_));
    match (model, is_acceleration, is_fixed) {
        (NBodyModel::ScreenedPoison { lambda, .. }, false, true) => {
            ("filter_bruteforce_fixed_rad_spoisson", *lambda)
        }
        (NBodyModel::ScreenedPoison { lambda, .. }, false, false) => {
            ("filter_bruteforce_adaptive_rad_spoisson", *lambda)
        }
        (NBodyModel::ScreenedPoison { lambda, .. }, true, true) => {
            ("filter_acceleration_fixed_rad_spoisson", *lambda)
        }
        (NBodyModel::ScreenedPoison { lambda, .. }, true, false) => {
            ("filter_acceleration_adaptive_rad_spoisson", *lambda)
        }
        (NBodyModel::Elastic { nu, .. }, false, true) => {
            ("filter_bruteforce_fixed_rad_elastic", *nu)
        }
        (NBodyModel::Elastic { nu, .. }, false, false) => {
            ("filter_bruteforce_adaptive_rad_elastic", *nu)
        }
        (NBodyModel::Elastic { nu, .. }, true, true) => {
            ("filter_acceleration_fixed_rad_elastic", *nu)
        }
        (NBodyModel::Elastic { nu, .. }, true, false) => {
            ("filter_acceleration_adaptive_rad_elastic", *nu)
        }
    }
}

/// the radius is passed to the kernel as `float` (fixed) or `const float*` (per vertex)
#[cfg(feature = "cuda")]
fn arg_radius(builder: &mut del_cudarc_sys::Builder, radius: &PyRadius) {
    match radius {
        PyRadius::Fixed(rad) => builder.arg_f32(*rad),
        PyRadius::PerVertex(vtx2rad) => builder.arg_data(&vtx2rad.data),
    }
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
    let num_vtx = shape(vtx2co, 0).unwrap();
    let num_wtx = shape(wtx2co, 0).unwrap();
    let num_dim = shape(vtx2co, 1).unwrap();
    let num_vdim = shape(vtx2rhs, 1).unwrap();
    let device = vtx2co.ctx.device_type;
    //
    chk2::<f32>(vtx2co, num_vtx, num_dim, device).unwrap();
    chk2::<f32>(vtx2rhs, num_vtx, num_vdim, device).unwrap();
    chk2::<f32>(wtx2co, num_wtx, num_dim, device).unwrap();
    chk2::<f32>(wtx2lhs, num_wtx, num_vdim, device).unwrap();
    let radius = get_radius(radius, num_vtx, device)?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::nbody::filter_bruteforce(
                &model,
                slice!(wtx2co, f32).unwrap().as_chunks::<3>().0,
                slice_mut!(wtx2lhs, f32).unwrap().as_chunks_mut::<3>().0,
                slice!(vtx2co, f32).unwrap().as_chunks::<3>().0,
                slice!(vtx2rhs, f32).unwrap().as_chunks::<3>().0,
                radius.to_cpu(),
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_cudarc_sys::{cu, cuda_check};
            cuda_check!(cu::cuInit(0)).unwrap();
            let stream = del_cudarc_sys::stream_from_u64(stream_ptr);
            let (kernel_name, model_param) = cuda_kernel(&model, radius, false);
            let func = del_cudarc_sys::cache_func::get_function_cached(
                "del_msh::nbody",
                del_msh_cuda_kernels::get("nbody").unwrap(),
                kernel_name,
            )
            .unwrap();
            let mut builder = del_cudarc_sys::Builder::new(stream);
            builder.arg_u32(num_wtx as u32);
            builder.arg_data(&wtx2co.data);
            builder.arg_data(&wtx2lhs.data);
            builder.arg_u32(num_vtx as u32);
            builder.arg_data(&vtx2co.data);
            builder.arg_data(&vtx2rhs.data);
            builder.arg_f32(model_param);
            arg_radius(&mut builder, &radius);
            builder
                .launch_kernel(
                    func,
                    del_cudarc_sys::LaunchConfig::from_num_thread_for_max_occupancy(
                        num_wtx as u32,
                        func,
                        0,
                        0,
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        _ => {
            todo!()
        }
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
    let num_vtx = shape(vtx2co, 0).unwrap();
    let num_wtx = shape(wtx2co, 0).unwrap();
    let num_dim = shape(vtx2co, 1).unwrap();
    let num_vdim = shape(vtx2rhs, 1).unwrap();
    let num_onode = shape(onode2idx_tree, 0).unwrap();
    let num_idx = shape(idx2jdx_offset, 0).unwrap() - 1;
    let device = vtx2co.ctx.device_type;
    //
    chk2::<f32>(vtx2co, num_vtx, num_dim, device).unwrap();
    chk2::<f32>(vtx2rhs, num_vtx, num_vdim, device).unwrap();
    chk2::<f32>(wtx2co, num_wtx, num_dim, device).unwrap();
    chk2::<f32>(wtx2lhs, num_wtx, num_vdim, device).unwrap();
    chk1::<f32>(transform_world2unit, 16, device).unwrap();
    chk1::<u32>(idx2jdx_offset, num_idx + 1, device).unwrap();
    chk1::<u32>(jdx2vtx, num_vtx, device).unwrap();
    chk2::<u32>(onode2idx_tree, num_onode, 9, device).unwrap();
    chk2::<f32>(onode2center, num_onode, 3, device).unwrap();
    chk1::<u32>(onode2depth, num_onode, device).unwrap();
    chk2::<f32>(onode2gcunit, num_onode, 3, device).unwrap();
    chk2::<f32>(onode2rhs, num_onode, 3, device).unwrap();
    let radius = get_radius(radius, num_vtx, device)?;
    //
    match device {
        dlpack::device_type_codes::CPU => {
            use slice_of_array::SliceNestExt;
            del_msh_cpu::nbody::filter_acceleration(
                &model,
                slice!(vtx2co, f32).unwrap().as_chunks::<3>().0,
                slice!(vtx2rhs, f32).unwrap().as_chunks::<3>().0,
                slice!(wtx2co, f32).unwrap().as_chunks::<3>().0,
                slice_mut!(wtx2lhs, f32).unwrap().as_chunks_mut::<3>().0,
                arrayref::array_ref![slice!(transform_world2unit, f32).unwrap(), 0, 16],
                del_msh_cpu::nbody::Octree {
                    onodes: slice!(onode2idx_tree, u32).unwrap().as_chunks::<9>().0,
                    onode2center: slice!(onode2center, f32).unwrap().as_chunks::<3>().0,
                    onode2depth: slice!(onode2depth, u32).unwrap(),
                },
                slice!(idx2jdx_offset, u32).unwrap(),
                slice!(jdx2vtx, u32).unwrap(),
                slice!(onode2gcunit, f32).unwrap().nest(),
                slice!(onode2rhs, f32).unwrap().as_chunks::<3>().0,
                theta,
                radius.to_cpu(),
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_cudarc_sys::{cu, cuda_check};
            cuda_check!(cu::cuInit(0)).unwrap();
            let stream = del_cudarc_sys::stream_from_u64(stream_ptr);
            let transform_unit2world = {
                let a = CuVec::<f32>::new(transform_world2unit.data as CUdeviceptr, 16, false);
                let a = a.copy_to_host().unwrap();
                let a = arrayref::array_ref![&a, 0, 16];
                let b = del_geo_core::mat4_col_major::try_inverse_with_pivot(a).unwrap();
                CuVec::from_slice(b.as_slice()).unwrap()
            };
            let (kernel_name, model_param) = cuda_kernel(&model, radius, true);
            let func = del_cudarc_sys::cache_func::get_function_cached(
                "del_msh::nbody",
                del_msh_cuda_kernels::get("nbody").unwrap(),
                kernel_name,
            )
            .unwrap();
            let mut builder = del_cudarc_sys::Builder::new(stream);
            builder.arg_u32(num_wtx as u32);
            builder.arg_data(&wtx2co.data);
            builder.arg_data(&wtx2lhs.data);
            builder.arg_u32(num_vtx as u32);
            builder.arg_data(&vtx2co.data);
            builder.arg_data(&vtx2rhs.data);
            builder.arg_f32(model_param);
            arg_radius(&mut builder, &radius);
            builder.arg_data(&transform_world2unit.data);
            builder.arg_dptr(transform_unit2world.dptr);
            builder.arg_u32(num_onode as u32);
            builder.arg_data(&onode2idx_tree.data);
            builder.arg_data(&onode2center.data);
            builder.arg_data(&onode2depth.data);
            builder.arg_data(&idx2jdx_offset.data);
            builder.arg_data(&jdx2vtx.data);
            builder.arg_data(&onode2gcunit.data);
            builder.arg_data(&onode2rhs.data);
            builder.arg_f32(theta);
            builder
                .launch_kernel(
                    func,
                    del_cudarc_sys::LaunchConfig::from_num_thread_for_max_occupancy(
                        num_wtx as u32,
                        func,
                        0,
                        0,
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        _ => {
            todo!()
        }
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
