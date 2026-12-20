type PyArray = pyo3::Py<PyAny>;
use del_dlpack::{
    check_2d_tensor as chk2, dlpack, get_managed_tensor_from_pyany as get_tensor,
    get_shape_tensor as shape, make_capsule_from_vec as capsule, slice, slice_mut,
};
use pyo3::{prelude::PyModule, pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(trimesh3_tri2normal, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh3_bwd_tri2normal, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh3_cotangent_laplacian, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        trimesh3_extend_avoid_intersection,
        m
    )?)?;
    Ok(())
}

#[pyfunction]
pub fn trimesh3_tri2normal(
    _py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    tri2nrm: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let tri2nrm = get_tensor(tri2nrm)?;
    let device_type = tri2vtx.ctx.device_type;
    let num_tri = shape(tri2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    //
    chk2::<u32>(tri2vtx, num_tri, 3, device_type).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device_type).unwrap();
    chk2::<f32>(tri2nrm, num_tri, 3, device_type).unwrap();
    //
    match device_type {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::trimesh3::tri2normal::<f32, u32>(
                slice!(tri2vtx, u32).unwrap().as_chunks::<3>().0,
                slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
                slice_mut!(tri2nrm, f32).unwrap().as_chunks_mut::<3>().0,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_cudarc_sys::{cu, cuda_check};
            use del_dlpack::del_cudarc_sys;
            cuda_check!(cu::cuInit(0)).unwrap();
            let stream = del_cudarc_sys::stream_from_u64(stream_ptr);
            let function = del_cudarc_sys::cache_func::get_function_cached(
                "del_msh::trimesh3",
                del_msh_cuda_kernels::get("trimesh3").unwrap(),
                "tri2normal",
            )
            .unwrap();
            let mut builder = del_cudarc_sys::Builder::new(stream);
            builder.arg_u32(num_tri as u32);
            builder.arg_data(&tri2vtx.data);
            builder.arg_data(&vtx2xyz.data);
            builder.arg_data(&tri2nrm.data);
            builder
                .launch_kernel(
                    function,
                    del_cudarc_sys::LaunchConfig::from_num_thread_for_max_occupancy(
                        num_tri as u32,
                        function,
                        0,
                        0,
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        _ => {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "GPU not supported (compile with --features cuda)",
            ));
        }
    }
    Ok(())
}

#[pyfunction]
pub fn trimesh3_bwd_tri2normal(
    _py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    dw_tri2nrm: &Bound<'_, PyAny>,
    dw_vtx2xyz: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let dw_tri2nrm = get_tensor(dw_tri2nrm)?;
    let dw_vtx2xyz = get_tensor(dw_vtx2xyz)?;
    //
    let device_type = tri2vtx.ctx.device_type;
    let num_tri = shape(tri2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    //
    chk2::<u32>(tri2vtx, num_tri, 3, device_type).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device_type).unwrap();
    chk2::<f32>(dw_tri2nrm, num_tri, 3, device_type).unwrap();
    chk2::<f32>(dw_vtx2xyz, num_vtx, 3, device_type).unwrap();
    //
    match device_type {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::trimesh3::bwd_tri2normal::<u32>(
                slice!(tri2vtx, u32).unwrap().as_chunks::<3>().0,
                slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
                slice_mut!(dw_tri2nrm, f32).unwrap().as_chunks_mut::<3>().0,
                slice_mut!(dw_vtx2xyz, f32).unwrap().as_chunks_mut::<3>().0,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_cudarc_sys::{cu, cuda_check};
            use del_dlpack::del_cudarc_sys;
            cuda_check!(cu::cuInit(0)).unwrap();
            let stream = del_cudarc_sys::stream_from_u64(stream_ptr);
            {
                let dptr: cu::CUdeviceptr = dw_vtx2xyz.data as cu::CUdeviceptr;
                cuda_check!(cu::cuMemsetD32Async(
                    dptr,
                    0,
                    (num_vtx * 3) as usize,
                    stream
                ))
                .unwrap();
                cuda_check!(cu::cuStreamSynchronize(stream)).unwrap();
            }
            {
                let function = del_cudarc_sys::cache_func::get_function_cached(
                    "del_msh::trimesh3",
                    del_msh_cuda_kernels::get("trimesh3").unwrap(),
                    "bwd_tri2normal",
                )
                .unwrap();
                let mut builder = del_cudarc_sys::Builder::new(stream);
                builder.arg_u32(num_tri as u32);
                builder.arg_data(&tri2vtx.data);
                builder.arg_data(&vtx2xyz.data);
                builder.arg_data(&dw_tri2nrm.data);
                builder.arg_data(&dw_vtx2xyz.data);
                builder
                    .launch_kernel(
                        function,
                        del_cudarc_sys::LaunchConfig::from_num_thread_for_max_occupancy(
                            num_tri as u32,
                            function,
                            0,
                            0,
                        )
                        .unwrap(),
                    )
                    .unwrap();
            }
        }
        _ => {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "GPU not supported (compile with --features cuda)",
            ))
        }
    }
    Ok(())
}

/// Returns the cotangent Laplacian in CRS form: (row2idx, idx2col, idx2val, row2val)
/// where `row2val` holds the diagonal and `idx2val` the off-diagonal entries.
#[pyfunction]
pub fn trimesh3_cotangent_laplacian(
    py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
) -> PyResult<(PyArray, PyArray, PyArray, PyArray)> {
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let num_tri = shape(tri2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    let device = dlpack::device_type_codes::CPU;
    chk2::<u32>(tri2vtx, num_tri, 3, device).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).unwrap();
    //
    let mat = del_msh_cpu::trimesh3::cotangent_laplacian::<u32, f32>(
        slice!(tri2vtx, u32).unwrap().as_chunks::<3>().0,
        slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
    );
    let num_row = mat.row2idx.len() as i64;
    let num_idx = mat.idx2col.len() as i64;
    Ok((
        capsule(py, vec![num_row], mat.row2idx),
        capsule(py, vec![num_idx], mat.idx2col),
        capsule(py, vec![num_idx], mat.idx2val),
        capsule(py, vec![num_vtx as i64], mat.row2val),
    ))
}

/// Move every vertex away from the mesh while avoiding the mesh itself: first by `step`
/// along the vertex normal, then `num_iter - 1` more steps away from the triangles.
/// `vtx2xyz` is (num_vtx, 3) float32 or float64; the result has the same shape and dtype.
/// The computation is done in float64.
#[pyfunction]
pub fn trimesh3_extend_avoid_intersection(
    py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    step: f64,
    num_iter: usize,
) -> PyResult<PyArray> {
    use crate::vtx2xy::Float64;
    use pyo3::exceptions::PyValueError;
    if num_iter == 0 {
        return Err(PyValueError::new_err("num_iter must be at least 1"));
    }
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let cpu = dlpack::device_type_codes::CPU;
    let num_tri = shape(tri2vtx, 0).map_err(PyValueError::new_err)?;
    let num_vtx = shape(vtx2xyz, 0).map_err(PyValueError::new_err)?;
    chk2::<u32>(tri2vtx, num_tri, 3, cpu).map_err(PyValueError::new_err)?;
    let is_f64 = del_dlpack::is_equal::<Float64>(&vtx2xyz.dtype);
    let vtx2xyz: Vec<[f64; 3]> = if is_f64 {
        chk2::<Float64>(vtx2xyz, num_vtx, 3, cpu).map_err(PyValueError::new_err)?;
        let v = slice!(vtx2xyz, f64).ok_or_else(|| PyValueError::new_err("invalid vtx2xyz"))?;
        v.as_chunks::<3>().0.to_vec()
    } else {
        chk2::<f32>(vtx2xyz, num_vtx, 3, cpu).map_err(PyValueError::new_err)?;
        let v = slice!(vtx2xyz, f32).ok_or_else(|| PyValueError::new_err("invalid vtx2xyz"))?;
        v.as_chunks::<3>()
            .0
            .iter()
            .map(|p| p.map(f64::from))
            .collect()
    };
    let tri2vtx: Vec<[usize; 3]> = slice!(tri2vtx, u32)
        .ok_or_else(|| PyValueError::new_err("invalid tri2vtx"))?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| i as usize))
        .collect();
    if tri2vtx.as_flattened().iter().any(|&i| i >= vtx2xyz.len()) {
        return Err(PyValueError::new_err(
            "tri2vtx has a vertex index >= the number of vertices",
        ));
    }
    let vtx2xyz1 = del_msh_cpu::trimesh3::vtx2xyz_extended_avoid_intersection(
        &tri2vtx, &vtx2xyz, step, num_iter,
    )
    .into_flattened();
    Ok(if is_f64 {
        capsule(
            py,
            vec![num_vtx, 3],
            vtx2xyz1.into_iter().map(Float64).collect(),
        )
    } else {
        capsule(
            py,
            vec![num_vtx, 3],
            vtx2xyz1.into_iter().map(|x| x as f32).collect(),
        )
    })
}
