use del_dlpack::{
    check_2d_tensor as chk2, dlpack, get_managed_tensor_from_pyany as get_tensor,
    get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{prelude::PyModule, pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(
        trimesh3_bem_eval_kelvinlet_bruteforce,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        trimesh3_bem_eval_kelvinlet_barnes_hut,
        m
    )?)?;
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn trimesh3_bem_eval_kelvinlet_bruteforce(
    _py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    vtx2rhs: &Bound<'_, PyAny>,
    wtx2xyz: &Bound<'_, PyAny>,
    wtx2lhs: &Bound<'_, PyAny>,
    mu: f32,
    nu: f32,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let vtx2rhs = get_tensor(vtx2rhs)?;
    let wtx2xyz = get_tensor(wtx2xyz)?;
    let wtx2lhs = get_tensor(wtx2lhs)?;
    let device_type = tri2vtx.ctx.device_type;
    let num_tri = shape(tri2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    let num_wtx = shape(wtx2xyz, 0).unwrap();
    chk2::<u32>(tri2vtx, num_tri, 3, device_type).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device_type).unwrap();
    chk2::<f32>(vtx2rhs, num_vtx, 3, device_type).unwrap();
    chk2::<f32>(wtx2xyz, num_wtx, 3, device_type).unwrap();
    chk2::<f32>(wtx2lhs, num_wtx, 3, device_type).unwrap();
    match device_type {
        dlpack::device_type_codes::CPU => {
            let tri2vtx_u32 = slice!(tri2vtx, u32).unwrap().as_chunks::<3>().0;
            let tri2vtx_usize: Vec<[usize; 3]> = tri2vtx_u32
                .iter()
                .map(|&[a, b, c]| [a as usize, b as usize, c as usize])
                .collect();
            del_msh_cpu::trimesh3_bem::eval_kelvinlet_bruteforce(
                &tri2vtx_usize,
                slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
                slice!(vtx2rhs, f32).unwrap().as_chunks::<3>().0,
                slice!(wtx2xyz, f32).unwrap().as_chunks::<3>().0,
                slice_mut!(wtx2lhs, f32).unwrap().as_chunks_mut::<3>().0,
                mu,
                nu,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_cudarc_sys::{cu, cuda_check};
            use del_dlpack::del_cudarc_sys;
            cuda_check!(cu::cuInit(0)).unwrap();
            let stream = del_cudarc_sys::stream_from_u64(stream_ptr);
            let function = del_cudarc_sys::cache_func::get_function_cached(
                "del_msh::trimesh3_bem",
                del_msh_cuda_kernels::get("trimesh3_bem").unwrap(),
                "eval_kelvinlet_bruteforce",
            )
            .unwrap();
            let mut builder = del_cudarc_sys::Builder::new(stream);
            builder.arg_u32(num_tri as u32);
            builder.arg_data(&tri2vtx.data);
            builder.arg_data(&vtx2xyz.data);
            builder.arg_data(&vtx2rhs.data);
            builder.arg_u32(num_wtx as u32);
            builder.arg_data(&wtx2xyz.data);
            builder.arg_data(&wtx2lhs.data);
            builder.arg_f32(mu);
            builder.arg_f32(nu);
            builder
                .launch_kernel(
                    function,
                    del_cudarc_sys::LaunchConfig::from_num_thread_for_max_occupancy(
                        num_wtx as u32,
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
#[allow(clippy::too_many_arguments)]
pub fn trimesh3_bem_eval_kelvinlet_barnes_hut(
    _py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    vtx2rhs: &Bound<'_, PyAny>,
    wtx2xyz: &Bound<'_, PyAny>,
    wtx2lhs: &Bound<'_, PyAny>,
    mu: f32,
    nu: f32,
    node2tri_btree: &Bound<'_, PyAny>,
    theta: f32,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let vtx2rhs = get_tensor(vtx2rhs)?;
    let wtx2xyz = get_tensor(wtx2xyz)?;
    let wtx2lhs = get_tensor(wtx2lhs)?;
    let node2tri_btree = get_tensor(node2tri_btree)?;
    let device_type = tri2vtx.ctx.device_type;
    let num_tri = shape(tri2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    let num_wtx = shape(wtx2xyz, 0).unwrap();
    chk2::<u32>(tri2vtx, num_tri, 3, device_type).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device_type).unwrap();
    chk2::<f32>(vtx2rhs, num_vtx, 3, device_type).unwrap();
    chk2::<f32>(wtx2xyz, num_wtx, 3, device_type).unwrap();
    chk2::<f32>(wtx2lhs, num_wtx, 3, device_type).unwrap();
    chk2::<u32>(node2tri_btree, (num_tri * 2 - 1).max(0), 3, device_type).unwrap();
    match device_type {
        dlpack::device_type_codes::CPU => {
            let tri2vtx_u32 = slice!(tri2vtx, u32).unwrap().as_chunks::<3>().0;
            let tri2vtx_usize: Vec<[usize; 3]> = tri2vtx_u32
                .iter()
                .map(|&[a, b, c]| [a as usize, b as usize, c as usize])
                .collect();
            del_msh_cpu::trimesh3_bem::eval_kelvinlet_barnes_hut(
                &tri2vtx_usize,
                slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
                slice!(vtx2rhs, f32).unwrap().as_chunks::<3>().0,
                slice!(wtx2xyz, f32).unwrap().as_chunks::<3>().0,
                slice_mut!(wtx2lhs, f32).unwrap().as_chunks_mut::<3>().0,
                mu,
                nu,
                slice!(node2tri_btree, u32).unwrap().as_chunks::<3>().0,
                theta,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_cudarc_sys::{cu, cuda_check, CuVec};
            use del_dlpack::del_cudarc_sys;
            cuda_check!(cu::cuInit(0)).unwrap();
            let stream = del_cudarc_sys::stream_from_u64(stream_ptr);
            let num_node = (num_tri * 2 - 1) as usize;
            // 17 floats per node (see `NUM_MOMENT` in trimesh3_bem.cu)
            let node2moment = CuVec::<f32>::alloc_zeros(num_node * 17, stream).unwrap();
            let node2flag = CuVec::<u32>::alloc_zeros(num_node, stream).unwrap();
            {
                let function = del_cudarc_sys::cache_func::get_function_cached(
                    "del_msh::trimesh3_bem",
                    del_msh_cuda_kernels::get("trimesh3_bem").unwrap(),
                    "kelvinlet_moments",
                )
                .unwrap();
                let mut builder = del_cudarc_sys::Builder::new(stream);
                builder.arg_u32(num_node as u32);
                builder.arg_data(&node2tri_btree.data);
                builder.arg_data(&tri2vtx.data);
                builder.arg_data(&vtx2xyz.data);
                builder.arg_data(&vtx2rhs.data);
                builder.arg_dptr(node2moment.dptr);
                builder.arg_dptr(node2flag.dptr);
                builder
                    .launch_kernel(
                        function,
                        del_cudarc_sys::LaunchConfig::from_num_thread_for_max_occupancy(
                            num_node as u32,
                            function,
                            0,
                            0,
                        )
                        .unwrap(),
                    )
                    .unwrap();
            }
            {
                let function = del_cudarc_sys::cache_func::get_function_cached(
                    "del_msh::trimesh3_bem",
                    del_msh_cuda_kernels::get("trimesh3_bem").unwrap(),
                    "eval_kelvinlet_barnes_hut",
                )
                .unwrap();
                let mut builder = del_cudarc_sys::Builder::new(stream);
                builder.arg_data(&tri2vtx.data);
                builder.arg_data(&vtx2xyz.data);
                builder.arg_data(&vtx2rhs.data);
                builder.arg_u32(num_wtx as u32);
                builder.arg_data(&wtx2xyz.data);
                builder.arg_data(&wtx2lhs.data);
                builder.arg_f32(mu);
                builder.arg_f32(nu);
                builder.arg_data(&node2tri_btree.data);
                builder.arg_dptr(node2moment.dptr);
                builder.arg_f32(theta);
                builder
                    .launch_kernel(
                        function,
                        del_cudarc_sys::LaunchConfig::from_num_thread_for_max_occupancy(
                            num_wtx as u32,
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
            ));
        }
    }
    Ok(())
}
