use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(
        polygon_mesh3_find_nearest_bruteforce,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        polygon_mesh3_find_nearest_with_bvh,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        polygon_mesh3_interpolate_values_at_points,
        m
    )?)?;
    Ok(())
}

/// For each query point, find the nearest polygon (triangle or quad) and its local parameter.
/// `wtx2elem` is set to `u32::MAX` if the mesh has no polygon.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn polygon_mesh3_find_nearest_bruteforce(
    _py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    wtx2xyz: &Bound<'_, PyAny>,
    wtx2elem: &Bound<'_, PyAny>,
    wtx2uv: &Bound<'_, PyAny>,
    stream_ptr: u64,
) -> PyResult<()> {
    find_nearest(
        elem2idx_offset,
        idx2vtx,
        vtx2xyz,
        None,
        wtx2xyz,
        wtx2elem,
        wtx2uv,
        stream_ptr,
    )
}

/// Find the nearest face using a precomputed polygon BVH.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn polygon_mesh3_find_nearest_with_bvh(
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    node2elem_btree: &Bound<'_, PyAny>,
    node2aabb: &Bound<'_, PyAny>,
    wtx2xyz: &Bound<'_, PyAny>,
    wtx2elem: &Bound<'_, PyAny>,
    wtx2uv: &Bound<'_, PyAny>,
    stream_ptr: u64,
) -> PyResult<()> {
    find_nearest(
        elem2idx_offset,
        idx2vtx,
        vtx2xyz,
        Some((node2elem_btree, node2aabb)),
        wtx2xyz,
        wtx2elem,
        wtx2uv,
        stream_ptr,
    )
}

#[allow(clippy::too_many_arguments)]
fn find_nearest(
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    bvh: Option<(&Bound<'_, PyAny>, &Bound<'_, PyAny>)>,
    wtx2xyz: &Bound<'_, PyAny>,
    wtx2elem: &Bound<'_, PyAny>,
    wtx2uv: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let wtx2xyz = get_tensor(wtx2xyz)?;
    let wtx2elem = get_tensor(wtx2elem)?;
    let wtx2uv = get_tensor(wtx2uv)?;
    //
    let device = elem2idx_offset.ctx.device_type;
    let num_elem = shape(elem2idx_offset, 0).unwrap() - 1;
    let num_idx = shape(idx2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    let num_wtx = shape(wtx2xyz, 0).unwrap();
    //
    chk1::<u32>(elem2idx_offset, num_elem + 1, device).unwrap();
    chk1::<u32>(idx2vtx, num_idx, device).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).unwrap();
    chk2::<f32>(wtx2xyz, num_wtx, 3, device).unwrap();
    chk1::<u32>(wtx2elem, num_wtx, device).unwrap();
    chk2::<f32>(wtx2uv, num_wtx, 2, device).unwrap();
    //
    let bvh = if let Some((nodes, boxes)) = bvh {
        let nodes = get_tensor(nodes)?;
        let boxes = get_tensor(boxes)?;
        let num_node = if num_elem == 0 { 0 } else { 2 * num_elem - 1 };
        chk2::<u32>(nodes, num_node, 3, device).map_err(pyo3::exceptions::PyValueError::new_err)?;
        chk2::<f32>(boxes, num_node, 6, device).map_err(pyo3::exceptions::PyValueError::new_err)?;
        Some((nodes, boxes))
    } else {
        None
    };
    if num_wtx == 0 {
        return Ok(());
    }
    match device {
        dlpack::device_type_codes::CPU => {
            let to_usize = |v: &[u32]| v.iter().map(|&i| i as usize).collect::<Vec<usize>>();
            let offsets = to_usize(slice!(elem2idx_offset, u32).unwrap());
            let indices = to_usize(slice!(idx2vtx, u32).unwrap());
            let vertices = slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0;
            let queries = slice!(wtx2xyz, f32).unwrap().as_chunks::<3>().0;
            let (elem, uv) = if let Some((nodes, boxes)) = bvh {
                del_msh_cpu::polygon_mesh3::find_nearest_with_bvh(
                    &offsets,
                    &indices,
                    vertices,
                    queries,
                    slice!(nodes, u32).unwrap().as_chunks::<3>().0,
                    slice!(boxes, f32).unwrap().as_chunks::<6>().0,
                )
            } else {
                del_msh_cpu::polygon_mesh3::find_nearest_bruteforce(
                    &offsets, &indices, vertices, queries,
                )
            };
            slice_mut!(wtx2elem, u32)
                .unwrap()
                .iter_mut()
                .zip(elem)
                .for_each(|(a, b)| *a = if b == usize::MAX { u32::MAX } else { b as u32 });
            slice_mut!(wtx2uv, f32)
                .unwrap()
                .as_chunks_mut::<2>()
                .0
                .copy_from_slice(&uv);
            Ok(())
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_dlpack::del_cudarc_sys::{self, cu, cuda_check};
            use pyo3::exceptions::{PyRuntimeError, PyValueError};
            // The BVH kernel uses one thread per query, the brute-force kernel one warp.
            let (kernel, queries_per_block) = if bvh.is_some() {
                ("find_nearest_with_bvh", 128)
            } else {
                ("find_nearest_bruteforce", 4)
            };
            cuda_check!(cu::cuInit(0)).map_err(PyRuntimeError::new_err)?;
            let stream = del_cudarc_sys::stream_from_u64(stream_ptr);
            let func = del_cudarc_sys::cache_func::get_function_cached(
                "del_msh::polygon_mesh3",
                del_msh_cuda_kernels::get("polygon_mesh3").unwrap(),
                kernel,
            )
            .map_err(PyRuntimeError::new_err)?;
            let mut builder = del_cudarc_sys::Builder::new(stream);
            for size in [num_wtx, num_elem, num_idx, num_vtx] {
                builder.arg_u32(
                    u32::try_from(size)
                        .map_err(|_| PyValueError::new_err("invalid mesh or query size"))?,
                );
            }
            builder.arg_data(&elem2idx_offset.data);
            builder.arg_data(&idx2vtx.data);
            builder.arg_data(&vtx2xyz.data);
            builder.arg_data(&wtx2xyz.data);
            builder.arg_data(&wtx2elem.data);
            builder.arg_data(&wtx2uv.data);
            if let Some((nodes, boxes)) = bvh {
                builder.arg_data(&nodes.data);
                builder.arg_data(&boxes.data);
            }
            let cfg = del_cudarc_sys::LaunchConfig {
                grid_dim: ((num_wtx as u32).div_ceil(queries_per_block), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            builder
                .launch_kernel(func, cfg)
                .map_err(PyRuntimeError::new_err)
        }
        _ => Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "GPU not supported (compile with --features cuda)",
        )),
    }
}

/// Interpolate a vertex field at the local coordinates of triangle and quad faces.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn polygon_mesh3_interpolate_values_at_points(
    _py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    vtx2value: &Bound<'_, PyAny>,
    wtx2elem: &Bound<'_, PyAny>,
    wtx2uv: &Bound<'_, PyAny>,
    wtx2value: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    use pyo3::exceptions::PyValueError;
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2value = get_tensor(vtx2value)?;
    let wtx2elem = get_tensor(wtx2elem)?;
    let wtx2uv = get_tensor(wtx2uv)?;
    let wtx2value = get_tensor(wtx2value)?;

    let device = elem2idx_offset.ctx.device_type;
    let num_wtx = shape(wtx2elem, 0).map_err(PyValueError::new_err)?;
    let dim = shape(vtx2value, 1).map_err(PyValueError::new_err)?;
    chk1::<u32>(elem2idx_offset, -1, device).map_err(PyValueError::new_err)?;
    chk1::<u32>(idx2vtx, -1, device).map_err(PyValueError::new_err)?;
    chk2::<f32>(vtx2value, -1, dim, device).map_err(PyValueError::new_err)?;
    chk1::<u32>(wtx2elem, num_wtx, device).map_err(PyValueError::new_err)?;
    chk2::<f32>(wtx2uv, num_wtx, 2, device).map_err(PyValueError::new_err)?;
    chk2::<f32>(wtx2value, num_wtx, dim, device).map_err(PyValueError::new_err)?;
    if num_wtx == 0 || dim == 0 {
        return Ok(());
    }

    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::polygon_mesh3::interpolate_values_at_points(
                slice!(elem2idx_offset, u32).unwrap(),
                slice!(idx2vtx, u32).unwrap(),
                slice!(vtx2value, f32).unwrap(),
                slice!(wtx2elem, u32).unwrap(),
                slice!(wtx2uv, f32).unwrap().as_chunks::<2>().0,
                dim as usize,
                slice_mut!(wtx2value, f32).unwrap(),
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use del_dlpack::del_cudarc_sys::{self, cu, cuda_check};
            cuda_check!(cu::cuInit(0)).unwrap();
            let stream = del_cudarc_sys::stream_from_u64(stream_ptr);
            let func = del_cudarc_sys::cache_func::get_function_cached(
                "del_msh::polygon_mesh3",
                del_msh_cuda_kernels::get("polygon_mesh3").unwrap(),
                "interpolate_values_at_points",
            )
            .unwrap();
            let mut builder = del_cudarc_sys::Builder::new(stream);
            let num_elem = (shape(elem2idx_offset, 0).unwrap() - 1).max(0);
            let sizes = [
                num_wtx,
                num_elem,
                shape(idx2vtx, 0).unwrap(),
                shape(vtx2value, 0).unwrap(),
                dim,
            ];
            // arg_u32 stores pointers into vec_u32. Keep them stable until launch.
            builder.vec_u32.reserve(sizes.len());
            for size in sizes {
                builder.arg_u32(
                    u32::try_from(size)
                        .map_err(|_| PyValueError::new_err("tensor size exceeds uint32"))?,
                );
            }
            builder.arg_data(&elem2idx_offset.data);
            builder.arg_data(&idx2vtx.data);
            builder.arg_data(&vtx2value.data);
            builder.arg_data(&wtx2elem.data);
            builder.arg_data(&wtx2uv.data);
            builder.arg_data(&wtx2value.data);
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
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "GPU not supported (compile with --features cuda)",
            ))
        }
    }
    Ok(())
}
