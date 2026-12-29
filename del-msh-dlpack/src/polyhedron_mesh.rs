use del_dlpack::{
    check_1d_tensor as chk1, check_2d_tensor as chk2, dlpack,
    get_managed_tensor_from_pyany as get_tensor, get_shape_tensor as shape, slice, slice_mut,
};
use pyo3::{pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(polyhedron_mesh_elem2volume, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(polyhedron_mesh_elem2center, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        polyhedron_mesh_bvhnode2aabb_from_bvhnodes,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        polyhedron_mesh_search_elem_contain_points,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(polyhedron_mesh_subdivide, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(polyhedron_mesh_extract_boundary, m)?)?;
    // Local vertex IDs indexed by cell size, face and corner. A -1 pads triangles
    // and unused faces so Torch can gather all cell types in one CUDA operation.
    let mut face_nodes = [[[-1i32; 4]; 6]; 9];
    for (n, num_faces) in [(4, 4), (5, 5), (6, 5), (8, 6)] {
        for (i, row) in face_nodes[n].iter_mut().take(num_faces).enumerate() {
            let nodes = del_msh_cpu::polyhedron_mesh::node_in_face(n, i);
            for (dst, &node) in row.iter_mut().zip(nodes) {
                *dst = node as i32;
            }
        }
    }
    m.add("_polyhedron_face_nodes", face_nodes)?;
    m.add_function(pyo3::wrap_pyfunction!(
        polyhedron_mesh_interpolate_values_at_points,
        m
    )?)?;
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn polyhedron_mesh_elem2volume(
    _py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    elem2volume: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let elem2volume = get_tensor(elem2volume)?;
    //
    let device = elem2idx_offset.ctx.device_type;
    let num_elem = shape(elem2idx_offset, 0).unwrap() - 1;
    let num_idx = shape(idx2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    //
    chk1::<u32>(elem2idx_offset, num_elem + 1, device).unwrap();
    chk1::<u32>(idx2vtx, num_idx, device).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).unwrap();
    chk1::<f32>(elem2volume, num_elem, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::polyhedron_mesh::elem2volume(
                slice!(elem2idx_offset, u32).unwrap(),
                slice!(idx2vtx, u32).unwrap(),
                slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
                1,
                slice_mut!(elem2volume, f32).unwrap(),
            );
        }
        _ => {
            todo!()
        }
    }
    Ok(())
}

#[pyfunction]
fn polyhedron_mesh_elem2center(
    _py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    elem2center: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let elem2center = get_tensor(elem2center)?;
    //
    let device = elem2idx_offset.ctx.device_type;
    let num_elem = shape(elem2idx_offset, 0).unwrap() - 1;
    let num_idx = shape(idx2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    let num_dim = shape(vtx2xyz, 1).unwrap();
    //
    chk1::<u32>(elem2idx_offset, num_elem + 1, device).unwrap();
    chk1::<u32>(idx2vtx, num_idx, device).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, num_dim, device).unwrap();
    chk2::<f32>(elem2center, num_elem, num_dim, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let flat = slice_mut!(elem2center, f32).unwrap();
            match num_dim {
                2 => flat.copy_from_slice(
                    del_msh_cpu::elem2center::from_polygon_mesh_as_points::<_, _, 2>(
                        slice!(elem2idx_offset, u32).unwrap(),
                        slice!(idx2vtx, u32).unwrap(),
                        slice!(vtx2xyz, f32).unwrap().as_chunks::<2>().0,
                    )
                    .as_flattened(),
                ),
                3 => flat.copy_from_slice(
                    del_msh_cpu::elem2center::from_polygon_mesh_as_points::<_, _, 3>(
                        slice!(elem2idx_offset, u32).unwrap(),
                        slice!(idx2vtx, u32).unwrap(),
                        slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
                    )
                    .as_flattened(),
                ),
                _ => panic!("unsupported num_dim: {num_dim}"),
            }
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::elem2center::from_polygon_mesh_as_points(
                stream(stream_ptr),
                &cuvec(elem2idx_offset),
                &cuvec(idx2vtx),
                num_dim as usize,
                &cuvec(vtx2xyz),
                &cuvec_mut(elem2center),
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
fn polyhedron_mesh_bvhnode2aabb_from_bvhnodes(
    _py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    node2elem_btree: &Bound<'_, PyAny>,
    node2aabb: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let node2elem_btree = get_tensor(node2elem_btree)?;
    let node2aabb = get_tensor(node2aabb)?;
    //
    let device = elem2idx_offset.ctx.device_type;
    let num_elem = shape(elem2idx_offset, 0).unwrap() - 1;
    let num_idx = shape(idx2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    let num_node = shape(node2elem_btree, 0).unwrap();
    //
    chk1::<u32>(elem2idx_offset, num_elem + 1, device).unwrap();
    chk1::<u32>(idx2vtx, num_idx, device).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).unwrap();
    chk2::<u32>(node2elem_btree, num_node, 3, device).unwrap();
    chk2::<f32>(node2aabb, num_node, 6, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::bvhnode2aabb3::update_for_polygon_polyhedron_mesh_with_bvh::<u32, f32>(
                slice_mut!(node2aabb, f32).unwrap().as_chunks_mut::<6>().0,
                0,
                slice!(node2elem_btree, u32).unwrap().as_chunks::<3>().0,
                slice!(elem2idx_offset, u32).unwrap(),
                slice!(idx2vtx, u32).unwrap(),
                slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::bvhnode2aabb3::update_for_polygon_polyhedron_mesh_with_bvh(
                stream(stream_ptr),
                &cuvec_mut(node2aabb),
                &cuvec(node2elem_btree),
                &cuvec(elem2idx_offset),
                &cuvec(idx2vtx),
                &cuvec(vtx2xyz),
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
fn polyhedron_mesh_search_elem_contain_points(
    _py: Python<'_>,
    node2elem_btree: &Bound<'_, PyAny>,
    node2aabb: &Bound<'_, PyAny>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    wtx2xyz: &Bound<'_, PyAny>,
    wtx2elem: &Bound<'_, PyAny>,
    wtx2param: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let node2elem_btree = get_tensor(node2elem_btree)?;
    let node2aabb = get_tensor(node2aabb)?;
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let wtx2xyz = get_tensor(wtx2xyz)?;
    let wtx2elem = get_tensor(wtx2elem)?;
    let wtx2param = get_tensor(wtx2param)?;
    //
    let device = node2elem_btree.ctx.device_type;
    let num_node = shape(node2elem_btree, 0).unwrap();
    let num_elem = shape(elem2idx_offset, 0).unwrap() - 1;
    let num_idx = shape(idx2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    let num_wtx = shape(wtx2xyz, 0).unwrap();
    //
    chk2::<u32>(node2elem_btree, num_node, 3, device).unwrap();
    chk2::<f32>(node2aabb, num_node, 6, device).unwrap();
    chk1::<u32>(elem2idx_offset, num_elem + 1, device).unwrap();
    chk1::<u32>(idx2vtx, num_idx, device).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).unwrap();
    chk2::<f32>(wtx2xyz, num_wtx, 3, device).unwrap();
    chk1::<u32>(wtx2elem, num_wtx, device).unwrap();
    chk2::<f32>(wtx2param, num_wtx, 3, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let (res_elem, res_param) = del_msh_cpu::polyhedron_mesh::search_elem_contain_points(
                slice!(node2elem_btree, u32).unwrap(),
                slice!(node2aabb, f32).unwrap(),
                slice!(elem2idx_offset, u32).unwrap(),
                slice!(idx2vtx, u32).unwrap(),
                slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
                slice!(wtx2xyz, f32).unwrap().as_chunks::<3>().0,
            );
            slice_mut!(wtx2elem, u32)
                .unwrap()
                .copy_from_slice(&res_elem);
            slice_mut!(wtx2param, f32)
                .unwrap()
                .copy_from_slice(&res_param);
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::polyhedron_mesh::search_elem_contain_points(
                stream(stream_ptr),
                &cuvec(node2elem_btree),
                &cuvec(node2aabb),
                &cuvec(elem2idx_offset),
                &cuvec(idx2vtx),
                &cuvec(vtx2xyz),
                &cuvec(wtx2xyz),
                &cuvec_mut(wtx2elem),
                &cuvec_mut(wtx2param),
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

/// Subdivide a mixed polyhedron mesh once.
/// Returns three dlpack capsules: (elem2idx_offset, idx2vtx, vtx2xyz) for the refined mesh.
#[pyfunction]
fn polyhedron_mesh_subdivide(
    py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<(pyo3::Py<PyAny>, pyo3::Py<PyAny>, pyo3::Py<PyAny>)> {
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    //
    let device = elem2idx_offset.ctx.device_type;
    let num_elem = shape(elem2idx_offset, 0).unwrap() - 1;
    let num_idx = shape(idx2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    //
    chk1::<u32>(elem2idx_offset, num_elem + 1, device).unwrap();
    chk1::<u32>(idx2vtx, num_idx, device).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let (new_elem2idx, new_idx2vtx, new_vtx2xyz) = del_msh_cpu::polyhedron_mesh::subdivide(
                slice!(elem2idx_offset, u32).unwrap(),
                slice!(idx2vtx, u32).unwrap(),
                slice!(vtx2xyz, f32).unwrap().as_chunks::<3>().0,
            );
            let num_new_elem = new_elem2idx.len() - 1;
            let num_new_idx = new_idx2vtx.len();
            let num_new_vtx = new_vtx2xyz.len() / 3;
            let cap0 =
                del_dlpack::make_capsule_from_vec(py, vec![num_new_elem as i64 + 1], new_elem2idx);
            let cap1 = del_dlpack::make_capsule_from_vec(py, vec![num_new_idx as i64], new_idx2vtx);
            let cap2 =
                del_dlpack::make_capsule_from_vec(py, vec![num_new_vtx as i64, 3], new_vtx2xyz);
            Ok((cap0, cap1, cap2))
        }
        _ => {
            todo!()
        }
    }
}

/// Extract the boundary surface of a mixed polyhedron mesh as a polygon mesh.
/// Returns DLPack capsules for the face offsets, vertex indices and owning element indices.
#[pyfunction]
fn polyhedron_mesh_extract_boundary(
    py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    num_vtx: usize,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<(pyo3::Py<PyAny>, pyo3::Py<PyAny>, pyo3::Py<PyAny>)> {
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    //
    let device = elem2idx_offset.ctx.device_type;
    let num_elem = shape(elem2idx_offset, 0).unwrap() - 1;
    let num_idx = shape(idx2vtx, 0).unwrap();
    //
    chk1::<u32>(elem2idx_offset, num_elem + 1, device).unwrap();
    chk1::<u32>(idx2vtx, num_idx, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            let elem2idx_offset = slice!(elem2idx_offset, u32).unwrap();
            let idx2vtx = slice!(idx2vtx, u32).unwrap();
            let (vtx2kdx_offset, kdx2elem) =
                del_msh_cpu::vtx2elem::from_polygon_mesh(elem2idx_offset, idx2vtx, num_vtx);
            let (elem2jdx_offset, jdx2elem) = del_msh_cpu::polyhedron_mesh::elem2elem_with_vtx2elem(
                elem2idx_offset,
                idx2vtx,
                &vtx2kdx_offset,
                &kdx2elem,
            );
            let (face2ldx_offset, ldx2vtx, face2elem) =
                del_msh_cpu::polyhedron_mesh::extract_boundary_with_face2elem(
                    elem2idx_offset,
                    idx2vtx,
                    &elem2jdx_offset,
                    &jdx2elem,
                );
            let num_face = face2ldx_offset.len() - 1;
            let num_ldx = ldx2vtx.len();
            let cap0 =
                del_dlpack::make_capsule_from_vec(py, vec![num_face as i64 + 1], face2ldx_offset);
            let cap1 = del_dlpack::make_capsule_from_vec(py, vec![num_ldx as i64], ldx2vtx);
            let cap2 = del_dlpack::make_capsule_from_vec(py, vec![num_face as i64], face2elem);
            Ok((cap0, cap1, cap2))
        }
        _ => Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "only CPU is supported",
        )),
    }
}

/// Interpolate vertex values at query points using element shape functions.
/// `vtx2value` holds per-vertex data of shape `(num_vtx, num_value_dim)`.
/// `wtx2value` is filled with the interpolated values at each query point.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn polyhedron_mesh_interpolate_values_at_points(
    _py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    vtx2value: &Bound<'_, PyAny>,
    wtx2elem: &Bound<'_, PyAny>,
    wtx2param: &Bound<'_, PyAny>,
    wtx2value: &Bound<'_, PyAny>,
    #[allow(unused_variables)] stream_ptr: u64,
) -> PyResult<()> {
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2value = get_tensor(vtx2value)?;
    let wtx2elem = get_tensor(wtx2elem)?;
    let wtx2param = get_tensor(wtx2param)?;
    let wtx2value = get_tensor(wtx2value)?;
    //
    let device = elem2idx_offset.ctx.device_type;
    let num_elem = shape(elem2idx_offset, 0).unwrap() - 1;
    let num_idx = shape(idx2vtx, 0).unwrap();
    let num_vtx = shape(vtx2value, 0).unwrap();
    let num_value_dim = shape(vtx2value, 1).unwrap();
    let num_wtx = shape(wtx2elem, 0).unwrap();
    //
    chk1::<u32>(elem2idx_offset, num_elem + 1, device).unwrap();
    chk1::<u32>(idx2vtx, num_idx, device).unwrap();
    chk2::<f32>(vtx2value, num_vtx, num_value_dim, device).unwrap();
    chk1::<u32>(wtx2elem, num_wtx, device).unwrap();
    chk2::<f32>(wtx2param, num_wtx, 3, device).unwrap();
    chk2::<f32>(wtx2value, num_wtx, num_value_dim, device).unwrap();
    //
    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::polyhedron_mesh::interpolate_values_at_points(
                slice!(elem2idx_offset, u32).unwrap(),
                slice!(idx2vtx, u32).unwrap(),
                slice!(vtx2value, f32).unwrap(),
                slice!(wtx2elem, u32).unwrap(),
                slice!(wtx2param, f32).unwrap(),
                num_value_dim as usize,
                slice_mut!(wtx2value, f32).unwrap(),
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::polyhedron_mesh::interpolate_values_at_points(
                stream(stream_ptr),
                &cuvec(elem2idx_offset),
                &cuvec(idx2vtx),
                &cuvec(vtx2value),
                &cuvec(wtx2elem),
                &cuvec(wtx2param),
                num_value_dim as usize,
                &cuvec_mut(wtx2value),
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
