use crate::error::{unsupported_device, OrPyErr};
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
    let num_elem = shape(elem2idx_offset, 0).or_value_err("elem2idx_offset")? - 1;
    let num_idx = shape(idx2vtx, 0).or_value_err("idx2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    let num_wtx = shape(wtx2xyz, 0).or_value_err("wtx2xyz")?;
    //
    chk1::<u32>(elem2idx_offset, num_elem + 1, device).or_value_err("elem2idx_offset")?;
    chk1::<u32>(idx2vtx, num_idx, device).or_value_err("idx2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).or_value_err("vtx2xyz")?;
    chk2::<f32>(wtx2xyz, num_wtx, 3, device).or_value_err("wtx2xyz")?;
    chk1::<u32>(wtx2elem, num_wtx, device).or_value_err("wtx2elem")?;
    chk2::<f32>(wtx2uv, num_wtx, 2, device).or_value_err("wtx2uv")?;
    //
    let bvh = if let Some((nodes, boxes)) = bvh {
        let nodes = get_tensor(nodes)?;
        let boxes = get_tensor(boxes)?;
        let num_node = if num_elem == 0 { 0 } else { 2 * num_elem - 1 };
        chk2::<u32>(nodes, num_node, 3, device).or_value_err("nodes")?;
        chk2::<f32>(boxes, num_node, 6, device).or_value_err("boxes")?;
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
            let offsets = to_usize(slice!(elem2idx_offset, u32).or_value_err("elem2idx_offset")?);
            let indices = to_usize(slice!(idx2vtx, u32).or_value_err("idx2vtx")?);
            let vertices = slice!(vtx2xyz, f32)
                .or_value_err("vtx2xyz")?
                .as_chunks::<3>()
                .0;
            let queries = slice!(wtx2xyz, f32)
                .or_value_err("wtx2xyz")?
                .as_chunks::<3>()
                .0;
            let (elem, uv) = if let Some((nodes, boxes)) = bvh {
                del_msh_cpu::polygon_mesh3::find_nearest_with_bvh(
                    &offsets,
                    &indices,
                    vertices,
                    queries,
                    slice!(nodes, u32).or_value_err("nodes")?.as_chunks::<3>().0,
                    slice!(boxes, f32).or_value_err("boxes")?.as_chunks::<6>().0,
                )
            } else {
                del_msh_cpu::polygon_mesh3::find_nearest_bruteforce(
                    &offsets, &indices, vertices, queries,
                )
            };
            slice_mut!(wtx2elem, u32)
                .or_value_err("wtx2elem")?
                .iter_mut()
                .zip(elem)
                .for_each(|(a, b)| *a = if b == usize::MAX { u32::MAX } else { b as u32 });
            slice_mut!(wtx2uv, f32)
                .or_value_err("wtx2uv")?
                .as_chunks_mut::<2>()
                .0
                .copy_from_slice(&uv);
            Ok(())
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            if let Some((nodes, boxes)) = bvh {
                del_msh_cuda::polygon_mesh3::find_nearest_with_bvh(
                    stream(stream_ptr)?,
                    &cuvec(elem2idx_offset)?,
                    &cuvec(idx2vtx)?,
                    &cuvec(vtx2xyz)?,
                    &cuvec(wtx2xyz)?,
                    &cuvec(nodes)?,
                    &cuvec(boxes)?,
                    &cuvec_mut(wtx2elem)?,
                    &cuvec_mut(wtx2uv)?,
                )
            } else {
                del_msh_cuda::polygon_mesh3::find_nearest_bruteforce(
                    stream(stream_ptr)?,
                    &cuvec(elem2idx_offset)?,
                    &cuvec(idx2vtx)?,
                    &cuvec(vtx2xyz)?,
                    &cuvec(wtx2xyz)?,
                    &cuvec_mut(wtx2elem)?,
                    &cuvec_mut(wtx2uv)?,
                )
            }
            .or_runtime_err()
        }
        _ => Err(unsupported_device(device)),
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
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let vtx2value = get_tensor(vtx2value)?;
    let wtx2elem = get_tensor(wtx2elem)?;
    let wtx2uv = get_tensor(wtx2uv)?;
    let wtx2value = get_tensor(wtx2value)?;

    let device = elem2idx_offset.ctx.device_type;
    let num_wtx = shape(wtx2elem, 0).or_value_err("wtx2elem")?;
    let dim = shape(vtx2value, 1).or_value_err("vtx2value")?;
    chk1::<u32>(elem2idx_offset, -1, device).or_value_err("elem2idx_offset")?;
    chk1::<u32>(idx2vtx, -1, device).or_value_err("idx2vtx")?;
    chk2::<f32>(vtx2value, -1, dim, device).or_value_err("vtx2value")?;
    chk1::<u32>(wtx2elem, num_wtx, device).or_value_err("wtx2elem")?;
    chk2::<f32>(wtx2uv, num_wtx, 2, device).or_value_err("wtx2uv")?;
    chk2::<f32>(wtx2value, num_wtx, dim, device).or_value_err("wtx2value")?;
    if num_wtx == 0 || dim == 0 {
        return Ok(());
    }

    match device {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::polygon_mesh3::interpolate_values_at_points(
                slice!(elem2idx_offset, u32).or_value_err("elem2idx_offset")?,
                slice!(idx2vtx, u32).or_value_err("idx2vtx")?,
                slice!(vtx2value, f32).or_value_err("vtx2value")?,
                slice!(wtx2elem, u32).or_value_err("wtx2elem")?,
                slice!(wtx2uv, f32)
                    .or_value_err("wtx2uv")?
                    .as_chunks::<2>()
                    .0,
                dim as usize,
                slice_mut!(wtx2value, f32).or_value_err("wtx2value")?,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::polygon_mesh3::interpolate_values_at_points(
                stream(stream_ptr)?,
                &cuvec(elem2idx_offset)?,
                &cuvec(idx2vtx)?,
                &cuvec(vtx2value)?,
                &cuvec(wtx2elem)?,
                &cuvec(wtx2uv)?,
                dim as usize,
                &cuvec_mut(wtx2value)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device)),
    }
    Ok(())
}
