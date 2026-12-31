use crate::error::{unsupported_device, value_err, OrPyErr};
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
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    //
    chk2::<u32>(tri2vtx, num_tri, 3, device_type).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device_type).or_value_err("vtx2xyz")?;
    chk2::<f32>(tri2nrm, num_tri, 3, device_type).or_value_err("tri2nrm")?;
    //
    match device_type {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::trimesh3::tri2normal::<f32, u32>(
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2xyz, f32)
                    .or_value_err("vtx2xyz")?
                    .as_chunks::<3>()
                    .0,
                slice_mut!(tri2nrm, f32)
                    .or_value_err("tri2nrm")?
                    .as_chunks_mut::<3>()
                    .0,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::trimesh3::tri2normal(
                stream(stream_ptr)?,
                &cuvec(tri2vtx)?,
                &cuvec(vtx2xyz)?,
                &cuvec_mut(tri2nrm)?,
            )
            .or_runtime_err()?;
        }
        _ => {
            return Err(unsupported_device(device_type));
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
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    //
    chk2::<u32>(tri2vtx, num_tri, 3, device_type).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device_type).or_value_err("vtx2xyz")?;
    chk2::<f32>(dw_tri2nrm, num_tri, 3, device_type).or_value_err("dw_tri2nrm")?;
    chk2::<f32>(dw_vtx2xyz, num_vtx, 3, device_type).or_value_err("dw_vtx2xyz")?;
    //
    match device_type {
        dlpack::device_type_codes::CPU => {
            del_msh_cpu::trimesh3::bwd_tri2normal::<u32>(
                slice!(tri2vtx, u32)
                    .or_value_err("tri2vtx")?
                    .as_chunks::<3>()
                    .0,
                slice!(vtx2xyz, f32)
                    .or_value_err("vtx2xyz")?
                    .as_chunks::<3>()
                    .0,
                slice_mut!(dw_tri2nrm, f32)
                    .or_value_err("dw_tri2nrm")?
                    .as_chunks_mut::<3>()
                    .0,
                slice_mut!(dw_vtx2xyz, f32)
                    .or_value_err("dw_vtx2xyz")?
                    .as_chunks_mut::<3>()
                    .0,
            );
        }
        #[cfg(feature = "cuda")]
        dlpack::device_type_codes::GPU => {
            use crate::cuda::{cuvec, cuvec_mut, stream};
            del_msh_cuda::trimesh3::bwd_tri2normal(
                stream(stream_ptr)?,
                &cuvec(tri2vtx)?,
                &cuvec(vtx2xyz)?,
                &cuvec(dw_tri2nrm)?,
                &cuvec_mut(dw_vtx2xyz)?,
            )
            .or_runtime_err()?;
        }
        _ => return Err(unsupported_device(device_type)),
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
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    let device = dlpack::device_type_codes::CPU;
    chk2::<u32>(tri2vtx, num_tri, 3, device).or_value_err("tri2vtx")?;
    chk2::<f32>(vtx2xyz, num_vtx, 3, device).or_value_err("vtx2xyz")?;
    //
    let mat = del_msh_cpu::trimesh3::cotangent_laplacian::<u32, f32>(
        slice!(tri2vtx, u32)
            .or_value_err("tri2vtx")?
            .as_chunks::<3>()
            .0,
        slice!(vtx2xyz, f32)
            .or_value_err("vtx2xyz")?
            .as_chunks::<3>()
            .0,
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

/// Move each vertex by `step` along its normal, then take `num_iter - 1` more steps
/// along the averaged distance gradient using a shared Barnes-Hut tree.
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
    if num_iter == 0 {
        return Err(value_err("num_iter must be at least 1"));
    }
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let cpu = dlpack::device_type_codes::CPU;
    let num_tri = shape(tri2vtx, 0).or_value_err("tri2vtx")?;
    let num_vtx = shape(vtx2xyz, 0).or_value_err("vtx2xyz")?;
    chk2::<u32>(tri2vtx, num_tri, 3, cpu).or_value_err("tri2vtx")?;
    let is_f64 = del_dlpack::is_equal::<Float64>(&vtx2xyz.dtype);
    let vtx2xyz: Vec<[f64; 3]> = if is_f64 {
        chk2::<Float64>(vtx2xyz, num_vtx, 3, cpu).or_value_err("vtx2xyz")?;
        let v = slice!(vtx2xyz, f64).or_value_err("vtx2xyz")?;
        v.as_chunks::<3>().0.to_vec()
    } else {
        chk2::<f32>(vtx2xyz, num_vtx, 3, cpu).or_value_err("vtx2xyz")?;
        let v = slice!(vtx2xyz, f32).or_value_err("vtx2xyz")?;
        v.as_chunks::<3>()
            .0
            .iter()
            .map(|p| p.map(f64::from))
            .collect()
    };
    let tri2vtx: Vec<[usize; 3]> = slice!(tri2vtx, u32)
        .or_value_err("tri2vtx")?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| i as usize))
        .collect();
    if tri2vtx.as_flattened().iter().any(|&i| i >= vtx2xyz.len()) {
        return Err(value_err(
            "tri2vtx has a vertex index >= the number of vertices",
        ));
    }
    let vtx2xyz1 = del_msh_cpu::trimesh3_approx_distance::vtx2xyz_extended_avoid_intersection(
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
