//! Topology of polygon meshes in any dimension.
//!
//! A polygon mesh is stored in the CSR format: `elem2idx_offset` (num_elem + 1,) and
//! `idx2vtx` (num_idx,), both uint32 on CPU.

use del_dlpack::{
    check_1d_tensor as chk1, dlpack, get_managed_tensor_from_pyany as get_tensor,
    get_shape_tensor as shape, make_capsule_from_vec as capsule, slice,
};
use pyo3::exceptions::PyValueError;
use pyo3::{pyfunction, Bound, Py, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(polygon_mesh_tri2vtx, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(polygon_mesh_edge2vtx, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(polygon_mesh_unify_two_indices, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(polygon_mesh_extract_flagged, m)?)?;
    Ok(())
}

/// Get the CSR arrays of a polygon mesh after checking that the offsets are consistent.
/// Every polygon must have at least `min_node` vertices.
fn polygon_mesh_slices<'a>(
    elem2idx_offset: &'a Bound<'a, PyAny>,
    idx2vtx: &'a Bound<'a, PyAny>,
    min_node: u32,
) -> PyResult<(&'a [u32], &'a [u32])> {
    let elem2idx_offset = get_tensor(elem2idx_offset)?;
    let idx2vtx = get_tensor(idx2vtx)?;
    let cpu = dlpack::device_type_codes::CPU;
    let num_offset = shape(elem2idx_offset, 0).map_err(PyValueError::new_err)?;
    let num_idx = shape(idx2vtx, 0).map_err(PyValueError::new_err)?;
    chk1::<u32>(elem2idx_offset, num_offset, cpu).map_err(PyValueError::new_err)?;
    chk1::<u32>(idx2vtx, num_idx, cpu).map_err(PyValueError::new_err)?;
    let elem2idx_offset = slice!(elem2idx_offset, u32)
        .ok_or_else(|| PyValueError::new_err("invalid elem2idx_offset"))?;
    let idx2vtx = slice!(idx2vtx, u32).ok_or_else(|| PyValueError::new_err("invalid idx2vtx"))?;
    if elem2idx_offset.first() != Some(&0) || elem2idx_offset.last() != Some(&(num_idx as u32)) {
        return Err(PyValueError::new_err(
            "elem2idx_offset must start with 0 and end with the length of idx2vtx",
        ));
    }
    if elem2idx_offset
        .windows(2)
        .any(|w| w[1] < w[0] || w[1] - w[0] < min_node)
    {
        return Err(PyValueError::new_err(format!(
            "elem2idx_offset must be non-decreasing and each polygon needs at least {min_node} vertices"
        )));
    }
    Ok((elem2idx_offset, idx2vtx))
}

/// Split each polygon into triangles as a fan from its first vertex.
/// Returns `tri2vtx` (num_tri, 3) and `tri2elem` (num_tri,), the polygon each triangle comes from.
#[pyfunction]
fn polygon_mesh_tri2vtx(
    py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (elem2idx_offset, idx2vtx) = polygon_mesh_slices(elem2idx_offset, idx2vtx, 3)?;
    let to_usize = |v: &[u32]| v.iter().map(|&i| i as usize).collect::<Vec<usize>>();
    let (tri2vtx, tri2elem) =
        del_msh_cpu::tri2vtx::from_polygon_mesh(&to_usize(elem2idx_offset), &to_usize(idx2vtx));
    let num_tri = tri2vtx.len() as i64;
    let tri2vtx: Vec<u32> = tri2vtx
        .into_flattened()
        .into_iter()
        .map(|i| i as u32)
        .collect();
    let tri2elem: Vec<u32> = tri2elem.into_iter().map(|i| i as u32).collect();
    Ok((
        capsule(py, vec![num_tri, 3], tri2vtx),
        capsule(py, vec![num_tri], tri2elem),
    ))
}

/// Unique edges of the polygons, each as (i_vtx0, i_vtx1) with i_vtx0 < i_vtx1.
/// Returns `edge2vtx` (num_edge, 2).
#[pyfunction]
fn polygon_mesh_edge2vtx(
    py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    num_vtx: usize,
) -> PyResult<Py<PyAny>> {
    let (elem2idx_offset, idx2vtx) = polygon_mesh_slices(elem2idx_offset, idx2vtx, 2)?;
    if idx2vtx.iter().any(|&i| i as usize >= num_vtx) {
        return Err(PyValueError::new_err(
            "idx2vtx has a vertex index >= num_vtx",
        ));
    }
    let edge2vtx = del_msh_cpu::edge2vtx::from_polygon_mesh(elem2idx_offset, idx2vtx, num_vtx);
    Ok(capsule(
        py,
        vec![edge2vtx.len() as i64, 2],
        edge2vtx.into_flattened(),
    ))
}

/// Unify two kinds of vertex indices of a polygon mesh (e.g., position and normal indices
/// of a Wavefront OBJ) into one, so that each unified vertex is a unique pair (vtxa, vtxb).
/// Returns `idx2uni` (num_idx,), `uni2vtxa` (num_uni,), and `uni2vtxb` (num_uni,).
#[pyfunction]
fn polygon_mesh_unify_two_indices(
    py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtxa: &Bound<'_, PyAny>,
    idx2vtxb: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let (elem2idx_offset, idx2vtxa) = polygon_mesh_slices(elem2idx_offset, idx2vtxa, 1)?;
    let idx2vtxb = get_tensor(idx2vtxb)?;
    chk1::<u32>(
        idx2vtxb,
        idx2vtxa.len() as i64,
        dlpack::device_type_codes::CPU,
    )
    .map_err(PyValueError::new_err)?;
    let idx2vtxb =
        slice!(idx2vtxb, u32).ok_or_else(|| PyValueError::new_err("invalid idx2vtxb"))?;
    let to_usize = |v: &[u32]| v.iter().map(|&i| i as usize).collect::<Vec<usize>>();
    let to_u32 = |v: Vec<usize>| v.into_iter().map(|i| i as u32).collect::<Vec<u32>>();
    let (idx2uni, uni2vtxa, uni2vtxb) = if idx2vtxa.is_empty() {
        (vec![], vec![], vec![])
    } else {
        del_msh_cpu::unify_index::unify_two_indices_of_polygon_mesh(
            &to_usize(elem2idx_offset),
            &to_usize(idx2vtxa),
            &to_usize(idx2vtxb),
        )
    };
    let num_idx = idx2uni.len() as i64;
    let num_uni = uni2vtxa.len() as i64;
    Ok((
        capsule(py, vec![num_idx], to_u32(idx2uni)),
        capsule(py, vec![num_uni], to_u32(uni2vtxa)),
        capsule(py, vec![num_uni], to_u32(uni2vtxb)),
    ))
}

/// Extract the polygons whose flag is nonzero.
/// `elem2flag` (num_elem,) is uint8. Returns the CSR arrays of the extracted polygons,
/// `felem2jdx_offset` (num_felem + 1,) and `jdx2vtx` (num_jdx,); vertex indices are kept.
#[pyfunction]
fn polygon_mesh_extract_flagged(
    py: Python<'_>,
    elem2idx_offset: &Bound<'_, PyAny>,
    idx2vtx: &Bound<'_, PyAny>,
    elem2flag: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (elem2idx_offset, idx2vtx) = polygon_mesh_slices(elem2idx_offset, idx2vtx, 1)?;
    let elem2flag = get_tensor(elem2flag)?;
    chk1::<u8>(
        elem2flag,
        elem2idx_offset.len() as i64 - 1,
        dlpack::device_type_codes::CPU,
    )
    .map_err(PyValueError::new_err)?;
    let elem2flag: Vec<bool> = slice!(elem2flag, u8)
        .ok_or_else(|| PyValueError::new_err("invalid elem2flag"))?
        .iter()
        .map(|&f| f != 0)
        .collect();
    let to_usize = |v: &[u32]| v.iter().map(|&i| i as usize).collect::<Vec<usize>>();
    let to_u32 = |v: Vec<usize>| v.into_iter().map(|i| i as u32).collect::<Vec<u32>>();
    let (felem2jdx, jdx2vtx) = del_msh_cpu::extract::from_polygonal_mesh_array(
        &to_usize(elem2idx_offset),
        &to_usize(idx2vtx),
        &elem2flag,
    );
    Ok((
        capsule(py, vec![felem2jdx.len() as i64], to_u32(felem2jdx)),
        capsule(py, vec![jdx2vtx.len() as i64], to_u32(jdx2vtx)),
    ))
}
