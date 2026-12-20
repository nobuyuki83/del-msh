//! Topology of uniform meshes, whose elements all have the same number of nodes
//! (e.g., line segments, triangles, quads, or tetrahedra).
//!
//! A uniform mesh is stored as `elem2vtx` (num_elem, num_node), uint32 on CPU.

use del_dlpack::{
    check_2d_tensor as chk2, dlpack, get_managed_tensor_from_pyany as get_tensor,
    get_shape_tensor as shape, make_capsule_from_vec as capsule, slice,
};
use pyo3::exceptions::PyValueError;
use pyo3::{pyfunction, Bound, Py, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(
        uniform_mesh_elem2elem_polygon_indexing,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        uniform_mesh_elem2elem_simplex_indexing,
        m
    )?)?;
    m.add_function(pyo3::wrap_pyfunction!(uniform_mesh_elem2group, m)?)?;
    Ok(())
}

/// Element adjacency of a uniform mesh. `face2idx` and `idx2node` define the faces of an element.
fn elem2elem(
    py: Python<'_>,
    elem2vtx: &Bound<'_, PyAny>,
    num_vtx: usize,
    face2idx_idx2node: fn(usize) -> (Vec<usize>, Vec<usize>),
    supported: &[usize],
) -> PyResult<Py<PyAny>> {
    let elem2vtx = get_tensor(elem2vtx)?;
    let num_elem = shape(elem2vtx, 0).map_err(PyValueError::new_err)?;
    let num_node = shape(elem2vtx, 1).map_err(PyValueError::new_err)?;
    chk2::<u32>(elem2vtx, num_elem, num_node, dlpack::device_type_codes::CPU)
        .map_err(PyValueError::new_err)?;
    let num_node = num_node as usize;
    if !supported.contains(&num_node) {
        return Err(PyValueError::new_err(format!(
            "elements with {num_node} nodes are not supported; supported: {supported:?}"
        )));
    }
    let elem2vtx =
        slice!(elem2vtx, u32).ok_or_else(|| PyValueError::new_err("invalid elem2vtx"))?;
    if elem2vtx.iter().any(|&i| i as usize >= num_vtx) {
        return Err(PyValueError::new_err(
            "elem2vtx has a vertex index >= num_vtx",
        ));
    }
    let (face2idx, idx2node) = face2idx_idx2node(num_node);
    use del_msh_cpu::elem2elem::from_uniform_mesh;
    let elem2elem: Vec<u32> = match num_node {
        2 => from_uniform_mesh::<u32, 2, 2>(
            elem2vtx.as_chunks::<2>().0,
            &face2idx,
            &idx2node,
            num_vtx,
        )
        .into_flattened(),
        3 => from_uniform_mesh::<u32, 3, 3>(
            elem2vtx.as_chunks::<3>().0,
            &face2idx,
            &idx2node,
            num_vtx,
        )
        .into_flattened(),
        4 => from_uniform_mesh::<u32, 4, 4>(
            elem2vtx.as_chunks::<4>().0,
            &face2idx,
            &idx2node,
            num_vtx,
        )
        .into_flattened(),
        _ => unreachable!(),
    };
    Ok(capsule(py, vec![num_elem, num_node as i64], elem2elem))
}

/// Element adjacency of a triangle or quad mesh. Face `i` of an element is its edge
/// from node `i` to node `(i + 1) % num_node`.
/// Returns `elem2elem` (num_elem, num_node); `u32::MAX` where there is no adjacent element.
#[pyfunction]
fn uniform_mesh_elem2elem_polygon_indexing(
    py: Python<'_>,
    elem2vtx: &Bound<'_, PyAny>,
    num_vtx: usize,
) -> PyResult<Py<PyAny>> {
    elem2elem(
        py,
        elem2vtx,
        num_vtx,
        del_msh_cpu::elem2elem::face2node_of_polygon_element,
        &[3, 4],
    )
}

/// Element adjacency of a line, triangle, or tetrahedron mesh. Face `i` of an element is
/// the face opposite to node `i`.
/// Returns `elem2elem` (num_elem, num_node); `u32::MAX` where there is no adjacent element.
#[pyfunction]
fn uniform_mesh_elem2elem_simplex_indexing(
    py: Python<'_>,
    elem2vtx: &Bound<'_, PyAny>,
    num_vtx: usize,
) -> PyResult<Py<PyAny>> {
    elem2elem(
        py,
        elem2vtx,
        num_vtx,
        del_msh_cpu::elem2elem::face2node_of_simplex_element,
        &[2, 3, 4],
    )
}

/// Group the elements into connected components through the adjacency `elem2elem`
/// (num_elem, num_face), as given by `uniform_mesh_elem2elem_*`; `u32::MAX` means no
/// adjacent element. Returns `num_group` and `elem2group` (num_elem,).
#[pyfunction]
fn uniform_mesh_elem2group(
    py: Python<'_>,
    elem2elem: &Bound<'_, PyAny>,
) -> PyResult<(usize, Py<PyAny>)> {
    let elem2elem = get_tensor(elem2elem)?;
    let num_elem = shape(elem2elem, 0).map_err(PyValueError::new_err)?;
    let num_face = shape(elem2elem, 1).map_err(PyValueError::new_err)?;
    chk2::<u32>(
        elem2elem,
        num_elem,
        num_face,
        dlpack::device_type_codes::CPU,
    )
    .map_err(PyValueError::new_err)?;
    let elem2elem =
        slice!(elem2elem, u32).ok_or_else(|| PyValueError::new_err("invalid elem2elem"))?;
    let num_elem = num_elem as usize;
    if elem2elem
        .iter()
        .any(|&j| j != u32::MAX && j as usize >= num_elem)
    {
        return Err(PyValueError::new_err(
            "elem2elem has an index that is neither an element nor u32::MAX",
        ));
    }
    let adj: Vec<usize> = elem2elem
        .iter()
        .map(|&j| {
            if j == u32::MAX {
                usize::MAX
            } else {
                j as usize
            }
        })
        .collect();
    // `elem2vtx` is only used for its length there, so `adj` is passed in its place
    fn group<const N: usize>(adj: &[usize]) -> (usize, Vec<usize>) {
        let adj = adj.as_chunks::<N>().0;
        del_msh_cpu::elem2group::from_uniform_mesh_with_elem2elem::<N, N>(adj, adj)
    }
    let (num_group, elem2group) = match num_face {
        2 => group::<2>(&adj),
        3 => group::<3>(&adj),
        4 => group::<4>(&adj),
        _ => {
            return Err(PyValueError::new_err(format!(
                "elem2elem must have 2, 3, or 4 columns, got {num_face}"
            )))
        }
    };
    let elem2group: Vec<u32> = elem2group.into_iter().map(|g| g as u32).collect();
    Ok((num_group, capsule(py, vec![num_elem as i64], elem2group)))
}
