use crate::vtx2xy::{positions_f64, Float64};
use del_dlpack::{
    check_2d_tensor, dlpack::device_type_codes::CPU, get_managed_tensor_from_pyany as get_tensor,
    make_capsule_from_vec as capsule, slice,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kdtree_build_2d, m)?)?;
    m.add_function(wrap_pyfunction!(kdtree_edge_2d, m)?)?;
    Ok(())
}

#[pyfunction]
fn kdtree_build_2d(py: Python, vtx2xy: &Bound<PyAny>) -> PyResult<Py<PyAny>> {
    let xy = positions_f64(get_tensor(vtx2xy)?)?;
    if xy.as_flattened().iter().any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err("KD-tree coordinates must be finite"));
    }
    let mut points = xy.iter().copied().zip(0..).collect();
    let mut tree = Vec::with_capacity(xy.len());
    del_msh_cpu::kdtree2::construct_kdtree(&mut tree, 0, &mut points, 0, xy.len(), 0);
    Ok(capsule(
        py,
        vec![tree.len() as i64, 3],
        tree.into_flattened(),
    ))
}

// find_edges recursively follows indices supplied by the caller. The median
// splits in construct_kdtree give forward child links and logarithmic depth.
fn check_tree(nodes: &[[usize; 3]]) -> PyResult<()> {
    let mut depth = vec![0; nodes.len()];
    for (i, &[vertex, left, right]) in nodes.iter().enumerate() {
        if vertex >= nodes.len() || (i != 0 && depth[i] == 0) {
            return Err(PyValueError::new_err("invalid KD-tree node"));
        }
        for child in [left, right] {
            if child == usize::MAX {
                continue;
            }
            if child <= i || child >= nodes.len() || depth[child] != 0 {
                return Err(PyValueError::new_err("invalid KD-tree child index"));
            }
            depth[child] = depth[i] + 1;
            if depth[child] > nodes.len().ilog2() {
                return Err(PyValueError::new_err("invalid KD-tree depth"));
            }
        }
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (tree, vtx2xy, vmin=None, vmax=None))]
fn kdtree_edge_2d(
    py: Python,
    tree: &Bound<PyAny>,
    vtx2xy: &Bound<PyAny>,
    vmin: Option<[f64; 2]>,
    vmax: Option<[f64; 2]>,
) -> PyResult<Py<PyAny>> {
    let xy = positions_f64(get_tensor(vtx2xy)?)?;
    let tree = get_tensor(tree)?;
    check_2d_tensor::<usize>(tree, xy.len() as i64, 3, CPU).map_err(PyValueError::new_err)?;
    let data = slice!(tree, usize).ok_or_else(|| PyValueError::new_err("invalid tree"))?;
    let nodes = data.as_chunks::<3>().0;
    check_tree(nodes)?;
    let (min, max) = match (vmin, vmax) {
        (Some(min), Some(max)) => (min, max),
        (None, None) if !xy.is_empty() => {
            let [x0, y0, x1, y1] = del_msh_cpu::vtx2xy::aabb2(xy);
            ([x0, y0], [x1, y1])
        }
        _ => {
            return Err(PyValueError::new_err(
                "provide both bounds or a nonempty point set",
            ))
        }
    };
    let mut edges = Vec::with_capacity((nodes.len() + 4) * 4);
    del_msh_cpu::kdtree2::find_edges(&mut edges, xy.as_flattened(), nodes, 0, min, max, 0);
    let corners = [min, [max[0], min[1]], max, [min[0], max[1]], min];
    for edge in corners.windows(2) {
        edges.extend_from_slice(edge.as_flattened());
    }
    Ok(capsule(
        py,
        vec![(edges.len() / 4) as i64, 2, 2],
        edges.into_iter().map(Float64).collect(),
    ))
}
