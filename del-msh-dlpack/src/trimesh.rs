use del_dlpack::{
    check_2d_tensor as chk2, dlpack, get_managed_tensor_from_pyany as get_tensor,
    get_shape_tensor as shape, make_capsule_from_vec as capsule, slice,
};
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(trimesh_subdivide, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh_tri2distance, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh_tri2area, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh_tri2tri, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh_unify_two_indices, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh_tri2circumcenter, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh_sample_uniformly, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh_unindexing, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh_boundaryedge2vtx, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh_extract, m)?)?;
    Ok(())
}

#[pyo3::pyfunction]
pub fn trimesh_subdivide(
    py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
) -> PyResult<(pyo3::Py<PyAny>, pyo3::Py<PyAny>)> {
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let num_tri = shape(tri2vtx, 0).unwrap();
    let num_vtx = shape(vtx2xyz, 0).unwrap();
    let num_dim = shape(vtx2xyz, 1).unwrap();
    let device = dlpack::device_type_codes::CPU;
    chk2::<u32>(tri2vtx, num_tri, 3, device).unwrap();
    chk2::<f32>(vtx2xyz, num_vtx, num_dim, device).unwrap();
    //
    let tri2vtx = slice!(tri2vtx, u32).unwrap().as_chunks::<3>().0;
    let vtx2xyz = slice!(vtx2xyz, f32).unwrap();
    let (tri2vtx1, vtx2xyz1) = match num_dim {
        2 => {
            let (t, v) = del_msh_cpu::trimesh::subdivide(tri2vtx, vtx2xyz.as_chunks::<2>().0);
            (t, v.into_flattened())
        }
        3 => {
            let (t, v) = del_msh_cpu::trimesh::subdivide(tri2vtx, vtx2xyz.as_chunks::<3>().0);
            (t, v.into_flattened())
        }
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "vtx2xyz must have 2 or 3 columns, got {num_dim}"
            )))
        }
    };
    let num_tri1 = tri2vtx1.len() as i64;
    let num_vtx1 = vtx2xyz1.len() as i64 / num_dim as i64;
    let tri2vtx1 = capsule(py, vec![num_tri1, 3], tri2vtx1.into_flattened());
    let vtx2xyz1 = capsule(py, vec![num_vtx1, num_dim as i64], vtx2xyz1);
    Ok((tri2vtx1, vtx2xyz1))
}

/// Topological distance from the triangle `idx_tri` to every triangle, counted in steps
/// across shared edges. `tri2tri` (num_tri, 3) lists the adjacent triangles,
/// with `u32::MAX` on a boundary edge. Unreachable triangles get `u32::MAX`.
#[pyo3::pyfunction]
pub fn trimesh_tri2distance(
    py: Python<'_>,
    idx_tri: usize,
    tri2tri: &Bound<'_, PyAny>,
) -> PyResult<pyo3::Py<PyAny>> {
    use pyo3::exceptions::PyValueError;
    let tri2tri = get_tensor(tri2tri)?;
    let num_tri = shape(tri2tri, 0).map_err(PyValueError::new_err)?;
    chk2::<u32>(tri2tri, num_tri, 3, dlpack::device_type_codes::CPU)
        .map_err(PyValueError::new_err)?;
    let tri2tri = slice!(tri2tri, u32)
        .ok_or_else(|| PyValueError::new_err("invalid tri2tri"))?
        .as_chunks::<3>()
        .0;
    if idx_tri >= tri2tri.len() {
        return Err(PyValueError::new_err(format!(
            "idx_tri {idx_tri} is out of range for {} triangles",
            tri2tri.len()
        )));
    }
    if tri2tri
        .as_flattened()
        .iter()
        .any(|&j| j != u32::MAX && j as usize >= tri2tri.len())
    {
        return Err(PyValueError::new_err(
            "tri2tri has an index that is neither a triangle nor u32::MAX",
        ));
    }
    let tri2dist: Vec<u32> = del_msh_cpu::dijkstra::elem2dist_for_uniform_mesh(idx_tri, tri2tri)
        .into_iter()
        .map(|d| u32::try_from(d).unwrap_or(u32::MAX))
        .collect();
    Ok(capsule(py, vec![tri2dist.len() as i64], tri2dist))
}

/// Adjacent triangle across each edge. The `i`-th edge of a triangle joins its
/// `i`-th and `(i+1)%3`-th vertices. Returns `tri2tri` (num_tri, 3) with `u32::MAX`
/// on a boundary edge.
#[pyo3::pyfunction]
pub fn trimesh_tri2tri(
    py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    num_vtx: usize,
) -> PyResult<pyo3::Py<PyAny>> {
    use pyo3::exceptions::PyValueError;
    let tri2vtx = get_tensor(tri2vtx)?;
    let num_tri = shape(tri2vtx, 0).map_err(PyValueError::new_err)?;
    chk2::<u32>(tri2vtx, num_tri, 3, dlpack::device_type_codes::CPU)
        .map_err(PyValueError::new_err)?;
    let tri2vtx = slice!(tri2vtx, u32)
        .ok_or_else(|| PyValueError::new_err("invalid tri2vtx"))?
        .as_chunks::<3>()
        .0;
    if tri2vtx
        .as_flattened()
        .iter()
        .any(|&i| i as usize >= num_vtx)
    {
        return Err(PyValueError::new_err(
            "tri2vtx has a vertex index >= num_vtx",
        ));
    }
    let (face2idx, idx2node) = del_msh_cpu::elem2elem::face2node_of_polygon_element(3);
    let tri2tri = del_msh_cpu::elem2elem::from_uniform_mesh::<u32, 3, 3>(
        tri2vtx, &face2idx, &idx2node, num_vtx,
    );
    Ok(capsule(
        py,
        vec![tri2tri.len() as i64, 3],
        tri2tri.into_flattened(),
    ))
}

/// Area of each triangle of a 2D or 3D mesh, chosen by the number of columns of `vtx2xyz`.
/// In 2D the area is signed: positive for a counterclockwise triangle.
/// In 3D the area is always non-negative.
#[pyo3::pyfunction]
pub fn trimesh_tri2area(
    py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
) -> PyResult<pyo3::Py<PyAny>> {
    use pyo3::exceptions::PyValueError;
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let num_tri = shape(tri2vtx, 0).map_err(PyValueError::new_err)?;
    let num_vtx = shape(vtx2xyz, 0).map_err(PyValueError::new_err)?;
    let num_dim = shape(vtx2xyz, 1).map_err(PyValueError::new_err)?;
    let device = dlpack::device_type_codes::CPU;
    chk2::<u32>(tri2vtx, num_tri, 3, device).map_err(PyValueError::new_err)?;
    chk2::<f32>(vtx2xyz, num_vtx, num_dim, device).map_err(PyValueError::new_err)?;
    let tri2vtx: Vec<[usize; 3]> = slice!(tri2vtx, u32)
        .ok_or_else(|| PyValueError::new_err("invalid tri2vtx"))?
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| i as usize))
        .collect();
    if tri2vtx
        .as_flattened()
        .iter()
        .any(|&i| i >= num_vtx as usize)
    {
        return Err(PyValueError::new_err(
            "tri2vtx has a vertex index >= the number of vertices",
        ));
    }
    let vtx2xyz = slice!(vtx2xyz, f32).ok_or_else(|| PyValueError::new_err("invalid vtx2xyz"))?;
    let tri2area = match num_dim {
        2 => del_msh_cpu::trimesh2::tri2area(&tri2vtx, vtx2xyz.as_chunks::<2>().0),
        3 => del_msh_cpu::trimesh3::tri2area(&tri2vtx, vtx2xyz.as_chunks::<3>().0),
        _ => {
            return Err(PyValueError::new_err(format!(
                "vtx2xyz must have 2 or 3 columns, got {num_dim}"
            )))
        }
    };
    Ok(capsule(py, vec![num_tri], tri2area))
}

/// Merge two index sets of the same triangles (e.g., xyz and uv of a Wavefront OBJ)
/// into one, so that each new vertex has one index of each set.
/// Returns `tri2uni` (num_tri, 3), `uni2vtxa` (num_uni,) and `uni2vtxb` (num_uni,).
#[pyo3::pyfunction]
#[allow(clippy::type_complexity)]
pub fn trimesh_unify_two_indices(
    py: Python<'_>,
    tri2vtxa: &Bound<'_, PyAny>,
    tri2vtxb: &Bound<'_, PyAny>,
) -> PyResult<(pyo3::Py<PyAny>, pyo3::Py<PyAny>, pyo3::Py<PyAny>)> {
    use pyo3::exceptions::PyValueError;
    let tri2vtxa = get_tensor(tri2vtxa)?;
    let tri2vtxb = get_tensor(tri2vtxb)?;
    let num_tri = shape(tri2vtxa, 0).map_err(PyValueError::new_err)?;
    let cpu = dlpack::device_type_codes::CPU;
    chk2::<u32>(tri2vtxa, num_tri, 3, cpu).map_err(PyValueError::new_err)?;
    chk2::<u32>(tri2vtxb, num_tri, 3, cpu).map_err(PyValueError::new_err)?;
    let tri2vtxa = slice!(tri2vtxa, u32)
        .ok_or_else(|| PyValueError::new_err("invalid tri2vtxa"))?
        .as_chunks::<3>()
        .0;
    let tri2vtxb = slice!(tri2vtxb, u32)
        .ok_or_else(|| PyValueError::new_err("invalid tri2vtxb"))?
        .as_chunks::<3>()
        .0;
    if tri2vtxa.is_empty() {
        return Err(PyValueError::new_err("the mesh has no triangle"));
    }
    let (tri2uni, uni2vtxa, uni2vtxb) =
        del_msh_cpu::unify_index::unify_two_indices_of_triangle_mesh(tri2vtxa, tri2vtxb);
    let num_uni = uni2vtxa.len() as i64;
    Ok((
        capsule(py, vec![tri2uni.len() as i64, 3], tri2uni.into_flattened()),
        capsule(py, vec![num_uni], uni2vtxa),
        capsule(py, vec![num_uni], uni2vtxb),
    ))
}

/// Check `tri2vtx` (num_tri, 3) uint32 on CPU and that its vertex indices are below `num_vtx`.
fn tri2vtx_slice(tri2vtx: &dlpack::Tensor, num_vtx: usize) -> PyResult<&[[u32; 3]]> {
    use pyo3::exceptions::PyValueError;
    let num_tri = shape(tri2vtx, 0).map_err(PyValueError::new_err)?;
    chk2::<u32>(tri2vtx, num_tri, 3, dlpack::device_type_codes::CPU)
        .map_err(PyValueError::new_err)?;
    let tri2vtx = slice!(tri2vtx, u32)
        .ok_or_else(|| PyValueError::new_err("invalid tri2vtx"))?
        .as_chunks::<3>()
        .0;
    if tri2vtx
        .as_flattened()
        .iter()
        .any(|&i| i as usize >= num_vtx)
    {
        return Err(PyValueError::new_err(
            "tri2vtx has a vertex index >= the number of vertices",
        ));
    }
    Ok(tri2vtx)
}

/// Copy the vertex attribute to each corner of the triangles.
/// `vtx2val` is (num_vtx, num_dim) float32 with 1 <= num_dim <= 4.
/// Returns `tri2node2val` (num_tri, 3, num_dim).
#[pyo3::pyfunction]
pub fn trimesh_unindexing(
    py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2val: &Bound<'_, PyAny>,
) -> PyResult<pyo3::Py<PyAny>> {
    use del_msh_cpu::unindex::unidex_vertex_attribute_for_triangle_mesh as unindex;
    use pyo3::exceptions::PyValueError;
    let vtx2val = get_tensor(vtx2val)?;
    let num_vtx = shape(vtx2val, 0).map_err(PyValueError::new_err)?;
    let num_dim = shape(vtx2val, 1).map_err(PyValueError::new_err)?;
    chk2::<f32>(vtx2val, num_vtx, num_dim, dlpack::device_type_codes::CPU)
        .map_err(PyValueError::new_err)?;
    let tri2vtx = tri2vtx_slice(get_tensor(tri2vtx)?, num_vtx as usize)?;
    let vtx2val = slice!(vtx2val, f32).ok_or_else(|| PyValueError::new_err("invalid vtx2val"))?;
    let tri2node2val = match num_dim {
        1 => unindex(tri2vtx, vtx2val.as_chunks::<1>().0).into_flattened(),
        2 => unindex(tri2vtx, vtx2val.as_chunks::<2>().0).into_flattened(),
        3 => unindex(tri2vtx, vtx2val.as_chunks::<3>().0).into_flattened(),
        4 => unindex(tri2vtx, vtx2val.as_chunks::<4>().0).into_flattened(),
        _ => {
            return Err(PyValueError::new_err(format!(
                "vtx2val must have 1 to 4 columns, got {num_dim}"
            )))
        }
    };
    Ok(capsule(
        py,
        vec![tri2vtx.len() as i64, 3, num_dim],
        tri2node2val,
    ))
}

/// Boundary edges of a triangle mesh, and the triangle adjacency that refers to them.
/// Returns `bedge2vtx` (num_bedge, 2), each boundary edge oriented as in its triangle, and
/// `tri2tri` (num_tri, 3). Entry `i` of `tri2tri` is across the edge opposite to vertex `i`:
/// a triangle index if it is below num_tri, or num_tri + (index of the boundary edge).
#[pyo3::pyfunction]
pub fn trimesh_boundaryedge2vtx(
    py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    num_vtx: usize,
) -> PyResult<(pyo3::Py<PyAny>, pyo3::Py<PyAny>)> {
    let tri2vtx: Vec<[usize; 3]> = tri2vtx_slice(get_tensor(tri2vtx)?, num_vtx)?
        .iter()
        .map(|t| t.map(|i| i as usize))
        .collect();
    let (bedge2vtx, tri2tri) = del_msh_cpu::trimesh_topology::boundaryedge2vtx(&tri2vtx, num_vtx);
    let to_u32 = |v: &[usize]| v.iter().map(|&i| i as u32).collect::<Vec<u32>>();
    Ok((
        capsule(
            py,
            vec![bedge2vtx.len() as i64, 2],
            to_u32(bedge2vtx.as_flattened()),
        ),
        capsule(
            py,
            vec![tri2tri.len() as i64, 3],
            to_u32(tri2tri.as_flattened()),
        ),
    ))
}

/// Circumcenter of each triangle of a 2D or 3D mesh.
/// Returns `tri2cc` (num_tri, num_dim) where num_dim is 2 or 3 as in `vtx2xyz`.
#[pyo3::pyfunction]
pub fn trimesh_tri2circumcenter(
    py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    vtx2xyz: &Bound<'_, PyAny>,
) -> PyResult<pyo3::Py<PyAny>> {
    use pyo3::exceptions::PyValueError;
    let tri2vtx = get_tensor(tri2vtx)?;
    let vtx2xyz = get_tensor(vtx2xyz)?;
    let num_tri = shape(tri2vtx, 0).map_err(PyValueError::new_err)?;
    let num_vtx = shape(vtx2xyz, 0).map_err(PyValueError::new_err)?;
    let num_dim = shape(vtx2xyz, 1).map_err(PyValueError::new_err)?;
    let cpu = dlpack::device_type_codes::CPU;
    chk2::<u32>(tri2vtx, num_tri, 3, cpu).map_err(PyValueError::new_err)?;
    chk2::<f32>(vtx2xyz, num_vtx, num_dim, cpu).map_err(PyValueError::new_err)?;
    let tri2vtx = slice!(tri2vtx, u32)
        .ok_or_else(|| PyValueError::new_err("invalid tri2vtx"))?
        .as_chunks::<3>()
        .0;
    let vtx2xyz = slice!(vtx2xyz, f32).ok_or_else(|| PyValueError::new_err("invalid vtx2xyz"))?;
    if tri2vtx.as_flattened().iter().any(|&i| i as i64 >= num_vtx) {
        return Err(PyValueError::new_err(
            "tri2vtx has a vertex index >= num_vtx",
        ));
    }
    let tri2cc = match num_dim {
        2 => del_msh_cpu::trimesh2::tri2circumcenter(tri2vtx, vtx2xyz.as_chunks::<2>().0)
            .into_flattened(),
        3 => del_msh_cpu::trimesh3::tri2circumcenter(tri2vtx, vtx2xyz.as_chunks::<3>().0)
            .into_flattened(),
        _ => {
            return Err(PyValueError::new_err(format!(
                "vtx2xyz must have 2 or 3 columns, got {num_dim}"
            )))
        }
    };
    Ok(capsule(py, vec![num_tri, num_dim], tri2cc))
}

/// Sample points uniformly on a triangle mesh, one point for each pair of random numbers.
/// `cumsum_tri2area` (num_tri + 1,) is the cumulative sum of the triangle areas starting at 0.
/// `smpl2val01` (num_sample, 2) holds random numbers in [0, 1].
/// Returns `smpl2tri` (num_sample,) and `smpl2r01` (num_sample, 2), where the point is
/// `r0 * p0 + r1 * p1 + (1 - r0 - r1) * p2` for the vertices (p0, p1, p2) of the triangle.
#[pyo3::pyfunction]
pub fn trimesh_sample_uniformly(
    py: Python<'_>,
    cumsum_tri2area: &Bound<'_, PyAny>,
    smpl2val01: &Bound<'_, PyAny>,
) -> PyResult<(pyo3::Py<PyAny>, pyo3::Py<PyAny>)> {
    use pyo3::exceptions::PyValueError;
    let cumsum = get_tensor(cumsum_tri2area)?;
    let smpl2val01 = get_tensor(smpl2val01)?;
    let cpu = dlpack::device_type_codes::CPU;
    let num_cumsum = shape(cumsum, 0).map_err(PyValueError::new_err)?;
    let num_sample = shape(smpl2val01, 0).map_err(PyValueError::new_err)?;
    del_dlpack::check_1d_tensor::<f32>(cumsum, num_cumsum, cpu).map_err(PyValueError::new_err)?;
    chk2::<f32>(smpl2val01, num_sample, 2, cpu).map_err(PyValueError::new_err)?;
    let cumsum =
        slice!(cumsum, f32).ok_or_else(|| PyValueError::new_err("invalid cumsum_tri2area"))?;
    let smpl2val01 = slice!(smpl2val01, f32)
        .ok_or_else(|| PyValueError::new_err("invalid smpl2val01"))?
        .as_chunks::<2>()
        .0;
    if cumsum.len() < 2
        || cumsum[0] != 0.0
        || cumsum.windows(2).any(|w| !w[1].is_finite() || w[1] < w[0])
        || !(cumsum[cumsum.len() - 1] > 0.0 && cumsum[cumsum.len() - 1].is_finite())
    {
        return Err(PyValueError::new_err(
            "cumsum_tri2area must start at 0, be non-decreasing, and end with a positive area",
        ));
    }
    if smpl2val01
        .as_flattened()
        .iter()
        .any(|v| !(0.0..=1.0).contains(v))
    {
        return Err(PyValueError::new_err("smpl2val01 must be in [0, 1]"));
    }
    let mut smpl2tri = Vec::<u32>::with_capacity(smpl2val01.len());
    let mut smpl2r01 = Vec::<f32>::with_capacity(smpl2val01.len() * 2);
    for &[a, b] in smpl2val01 {
        let point = del_msh_cpu::trimesh::sample_uniformly(cumsum, a, b);
        smpl2tri.push(point.i_tri as u32);
        smpl2r01.extend_from_slice(&point.bc[..2]);
    }
    Ok((
        capsule(py, vec![num_sample], smpl2tri),
        capsule(py, vec![num_sample, 2], smpl2r01),
    ))
}

/// Extract some triangles as a new mesh with renumbered vertices.
/// `tri2trinew` (num_tri,) gives the new index of each triangle, or `u32::MAX` to drop it;
/// every new index in 0..num_tri_new must be used exactly once.
/// Returns `trinew2vtxnew` (num_tri_new, 3), `num_vtx_new`, and `vtx2vtxnew` (num_vtx,),
/// which is `u32::MAX` for a vertex not used by the new mesh.
#[pyo3::pyfunction]
#[allow(clippy::type_complexity)]
pub fn trimesh_extract(
    py: Python<'_>,
    tri2vtx: &Bound<'_, PyAny>,
    num_vtx: usize,
    tri2trinew: &Bound<'_, PyAny>,
    num_tri_new: usize,
) -> PyResult<(pyo3::Py<PyAny>, usize, pyo3::Py<PyAny>)> {
    use pyo3::exceptions::PyValueError;
    let tri2vtx = tri2vtx_slice(get_tensor(tri2vtx)?, num_vtx)?;
    let tri2trinew = get_tensor(tri2trinew)?;
    del_dlpack::check_1d_tensor::<u32>(
        tri2trinew,
        tri2vtx.len() as i64,
        dlpack::device_type_codes::CPU,
    )
    .map_err(PyValueError::new_err)?;
    let tri2trinew =
        slice!(tri2trinew, u32).ok_or_else(|| PyValueError::new_err("invalid tri2trinew"))?;
    let mut is_used = vec![false; num_tri_new];
    for &j in tri2trinew.iter().filter(|&&j| j != u32::MAX) {
        let j = j as usize;
        if j >= num_tri_new || is_used[j] {
            return Err(PyValueError::new_err(
                "tri2trinew must use each index in 0..num_tri_new exactly once",
            ));
        }
        is_used[j] = true;
    }
    if is_used.iter().any(|&b| !b) {
        return Err(PyValueError::new_err(
            "tri2trinew must use each index in 0..num_tri_new exactly once",
        ));
    }
    let to_usize = |i: u32| {
        if i == u32::MAX {
            usize::MAX
        } else {
            i as usize
        }
    };
    let to_u32 = |i: usize| if i == usize::MAX { u32::MAX } else { i as u32 };
    let tri2vtx: Vec<[usize; 3]> = tri2vtx.iter().map(|t| t.map(|i| i as usize)).collect();
    let tri2trinew: Vec<usize> = tri2trinew.iter().map(|&i| to_usize(i)).collect();
    let (trinew2vtxnew, num_vtx_new, vtx2vtxnew) =
        del_msh_cpu::extract::extract(&tri2vtx, num_vtx, &tri2trinew, num_tri_new);
    let trinew2vtxnew: Vec<u32> = trinew2vtxnew
        .as_flattened()
        .iter()
        .map(|&i| to_u32(i))
        .collect();
    let vtx2vtxnew: Vec<u32> = vtx2vtxnew.into_iter().map(to_u32).collect();
    Ok((
        capsule(py, vec![num_tri_new as i64, 3], trinew2vtxnew),
        num_vtx_new,
        capsule(py, vec![num_vtx as i64], vtx2vtxnew),
    ))
}
