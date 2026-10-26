use del_dlpack::{
    check_2d_tensor as chk2, dlpack, get_managed_tensor_from_pyany as get_tensor,
    get_shape_tensor as shape, make_capsule_from_vec as capsule, slice,
};
use pyo3::{types::PyModule, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(trimesh_subdivide, m)?)?;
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
