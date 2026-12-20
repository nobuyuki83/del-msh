use pyo3::{pyfunction, Bound, PyAny, PyResult, Python};

pub fn add_functions(_py: Python, m: &Bound<pyo3::types::PyModule>) -> PyResult<()> {
    use pyo3::prelude::PyModuleMethods;
    m.add_function(pyo3::wrap_pyfunction!(trimesh3_primitive_torus_zup, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh3_primitive_sphere_yup, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh3_primitive_capsule_yup, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(trimesh3_primitive_cylinder_yup, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(
        trimesh3_primitive_hemisphere_zup,
        m
    )?)?;
    Ok(())
}

#[pyfunction]
fn trimesh3_primitive_torus_zup(
    py: Python<'_>,
    major_radius: f32,
    minor_radius: f32,
    ndiv_major: usize,
    ndiv_minor: usize,
) -> PyResult<(pyo3::Py<PyAny>, pyo3::Py<PyAny>)> {
    let (tri2vtx, vtx2xyz) = del_msh_cpu::trimesh3_primitive::torus_zup::<u32, f32>(
        major_radius,
        minor_radius,
        ndiv_major,
        ndiv_minor,
    );
    let tri2vtx_cap = del_dlpack::make_capsule_from_vec(
        py,
        vec![tri2vtx.len() as i64, 3],
        tri2vtx.as_flattened().to_vec(),
    );
    let vtx2xyz_cap = del_dlpack::make_capsule_from_vec(
        py,
        vec![vtx2xyz.len() as i64, 3],
        vtx2xyz.as_flattened().to_vec(),
    );
    Ok((tri2vtx_cap, vtx2xyz_cap))
}

#[pyfunction]
fn trimesh3_primitive_sphere_yup(
    py: Python<'_>,
    radius: f32,
    ndiv_longtitude: usize,
    ndiv_latitude: usize,
) -> PyResult<(pyo3::Py<PyAny>, pyo3::Py<PyAny>)> {
    let trimesh3 = del_msh_cpu::trimesh3_primitive::sphere_yup::<u32, f32>(
        radius,
        ndiv_longtitude,
        ndiv_latitude,
    );
    let tri2vtx_cap = del_dlpack::make_capsule_from_vec(
        py,
        vec![trimesh3.tri2vtx.len() as i64, 3],
        trimesh3.tri2vtx.as_flattened().to_vec(),
    );
    let vtx2xyz_cap = del_dlpack::make_capsule_from_vec(
        py,
        vec![trimesh3.vtx2xyz.len() as i64, 3],
        trimesh3.vtx2xyz.as_flattened().to_vec(),
    );
    Ok((tri2vtx_cap, vtx2xyz_cap))
}

type Capsules = (pyo3::Py<PyAny>, pyo3::Py<PyAny>);

/// Return `tri2vtx` (num_tri, 3) uint32 and `vtx2xyz` (num_vtx, 3) float32 as DLPack capsules.
fn to_capsules<Index: Copy + TryInto<u32>>(
    py: Python<'_>,
    tri2vtx: Vec<[Index; 3]>,
    vtx2xyz: Vec<[f32; 3]>,
) -> PyResult<Capsules> {
    let num_tri = tri2vtx.len() as i64;
    let num_vtx = vtx2xyz.len() as i64;
    let tri2vtx = tri2vtx
        .as_flattened()
        .iter()
        .map(|&i| i.try_into())
        .collect::<Result<Vec<u32>, _>>()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("too many vertices for uint32"))?;
    Ok((
        del_dlpack::make_capsule_from_vec(py, vec![num_tri, 3], tri2vtx),
        del_dlpack::make_capsule_from_vec(py, vec![num_vtx, 3], vtx2xyz.into_flattened()),
    ))
}

fn check_ndiv(name: &str, ndiv: usize, min: usize) -> PyResult<()> {
    if ndiv < min {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must be at least {min}, got {ndiv}"
        )));
    }
    Ok(())
}

/// Capsule along the y axis: a cylinder of `length` with hemispherical caps of `radius`.
#[pyfunction]
fn trimesh3_primitive_capsule_yup(
    py: Python<'_>,
    radius: f32,
    length: f32,
    ndiv_circumference: usize,
    ndiv_longtitude: usize,
    ndiv_length: usize,
) -> PyResult<Capsules> {
    check_ndiv("ndiv_circumference", ndiv_circumference, 3)?;
    check_ndiv("ndiv_longtitude", ndiv_longtitude, 1)?;
    check_ndiv("ndiv_length", ndiv_length, 1)?;
    let (tri2vtx, vtx2xyz) = del_msh_cpu::trimesh3_primitive::capsule_yup::<u32, f32>(
        radius,
        length,
        ndiv_circumference,
        ndiv_longtitude,
        ndiv_length,
    );
    to_capsules(py, tri2vtx, vtx2xyz)
}

/// Cylinder along the y axis. With `is_closed_end`, both ends are capped.
/// With `is_center`, the cylinder is centered at the origin; otherwise it starts at y = 0.
#[pyfunction]
fn trimesh3_primitive_cylinder_yup(
    py: Python<'_>,
    radius: f32,
    length: f32,
    ndiv_circumference: usize,
    ndiv_length: usize,
    is_closed_end: bool,
    is_center: bool,
) -> PyResult<Capsules> {
    check_ndiv("ndiv_circumference", ndiv_circumference, 3)?;
    check_ndiv("ndiv_length", ndiv_length, 1)?;
    if is_closed_end {
        let (tri2vtx, vtx2xyz) = del_msh_cpu::trimesh3_primitive::cylinder_closed_end_yup::<u32, f32>(
            radius,
            length,
            ndiv_circumference,
            ndiv_length,
            is_center,
        );
        to_capsules(py, tri2vtx, vtx2xyz)
    } else {
        let (tri2vtx, vtx2xyz) = del_msh_cpu::trimesh3_primitive::cylinder_open_end_yup::<f32>(
            ndiv_circumference,
            ndiv_length,
            radius,
            length,
            is_center,
        );
        to_capsules(py, tri2vtx, vtx2xyz)
    }
}

/// Upper hemisphere (z >= 0) centered at the origin.
#[pyfunction]
fn trimesh3_primitive_hemisphere_zup(
    py: Python<'_>,
    radius: f32,
    ndiv_longtitude: usize,
    ndiv_latitude: usize,
) -> PyResult<Capsules> {
    check_ndiv("ndiv_longtitude", ndiv_longtitude, 1)?;
    check_ndiv("ndiv_latitude", ndiv_latitude, 3)?;
    let (tri2vtx, vtx2xyz) =
        del_msh_cpu::trimesh3_primitive::hemisphere_zup(radius, ndiv_longtitude, ndiv_latitude);
    to_capsules(py, tri2vtx, vtx2xyz)
}
